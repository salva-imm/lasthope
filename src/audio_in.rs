//! Ears: microphone -> Silero VAD -> Whisper, all local via sherpa-onnx.
//!
//! The mic is only open while the gate is open. The core closes the gate
//! whenever she is not listening (thinking, speaking, asleep, deafened), and
//! the mic thread then drops the input stream, so she never hears herself.
//!
//! The VAD finds stretches of speech; a turn ends only after a longer silence
//! (END_OF_TURN_MS, default 1.2 s), and the whole turn is transcribed at once,
//! so thinking pauses don't split a sentence and Whisper gets full context.
//! A turn that sounds cut off ("and…", "because the") is held a little longer
//! (HOLD); if nothing more comes it is passed on as trailed off, and she asks
//! for the rest.
//!
//! Bluetooth headsets drop to phone-call quality (16 kHz, both directions)
//! while their mic is open, so by default the headset's own mic is avoided
//! when another one (e.g. the laptop's) exists. The mic can be chosen live
//! (`MicChoice`: the Chamber's picker, `/mic`); MIC_DEVICE is only the
//! starting choice when none was saved.

use std::path::{Path, PathBuf};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use rodio::Source;
use rodio::cpal::traits::{DeviceTrait, HostTrait};
use rodio::microphone::{Input, Microphone, MicrophoneBuilder, available_inputs};
use sherpa_onnx::{
    LinearResampler, OfflineRecognizer, OfflineRecognizerConfig, VadModelConfig,
    VoiceActivityDetector,
};

use serde::Serialize;

use crate::config::{AsrEngine, Config};
use crate::corrections::Corrections;
use crate::route::Route;

const SAMPLE_RATE: i32 = 16_000;
pub const WHISPER_DIR: &str = "sherpa-onnx-whisper-small.en";
pub const MOONSHINE_DIR: &str = "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27";
/// Silence that closes one VAD speech segment (a turn may hold several).
const SEGMENT_SILENCE: f32 = 0.5;

/// Open/closed switch for the microphone, shared between the core and the
/// capture thread.
#[derive(Clone)]
pub struct Gate(Arc<(Mutex<bool>, Condvar)>);

impl Gate {
    pub fn new(open: bool) -> Self {
        Self(Arc::new((Mutex::new(open), Condvar::new())))
    }

    pub fn set(&self, open: bool) {
        let (lock, cvar) = &*self.0;
        let mut g = lock.lock().unwrap();
        if *g != open {
            *g = open;
            cvar.notify_all();
        }
    }

    pub fn is_open(&self) -> bool {
        *self.0.0.lock().unwrap()
    }

    fn wait_open(&self) {
        let (lock, cvar) = &*self.0;
        let mut g = lock.lock().unwrap();
        while !*g {
            g = cvar.wait(g).unwrap();
        }
    }
}

/// Which mic she should listen through, shared between the core (which
/// changes it) and the mic thread (which reopens the input when it changes).
/// `None` chooses automatically; "default" is the system default; any other
/// text picks the first input whose name contains it.
#[derive(Clone)]
pub struct MicChoice(Arc<Mutex<(Option<String>, u64)>>);

impl MicChoice {
    pub fn new(pref: Option<String>) -> Self {
        Self(Arc::new(Mutex::new((pref, 0))))
    }

    pub fn get(&self) -> Option<String> {
        self.0.lock().unwrap().0.clone()
    }

    pub fn set(&self, pref: Option<String>) {
        let mut g = self.0.lock().unwrap();
        g.0 = pref;
        g.1 += 1;
    }

    fn snapshot(&self) -> (Option<String>, u64) {
        self.0.lock().unwrap().clone()
    }

    fn generation(&self) -> u64 {
        self.0.lock().unwrap().1
    }
}

static ENGINE: std::sync::OnceLock<AsrEngine> = std::sync::OnceLock::new();

/// Choose the engine for this run (the Chamber shows it).
pub fn set_engine(engine: AsrEngine) {
    let _ = ENGINE.set(engine);
}

/// The engine the ears use, for the Chamber.
pub fn engine_name() -> &'static str {
    match ENGINE.get() {
        Some(AsrEngine::Moonshine) => "Moonshine Tiny",
        _ => "Whisper small.en",
    }
}

pub(crate) struct Ears {
    asr: OfflineRecognizer,
    vad: VoiceActivityDetector,
    /// `misheard => meant`, applied to every transcript.
    fix: Option<Corrections>,
}

/// Audio handed to the transcriber, from this machine's mic or a browser.
pub(crate) enum Chunk {
    /// Mono samples at `rate` Hz from the native mic (the VAD runs here).
    Audio { samples: Vec<f32>, rate: u32 },
    /// A stretch of speech the browser's VAD found: 16 kHz samples starting
    /// at `start` on the browser's timeline (samples since it began listening).
    Segment { start: i64, samples: Vec<f32> },
    /// Where the browser's timeline is now, and whether its VAD hears speech.
    Tick { now: i64, speaking: bool },
    /// The mic was closed (or the source changed): drop any half-heard utterance.
    Closed,
}

/// Load the models and start listening. Every finished turn is passed to
/// `on_heard`, with `true` when it trailed off mid-sentence. Returns once the models are loaded (or failed to).
///
/// Two threads: "mic" only drains the microphone (rodio keeps just 100 ms of
/// audio and silently drops the rest if nobody reads it), "transcriber" runs
/// VAD and Whisper. Slow transcription can therefore never lose speech.
///
/// Set `LASTHOPE_DEBUG_AUDIO=1` to save every turn to `debug-audio/`.
pub fn spawn(
    cfg: &Config,
    gate: Gate,
    choice: MicChoice,
    route: Route,
    on_heard: impl Fn(String, bool) + Send + 'static,
) -> Result<()> {
    let models = cfg.models_dir.clone();
    let engine = cfg.asr_engine;
    set_engine(engine);
    let fix = Corrections::new(cfg.corrections_path.clone());
    let turn_gap = (cfg.end_of_turn.as_secs_f64() * SAMPLE_RATE as f64) as i64;
    let debug_dir = std::env::var("LASTHOPE_DEBUG_AUDIO")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        .map(|_| PathBuf::from("debug-audio"));
    let (tx, rx) = std_mpsc::channel::<Chunk>();
    route.set_ears(tx.clone());
    let (init_tx, init_rx) = std_mpsc::channel();
    thread::Builder::new().name("transcriber".into()).spawn(move || {
        let ears = match Ears::load(&models, engine) {
            Ok(mut e) => {
                e.fix = Some(fix);
                let _ = init_tx.send(Ok(()));
                e
            }
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        };
        ears.transcribe_loop(rx, &on_heard, turn_gap, debug_dir);
    })?;
    init_rx.recv().context("transcriber thread died while loading")??;
    thread::Builder::new()
        .name("mic".into())
        .spawn(move || capture_loop(&gate, &tx, &choice, &route))?;
    Ok(())
}

/// Mic thread: open the mic while the gate is open, forward 50 ms mono chunks.
/// A new choice of mic closes the input at once and opens the chosen one.
/// While a browser is her mic, this machine's mic stays closed.
fn capture_loop(gate: &Gate, tx: &std_mpsc::Sender<Chunk>, choice: &MicChoice, route: &Route) {
    let mut announced = None;
    let mut warned = None;
    loop {
        gate.wait_open();
        if route.is_browser() {
            thread::sleep(Duration::from_millis(200));
            continue;
        }
        // chosen on every opening, so plugging headphones in or out is followed
        let (pref, generation) = choice.snapshot();
        let (mut mic, name, missing) = match open_mic(pref.as_deref()) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("  ! microphone: {e:#}; retrying in 2s");
                thread::sleep(Duration::from_secs(2));
                continue;
            }
        };
        if missing && warned != pref {
            eprintln!("  ! no microphone matches {:?}; listening through {name} until it returns", pref.as_deref().unwrap_or(""));
        }
        warned = if missing { pref.clone() } else { None };
        let channels = mic.channels().get() as usize;
        let rate = mic.sample_rate().get();
        let now = (name, rate, channels);
        if announced.as_ref() != Some(&now) {
            eprintln!("  (mic: {}, {rate} Hz, {channels} ch)", now.0);
            announced = Some(now);
        }
        let window = (rate / 20) as usize;
        'read: loop {
            let mut mono = Vec::with_capacity(window);
            while mono.len() < window {
                let mut sum = 0.0;
                for _ in 0..channels {
                    match mic.next() {
                        Some(s) => sum += s,
                        None => break 'read, // stream error: reopen
                    }
                }
                mono.push(sum / channels as f32);
            }
            if !gate.is_open() || choice.generation() != generation || route.is_browser() {
                break;
            }
            if tx.send(Chunk::Audio { samples: mono, rate }).is_err() {
                return;
            }
        }
        drop(mic); // closes the input stream until the gate reopens
        if tx.send(Chunk::Closed).is_err() {
            return;
        }
    }
}

fn device_name(d: &rodio::cpal::Device) -> Option<String> {
    d.description().ok().map(|d| d.name().to_string())
}

/// Which mic to open (`None` in the result: the system default), and
/// whether the preferred mic was missing (then the automatic choice is used).
/// - "default": the system default.
/// - other text: the first input whose name contains it.
/// - no preference: the default, unless it is the same device as the default
///   output (a headset) and another input exists: then that other input.
fn choose_input(pref: Option<&str>) -> Result<(Option<Input>, bool)> {
    let inputs = available_inputs()?;
    match pref {
        Some(p) if p.eq_ignore_ascii_case("default") => Ok((None, false)),
        Some(p) => {
            let wanted = p.to_lowercase();
            let exact = inputs.iter().position(|i| i.to_string().to_lowercase() == wanted);
            let near = || inputs.iter().position(|i| i.to_string().to_lowercase().contains(&wanted));
            match exact.or_else(near) {
                Some(i) => Ok((Some(inputs.into_iter().nth(i).expect("found")), false)),
                None => Ok((automatic(inputs), true)),
            }
        }
        None => Ok((automatic(inputs), false)),
    }
}

fn automatic(inputs: Vec<Input>) -> Option<Input> {
    let host = rodio::cpal::default_host();
    let default_in = host.default_input_device().and_then(|d| device_name(&d));
    let default_out = host.default_output_device().and_then(|d| device_name(&d));
    if default_in.is_some() && default_in == default_out {
        inputs.into_iter().find(|i| Some(i.to_string()) != default_in)
    } else {
        None
    }
}

/// The microphones on this machine, and which one she listens through.
#[derive(Clone, Debug, Serialize)]
pub struct Mics {
    pub inputs: Vec<MicInput>,
    /// The choice as stored: None is automatic, "default" the system default.
    pub choice: Option<String>,
    /// The mic she listens through with that choice, right now.
    pub listening: Option<String>,
    /// The chosen mic is not plugged in: the automatic choice stands in.
    pub missing: bool,
    /// The automatic choice passed over the headset's own mic.
    pub headset_avoided: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct MicInput {
    pub name: String,
    pub system_default: bool,
}

/// Look at the inputs now (this asks the system: call it off the async threads).
pub fn mics(choice: Option<&str>) -> Result<Mics> {
    let default_in = rodio::cpal::default_host().default_input_device().and_then(|d| device_name(&d));
    let inputs = available_inputs()?
        .into_iter()
        .map(|i| {
            let name = i.to_string();
            MicInput { system_default: Some(&name) == default_in.as_ref(), name }
        })
        .collect();
    let (chosen, missing) = choose_input(choice)?;
    let listening = chosen.map(|i| i.to_string()).or(default_in.clone());
    let automatic = choice.is_none() || missing;
    Ok(Mics {
        inputs,
        choice: choice.map(str::to_string),
        headset_avoided: automatic && listening.is_some() && listening != default_in,
        listening,
        missing,
    })
}

/// For `--mics`: list inputs and say which one would be used.
pub fn describe_mics(pref: Option<&str>) -> Result<String> {
    let m = mics(pref)?;
    let mut out = String::from("microphones:\n");
    for (n, input) in m.inputs.iter().enumerate() {
        let tag = if input.system_default { "  (system default)" } else { "" };
        out.push_str(&format!("  {}  {}{tag}\n", n + 1, input.name));
    }
    let speaker = rodio::cpal::default_host().default_output_device().and_then(|d| device_name(&d));
    out.push_str(&format!("speaker: {}\n", speaker.as_deref().unwrap_or("none")));
    out.push_str(&format!(
        "chosen: {}\n",
        match m.choice.as_deref() {
            None => "automatic".to_string(),
            Some(c) if c.eq_ignore_ascii_case("default") => "the system default".to_string(),
            Some(c) => format!("{c:?}{}", if m.missing { " (not plugged in)" } else { "" }),
        }
    ));
    out.push_str(&format!("she listens through: {}", m.listening.as_deref().unwrap_or("none")));
    if m.headset_avoided {
        out.push_str("  (the default mic is your headset's: avoided, it would drop the headset to call quality)");
    }
    Ok(out)
}

fn open_mic(pref: Option<&str>) -> Result<(Microphone, String, bool)> {
    let (input, missing) = choose_input(pref)?;
    let (builder, name) = match input {
        Some(input) => {
            let name = input.to_string();
            (MicrophoneBuilder::new().device(input)?, name)
        }
        None => {
            let name = rodio::cpal::default_host()
                .default_input_device()
                .and_then(|d| device_name(&d))
                .unwrap_or_else(|| "default".into());
            (MicrophoneBuilder::new().default_device()?, name)
        }
    };
    let mic = builder
        .default_config()?
        .prefer_channel_counts([1.try_into().unwrap()])
        .prefer_sample_rates([16_000.try_into().unwrap()])
        .open_stream()?;
    Ok((mic, name, missing))
}

impl Ears {
    pub(crate) fn load(models: &Path, engine: AsrEngine) -> Result<Self> {
        let file = |p: std::path::PathBuf| -> Result<String> {
            anyhow::ensure!(
                p.exists(),
                "missing model file {} (lasthope --fetch-models downloads it)",
                p.display()
            );
            Ok(p.to_string_lossy().into_owned())
        };

        let mut c = OfflineRecognizerConfig::default();
        match engine {
            AsrEngine::Whisper => {
                let dir = models.join(WHISPER_DIR);
                c.model_config.whisper.encoder = Some(file(dir.join("small.en-encoder.int8.onnx"))?);
                c.model_config.whisper.decoder = Some(file(dir.join("small.en-decoder.int8.onnx"))?);
                c.model_config.whisper.language = Some("en".into());
                c.model_config.whisper.task = Some("transcribe".into());
                c.model_config.whisper.tail_paddings = -1;
                c.model_config.tokens = Some(file(dir.join("small.en-tokens.txt"))?);
            }
            AsrEngine::Moonshine => {
                // Moonshine v2: an encoder and one merged decoder
                let dir = models.join(MOONSHINE_DIR);
                c.model_config.moonshine.encoder = Some(file(dir.join("encoder_model.ort"))?);
                c.model_config.moonshine.merged_decoder = Some(file(dir.join("decoder_model_merged.ort"))?);
                c.model_config.tokens = Some(file(dir.join("tokens.txt"))?);
            }
        }
        c.model_config.num_threads = 4;
        let asr = OfflineRecognizer::create(&c).ok_or_else(|| anyhow!("failed to load the {engine:?} model"))?;

        let mut v = VadModelConfig::default();
        v.silero_vad.model = Some(file(models.join("silero_vad.onnx"))?);
        v.silero_vad.threshold = 0.5;
        v.silero_vad.min_silence_duration = SEGMENT_SILENCE;
        v.silero_vad.min_speech_duration = 0.25;
        v.silero_vad.max_speech_duration = 30.0;
        v.silero_vad.window_size = 512;
        v.sample_rate = SAMPLE_RATE;
        v.num_threads = 1;
        let vad = VoiceActivityDetector::create(&v, 60.0).ok_or_else(|| anyhow!("failed to load VAD"))?;

        Ok(Self { asr, vad, fix: None })
    }

    /// Transcriber thread: the VAD finds speech, segments are gathered into a
    /// turn, and a turn is transcribed once `turn_gap` samples of silence follow.
    fn transcribe_loop(
        &self,
        rx: std_mpsc::Receiver<Chunk>,
        on_heard: &dyn Fn(String, bool),
        turn_gap: i64,
        debug_dir: Option<PathBuf>,
    ) {
        let mut resampler: Option<(u32, LinearResampler)> = None;
        let mut history = History::default();
        let mut turn = Turn::default();
        let mut saved = 0u32;
        // the turn held because it sounded unfinished, and what was heard of it
        let mut held = None;
        let transcribe = |span: (i64, i64), history: &History, saved: &mut u32| {
            let speech = history.slice(span.0, span.1);
            let started = Instant::now();
            let text = self.transcribe(speech);
            eprintln!(
                "  ({:.1}s of speech, transcribed in {} ms)",
                speech.len() as f32 / SAMPLE_RATE as f32,
                started.elapsed().as_millis()
            );
            if let Some(dir) = &debug_dir {
                *saved += 1;
                let _ = std::fs::create_dir_all(dir);
                let heard = dir.join(format!("heard-{saved:03}.wav"));
                let context = dir.join(format!("context-{saved:03}.wav"));
                sherpa_onnx::write(&heard.to_string_lossy(), speech, SAMPLE_RATE);
                let lead_in = history.slice(span.0 - CONTEXT, span.1);
                sherpa_onnx::write(&context.to_string_lossy(), lead_in, SAMPLE_RATE);
                eprintln!("  (saved {}: {text:?})", heard.display());
            }
            let text = clean_transcript(&text)?;
            match &self.fix {
                Some(fix) => clean_transcript(&fix.apply(&text)),
                None => Some(text),
            }
        };
        // a finished turn: passed on, or held once more if it sounds cut off
        type Held = Option<((i64, i64), Option<String>)>;
        let finish = |span: (i64, i64), turn: &mut Turn, held: &mut Held, history: &History, saved: &mut u32| {
            let (text, trailed) = match held.take() {
                Some((was, text)) if was == span => (text, true), // nothing more came
                _ => (transcribe(span, history, saved), false),
            };
            let Some(text) = text else { return };
            if !trailed && sounds_unfinished(&text) {
                eprintln!("  (sounds unfinished: \"{text}\"; listening on)");
                turn.hold(span);
                *held = Some((span, Some(text)));
                return;
            }
            on_heard(text, trailed);
        };

        for chunk in rx {
            let (samples, rate) = match chunk {
                Chunk::Audio { samples, rate } => (samples, rate),
                // the browser's VAD already found the speech: gather it into turns here
                Chunk::Segment { start, samples } => {
                    history.put(start, &samples);
                    turn.add_segment(start, samples.len() as i64);
                    continue;
                }
                Chunk::Tick { now, speaking } => {
                    let gap = if turn.held { turn_gap + HOLD } else { turn_gap };
                    if let Some(span) = turn.take_if_done(now, speaking, gap) {
                        finish(span, &mut turn, &mut held, &history, &mut saved);
                    }
                    continue;
                }
                Chunk::Closed => {
                    // mic closed mid-turn (she started speaking, muted, ...): drop it
                    self.vad.reset();
                    history = History::default();
                    turn = Turn::default();
                    held = None;
                    if let Some((_, r)) = &resampler {
                        r.reset();
                    }
                    continue;
                }
            };
            let samples = if rate as i32 == SAMPLE_RATE {
                samples
            } else {
                if resampler.as_ref().is_none_or(|(r, _)| *r != rate) {
                    resampler = LinearResampler::create(rate as i32, SAMPLE_RATE).map(|r| (rate, r));
                }
                match &resampler {
                    Some((_, r)) => r.resample(&samples, false),
                    None => {
                        eprintln!("  ! cannot resample {rate} Hz audio");
                        continue;
                    }
                }
            };
            self.vad.accept_waveform(&samples);
            history.push(&samples);

            while let Some(segment) = self.vad.front() {
                turn.add_segment(segment.start(), segment.n() as i64);
                self.vad.pop();
            }
            let gap = if turn.held { turn_gap + HOLD } else { turn_gap };
            if let Some(span) = turn.take_if_done(history.end(), self.vad.detected(), gap) {
                finish(span, &mut turn, &mut held, &history, &mut saved);
            }
        }
        // input ended (tests): whatever was being said is a turn
        self.vad.flush();
        while let Some(segment) = self.vad.front() {
            turn.add_segment(segment.start(), segment.n() as i64);
            self.vad.pop();
        }
        while let Some(span) = turn.take_if_done(i64::MAX, false, 0) {
            finish(span, &mut turn, &mut held, &history, &mut saved);
        }
    }

    /// Transcribe 16 kHz mono samples.
    pub(crate) fn transcribe(&self, samples: &[f32]) -> String {
        let stream = self.asr.create_stream();
        stream.accept_waveform(SAMPLE_RATE, samples);
        self.asr.decode(&stream);
        stream.get_result().map(|r| r.text).unwrap_or_default()
    }
}

/// Audio before the first segment of a turn, so soft first words survive
/// (the VAD fires a little after the "t" of "talk" begins).
const PREROLL: i64 = SAMPLE_RATE as i64 * 4 / 10; // 400 ms
/// Lead-in saved next to each turn in debug mode.
const CONTEXT: i64 = SAMPLE_RATE as i64 * 2;
/// How much recent audio to keep (also the longest possible turn).
const HISTORY: usize = SAMPLE_RATE as usize * 60;
/// Extra silence allowed after a turn that sounds cut off, before she asks.
const HOLD: i64 = SAMPLE_RATE as i64 * 3;
/// A turn this long is transcribed even if speech continues.
const MAX_TURN: i64 = SAMPLE_RATE as i64 * 45;

/// Recent audio fed to the VAD, indexed like the VAD's own sample positions
/// (counted from the last reset).
#[derive(Default)]
struct History {
    samples: Vec<f32>,
    /// VAD position of `samples[0]`.
    first: i64,
}

impl History {
    fn push(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
        if self.samples.len() > 2 * HISTORY {
            let drop = self.samples.len() - HISTORY;
            self.samples.drain(..drop);
            self.first += drop as i64;
        }
    }

    /// Place a browser segment at `start`: silence fills a gap before it, and
    /// it overwrites anything it overlaps (timelines jitter by a few ms).
    fn put(&mut self, start: i64, samples: &[f32]) {
        let end = self.end();
        if start - end > HISTORY as i64 {
            self.samples.clear();
            self.first = start;
        } else if start > end {
            self.samples.resize(self.samples.len() + (start - end) as usize, 0.0);
        }
        let from = start.max(self.first);
        let skip = (from - start) as usize;
        if skip >= samples.len() {
            return;
        }
        let at = (from - self.first) as usize;
        let overlap = (self.samples.len() - at).min(samples.len() - skip);
        self.samples[at..at + overlap].copy_from_slice(&samples[skip..skip + overlap]);
        let rest = &samples[skip + overlap..];
        self.push(rest);
    }

    /// VAD position just after the newest sample.
    fn end(&self) -> i64 {
        self.first + self.samples.len() as i64
    }

    fn slice(&self, from: i64, to: i64) -> &[f32] {
        let end = self.end().min(to).max(self.first);
        let from = from.max(self.first).min(end);
        &self.samples[(from - self.first) as usize..(end - self.first) as usize]
    }
}

/// Gathers VAD segments into one turn: from PREROLL before the first segment
/// (never reaching into the previous turn) to the end of the last one.
#[derive(Default)]
struct Turn {
    span: Option<(i64, i64)>,
    last_end: i64,
    /// Taken but put back: it sounded unfinished, so it waits for more.
    held: bool,
}

impl Turn {
    fn add_segment(&mut self, start: i64, len: i64) {
        let end = start + len;
        self.held = false; // they went on: an ordinary pause ends it again
        match &mut self.span {
            Some((_, e)) => *e = (*e).max(end),
            None => self.span = Some(((start - PREROLL).max(self.last_end), end)),
        }
    }

    /// The finished turn, once nobody is speaking and `gap` samples have
    /// passed since its speech ended (or it has grown too long).
    fn take_if_done(&mut self, now: i64, speaking: bool, gap: i64) -> Option<(i64, i64)> {
        let (start, end) = self.span?;
        let quiet_long_enough = !speaking && now.saturating_sub(end) >= gap;
        if quiet_long_enough || end - start >= MAX_TURN {
            self.span = None;
            self.held = false;
            self.last_end = end;
            Some((start, end))
        } else {
            None
        }
    }
}

impl Turn {
    /// Put a taken turn back, to wait HOLD longer for the rest of it.
    fn hold(&mut self, span: (i64, i64)) {
        self.span = Some(span);
        self.held = true;
    }
}

/// Does this turn stop mid-sentence? It ends in "...", a comma or a dash, or
/// on a word that cannot end a sentence ("and", "because", "the", "um").
/// A question or exclamation is finished, whatever its last word.
pub fn sounds_unfinished(text: &str) -> bool {
    const OPEN: &[&str] = &[
        "and", "or", "but", "because", "cause", "cuz", "although", "though", "unless", "whether",
        "if", "than", "the", "a", "an", "my", "your", "our", "their", "his", "of", "to", "from",
        "into", "with", "about", "which", "whose", "where", "when", "while", "um", "uh", "uhm",
        "umm", "er", "erm", "hmm", "also", "plus", "then",
    ];
    let t = text.trim();
    if t.ends_with(['?', '!']) {
        return false;
    }
    if t.ends_with("...") || t.ends_with(['…', ',', '-', '—', ':', ';']) {
        return true;
    }
    let last = t.trim_end_matches(['.', '"', '\'']).rsplit(char::is_whitespace).next().unwrap_or("");
    let last = last.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_lowercase();
    OPEN.contains(&last.as_str())
}

/// Drop Whisper's non-speech markers ("[BLANK_AUDIO]", "(wind blowing)") and
/// anything left that is no word: a lone letter or mark ("*g") is noise, a
/// number is kept.
fn clean_transcript(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    let mut depth = 0i32;
    for c in raw.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = (depth - 1).max(0),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    let out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let letters = out.chars().filter(|c| c.is_alphabetic()).count();
    (letters >= 2 || out.chars().any(|c| c.is_ascii_digit())).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed the transcriber thread Kokoro speech in 50 ms chunks, all at once
    /// (a worst case for slow transcription). Nothing may be lost.
    /// Needs the model files: `cargo test --release -- --ignored`
    #[test]
    #[ignore]
    fn transcriber_keeps_whole_utterances() {
        let voice = crate::speech_out::Engine::load(crate::config::TtsEngine::Kokoro, Path::new("./kokoro-multi-lang-v1_0")).unwrap();
        let ears = Ears::load(Path::new("./models"), AsrEngine::Whisper).unwrap();
        let (a, rate) = voice.synth("Talk to me.").unwrap().unwrap();
        let (b, _) = voice.synth("Tell me something about Rust and the EVM.").unwrap().unwrap();
        // Real mic level: the user's recordings peak around 0.04-0.08 RMS, Kokoro ~0.6.
        let quiet = |v: &[f32]| v.iter().map(|x| x * 0.08).collect::<Vec<f32>>();
        let (a, b) = (quiet(&a), quiet(&b));

        // a turn ends after 1.2 s of silence: shorter thinking pauses stay in one turn
        let gap = (1.2 * SAMPLE_RATE as f64) as i64;
        for (pause_ms, expected) in [(400u32, 1usize), (900, 1), (1800, 2)] {
            let mut audio = vec![0.0; rate as usize / 2];
            audio.extend(&a);
            audio.extend(vec![0.0; (rate * pause_ms / 1000) as usize]);
            audio.extend(&b);
            audio.extend(vec![0.0; rate as usize * 2]);

            let (tx, rx) = std_mpsc::channel();
            for c in audio.chunks(rate as usize / 20) {
                tx.send(Chunk::Audio { samples: c.to_vec(), rate }).unwrap();
            }
            drop(tx);
            let heard = std::cell::RefCell::new(Vec::new());
            ears.transcribe_loop(rx, &|t, _| heard.borrow_mut().push(t), gap, None);
            let heard = heard.into_inner();
            println!("pause {pause_ms} ms -> {heard:?}");
            assert_eq!(heard.len(), expected, "{heard:?}");
            let all = heard.join(" ").to_lowercase();
            assert!(all.starts_with("talk to me"), "{all}");
            assert!(all.contains("rust") && all.contains("evm"), "{all}");
            ears.vad.reset();
        }
    }

    /// Diagnostic: how late does the VAD open a segment on real recordings?
    /// `cargo test --release vad_onset_lag -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn vad_onset_lag() {
        let ears = Ears::load(Path::new("./models"), AsrEngine::Whisper).unwrap();
        let mut files: Vec<_> = std::fs::read_dir("debug-audio").unwrap().flatten().map(|e| e.path()).collect();
        files.sort();
        for f in files {
            let wave = sherpa_onnx::Wave::read(&f.to_string_lossy()).unwrap();
            let speech = wave.samples();
            let lead = SAMPLE_RATE as usize; // 1 s of silence before
            let onset = lead + speech.iter().position(|x| x.abs() > 0.01).unwrap_or(0);
            let mut audio = vec![0.0f32; lead];
            audio.extend_from_slice(speech);
            audio.extend(vec![0.0f32; SAMPLE_RATE as usize]);
            ears.vad.reset();
            for c in audio.chunks(800) {
                ears.vad.accept_waveform(c);
            }
            ears.vad.flush();
            if let Some(seg) = ears.vad.front() {
                let lag_ms = (seg.start() - onset as i64) * 1000 / SAMPLE_RATE as i64;
                println!("{}: segment opens {lag_ms:+} ms vs first sound", f.display());
            }
            while ears.vad.front().is_some() {
                ears.vad.pop();
            }
        }
    }

    #[test]
    fn turn_joins_segments_until_a_long_silence() {
        let sec = SAMPLE_RATE as i64;
        let mut t = Turn::default();
        t.add_segment(2 * sec, sec); // speech 2.0-3.0 s
        assert_eq!(t.take_if_done(3 * sec + sec / 2, false, sec), None); // 0.5 s quiet: wait
        t.add_segment(3 * sec + sec / 2, sec); // speech again 3.5-4.5 s
        assert_eq!(t.take_if_done(5 * sec, true, sec), None); // still speaking
        assert_eq!(t.take_if_done(5 * sec + sec / 2, false, sec), Some((2 * sec - PREROLL, 4 * sec + sec / 2)));
        assert_eq!(t.take_if_done(9 * sec, false, sec), None); // nothing pending
        // next turn starts 0.1 s after the last: preroll stops at the previous end
        t.add_segment(4 * sec + sec / 2 + sec / 10, sec);
        assert_eq!(t.take_if_done(20 * sec, false, sec).unwrap().0, 4 * sec + sec / 2);
    }

    #[test]
    fn unfinished_turns_are_held_longer() {
        let sec = SAMPLE_RATE as i64;
        let mut t = Turn::default();
        t.add_segment(sec, sec); // speech 1-2 s
        let span = t.take_if_done(3 * sec + sec / 2, false, sec).unwrap();
        t.hold(span); // it sounded cut off
        assert!(t.held);
        assert_eq!(t.take_if_done(4 * sec, false, sec + HOLD), None, "still holding the same span");
        assert_eq!(t.take_if_done(6 * sec, false, sec + HOLD), Some(span), "given up waiting: the same span");
        // they went on: the turn grows and an ordinary pause ends it again
        t.hold(span);
        t.add_segment(3 * sec, sec);
        assert!(!t.held);
        assert_eq!(t.take_if_done(5 * sec + sec / 2, false, sec), Some((span.0, 4 * sec)));
    }

    #[test]
    fn sentences_that_stop_midway() {
        for cut in ["I was thinking about the.", "I want to learn more about", "So I went there and",
            "Because...", "It is, um", "My plan for tomorrow is,", "I think the main problem with"] {
            assert!(sounds_unfinished(cut), "{cut}");
        }
        for whole in ["I kept my oath.", "Thank you.", "Go on.", "What do you think of?", "I think so.",
            "That's it.", "I did a vigil", "Read the next page.", "Me too!"] {
            assert!(!sounds_unfinished(whole), "{whole}");
        }
    }

    /// Kokoro's voice through the real VAD and Whisper: a sentence broken off
    /// is held, and passed on as trailed only if nothing follows.
    /// `cargo test --release trailing_off -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn trailing_off_is_held_then_passed_on() {
        let voice = crate::speech_out::Engine::load(crate::config::TtsEngine::Kokoro, Path::new("./kokoro-multi-lang-v1_0")).unwrap();
        for engine in [AsrEngine::Whisper, AsrEngine::Moonshine] {
            let ears = Ears::load(Path::new("./models"), engine).unwrap();
            let (cut, rate) = voice.synth("Tomorrow I will study the storage layout and").unwrap().unwrap();
            let (rest, _) = voice.synth("then write a contract that uses it.").unwrap().unwrap();
            let quiet = |v: &[f32]| v.iter().map(|x| x * 0.08).collect::<Vec<f32>>();
            let gap = (1.2 * SAMPLE_RATE as f64) as i64;
            let silence = |secs: f32| vec![0.0; (rate as f32 * secs) as usize];
            let run = |audio: Vec<f32>| {
                let (tx, rx) = std_mpsc::channel();
                for c in audio.chunks(rate as usize / 20) {
                    tx.send(Chunk::Audio { samples: c.to_vec(), rate }).unwrap();
                }
                drop(tx);
                let heard = std::cell::RefCell::new(Vec::new());
                ears.transcribe_loop(rx, &|t, trailed| heard.borrow_mut().push((t, trailed)), gap, None);
                ears.vad.reset();
                heard.into_inner()
            };
            // a 2 s pause after "the": longer than a turn, shorter than the hold
            let mut went_on = silence(0.5);
            went_on.extend(quiet(&cut));
            went_on.extend(silence(2.0));
            went_on.extend(quiet(&rest));
            went_on.extend(silence(2.0));
            let heard = run(went_on);
            println!("{engine:?} went on -> {heard:?}");
            assert_eq!(heard.len(), 1, "{heard:?}");
            assert!(!heard[0].1 && heard[0].0.to_lowercase().contains("contract"), "{heard:?}");
            // nothing follows: passed on, marked trailed
            let mut stopped = silence(0.5);
            stopped.extend(quiet(&cut));
            stopped.extend(silence(6.0));
            let heard = run(stopped);
            println!("{engine:?} stopped -> {heard:?}");
            assert_eq!(heard.len(), 1, "{heard:?}");
            assert!(heard[0].1, "{heard:?}");
        }
    }

    #[test]
    fn overlong_turn_is_cut() {
        let mut t = Turn::default();
        t.add_segment(PREROLL, MAX_TURN);
        assert_eq!(t.take_if_done(MAX_TURN, true, i64::MAX), Some((0, PREROLL + MAX_TURN)));
    }

    #[test]
    fn history_trims_and_keeps_positions() {
        let mut h = History::default();
        let chunk = vec![1.0f32; HISTORY];
        h.push(&chunk);
        h.push(&chunk);
        h.push(&[2.0; 10]);
        assert_eq!(h.samples.len(), HISTORY);
        assert_eq!(h.first, (2 * HISTORY + 10 - HISTORY) as i64);
        let end = (2 * HISTORY + 10) as i64;
        assert_eq!(h.slice(end - 10, end), &[2.0; 10]);
        assert!(h.slice(0, 5).is_empty()); // trimmed away
    }

    #[test]
    fn browser_segments_land_at_their_place() {
        let mut h = History::default();
        h.put(100, &[1.0; 50]); // a gap before it becomes silence
        assert_eq!(h.end(), 150);
        assert_eq!(h.slice(0, 100), &[0.0; 100][..]);
        assert_eq!(h.slice(100, 150), &[1.0; 50][..]);
        h.put(140, &[2.0; 20]); // overlaps the tail: overwrites, then extends
        assert_eq!(h.end(), 160);
        assert_eq!(h.slice(130, 140), &[1.0; 10][..]);
        assert_eq!(h.slice(140, 160), &[2.0; 20][..]);
        h.put(160 + 2 * HISTORY as i64, &[3.0; 5]); // far later: starts afresh
        assert_eq!(h.first, 160 + 2 * HISTORY as i64);
        assert_eq!(h.samples, vec![3.0; 5]);
    }

    /// The browser path: two segments with a thinking pause make one turn,
    /// passed on once the ticks show a long enough silence.
    #[test]
    #[ignore]
    fn browser_segments_make_turns() {
        let voice = crate::speech_out::Engine::load(crate::config::TtsEngine::Kokoro, Path::new("./kokoro-multi-lang-v1_0")).unwrap();
        let ears = Ears::load(Path::new("./models"), AsrEngine::Moonshine).unwrap();
        let to16k = |text: &str| {
            let (v, rate) = voice.synth(text).unwrap().unwrap();
            let r = LinearResampler::create(rate as i32, SAMPLE_RATE).unwrap();
            r.resample(&v.iter().map(|x| x * 0.08).collect::<Vec<f32>>(), true)
        };
        let (a, b) = (to16k("Talk to me."), to16k("Tell me something about Rust."));
        let gap = (1.2 * SAMPLE_RATE as f64) as i64;
        let (tx, rx) = std_mpsc::channel();
        let b_start = a.len() as i64 + SAMPLE_RATE as i64 * 9 / 10;
        let b_end = b_start + b.len() as i64;
        tx.send(Chunk::Segment { start: 0, samples: a.clone() }).unwrap();
        tx.send(Chunk::Tick { now: b_start - 100, speaking: false }).unwrap(); // a thinking pause
        tx.send(Chunk::Segment { start: b_start, samples: b }).unwrap();
        tx.send(Chunk::Tick { now: b_end + gap / 2, speaking: false }).unwrap(); // not yet
        tx.send(Chunk::Tick { now: b_end + gap, speaking: false }).unwrap(); // done
        drop(tx);
        let heard = std::cell::RefCell::new(Vec::new());
        ears.transcribe_loop(rx, &|t, trailed| heard.borrow_mut().push((t, trailed)), gap, None);
        let heard = heard.into_inner();
        println!("{heard:?}");
        assert_eq!(heard.len(), 1, "{heard:?}");
        assert!(heard[0].0.to_lowercase().contains("rust"), "{heard:?}");
    }

    #[test]
    fn transcript_cleaning() {
        assert_eq!(clean_transcript(" [BLANK_AUDIO] "), None);
        assert_eq!(clean_transcript("(wind blowing) ..."), None);
        assert_eq!(clean_transcript(" *g"), None);
        assert_eq!(clean_transcript("42").as_deref(), Some("42"));
        assert_eq!(clean_transcript("No.").as_deref(), Some("No."));
        assert_eq!(
            clean_transcript(" Talk to me,  (coughs) what is the EVM? "),
            Some("Talk to me, what is the EVM?".into())
        );
    }
}
