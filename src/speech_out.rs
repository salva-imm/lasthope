//! Her voice: text -> loqui-g2p phonemes -> a TTS engine -> rodio.
//!
//! Two engines read the same phonemes: Kokoro (sherpa-onnx, 28 voices,
//! ~400 MB) and sanoTTS (two tiny voices in pure Rust, ~3 MB). TTS_ENGINE
//! picks one at start. sanoTTS is GPL-3.0 code and is only built with
//! `--features sano`.
//!
//! A dedicated thread owns the engine and the speaker. Replies are split
//! into sentences; the next sentence is synthesized while the previous one
//! plays, and speech can be cut off at any moment through a cancel flag.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use loqui_g2p::{Dialect, G2p, OovFallback};
use rodio::buffer::SamplesBuffer;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player};
use sherpa_onnx::{GenerationConfig, OfflineTts, OfflineTtsConfig};
use tokio::sync::oneshot;

use crate::config::{Config, TtsEngine};
use crate::route::{Route, ToBrowser};
#[cfg(feature = "sano")]
use crate::sano_amy::Amy;
#[cfg(feature = "sano")]
use crate::sano_heart::HeartNano;

pub const DEFAULT_SPEED: f32 = 1.0;

/// The voices one engine offers, and how fast it may be made to speak.
pub struct VoiceList {
    pub engine: &'static str,
    pub voices: &'static [(i32, &'static str)],
    pub default: i32,
    /// Pace in percent (100 = the voice's own pace).
    pub pace: (u32, u32),
    /// Where the chosen voice is kept (each engine remembers its own).
    pub setting: &'static str,
}

impl VoiceList {
    pub fn name(&self, id: i32) -> Option<&'static str> {
        self.voices.iter().find(|(v, _)| *v == id).map(|(_, n)| *n)
    }
}

/// The English speakers of kokoro-multi-lang-v1_0 (ids 0-27, in voices.bin
/// order). The rest of its 53 voices are other languages, which our English
/// phonemizer cannot feed.
const KOKORO: VoiceList = VoiceList {
    engine: "Kokoro",
    voices: &[
        (0, "Alloy (US)"), (1, "Aoede (US)"), (2, "Bella (US)"), (3, "Heart (US)"),
        (4, "Jessica (US)"), (5, "Kore (US)"), (6, "Nicole (US)"), (7, "Nova (US)"),
        (8, "River (US)"), (9, "Sarah (US)"), (10, "Sky (US)"), (11, "Adam (US, male)"),
        (12, "Echo (US, male)"), (13, "Eric (US, male)"), (14, "Fenrir (US, male)"),
        (15, "Liam (US, male)"), (16, "Michael (US, male)"), (17, "Onyx (US, male)"),
        (18, "Puck (US, male)"), (19, "Santa (US, male)"), (20, "Alice (UK)"), (21, "Emma (UK)"),
        (22, "Isabella (UK)"), (23, "Lily (UK)"), (24, "Daniel (UK, male)"),
        (25, "Fable (UK, male)"), (26, "George (UK, male)"), (27, "Lewis (UK, male)"),
    ],
    default: 2, // Bella, the voice used so far
    pace: (70, 130),
    setting: "voice",
};

const SANO: VoiceList = VoiceList {
    engine: "sanoTTS",
    voices: &[(SANO_HEART, "Heart nano (US, 104k)"), (SANO_AMY, "Amy (US, 1.46M)")],
    default: SANO_HEART,
    pace: (70, 130),
    setting: "voice.sano",
};
const SANO_HEART: i32 = 0;
const SANO_AMY: i32 = 1;

static ENGINE: OnceLock<TtsEngine> = OnceLock::new();

/// Choose the engine for this run (before the voice thread starts).
pub fn set_engine(engine: TtsEngine) {
    let _ = ENGINE.set(engine);
}

/// The active engine's voices (Kokoro's until `set_engine` says otherwise).
pub fn voice_list() -> &'static VoiceList {
    match ENGINE.get() {
        Some(TtsEngine::Sano) => &SANO,
        _ => &KOKORO,
    }
}

/// Which voice and pace she speaks with; changeable while she runs.
pub struct VoiceSettings {
    sid: AtomicI32,
    /// f32 bits
    speed: AtomicU32,
}

impl VoiceSettings {
    fn new(list: &VoiceList) -> Self {
        Self { sid: AtomicI32::new(list.default), speed: AtomicU32::new(DEFAULT_SPEED.to_bits()) }
    }

    fn set(&self, list: &VoiceList, sid: i32, speed: f32) {
        if list.name(sid).is_some() {
            self.sid.store(sid, Ordering::Relaxed);
        }
        let (lo, hi) = list.pace;
        let speed = speed.clamp(lo as f32 / 100.0, hi as f32 / 100.0);
        self.speed.store(speed.to_bits(), Ordering::Relaxed);
    }

    fn get(&self) -> (i32, f32) {
        (self.sid.load(Ordering::Relaxed), f32::from_bits(self.speed.load(Ordering::Relaxed)))
    }
}
/// Silence before each reply (see `speak`).
const LEAD_IN_MS: usize = 200;

/// Words the phonemizer would get wrong, rewritten before phonemizing.
const PRONUNCIATIONS: &[(&str, &str)] = &[("lasthope", "Last Hope"), ("API", "A P I")];

/// Something that can say things. Voice mode speaks aloud; text mode prints.
pub trait Mouth: Send + Sync {
    /// Speak `text`; resolves when finished or cancelled via `cancel`.
    fn speak(&self, text: String, cancel: Arc<AtomicBool>) -> oneshot::Receiver<Result<()>>;
    /// Synthesize `text` into a WAV file instead of playing it.
    fn save_wav(&self, text: String, path: PathBuf) -> oneshot::Receiver<Result<()>>;
    /// Change voice and pace (no-op without a voice).
    fn set_voice(&self, _sid: i32, _speed: f32) {}
}

enum Job {
    Speak { text: String, cancel: Arc<AtomicBool>, done: oneshot::Sender<Result<()>> },
    Save { text: String, path: PathBuf, done: oneshot::Sender<Result<()>> },
}

/// Handle to the voice thread.
pub struct Voice {
    jobs: std_mpsc::Sender<Job>,
    settings: Arc<VoiceSettings>,
}

impl Voice {
    /// Load the engine and the phonemizer on a dedicated thread. She speaks
    /// through this machine's speaker, or the browser `route` names.
    pub fn spawn(cfg: &Config, route: Route) -> Result<Self> {
        set_engine(cfg.tts_engine);
        let dir = match cfg.tts_engine {
            TtsEngine::Kokoro => cfg.kokoro_dir.clone(),
            TtsEngine::Sano => cfg.models_dir.join("sano"),
        };
        let kind = cfg.tts_engine;
        let settings = Arc::new(VoiceSettings::new(voice_list()));
        let engine_settings = settings.clone();
        let (jobs, rx) = std_mpsc::channel::<Job>();
        let (init_tx, init_rx) = std_mpsc::channel();
        thread::Builder::new().name("voice".into()).spawn(move || {
            let engine = match Engine::load(kind, &dir) {
                Ok(mut e) => {
                    e.settings = engine_settings;
                    let _ = init_tx.send(Ok(()));
                    e
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            for job in rx {
                match job {
                    Job::Speak { text, cancel, done } => {
                        let spoken = if route.is_browser() {
                            engine.speak_in_browser(&text, &cancel, &route)
                        } else {
                            engine.speak(&text, &cancel)
                        };
                        let _ = done.send(spoken);
                    }
                    Job::Save { text, path, done } => {
                        let _ = done.send(engine.save_wav(&text, &path));
                    }
                }
            }
        })?;
        init_rx.recv().context("voice thread died while loading")??;
        Ok(Self { jobs, settings })
    }

    fn submit(&self, make: impl FnOnce(oneshot::Sender<Result<()>>) -> Job) -> oneshot::Receiver<Result<()>> {
        let (tx, rx) = oneshot::channel();
        // If the thread is gone, the dropped sender resolves the receiver with an error.
        let _ = self.jobs.send(make(tx));
        rx
    }
}

impl Mouth for Voice {
    fn speak(&self, text: String, cancel: Arc<AtomicBool>) -> oneshot::Receiver<Result<()>> {
        self.submit(|done| Job::Speak { text, cancel, done })
    }

    fn save_wav(&self, text: String, path: PathBuf) -> oneshot::Receiver<Result<()>> {
        self.submit(|done| Job::Save { text, path, done })
    }

    fn set_voice(&self, sid: i32, speed: f32) {
        self.settings.set(voice_list(), sid, speed);
    }
}

enum Tts {
    Kokoro(OfflineTts),
    /// GPL-3.0 code, only in builds with the `sano` feature.
    #[cfg(feature = "sano")]
    Sano { heart: Box<HeartNano>, amy: Box<Amy> },
}

pub(crate) struct Engine {
    tts: Tts,
    g2p: G2p,
    settings: Arc<VoiceSettings>,
}

impl Engine {
    /// `dir`: the Kokoro folder, or the folder holding sanoTTS's `heart-nano/` and `amy/`.
    pub(crate) fn load(kind: TtsEngine, dir: &Path) -> Result<Self> {
        let file = |name: &str| -> Result<String> {
            let p = dir.join(name);
            anyhow::ensure!(p.exists(), "missing voice file {} (lasthope --fetch-models downloads it)", p.display());
            Ok(p.to_string_lossy().into_owned())
        };
        let tts = match kind {
            TtsEngine::Kokoro => {
                let mut c = OfflineTtsConfig::default();
                c.model.kokoro.model = Some(file("model.onnx")?);
                c.model.kokoro.voices = Some(file("voices.bin")?);
                c.model.kokoro.tokens = Some(file("tokens.txt")?);
                c.model.kokoro.length_scale = 1.0;
                c.model.num_threads = 4;
                c.max_num_sentences = 1;
                Tts::Kokoro(OfflineTts::create(&c).ok_or_else(|| anyhow!("failed to load Kokoro"))?)
            }
            #[cfg(not(feature = "sano"))]
            TtsEngine::Sano => anyhow::bail!("{}", crate::config::SANO_MISSING),
            #[cfg(feature = "sano")]
            TtsEngine::Sano => {
                file("heart-nano/front_q8.bin")?;
                file("amy/manifest.json")?;
                Tts::Sano {
                    heart: Box::new(HeartNano::load(&dir.join("heart-nano")).context("loading sanoTTS heart-nano")?),
                    amy: Box::new(Amy::load(&dir.join("amy")).context("loading sanoTTS amy")?),
                }
            }
        };
        let g2p = G2p::new(Dialect::American, OovFallback::Neural)
            .map_err(|e| anyhow!("failed to load phonemizer: {e:?}"))?;
        let list = match kind {
            TtsEngine::Kokoro => &KOKORO,
            TtsEngine::Sano => &SANO,
        };
        Ok(Self { tts, g2p, settings: Arc::new(VoiceSettings::new(list)) })
    }

    /// Choose voice and pace directly (tests and `--say`).
    pub(crate) fn set_voice(&self, sid: i32, speed: f32) {
        let list = match self.tts {
            Tts::Kokoro(_) => &KOKORO,
            #[cfg(feature = "sano")]
            Tts::Sano { .. } => &SANO,
        };
        self.settings.set(list, sid, speed);
    }

    /// One sentence -> samples at the model's sample rate.
    pub(crate) fn synth(&self, sentence: &str) -> Result<Option<(Vec<f32>, u32)>> {
        let phonemes = self.g2p.phonemize(sentence);
        if phonemes.trim().is_empty() {
            return Ok(None);
        }
        let (sid, speed) = self.settings.get();
        match &self.tts {
            Tts::Kokoro(tts) => {
                let cfg = GenerationConfig {
                    sid,
                    speed,
                    phoneme_codepoints: Some(vec![phonemes.chars().map(|c| c as i32).collect()]),
                    ..Default::default()
                };
                let audio = tts
                    .generate_with_config::<fn(&[f32], f32) -> bool>("", &cfg, None)
                    .ok_or_else(|| anyhow!("speech synthesis failed for {sentence:?}"))?;
                Ok(Some((audio.samples().to_vec(), audio.sample_rate() as u32)))
            }
            // pace is the inverse of how long each sound lasts
            #[cfg(feature = "sano")]
            Tts::Sano { heart, amy } => {
                let (samples, rate) = if sid == SANO_AMY {
                    let ids = amy.ids(&phonemes);
                    if ids.len() <= 3 {
                        return Ok(None); // only the framing: nothing it can say
                    }
                    (amy.synth(&ids, 1.0 / speed)?, amy.sample_rate())
                } else {
                    let ids = heart.ids(&phonemes);
                    if ids.is_empty() {
                        return Ok(None);
                    }
                    (heart.synth(&ids, 1.0 / speed, crate::sano_heart::DEFAULT_SEED)?, HeartNano::SAMPLE_RATE)
                };
                Ok((!samples.is_empty()).then_some((samples, rate)))
            }
        }
    }

    fn speak(&self, text: &str, cancel: &AtomicBool) -> Result<()> {
        // Open the speaker per reply so a changed output device (headphones) is picked up.
        let mut sink = open_speaker()?;
        sink.log_on_drop(false);
        let player = Player::connect_new(sink.mixer());
        // Bluetooth headphones often swallow the first moments of a new stream;
        // let that be silence rather than her first syllable.
        player.append(SamplesBuffer::new(
            1.try_into().unwrap(),
            24_000.try_into().unwrap(),
            vec![0.0f32; 24_000 * LEAD_IN_MS / 1000],
        ));

        for sentence in split_sentences(&for_speech(text)) {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            if let Some((samples, rate)) = self.synth(&sentence)? {
                player.append(SamplesBuffer::new(
                    1.try_into().unwrap(),
                    rate.try_into().context("zero sample rate")?,
                    samples,
                ));
            }
        }
        while !player.empty() {
            if cancel.load(Ordering::Relaxed) {
                player.stop();
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
        Ok(())
    }

    /// Send each sentence to the browser as it is made; it plays them in
    /// order and says when each has finished, so the mic stays closed until
    /// her last word has actually been heard.
    fn speak_in_browser(&self, text: &str, cancel: &AtomicBool, route: &Route) -> Result<()> {
        // nobody to hear her yet: hold her words until a browser connects
        // (or she is cut off), so a greeting is not spoken into the void
        if !route.has_client() {
            eprintln!("  (waiting for a browser to speak through: open the chamber and press Connect)");
            while !route.has_client() {
                if cancel.load(Ordering::Relaxed) || !route.is_browser() {
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(100));
            }
            thread::sleep(Duration::from_millis(500)); // let the page start its audio
        }
        let mut last = None;
        let mut total = 0.0f32;
        for sentence in split_sentences(&for_speech(text)) {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            if let Some((samples, rate)) = self.synth(&sentence)? {
                total += samples.len() as f32 / rate as f32;
                match route.play(samples, rate) {
                    Some(id) => last = Some(id),
                    None => break, // the browser left
                }
            }
        }
        if let Some(id) = last {
            // the browser may lag behind, but never by more than a few seconds
            let limit = Duration::from_secs_f32(total + 5.0);
            if !route.wait_played(id, cancel, limit) {
                route.send(ToBrowser::Stop);
            }
        }
        Ok(())
    }

    pub(crate) fn save_wav(&self, text: &str, path: &Path) -> Result<()> {
        let mut all = Vec::new();
        let mut rate = 0;
        for sentence in split_sentences(&for_speech(text)) {
            if let Some((samples, r)) = self.synth(&sentence)? {
                all.extend(samples);
                rate = r;
            }
        }
        anyhow::ensure!(!all.is_empty(), "nothing to say");
        let ok = sherpa_onnx::write(&path.to_string_lossy(), &all, rate as i32);
        anyhow::ensure!(ok, "could not write {}", path.display());
        Ok(())
    }
}

/// Open the default output device with a buffer size it actually supports.
/// rodio aims for 50 ms (2048 frames at 44.1 kHz), which Bluetooth headphones
/// on macOS reject ("supported range 14..=1024"), so clamp to the device's
/// range; then try the device's own default; then rodio's full fallback.
fn open_speaker() -> Result<MixerDeviceSink> {
    use rodio::cpal::traits::{DeviceTrait, HostTrait};
    use rodio::cpal::{BufferSize, SupportedBufferSize};

    let device = rodio::cpal::default_host().default_output_device();
    if let Some(device) = device {
        if let Ok(config) = device.default_output_config() {
            let ideal = (config.sample_rate() / 20).next_power_of_two() / 2; // ~50 ms
            let size = match *config.buffer_size() {
                SupportedBufferSize::Range { min, max } => ideal.clamp(min, max),
                SupportedBufferSize::Unknown => ideal,
            };
            for buffer in [BufferSize::Fixed(size), BufferSize::Default] {
                if let Ok(sink) = DeviceSinkBuilder::from_device(device.clone())
                    .map(|b| b.with_buffer_size(buffer))
                    .and_then(|b| b.open_stream())
                {
                    return Ok(sink);
                }
            }
        }
    }
    DeviceSinkBuilder::open_default_sink().context("opening the speaker")
}

/// Strip what cannot be spoken (markdown symbols) and apply pronunciation fixes.
pub fn for_speech(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .filter(|c| !matches!(c, '*' | '_' | '#' | '`' | '~'))
        .map(|c| if matches!(c, '|' | '>') { ' ' } else { c })
        .collect();
    cleaned
        .split_whitespace()
        .map(|word| {
            // the first run of letters/digits, so "lasthope's" matches "lasthope"
            let core = word
                .find(char::is_alphanumeric)
                .map(|s| {
                    let rest = &word[s..];
                    &rest[..rest.find(|c: char| !c.is_alphanumeric()).unwrap_or(rest.len())]
                })
                .unwrap_or("");
            match PRONUNCIATIONS.iter().find(|(w, _)| w.eq_ignore_ascii_case(core)) {
                Some((_, say)) if !core.is_empty() => word.replacen(core, say, 1),
                _ => word.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Split into sentences on . ? ! (followed by space or end) and line breaks.
/// Decimals like "3.5" stay intact. Terminal punctuation is kept.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\n' {
            push_trimmed(&mut out, &mut current);
            continue;
        }
        current.push(c);
        if matches!(c, '.' | '?' | '!') {
            // keep runs like "?!" or "..." together
            while let Some(&n) = chars.peek() {
                if matches!(n, '.' | '?' | '!' | '"' | '\'' | ')') {
                    current.push(n);
                    chars.next();
                } else {
                    break;
                }
            }
            if chars.peek().is_none_or(|n| n.is_whitespace()) {
                push_trimmed(&mut out, &mut current);
            }
        }
    }
    push_trimmed(&mut out, &mut current);
    out
}

fn push_trimmed(out: &mut Vec<String>, current: &mut String) {
    let s = current.trim();
    if s.chars().any(char::is_alphanumeric) {
        out.push(s.to_string());
    }
    current.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_sentence_ends() {
        assert_eq!(
            split_sentences("The work waits. Did you keep it? Speak!"),
            vec!["The work waits.", "Did you keep it?", "Speak!"]
        );
    }

    #[test]
    fn keeps_decimals_and_runs() {
        assert_eq!(
            split_sentences("Version 3.5 is out... Really?! Yes"),
            vec!["Version 3.5 is out...", "Really?!", "Yes"]
        );
    }

    #[test]
    fn splits_lines_and_drops_empty() {
        assert_eq!(
            split_sentences("First line\n\n  \nSecond. . ."),
            vec!["First line", "Second."]
        );
        assert!(split_sentences("  ... ").is_empty());
    }

    /// Kokoro -> Whisper through the real modules, no mic or speaker needed.
    /// Needs the model files: `cargo test --release -- --ignored`
    #[test]
    #[ignore]
    fn voice_round_trip_through_whisper() {
        let engine = Engine::load(TtsEngine::Kokoro, Path::new("./kokoro-multi-lang-v1_0")).unwrap();
        let ears = crate::audio_in::Ears::load(Path::new("./models"), crate::config::AsrEngine::Whisper).unwrap();
        let said = "Did you keep your oath? Twenty five minutes of Rust and the EVM, Lasthope.";
        let mut heard = Vec::new();
        for sentence in split_sentences(&for_speech(said)) {
            let (samples, rate) = engine.synth(&sentence).unwrap().unwrap();
            let rs = sherpa_onnx::LinearResampler::create(rate as i32, 16_000).unwrap();
            heard.push(ears.transcribe(&rs.resample(&samples, true)));
        }
        let heard = heard.join(" ").to_lowercase();
        println!("heard: {heard}");
        for word in ["oath", "minutes", "rust", "evm", "last hope"] {
            assert!(heard.contains(word), "missing {word:?} in {heard:?}");
        }
    }

    /// Opens the real default speaker and plays 300 ms of silence.
    /// `cargo test --release opens_the_speaker -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn opens_the_speaker() {
        let mut sink = open_speaker().expect("speaker");
        sink.log_on_drop(false);
        println!("speaker config: {:?}", sink.config());
        let player = Player::connect_new(sink.mixer());
        player.append(SamplesBuffer::new(1.try_into().unwrap(), 24_000.try_into().unwrap(), vec![0.0f32; 7200]));
        player.sleep_until_end();
    }

    #[test]
    fn speech_cleanup() {
        assert_eq!(for_speech("**Rise**, #seeker"), "Rise, seeker");
        assert_eq!(for_speech("Welcome to LASTHOPE."), "Welcome to Last Hope.");
        assert_eq!(for_speech("lasthope's door"), "Last Hope's door");
        assert_eq!(for_speech("Retrying, the API hit the limit."), "Retrying, the A P I hit the limit.");
    }
}

