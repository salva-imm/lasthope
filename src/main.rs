//! lasthope: a local voice companion.
//!
//! Ears (Whisper + VAD) and voice (Kokoro) run locally through sherpa-onnx;
//! only the LLM call leaves the machine. See readme.md.

mod audio_in;
mod config;
mod core_loop;
mod corrections;
mod grimoire;
mod llm;
mod memory;
mod models;
mod persona;
mod rite;
mod route;
#[cfg(feature = "sano")]
mod sano_amy;
#[cfg(feature = "sano")]
mod sano_heart;
mod speech_out;
mod streak;
mod text_io;
mod timer;
mod tls;
mod web;

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::audio_in::{Gate, MicChoice};
use crate::config::Config;
use crate::core_loop::{Core, Input};
use crate::memory::Memory;
use crate::llm::LlmClient;
use crate::persona::Persona;
use crate::speech_out::{Mouth, Voice};

const USAGE: &str = "\
usage: lasthope [--text] [--no-ui] | --mics | --hear FILE.wav… | --say TEXT [--voice N] [--out FILE.wav]
                | --fetch-models [all|light]

  --text   type instead of speaking: stdin replaces the mic, stdout the speaker
           (no speech models are loaded)
  --no-ui  no web UI; the program ends when the rite closes
  --mics   list microphones and show which one she will listen through
           (with MIC_DEVICE; a mic chosen in the Chamber or with /mic overrides it)
  --hear   transcribe WAV files with the ears (ASR_ENGINE, corrections.txt applied) and time it
  --say    speak TEXT into a WAV file (TTS_ENGINE; default output.wav) and time it
  --fetch-models  download the speech models now: the configured engines, every engine
           (all) or the small ones (light). Missing models are also fetched on first use.

settings (environment or .env): LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
optional: LLM_TEMPERATURE (0.8), PERSONA_PATH (./persona.md), DB_PATH (./lasthope.db),
          MIC_DEVICE (part of a mic name, or \"default\"; the starting choice), END_OF_TURN_MS (1200),
          KOKORO_DIR (./kokoro-multi-lang-v1_0), MODELS_DIR (./models),
          UI_BIND (127.0.0.1; 0.0.0.0 lets your phone in, with a key), UI_PORT (7700), UI_DIR (./ui),
          UI_TLS (auto: https with a self-signed certificate when UI_BIND lets other devices in),
          BOOKS_DIR (./books: the grimoire's PDFs),
          ASR_ENGINE (whisper | moonshine), TTS_ENGINE (kokoro | sano),
          CORRECTIONS_PATH (./corrections.txt: \"misheard => meant\" per line)

spoken commands: \"close the rite\" / \"end the session\" ends the session,
                 \"begin / pause / reset the vigil\" drives the focus timer,
                 \"read the next page\" / \"a random page\" / \"read a page for my oath\" /
                 \"leave the page\" opens and closes the grimoire,
                 \"please say …\" speaks the rest into output.wav";

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}\n\n{}", text_io::COMMANDS_HELP);
        return Ok(());
    }
    if args.iter().any(|a| a == "--mics") {
        let pref = std::env::var("MIC_DEVICE").ok().filter(|v| !v.is_empty());
        println!("{}", audio_in::describe_mics(pref.as_deref())?);
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--hear") {
        return hear(&args[1..]).await;
    }
    if args.first().is_some_and(|a| a == "--say") {
        return say(&args[1..]).await;
    }
    if args.first().is_some_and(|a| a == "--fetch-models") {
        anyhow::ensure!(args.len() <= 2, "--fetch-models takes at most one of all, light\n\n{USAGE}");
        let set = models::Set::parse(args.get(1).map(String::as_str))?;
        let cfg = Config::load_speech()?;
        let n = models::ensure(&cfg, set).await?;
        eprintln!("{}", if n == 0 { "models ready (nothing to fetch)" } else { "models ready" });
        return Ok(());
    }
    if let Some(bad) = args.iter().find(|a| *a != "--text" && *a != "--no-ui") {
        anyhow::bail!("unknown argument {bad:?}\n\n{USAGE}");
    }
    let text_mode = args.iter().any(|a| a == "--text");
    let want_ui = !args.iter().any(|a| a == "--no-ui");

    let cfg = Config::load()?;
    speech_out::set_engine(cfg.tts_engine);
    audio_in::set_engine(cfg.asr_engine);
    let llm = LlmClient::new(cfg.llm.clone())?;
    let persona = Persona::new(cfg.persona_path.clone(), cfg.temperature);
    let memory = Memory::open(&cfg.db_path).await?;
    let (handle, inputs) = core_loop::channel();
    let gate = Gate::new(false);
    // a mic chosen in the Chamber (or with /mic) outlives restarts; MIC_DEVICE is the starting choice
    let mics = MicChoice::new(match memory.setting(core_loop::MIC_SETTING).await? {
        Some(v) if v == core_loop::MIC_AUTOMATIC => None,
        Some(v) => Some(v),
        None => cfg.mic_device.clone(),
    });
    let pacer = core_loop::Pacer::default();

    // where she hears and speaks: this machine, or a browser (the Chamber
    // switches it); with no mic here at all, a browser stands in
    let chosen = memory.setting(route::SETTING).await?.as_deref().and_then(route::Source::parse);
    let mut no_mic_here = false;
    let source = match chosen.unwrap_or(route::Source::Native) {
        route::Source::Native if !text_mode => {
            let choice = mics.get();
            let found = tokio::task::spawn_blocking(move || audio_in::mics(choice.as_deref())).await?;
            no_mic_here = found.map_or(true, |m| m.inputs.is_empty());
            if no_mic_here { route::Source::Browser } else { route::Source::Native }
        }
        other => other,
    };
    anyhow::ensure!(
        text_mode || source == route::Source::Native || want_ui,
        "{} she hears through a browser, which needs the web UI: drop --no-ui",
        if no_mic_here { "There is no microphone on this machine, so" } else { "In the Chamber you chose that" }
    );
    let route = route::Route::new(if text_mode { route::Source::Native } else { source });

    let mouth: Arc<dyn Mouth> = if text_mode {
        Arc::new(text_io::TextMouth)
    } else {
        let t = Instant::now();
        models::ensure(&cfg, models::Set::Configured).await?;
        eprintln!("loading voice and ears…");
        let voice = Voice::spawn(&cfg, route.clone())?;
        let h = handle.clone();
        audio_in::spawn(&cfg, gate.clone(), mics.clone(), route.clone(), move |text, trailed| {
            h.send(if trailed { Input::Trailed(text) } else { Input::Heard(text) })
        })?;
        eprintln!("models loaded in {:.1}s", t.elapsed().as_secs_f32());
        Arc::new(voice)
    };

    text_io::spawn_stdin(
        handle.clone(),
        pacer.clone(),
        memory.clone(),
        mics.clone(),
        tokio::runtime::Handle::current(),
        text_mode,
    );
    let echo_user = !text_mode || !text_io::stdin_is_terminal();
    let printer = tokio::spawn(text_io::print_events(handle.subscribe(), echo_user));
    {
        let h = handle.clone();
        tokio::spawn(async move {
            // first Ctrl-C: close the session (summary included); second: quit now
            if tokio::signal::ctrl_c().await.is_ok() {
                eprintln!("  · closing (Ctrl-C again to quit at once)");
                h.send(Input::Shutdown);
            }
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        });
    }

    eprintln!(
        "lasthope: {} mode, mind = {}, persona = {}, memory = {} — /help for commands",
        if text_mode { "text" } else { "voice" },
        llm.model(),
        persona.path().display(),
        cfg.db_path.display()
    );

    // the web UI; while it is up, closing the rite does not end the program
    let ui_up = want_ui && {
        let mode = if text_mode { "text" } else { "voice" };
        let books = cfg.books_dir.clone();
        let audio = web::Audio { route: route.clone(), gate: gate.clone(), models_dir: cfg.models_dir.clone() };
        let tls = cfg.ui_tls();
        match web::start(cfg.ui_bind, cfg.ui_port, cfg.ui_dir.clone(), handle.clone(), memory.clone(), mode, books, mics.clone(), audio, tls).await {
            Ok(links) => {
                for link in &links {
                    eprintln!("chamber: {link}");
                }
                if !text_mode && route.is_browser() {
                    eprintln!("{}", browser_banner(no_mic_here, &links, cfg.ui_bind.is_loopback(), tls));
                }
                true
            }
            Err(e) => {
                eprintln!("  ! no web UI: {e:#}");
                false
            }
        }
    };

    Core::new(llm, persona, memory, mouth, gate, pacer, handle, inputs, cfg.books_dir.clone(), mics, route, text_mode)
        .run(ui_up)
        .await;
    let _ = tokio::time::timeout(Duration::from_secs(1), printer).await;
    Ok(())
}

/// How to reach her when a browser is her mic and speaker.
fn browser_banner(no_mic_here: bool, links: &[String], loopback: bool, tls: bool) -> String {
    let why = if no_mic_here {
        "no microphone on this machine: she hears and speaks through a browser"
    } else {
        "she hears and speaks through a browser (chosen in the Chamber)"
    };
    // the link for other devices when there is one, else this machine's
    let link = links.iter().rfind(|l| l.contains("://")).map(|l| l.split("  ").next().unwrap_or(l)).unwrap_or("");
    let mut out = format!("\n  ╭─ {why}\n  │  open   {link}\n  │  then   allow the microphone (and click the page once so she may speak)\n");
    if loopback {
        out.push_str("  │  from another device: set UI_BIND=0.0.0.0 in .env and restart\n");
    } else if tls {
        out.push_str("  │  the browser warns once about the self-signed certificate: continue\n");
    } else {
        out.push_str("  │  UI_TLS=off: another device's browser will not open its mic over http\n");
    }
    out.push_str("  ╰─ the Chamber switches back to this machine's mic under Her nature");
    out
}

/// `--hear FILE…`: what the ears make of recordings, and how fast.
async fn hear(files: &[String]) -> Result<()> {
    anyhow::ensure!(!files.is_empty(), "--hear needs WAV files\n\n{USAGE}");
    let cfg = Config::load_speech()?;
    models::ensure(&cfg, models::Set::Ears).await?;
    let t = Instant::now();
    let ears = audio_in::Ears::load(&cfg.models_dir, cfg.asr_engine)?;
    let fix = corrections::Corrections::new(cfg.corrections_path.clone());
    eprintln!("{:?} loaded in {} ms", cfg.asr_engine, t.elapsed().as_millis());
    for file in files {
        let wave = sherpa_onnx::Wave::read(file).ok_or_else(|| anyhow::anyhow!("cannot read {file}"))?;
        let audio = match wave.sample_rate() {
            16_000 => wave.samples().to_vec(),
            r => sherpa_onnx::LinearResampler::create(r, 16_000)
                .ok_or_else(|| anyhow::anyhow!("no resampler for {r} Hz"))?
                .resample(wave.samples(), true),
        };
        let t = Instant::now();
        let text = fix.apply(ears.transcribe(&audio).trim());
        let ms = t.elapsed().as_millis();
        println!("{file}\t{:.1}s audio\t{ms} ms\t{text}", audio.len() as f32 / 16_000.0);
    }
    Ok(())
}

/// `--say TEXT [--voice N] [--out FILE]`: her voice into a WAV file, timed.
async fn say(args: &[String]) -> Result<()> {
    let mut text = None;
    let mut voice = None;
    let mut out = "output.wav".to_string();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--voice" => voice = Some(it.next().and_then(|v| v.parse().ok()).ok_or_else(|| anyhow::anyhow!("--voice needs a number"))?),
            "--out" => out = it.next().ok_or_else(|| anyhow::anyhow!("--out needs a file"))?.clone(),
            _ if text.is_none() => text = Some(a.clone()),
            _ => anyhow::bail!("unexpected {a:?}\n\n{USAGE}"),
        }
    }
    let text = text.ok_or_else(|| anyhow::anyhow!("--say needs the text\n\n{USAGE}"))?;
    let cfg = Config::load_speech()?;
    models::ensure(&cfg, models::Set::Voice).await?;
    speech_out::set_engine(cfg.tts_engine);
    let list = speech_out::voice_list();
    let dir = match cfg.tts_engine {
        config::TtsEngine::Kokoro => cfg.kokoro_dir.clone(),
        config::TtsEngine::Sano => cfg.models_dir.join("sano"),
    };
    let t = Instant::now();
    let engine = speech_out::Engine::load(cfg.tts_engine, &dir)?;
    let loaded = t.elapsed();
    let voice = voice.unwrap_or(list.default);
    anyhow::ensure!(list.name(voice).is_some(), "{} has no voice {voice}", list.engine);
    engine.set_voice(voice, speech_out::DEFAULT_SPEED);
    let t = Instant::now();
    engine.save_wav(&text, std::path::Path::new(&out))?;
    let took = t.elapsed();
    let wave = sherpa_onnx::Wave::read(&out).ok_or_else(|| anyhow::anyhow!("cannot read back {out}"))?;
    let secs = wave.samples().len() as f32 / wave.sample_rate() as f32;
    println!(
        "{out}\t{} / {}\tloaded {} ms\t{:.2}s audio in {} ms (RTF {:.3})",
        list.engine,
        list.name(voice).unwrap_or("?"),
        loaded.as_millis(),
        secs,
        took.as_millis(),
        took.as_secs_f32() / secs
    );
    Ok(())
}
