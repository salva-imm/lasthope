//! The speech models: which files each engine needs, and fetching the missing ones.
//!
//! Nothing is bundled. On first use each model is downloaded from its
//! authors' release page, checked against a pinned SHA-256, unpacked into a
//! staging folder and only then moved into place, so an interrupted fetch
//! never leaves half a model behind (it is simply fetched again next time).

use std::fs;
use std::io::{self, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

use crate::audio_in::{MOONSHINE_DIR, WHISPER_DIR};
use crate::config::{AsrEngine, Config, TtsEngine};

/// Tries per model before giving up.
const ATTEMPTS: u32 = 3;

const SHERPA: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download";
#[cfg(feature = "sano")]
const SANO: &str = "https://github.com/Ampixa/sanoTTS/releases/download";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pack {
    File,
    TarBz2,
    TarGz,
}

#[derive(Debug)]
pub struct Model {
    name: &'static str,
    url: String,
    sha256: &'static str,
    pack: Pack,
    /// Roughly how much is downloaded, for the message (MB).
    mb: u32,
    /// Where it ends up: the file itself (`Pack::File`) or a folder.
    dest: PathBuf,
    /// A file inside `dest` that exists only once the model is complete.
    marker: &'static str,
    /// Drop the archive's top folder (sherpa-onnx archives have one).
    strip_top: bool,
    /// Files in the archive that are not used and not unpacked.
    skip: &'static [&'static str],
    /// When not empty: only these files (paths inside the archive, after the
    /// top folder) are unpacked, straight into `dest`.
    keep: &'static [&'static str],
}

impl Model {
    fn present(&self) -> bool {
        match self.pack {
            Pack::File => self.dest.is_file(),
            _ => self.dest.join(self.marker).is_file(),
        }
    }
}

/// Which models to make sure of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set {
    /// What the configured ears need (the VAD included).
    Ears,
    /// What the configured voice needs.
    Voice,
    /// Ears and voice as configured.
    Configured,
    /// Every engine this build can run.
    All,
    /// Moonshine, and sanoTTS when built with it.
    Light,
}

impl Set {
    pub fn parse(s: Option<&str>) -> Result<Self> {
        Ok(match s {
            None => Set::Configured,
            Some("all") => Set::All,
            Some("light") => Set::Light,
            Some(other) => bail!("--fetch-models takes all or light, not {other:?}"),
        })
    }
}

fn vad(cfg: &Config) -> Model {
    Model {
        name: "Silero VAD",
        url: format!("{SHERPA}/asr-models/silero_vad.onnx"),
        sha256: "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        pack: Pack::File,
        mb: 1,
        dest: cfg.models_dir.join("silero_vad.onnx"),
        marker: "",
        strip_top: false,
        skip: &[],
        keep: &[],
    }
}

fn ears(cfg: &Config, engine: AsrEngine) -> Model {
    match engine {
        AsrEngine::Whisper => Model {
            name: "Whisper small.en",
            url: format!("{SHERPA}/asr-models/{WHISPER_DIR}.tar.bz2"),
            sha256: "0cdba2b8aaab69e04847f3427cc9709574112e67913a1a84b7fec3a8729faa9a",
            pack: Pack::TarBz2,
            mb: 610,
            dest: cfg.models_dir.join(WHISPER_DIR),
            marker: "small.en-encoder.int8.onnx",
            strip_top: true,
            // only the int8 models are used; the full-precision copies are ~900 MB
            skip: &["small.en-encoder.onnx", "small.en-decoder.onnx"],
            keep: &[],
        },
        AsrEngine::Moonshine => Model {
            name: "Moonshine Tiny",
            url: format!("{SHERPA}/asr-models/{MOONSHINE_DIR}.tar.bz2"),
            sha256: "9ec31b342d8fa3240c3b81b8f82e1cf7e3ac467c93ca5a999b741d5887164f8d",
            pack: Pack::TarBz2,
            mb: 30,
            dest: cfg.models_dir.join(MOONSHINE_DIR),
            marker: "encoder_model.ort",
            strip_top: true,
            skip: &[],
            keep: &[],
        },
    }
}

fn voice(cfg: &Config, engine: TtsEngine) -> Vec<Model> {
    match engine {
        TtsEngine::Kokoro => vec![Model {
            name: "Kokoro",
            url: format!("{SHERPA}/tts-models/kokoro-multi-lang-v1_0.tar.bz2"),
            sha256: "60703707bc05ccd48d60e1eb723f38b07d6e474795a0b6a588d7220400e0f7a4",
            pack: Pack::TarBz2,
            mb: 330,
            dest: cfg.kokoro_dir.clone(),
            marker: "model.onnx",
            strip_top: true,
            skip: &[],
            keep: &[],
        }],
        #[cfg(feature = "sano")]
        TtsEngine::Sano => vec![
            Model {
                name: "sanoTTS Heart nano",
                url: format!("{SANO}/voices-v2/heartnano-f16-s48k65.tar.gz"),
                sha256: "f4f248cd48f2daa2a641f1ec6a267ab287af3e7392ef7e5cfe80b8004e9e2755",
                pack: Pack::TarGz,
                mb: 1,
                dest: cfg.models_dir.join("sano/heart-nano"),
                marker: "front_q8.bin",
                strip_top: false,
                skip: &[],
                keep: &[],
            },
            Model {
                name: "sanoTTS Amy",
                url: format!("{SANO}/voices-v1/amy-en-1p46m.tar.gz"),
                sha256: "86ac4d6d5feb26c478dfef89eba05bf4e084a8dd8cfc5a765254af3224473233",
                pack: Pack::TarGz,
                mb: 3,
                dest: cfg.models_dir.join("sano/amy"),
                marker: "manifest.json",
                strip_top: false,
                skip: &[],
                keep: &[],
            },
        ],
        // a build without sanoTTS refuses TTS_ENGINE=sano when it reads the config
        #[cfg(not(feature = "sano"))]
        TtsEngine::Sano => Vec::new(),
    }
}

fn models(cfg: &Config, set: Set) -> Vec<Model> {
    let tts_all: &[TtsEngine] = if cfg!(feature = "sano") { &[TtsEngine::Kokoro, TtsEngine::Sano] } else { &[TtsEngine::Kokoro] };
    let (asr, tts): (&[AsrEngine], &[TtsEngine]) = match set {
        Set::Ears => (&[cfg.asr_engine], &[]),
        Set::Voice => (&[], &[cfg.tts_engine]),
        Set::Configured => (&[cfg.asr_engine], &[cfg.tts_engine]),
        Set::All => (&[AsrEngine::Whisper, AsrEngine::Moonshine], tts_all),
        Set::Light => (&[AsrEngine::Moonshine], if cfg!(feature = "sano") { &[TtsEngine::Sano] } else { &[] }),
    };
    let mut list = Vec::new();
    if !asr.is_empty() {
        list.push(vad(cfg));
    }
    list.extend(asr.iter().map(|&e| ears(cfg, e)));
    list.extend(tts.iter().flat_map(|&e| voice(cfg, e)));
    list
}

const NPM: &str = "https://registry.npmjs.org";

/// What a browser needs to be her mic: Silero VAD for the web (vad-web) and
/// the ONNX runtime it runs on. Served to the page from `models/web/`.
fn browser(models_dir: &Path) -> Vec<Model> {
    vec![
        Model {
            name: "browser VAD (vad-web)",
            url: format!("{NPM}/@ricky0123/vad-web/-/vad-web-0.0.31.tgz"),
            sha256: "d1a211cf1a2ed26297da52cc08de79e75d79838a274bfc6de546feb1f828c940",
            pack: Pack::TarGz,
            mb: 5,
            dest: models_dir.join("web/vad"),
            marker: "bundle.min.js",
            strip_top: true,
            skip: &[],
            keep: &["dist/bundle.min.js", "dist/vad.worklet.bundle.min.js", "dist/silero_vad_v5.onnx"],
        },
        Model {
            name: "browser ONNX runtime",
            url: format!("{NPM}/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz"),
            sha256: "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c",
            pack: Pack::TarGz,
            mb: 33,
            dest: models_dir.join("web/ort"),
            marker: "ort.wasm.min.js",
            strip_top: true,
            skip: &[],
            keep: &["dist/ort.wasm.min.js", "dist/ort-wasm-simd-threaded.wasm", "dist/ort-wasm-simd-threaded.mjs"],
        },
    ]
}

/// A file the browser asks for under `/vad/`, once it is on disk.
pub fn browser_file(models_dir: &Path, name: &str) -> Option<PathBuf> {
    let known = browser(models_dir)
        .into_iter()
        .find(|m| m.keep.iter().any(|k| k.rsplit('/').next() == Some(name)))?;
    Some(known.dest.join(name)).filter(|p| p.is_file())
}

/// Fetch the browser's VAD files if they are missing (the first time a
/// browser becomes her mic).
pub async fn ensure_browser(models_dir: &Path) -> Result<usize> {
    fetch_missing(browser(models_dir)).await
}

/// Download whichever of `set` is missing. Returns how many were fetched.
pub async fn ensure(cfg: &Config, set: Set) -> Result<usize> {
    fetch_missing(models(cfg, set)).await
}

async fn fetch_missing(list: Vec<Model>) -> Result<usize> {
    let missing: Vec<Model> = list.into_iter().filter(|m| !m.present()).collect();
    if missing.is_empty() {
        return Ok(0);
    }
    let total: u32 = missing.iter().map(|m| m.mb).sum();
    let names: Vec<&str> = missing.iter().map(|m| m.name).collect();
    eprintln!("downloading {} (~{total} MB)", names.join(", "));
    let client = reqwest::Client::builder()
        .user_agent("lasthope")
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(60))
        .build()?;
    for m in &missing {
        // a flaky network (Wi-Fi on a Pi) gets a few more tries
        let mut attempt = 1;
        loop {
            match fetch(&client, m).await {
                Ok(()) => break,
                Err(e) if attempt < ATTEMPTS && !m.dest.exists() => {
                    eprintln!("  {} failed ({e:#}); trying again", m.name);
                    attempt += 1;
                    tokio::time::sleep(Duration::from_secs(3)).await;
                }
                Err(e) => return Err(e.context(format!("downloading {} from {}", m.name, m.url))),
            }
        }
    }
    Ok(missing.len())
}

/// `<dest><suffix>` next to `dest`.
fn beside(dest: &Path, suffix: &str) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    dest.with_file_name(name)
}

async fn fetch(client: &reqwest::Client, m: &Model) -> Result<()> {
    ensure!(
        !m.dest.exists(),
        "{} exists but is incomplete (no {}); move it away or delete it, and it is downloaded again",
        m.dest.display(),
        m.marker
    );
    if let Some(parent) = m.dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let part = beside(&m.dest, ".download");
    eprintln!("  {} (~{} MB)", m.name, m.mb);
    let sha = download(client, &m.url, &part).await?;
    if sha != m.sha256 {
        let _ = fs::remove_file(&part);
        bail!("the download does not match its pinned checksum (got sha256 {sha}); nothing was kept");
    }
    if m.pack == Pack::File {
        fs::rename(&part, &m.dest)?;
        return Ok(());
    }
    let staging = beside(&m.dest, ".unpacking");
    if staging.exists() {
        fs::remove_dir_all(&staging)?; // left by an earlier, interrupted run
    }
    let (archive, stage, pack, strip, skip, keep) = (part.clone(), staging.clone(), m.pack, m.strip_top, m.skip, m.keep);
    tokio::task::spawn_blocking(move || unpack(&archive, &stage, pack, strip, skip, keep)).await??;
    ensure!(staging.join(m.marker).is_file(), "the archive has no {}", m.marker);
    fs::rename(&staging, &m.dest)?;
    fs::remove_file(&part)?;
    Ok(())
}

/// Stream `url` into `to`; returns the SHA-256 (hex) of what was written.
async fn download(client: &reqwest::Client, url: &str, to: &Path) -> Result<String> {
    let mut resp = client.get(url).send().await?.error_for_status()?;
    let total = resp.content_length().filter(|&n| n > 0);
    let mut file = io::BufWriter::new(fs::File::create(to).with_context(|| format!("creating {}", to.display()))?);
    let mut hash = Sha256::new();
    let (mut got, mut tenth, mut shown) = (0u64, 0u64, Instant::now());
    while let Some(chunk) = resp.chunk().await? {
        hash.update(&chunk);
        file.write_all(&chunk)?;
        got += chunk.len() as u64;
        // a line per tenth of a large file (per 10 s when the size is unknown)
        match total {
            Some(t) if t > 20 << 20 && got * 10 / t > tenth => {
                tenth = got * 10 / t;
                eprintln!("    {}% of {} MB", tenth * 10, t >> 20);
            }
            None if shown.elapsed() >= Duration::from_secs(10) => {
                shown = Instant::now();
                eprintln!("    {} MB", got >> 20);
            }
            _ => {}
        }
    }
    file.flush()?;
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The part of an archive path to write under the staging folder: None for
/// the stripped top folder itself, `.`, and anything trying to leave the folder.
fn inner_path(path: &Path, strip_top: bool) -> Option<PathBuf> {
    let mut parts = Vec::new();
    for c in path.components() {
        match c {
            Component::Normal(p) => parts.push(p),
            Component::CurDir => {}
            _ => return None,
        }
    }
    let parts = if strip_top { parts.get(1..)? } else { &parts[..] };
    (!parts.is_empty()).then(|| parts.iter().collect())
}

fn unpack(archive: &Path, staging: &Path, pack: Pack, strip_top: bool, skip: &[&str], keep: &[&str]) -> Result<()> {
    let file = BufReader::new(fs::File::open(archive)?);
    let reader: Box<dyn Read> = match pack {
        Pack::TarBz2 => Box::new(bzip2::read::BzDecoder::new(file)),
        Pack::TarGz => Box::new(flate2::read::GzDecoder::new(file)),
        Pack::File => unreachable!("a plain file is not unpacked"),
    };
    fs::create_dir_all(staging)?;
    let mut tar = tar::Archive::new(reader);
    for entry in tar.entries()? {
        let mut entry = entry?;
        let Some(rel) = inner_path(&entry.path()?, strip_top) else { continue };
        if rel.file_name().and_then(|n| n.to_str()).is_some_and(|n| skip.contains(&n)) {
            continue;
        }
        let out = if keep.is_empty() {
            staging.join(&rel)
        } else if keep.iter().any(|k| Path::new(k) == rel) {
            staging.join(rel.file_name().unwrap_or_default())
        } else {
            continue;
        };
        match entry.header().entry_type() {
            tar::EntryType::Directory => fs::create_dir_all(&out)?,
            tar::EntryType::Regular | tar::EntryType::Continuous => {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                io::copy(&mut entry, &mut fs::File::create(&out)?)?;
            }
            _ => {} // links and the like: none of the models use them
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_paths_stay_inside() {
        let p = |s: &str, strip| inner_path(Path::new(s), strip);
        assert_eq!(p("top/a/b.onnx", true), Some(PathBuf::from("a/b.onnx")));
        assert_eq!(p("./front_q8.bin", false), Some(PathBuf::from("front_q8.bin")));
        assert_eq!(p("top", true), None);
        assert_eq!(p("top/", true), None);
        assert_eq!(p("top/../../etc/x", true), None);
        assert_eq!(p("/etc/passwd", false), None);
    }

    #[test]
    fn unpacks_with_strip_and_skip() {
        let dir = std::env::temp_dir().join(format!("lasthope-models-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("m.tar.gz");
        {
            let gz = flate2::write::GzEncoder::new(fs::File::create(&archive).unwrap(), flate2::Compression::fast());
            let mut b = tar::Builder::new(gz);
            for (name, body) in [("top/keep.txt", "yes"), ("top/big.onnx", "no"), ("top/sub/x.txt", "deep")] {
                let mut h = tar::Header::new_gnu();
                h.set_size(body.len() as u64);
                h.set_mode(0o644);
                h.set_cksum();
                b.append_data(&mut h, name, body.as_bytes()).unwrap();
            }
            b.into_inner().unwrap().finish().unwrap();
        }
        let out = dir.join("out");
        unpack(&archive, &out, Pack::TarGz, true, &["big.onnx"], &[]).unwrap();
        assert_eq!(fs::read_to_string(out.join("keep.txt")).unwrap(), "yes");
        assert_eq!(fs::read_to_string(out.join("sub/x.txt")).unwrap(), "deep");
        assert!(!out.join("big.onnx").exists());
        // only what is kept, flattened
        let only = dir.join("only");
        unpack(&archive, &only, Pack::TarGz, true, &[], &["sub/x.txt"]).unwrap();
        assert_eq!(fs::read_to_string(only.join("x.txt")).unwrap(), "deep");
        assert!(!only.join("keep.txt").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
