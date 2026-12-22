// SPDX-License-Identifier: GPL-3.0-only
// A port of GPL-3.0 code from sanoTTS (github.com/ampixa/sanoTTS); see
// LICENSES/GPL-3.0.txt. Built only with `--features sano`.

//! sanoTTS "amy" (piperlite, 1.45 M parameters, 22.05 kHz) in plain Rust.
//!
//! A port of sanoTTS's numpy runtime (`pypkg/sanotts/models.py`): Piper
//! phoneme ids -> duration model -> acoustic model (a Piper generator latent
//! per frame) -> piperlite decoder (three transposed convolutions and
//! residual banks) -> waveform. Weights are read straight from the shipped
//! package (`manifest.json` + `weights.fp16.bin`) and widened to f32 once.
//!
//! The phonemes come from loqui-g2p, which prints misaki's alphabet (the one
//! Kokoro reads). The voice wants the IPA espeak-ng prints, so `ids` applies
//! the inverse map of sanoTTS's `piper_g2p.py` and Piper's id framing.
//! The package's sibilant-injection extra is not used: sanoTTS's own
//! synthesize path does not apply it either.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

const PAD: i64 = 0;
const BOS: i64 = 1;
const EOS: i64 = 2;
/// An id beyond a model's vocabulary becomes a schwa, as in sanoTTS.
const SCHWA: i64 = 59;
/// Output samples per latent frame (8 * 8 * 4).
const HOP: usize = 256;

pub struct Amy {
    sample_rate: u32,
    /// The manifest's pace (1.08 for amy): 1.0 from `synth` means this.
    length_scale: f32,
    id_map: HashMap<char, i64>,
    duration: Duration,
    acoustic: Acoustic,
    decoder: Decoder,
}

impl Amy {
    pub fn load(dir: &Path) -> Result<Self> {
        let read = |name: &str| std::fs::read(dir.join(name)).with_context(|| format!("reading {}", dir.join(name).display()));
        let manifest: Value = serde_json::from_slice(&read("manifest.json")?).context("manifest.json")?;
        ensure!(manifest["format"] == "roota.raw-fp16.v1", "amy: unknown package format {}", manifest["format"]);
        let blob = read(manifest["weights_file"].as_str().unwrap_or("weights.fp16.bin"))?;
        let component = |name: &str| -> Result<(Weights, &Value)> {
            let c = &manifest["components"][name];
            ensure!(c.is_object(), "amy: manifest has no {name} component");
            Ok((Weights::read(&c["tensors"], &blob).with_context(|| format!("amy {name}"))?, &c["config"]))
        };
        let (w, c) = component("duration")?;
        let duration = Duration::new(&w, c)?;
        let (w, c) = component("acoustic")?;
        let acoustic = Acoustic::new(&w, c)?;
        let (w, c) = component("decoder")?;
        let decoder = Decoder::new(&w, c)?;

        let config: Value = serde_json::from_slice(&read("piper-phoneme-config.json")?).context("piper-phoneme-config.json")?;
        let mut id_map = HashMap::new();
        for (symbol, ids) in config["phoneme_id_map"].as_object().ok_or_else(|| anyhow!("amy: no phoneme_id_map"))? {
            let mut chars = symbol.chars();
            if let (Some(c), None, Some(id)) = (chars.next(), chars.next(), ids[0].as_i64()) {
                id_map.insert(c, id);
            }
        }
        Ok(Self {
            sample_rate: manifest["sample_rate"].as_u64().unwrap_or(22_050) as u32,
            length_scale: manifest["inference"]["duration_length_scale"].as_f64().unwrap_or(1.0) as f32,
            id_map,
            duration,
            acoustic,
            decoder,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// loqui-g2p's misaki phonemes -> this voice's Piper ids: BOS, PAD, then
    /// each symbol followed by PAD, then EOS. Symbols the voice lacks are dropped.
    pub fn ids(&self, phonemes: &str) -> Vec<i64> {
        let mut ids = vec![BOS, PAD];
        for c in misaki_to_espeak_ipa(phonemes).chars() {
            if let Some(&id) = self.id_map.get(&c) {
                ids.extend([id, PAD]);
            }
        }
        ids.push(EOS);
        ids
    }

    /// Piper ids -> samples at `sample_rate()`. `length_scale` multiplies the
    /// voice's own pace: above 1 is slower.
    pub fn synth(&self, ids: &[i64], length_scale: f32) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "amy: no phonemes");
        ensure!(length_scale > 0.0, "amy: length_scale must be positive");
        let durations = self.duration.forward(ids, length_scale * self.length_scale);
        let (latent, frames) = self.acoustic.forward(ids, &durations);
        let mut audio = self.decoder.forward(&latent, frames);
        for s in &mut audio {
            *s = s.clamp(-1.0, 1.0);
        }
        Ok(audio)
    }
}

// --- the weights ---------------------------------------------------------------

/// One component's tensors, f16 widened to f32, by name.
struct Weights(HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Weights {
    fn read(tensors: &Value, blob: &[u8]) -> Result<Self> {
        let mut map = HashMap::new();
        for t in tensors.as_array().ok_or_else(|| anyhow!("no tensor list"))? {
            let name = t["name"].as_str().ok_or_else(|| anyhow!("tensor without a name"))?;
            ensure!(t["dtype"] == "float16", "{name}: dtype {} is not float16", t["dtype"]);
            let shape: Vec<usize> = t["shape"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|d| d as usize).collect();
            let (offset, nbytes) = (t["offset_bytes"].as_u64().unwrap_or(0) as usize, t["nbytes"].as_u64().unwrap_or(0) as usize);
            let raw = blob.get(offset..offset + nbytes).ok_or_else(|| anyhow!("{name}: outside the weights file"))?;
            ensure!(nbytes == 2 * shape.iter().product::<usize>(), "{name}: size does not match its shape");
            let data = raw.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes(*b))).collect();
            map.insert(name.to_string(), (shape, data));
        }
        Ok(Self(map))
    }

    fn get(&self, name: &str) -> Result<(&[usize], &[f32])> {
        self.0.get(name).map(|(s, d)| (s.as_slice(), d.as_slice())).ok_or_else(|| anyhow!("missing tensor {name}"))
    }

    fn scalar(&self, name: &str) -> Result<f32> {
        Ok(self.get(name)?.1[0])
    }

    /// A Conv1d: weight [out, in, k], bias [out].
    fn conv(&self, prefix: &str) -> Result<Conv> {
        let (shape, w) = self.get(&format!("{prefix}.weight"))?;
        let (_, b) = self.get(&format!("{prefix}.bias"))?;
        ensure!(shape.len() == 3 && b.len() == shape[0], "{prefix}: not a conv1d");
        Ok(Conv { w: w.to_vec(), b: b.to_vec(), out: shape[0], inp: shape[1], k: shape[2] })
    }

    fn res_block(&self, prefix: &str) -> Result<ResBlock> {
        Ok(ResBlock {
            scale: self.scalar(&format!("{prefix}.scale"))?,
            c1: self.conv(&format!("{prefix}.net.0"))?,
            c2: self.conv(&format!("{prefix}.net.2"))?,
        })
    }

    fn embedding(&self, vocab: usize, hidden: usize) -> Result<Vec<f32>> {
        let (shape, e) = self.get("embedding.weight")?;
        ensure!(shape == [vocab, hidden], "embedding shape {shape:?} is not [{vocab}, {hidden}]");
        Ok(e.to_vec())
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // subnormal: normalise
            let shift = frac.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((frac << shift) & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

fn usize_of(config: &Value, key: &str) -> Result<usize> {
    config[key].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("config has no {key}"))
}

// --- layers (activations are [channels][time], row-major) ---------------------

struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    out: usize,
    inp: usize,
    k: usize,
}

impl Conv {
    /// PyTorch Conv1d with "same" padding, dilation*(k/2) on each side.
    fn forward(&self, x: &[f32], t: usize, dilation: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.inp * t);
        let pad = (dilation * (self.k / 2)) as isize;
        let mut out = vec![0.0f32; self.out * t];
        rows_in_parallel(&mut out, t, self.inp * self.k * t, |oc, row| {
            row.fill(self.b[oc]);
            for ic in 0..self.inp {
                let xr = &x[ic * t..(ic + 1) * t];
                let w = &self.w[(oc * self.inp + ic) * self.k..][..self.k];
                for (kk, &wk) in w.iter().enumerate() {
                    let off = (kk * dilation) as isize - pad;
                    let lo = (-off).max(0) as usize;
                    let hi = (t as isize - off).min(t as isize).max(0) as usize;
                    if hi <= lo {
                        continue;
                    }
                    let src = &xr[(lo as isize + off) as usize..(hi as isize + off) as usize];
                    for (o, s) in row[lo..hi].iter_mut().zip(src) {
                        *o += wk * s;
                    }
                }
            }
        });
        out
    }
}

/// Fill each `len`-long row of `out` with `f(row index, row)`, spread over
/// the CPU cores when a row is worth it (`cost`: multiply-adds per row).
fn rows_in_parallel(out: &mut [f32], len: usize, cost: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = out.len() / len.max(1);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows);
    if threads < 2 || rows * cost < 2_000_000 {
        for (i, row) in out.chunks_exact_mut(len).enumerate() {
            f(i, row);
        }
        return;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (c, chunk) in out.chunks_mut(per * len).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (i, row) in chunk.chunks_exact_mut(len).enumerate() {
                    f(c * per + i, row);
                }
            });
        }
    });
}

/// x + scale * conv2(silu(conv1(x)))
struct ResBlock {
    scale: f32,
    c1: Conv,
    c2: Conv,
}

impl ResBlock {
    fn forward(&self, x: &mut [f32], t: usize) {
        let mut h = self.c1.forward(x, t, 1);
        for v in &mut h {
            *v /= 1.0 + (-*v).exp();
        }
        let u = self.c2.forward(&h, t, 1);
        for (a, b) in x.iter_mut().zip(u) {
            *a += self.scale * b;
        }
    }
}

/// ConvTranspose1d: weight [in, out, k]; out[oc, t*stride + k - pad] += w * x[ic, t].
struct Up {
    w: Vec<f32>,
    b: Vec<f32>,
    inp: usize,
    out: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

impl Up {
    fn new(w: &Weights, name: &str, stride: usize, pad: usize) -> Result<Self> {
        let (shape, weight) = w.get(&format!("{name}.weight"))?;
        let (_, b) = w.get(&format!("{name}.bias"))?;
        ensure!(shape.len() == 3 && b.len() == shape[1], "{name}: not a transposed conv");
        Ok(Self { w: weight.to_vec(), b: b.to_vec(), inp: shape[0], out: shape[1], k: shape[2], stride, pad })
    }

    fn forward(&self, x: &[f32], t: usize) -> (Vec<f32>, usize) {
        let len = (t - 1) * self.stride + self.k - 2 * self.pad;
        let mut out = vec![0.0f32; self.out * len];
        rows_in_parallel(&mut out, len, self.inp * self.k * t, |oc, row| {
            row.fill(self.b[oc]);
            for ic in 0..self.inp {
                let xr = &x[ic * t..(ic + 1) * t];
                let w = &self.w[(ic * self.out + oc) * self.k..][..self.k];
                for (kk, &wk) in w.iter().enumerate() {
                    // inputs whose output j = ti*stride + kk - pad lands inside the row
                    let first = self.pad.saturating_sub(kk).div_ceil(self.stride);
                    let mut j = first * self.stride + kk - self.pad;
                    for &xv in &xr[first.min(t)..] {
                        if j >= len {
                            break;
                        }
                        row[j] += wk * xv;
                        j += self.stride;
                    }
                }
            }
        });
        (out, len)
    }
}

fn leaky_relu(x: &[f32], slope: f32) -> Vec<f32> {
    x.iter().map(|&v| if v > 0.0 { v } else { slope * v }).collect()
}

/// linspace(0, 1, n) computed in f64, as numpy does; one point is 0.
fn linspace01(n: usize) -> impl Iterator<Item = f32> {
    (0..n).map(move |i| if n < 2 { 0.0 } else { (i as f64 / (n - 1) as f64) as f32 })
}

fn clamp_ids(ids: &[i64], vocab: usize) -> Vec<usize> {
    let fallback = if (SCHWA as usize) < vocab { SCHWA as usize } else { 0 };
    ids.iter().map(|&i| if i >= 0 && (i as usize) < vocab { i as usize } else { fallback }).collect()
}

/// Embedding rows for `ids`, as [hidden][n], followed by `features` rows.
fn embed(table: &[f32], hidden: usize, ids: &[usize], features: &[Vec<f32>]) -> Vec<f32> {
    let n = ids.len();
    let mut x = vec![0.0f32; (hidden + features.len()) * n];
    for (j, &id) in ids.iter().enumerate() {
        for h in 0..hidden {
            x[h * n + j] = table[id * hidden + h];
        }
    }
    for (f, row) in features.iter().enumerate() {
        x[(hidden + f) * n..(hidden + f + 1) * n].copy_from_slice(row);
    }
    x
}

// --- the three models ------------------------------------------------------------

struct Duration {
    vocab: usize,
    hidden: usize,
    max_tokens: usize,
    max_duration: f32,
    embedding: Vec<f32>,
    input: Conv,
    blocks: Vec<ResBlock>,
    output: Conv,
}

impl Duration {
    fn new(w: &Weights, c: &Value) -> Result<Self> {
        if c["architecture"] != "duration_conv" {
            bail!("amy: unsupported duration architecture {}", c["architecture"]);
        }
        let (vocab, hidden) = (usize_of(c, "vocab_size")?, usize_of(c, "hidden")?);
        Ok(Self {
            vocab,
            hidden,
            max_tokens: usize_of(c, "max_tokens")?,
            max_duration: usize_of(c, "max_duration")? as f32,
            embedding: w.embedding(vocab, hidden)?,
            input: w.conv("input_proj")?,
            blocks: (0..usize_of(c, "depth")?).map(|i| w.res_block(&format!("blocks.{i}"))).collect::<Result<_>>()?,
            output: w.conv("output")?,
        })
    }

    /// Frames per id: round(max(exp(log d), 1) * scale), within 1..=max_duration.
    fn forward(&self, ids: &[i64], scale: f32) -> Vec<usize> {
        let ids = clamp_ids(ids, self.vocab);
        let n = ids.len();
        let hint = ((n as f64).ln_1p() / (self.max_tokens as f64).ln_1p()) as f32;
        let features = [linspace01(n).collect(), vec![hint; n], vec![1.0; n]];
        let mut x = self.input.forward(&embed(&self.embedding, self.hidden, &ids, &features), n, 1);
        for b in &self.blocks {
            b.forward(&mut x, n);
        }
        let log_d = self.output.forward(&x, n, 1);
        log_d
            .iter()
            .map(|&l| (l.exp().max(1.0) * scale).round_ties_even().clamp(1.0, self.max_duration) as usize)
            .collect()
    }
}

struct Acoustic {
    vocab: usize,
    hidden: usize,
    embedding: Vec<f32>,
    token_input: Conv,
    token_blocks: Vec<ResBlock>,
    frame_input: Conv,
    frame_blocks: Vec<ResBlock>,
    output: Conv,
}

impl Acoustic {
    fn new(w: &Weights, c: &Value) -> Result<Self> {
        if c["architecture"] != "token_context" {
            bail!("amy: unsupported acoustic architecture {}", c["architecture"]);
        }
        let (vocab, hidden) = (usize_of(c, "vocab_size")?, usize_of(c, "hidden")?);
        let blocks = |prefix: &str, n: usize| (0..n).map(|i| w.res_block(&format!("{prefix}.{i}"))).collect::<Result<Vec<_>>>();
        let output = w.conv("output")?;
        ensure!(output.out == usize_of(c, "out_channels")?, "amy: acoustic output channels");
        Ok(Self {
            vocab,
            hidden,
            embedding: w.embedding(vocab, hidden)?,
            token_input: w.conv("token_input_proj")?,
            token_blocks: blocks("token_blocks", usize_of(c, "token_depth")?)?,
            frame_input: w.conv("frame_input_proj")?,
            frame_blocks: blocks("frame_blocks", usize_of(c, "depth")?)?,
            output,
        })
    }

    /// -> (latent [channels][frames], frames)
    fn forward(&self, ids: &[i64], durations: &[usize]) -> (Vec<f32>, usize) {
        let ids = clamp_ids(ids, self.vocab);
        let n = ids.len();
        let frames: usize = durations.iter().sum();

        // token stage
        let max_d = (*durations.iter().max().unwrap_or(&1) as f64).max(1.0);
        let d_hint = durations.iter().map(|&d| ((d as f64).ln_1p() / max_d.ln_1p()) as f32).collect();
        let mut tok = self.token_input.forward(&embed(&self.embedding, self.hidden, &ids, &[linspace01(n).collect(), d_hint]), n, 1);
        for b in &self.token_blocks {
            b.forward(&mut tok, n);
        }

        // each token's context repeated over its frames, plus three position features
        let rows = self.hidden + 3;
        let mut x = vec![0.0f32; rows * frames];
        let token_count = (n.max(2) - 1) as f64;
        let mut pos = 0;
        for (j, &d) in durations.iter().enumerate() {
            for f in 0..d {
                for h in 0..self.hidden {
                    x[h * frames + pos + f] = tok[h * n + j];
                }
                x[(self.hidden + 1) * frames + pos + f] = (j as f64 / token_count) as f32;
                x[(self.hidden + 2) * frames + pos + f] = if d == 1 { 0.0 } else { (f as f64 / (d - 1) as f64) as f32 };
            }
            pos += d;
        }
        for (slot, v) in x[self.hidden * frames..(self.hidden + 1) * frames].iter_mut().zip(linspace01(frames)) {
            *slot = v;
        }
        let mut x = self.frame_input.forward(&x, frames, 1);
        for b in &self.frame_blocks {
            b.forward(&mut x, frames);
        }
        (self.output.forward(&x, frames, 1), frames)
    }
}

/// Branch kernel sizes are in the weights; these are the dilations per branch.
const BANK_DILATIONS: [(usize, usize); 3] = [(1, 2), (2, 6), (3, 12)];

/// Mean over branches of y2 = conv2(lrelu(y1)) + y1, y1 = conv1(lrelu(x)) + x.
struct Bank(Vec<(Conv, Conv, usize, usize)>);

impl Bank {
    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut acc = vec![0.0f32; x.len()];
        for (c1, c2, d1, d2) in &self.0 {
            let mut y1 = c1.forward(&leaky_relu(x, 0.1), t, *d1);
            for (a, b) in y1.iter_mut().zip(x) {
                *a += b;
            }
            let y2 = c2.forward(&leaky_relu(&y1, 0.1), t, *d2);
            for ((a, b), c) in acc.iter_mut().zip(y2).zip(&y1) {
                *a += b + c;
            }
        }
        let n = self.0.len() as f32;
        for a in &mut acc {
            *a /= n;
        }
        acc
    }
}

struct Decoder {
    pre: Conv,
    stages: Vec<(Up, Bank)>,
    post: Conv,
}

impl Decoder {
    fn new(w: &Weights, c: &Value) -> Result<Self> {
        ensure!(c["variant"] == "piperlite", "amy: unsupported decoder variant {}", c["variant"]);
        ensure!(c["activation"].as_str().unwrap_or("leaky_relu") == "leaky_relu", "amy: decoder activation");
        ensure!(c["res_layers"].as_u64().unwrap_or(1) == 1, "amy: decoder res_layers");
        ensure!(c["pre_tanh_repair_channels"].as_u64().unwrap_or(0) == 0, "amy: pre_tanh_repair is not ported");
        ensure!(c["post_filter_channels"].as_u64().unwrap_or(0) == 0, "amy: the post filter is not ported");
        let mut stages = Vec::new();
        for (i, (stride, pad)) in [(8, 4), (8, 4), (4, 2)].into_iter().enumerate() {
            let branches: Vec<usize> = match c[format!("stage{i}_branches")].as_array() {
                Some(b) => b.iter().filter_map(Value::as_u64).map(|b| b as usize).collect(),
                None => vec![0, 1, 2],
            };
            let bank = branches
                .iter()
                .map(|&b| {
                    let (d1, d2) = *BANK_DILATIONS.get(b).ok_or_else(|| anyhow!("amy: branch {b}"))?;
                    let p = format!("res{i}.0.blocks.{b}");
                    Ok((w.conv(&format!("{p}.conv1"))?, w.conv(&format!("{p}.conv2"))?, d1, d2))
                })
                .collect::<Result<_>>()?;
            stages.push((Up::new(w, &format!("up{i}"), stride, pad)?, Bank(bank)));
        }
        Ok(Self { pre: w.conv("pre")?, stages, post: w.conv("post")? })
    }

    fn forward(&self, latent: &[f32], frames: usize) -> Vec<f32> {
        let mut x = self.pre.forward(latent, frames, 1);
        let mut t = frames;
        for (up, bank) in &self.stages {
            let (y, len) = up.forward(&leaky_relu(&x, 0.1), t);
            t = len;
            x = bank.forward(&y, t);
        }
        debug_assert_eq!(t, frames * HOP);
        let mut audio = self.post.forward(&leaky_relu(&x, 0.01), t, 1);
        for s in &mut audio {
            *s = s.tanh();
        }
        audio
    }
}

// --- misaki -> espeak IPA (sanoTTS piper_g2p.misaki_to_espeak_ipa) -------------

/// Longest match first: (misaki, espeak, allowed before a vowel).
const M2E_RULES: &[(&str, &str, bool)] = &[
    ("ɜɹ", "ɜː", false),
    ("əɹ", "ɚ", false),
    ("A", "eɪ", true),
    ("I", "aɪ", true),
    ("O", "oʊ", true),
    ("W", "aʊ", true),
    ("Y", "ɔɪ", true),
    ("ʤ", "dʒ", true),
    ("ʧ", "tʃ", true),
    ("T", "ɾ", true),
    ("ᵊ", "ə", true),
    ("u", "uː", true),
    ("ɑ", "ɑː", true),
    ("ɔ", "ɔː", true),
    ("ɜ", "ɜː", true),
];
const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻɐ";
const STRESS: &str = "ˈˌ";
const TRAILING_PUNCT: &str = ".,;:!?\")'”’—…";
/// Punctuation espeak-ng drops, so the voice never saw it.
const PUNCT_DROPPED: &str = "—–…";

fn is_vowel(c: Option<&char>) -> bool {
    c.is_some_and(|c| VOWELS.contains(*c))
}

/// Which `i` in one token were espeak's long `iː` (see piper_g2p._long_i_positions).
fn long_i(token: &[char]) -> Vec<bool> {
    let core_len = token.len() - token.iter().rev().take_while(|c| TRAILING_PUNCT.contains(**c)).count();
    (0..token.len())
        .map(|i| {
            if token[i] != 'i' || token.get(i + 1) == Some(&'ə') {
                return false;
            }
            match token[..i].iter().rposition(|c| STRESS.contains(*c)) {
                Some(s) => !token[s + 1..i].iter().any(|c| VOWELS.contains(*c)),
                None if token[i + 1..].iter().any(|c| STRESS.contains(*c)) => true,
                None => !token[..core_len].iter().enumerate().any(|(j, c)| j != i && VOWELS.contains(*c)),
            }
        })
        .collect()
}

pub fn misaki_to_espeak_ipa(phonemes: &str) -> String {
    let max_rule = M2E_RULES.iter().map(|(k, ..)| k.chars().count()).max().unwrap_or(1);
    let mut tokens = Vec::new();
    for token in phonemes.split(' ') {
        let t: Vec<char> = token.chars().collect();
        let long = long_i(&t);
        let mut out = String::new();
        let mut i = 0;
        'scan: while i < t.len() {
            for width in (1..=max_rule.min(t.len() - i)).rev() {
                let key: String = t[i..i + width].iter().collect();
                if let Some((_, to, before_vowel)) = M2E_RULES.iter().find(|(k, ..)| *k == key) {
                    if !before_vowel && is_vowel(t.get(i + width)) {
                        continue;
                    }
                    out.push_str(to);
                    i += width;
                    continue 'scan;
                }
            }
            match t[i] {
                'i' if long[i] => out.push_str("iː"),
                '“' | '”' => out.push('"'),
                '‘' | '’' => out.push('\''),
                c if PUNCT_DROPPED.contains(c) => {}
                c => out.push(c),
            }
            i += 1;
        }
        tokens.push(out);
    }
    // a token that mapped to nothing must not leave a doubled space behind
    let joined = tokens.join(" ");
    let mut collapsed = String::with_capacity(joined.len());
    for c in joined.chars() {
        if !(c == ' ' && collapsed.ends_with(' ')) {
            collapsed.push(c);
        }
    }
    collapsed.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOICE: &str = "./models/sano/amy";
    /// Where the reference audio from sanoTTS's Python runtime is kept
    /// (`SANO_CHECK_DIR`, outside the repo; see the comparison test).
    fn check_dir() -> String {
        std::env::var("SANO_CHECK_DIR").map_or_else(|_| "target/sano-check/amy".into(), |d| format!("{d}/amy"))
    }
    const SENTENCES: [&str; 3] = [
        "Good evening, initiate.",
        "The vigil begins: twenty five minutes.",
        "Read the page, then answer my question.",
    ];

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
    }

    #[test]
    fn misaki_becomes_espeak() {
        assert_eq!(misaki_to_espeak_ipa("hˈA wˈɜɹld"), "hˈeɪ wˈɜːld");
        assert_eq!(misaki_to_espeak_ipa("sˈi bˈɛTəɹ"), "sˈiː bˈɛɾɚ");
        assert_eq!(misaki_to_espeak_ipa("ðə — dˈɔɹ…"), "ðə dˈɔːɹ");
        assert_eq!(misaki_to_espeak_ipa("hˈæpi"), "hˈæpi");
    }

    /// Writes loqui's phonemes and our ids for the Python reference to read.
    /// `cargo test --release -- --ignored amy_writes_ids`
    #[test]
    #[ignore]
    fn amy_writes_ids() {
        use loqui_g2p::{Dialect, G2p, OovFallback};
        let g2p = G2p::new(Dialect::American, OovFallback::Neural).unwrap();
        let amy = Amy::load(Path::new(VOICE)).unwrap();
        let check = check_dir();
        std::fs::create_dir_all(&check).unwrap();
        let mut lines = String::new();
        for s in SENTENCES {
            let p = g2p.phonemize(s);
            let ids = amy.ids(&p);
            println!("{s:?}\n  {p}\n  {}\n  {ids:?}", misaki_to_espeak_ipa(&p));
            lines += &format!("{p}\t{}\n", ids.iter().map(i64::to_string).collect::<Vec<_>>().join(" "));
        }
        std::fs::write(format!("{check}/ids.tsv"), lines).unwrap();
    }

    /// Compares our audio with sanoTTS's numpy runtime on the same ids
    /// (reference written by the check script). `-- --ignored amy_matches_numpy`
    #[test]
    #[ignore]
    fn amy_matches_numpy() {
        if std::env::var("SANO_CHECK_DIR").is_err() {
            eprintln!("SANO_CHECK_DIR not set: skipped");
            return;
        }
        let amy = Amy::load(Path::new(VOICE)).unwrap();
        let check = check_dir();
        let tsv = std::fs::read_to_string(format!("{check}/ids.tsv")).unwrap();
        let (mut audio_s, mut synth_s) = (0.0, 0.0);
        for (i, line) in tsv.lines().enumerate() {
            let ids: Vec<i64> = line.split('\t').nth(1).unwrap().split(' ').map(|v| v.parse().unwrap()).collect();
            let started = std::time::Instant::now();
            let ours = amy.synth(&ids, 1.0).unwrap();
            synth_s += started.elapsed().as_secs_f64();
            audio_s += ours.len() as f64 / f64::from(amy.sample_rate());
            let raw = std::fs::read(format!("{check}/ref-{i}.f32")).unwrap();
            let reference: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            assert_eq!(ours.len(), reference.len(), "sentence {i}: length");
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>();
            let corr = dot(&ours, &reference) / (dot(&ours, &ours) * dot(&reference, &reference)).sqrt();
            let max_diff = ours.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("sentence {i}: {} samples, corr {corr:.7}, max |diff| {max_diff:.2e}", ours.len());
            assert!(corr >= 0.999, "sentence {i}: corr {corr}");
        }
        println!("real-time factor {:.4} ({synth_s:.3} s for {audio_s:.2} s of audio)", synth_s / audio_s);
        // pace: 1.0 is the voice's own 1.08; bigger is slower
        let ids: Vec<i64> = tsv.lines().next().unwrap().split('\t').nth(1).unwrap().split(' ').map(|v| v.parse().unwrap()).collect();
        let len = |scale| amy.synth(&ids, scale).unwrap().len();
        let (fast, normal, slow) = (len(0.77), len(1.0), len(1.3));
        println!("pace: 0.77 -> {fast}, 1.0 -> {normal}, 1.3 -> {slow} samples");
        assert!(fast < normal && normal < slow);
    }
}
