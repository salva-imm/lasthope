// SPDX-License-Identifier: GPL-3.0-only
// A port of GPL-3.0 code from sanoTTS (github.com/ampixa/sanoTTS); see
// LICENSES/GPL-3.0.txt. Built only with `--features sano`.

//! The sanoTTS heart-nano voice (104k parameters, 24 kHz), in plain Rust.
//!
//! A port of the package's own runtime (sanotts `nano.py` local-feature front
//! end + `nano_dsp.py` harmonic-plus-noise decoder, by way of its one-file
//! browser port `web/heartnano_dsp.js`): misaki phoneme ids -> durations ->
//! mel-100 frames -> per-frame pitch, voicing and envelopes -> 80 harmonics
//! plus shaped noise -> PCM. The float32 rounding points of the reference are
//! kept, so the output matches it to float rounding.
//!
//! Files read from the voice folder: `front_q8.bin` (int8 front end),
//! `nano_q8_meta.h` (its offsets) and `dsp_decoder.npz` (float16 decoder).

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};

const SR: f64 = 24_000.0;
const HOP: usize = 256;
const N_FFT: usize = 1024;
const N_BINS: usize = N_FFT / 2 + 1;
const N_HARM: usize = 80;
const TABLE: usize = 1024;
const F0_REF: f64 = 200.0;
const F0_SCALE: f64 = 0.5;
const MEL_MEAN: f64 = -4.0;
const MEL_STD: f64 = 4.0;
const MELS: usize = 100;
const TWO_PI: f64 = 2.0 * PI;

/// sanotts `engine.DEFAULT_NANO_SEED`: the noise seed the package renders with.
pub const DEFAULT_SEED: u64 = 2_236_265_385_529_901_705;

/// The 62-symbol misaki vocabulary (`nano_frontend.DEFAULT_VOCABULARY`).
const BOS: i64 = 1;
const EOS: i64 = 2;
const VOCAB: &[(char, i64)] = &[
    (' ', 3), ('!', 4), ('"', 5), ('(', 6), (')', 7), (',', 8), ('.', 9), (':', 10), (';', 11),
    ('?', 12), ('A', 13), ('I', 14), ('O', 15), ('T', 16), ('W', 17), ('Y', 18), ('b', 19),
    ('d', 20), ('f', 21), ('h', 22), ('i', 23), ('j', 24), ('k', 25), ('l', 26), ('m', 27),
    ('n', 28), ('p', 29), ('s', 30), ('t', 31), ('u', 32), ('v', 33), ('w', 34), ('z', 35),
    ('æ', 36), ('ð', 37), ('ŋ', 38), ('ɐ', 39), ('ɑ', 40), ('ɔ', 41), ('ə', 42), ('ɛ', 43),
    ('ɜ', 44), ('ɡ', 45), ('ɪ', 46), ('ɹ', 47), ('ʃ', 48), ('ʊ', 49), ('ʌ', 50), ('ʒ', 51),
    ('ʤ', 52), ('ʧ', 53), ('ˈ', 54), ('ˌ', 55), ('θ', 56), ('ᵊ', 57), ('ᵻ', 58), ('—', 59),
    ('“', 60), ('”', 61),
];

pub struct HeartNano {
    front: Front,
    dsp: Dsp,
}

impl HeartNano {
    pub const SAMPLE_RATE: u32 = 24_000;

    pub fn load(dir: &Path) -> Result<Self> {
        let read = |name: &str| {
            std::fs::read(dir.join(name)).with_context(|| format!("reading {}", dir.join(name).display()))
        };
        let meta = parse_meta(&String::from_utf8_lossy(&read("nano_q8_meta.h")?))?;
        let front = Front::load(&read("front_q8.bin")?, &meta)?;
        let dsp = Dsp::load(&read_npz(&read("dsp_decoder.npz")?)?)?;
        Ok(Self { front, dsp })
    }

    /// Misaki phonemes (loqui-g2p's output) -> ids framed by BOS and EOS.
    /// Unknown symbols are dropped; nothing left gives an empty list.
    pub fn ids(&self, phonemes: &str) -> Vec<i64> {
        let kept: Vec<i64> = phonemes
            .chars()
            .filter_map(|c| VOCAB.iter().find(|(v, _)| *v == c).map(|(_, id)| *id))
            .collect();
        if kept.is_empty() {
            return kept;
        }
        let mut ids = Vec::with_capacity(kept.len() + 2);
        ids.push(BOS);
        ids.extend(kept);
        ids.push(EOS);
        ids
    }

    /// Whole-utterance synthesis, clipped to [-1, 1]. `length_scale` > 1 is slower.
    pub fn synth(&self, ids: &[i64], length_scale: f32, seed: u64) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "heart-nano: no phonemes to say");
        ensure!(length_scale > 0.0, "heart-nano: length scale must be positive");
        let ids: Vec<usize> = ids
            .iter()
            .map(|&id| {
                usize::try_from(id)
                    .ok()
                    .filter(|&i| i < self.front.v)
                    .ok_or_else(|| anyhow!("heart-nano: phoneme id {id} is outside the vocabulary"))
            })
            .collect::<Result<_>>()?;
        let durs = self.front.durations(&ids, f64::from(length_scale));
        let (mel, frames) = self.front.mel(&ids, &durs);
        ensure!(frames >= 2, "heart-nano: too short to speak");
        let y = self.dsp.render(&mel, frames, seed);
        Ok(y.into_iter().map(|v| (v as f32).clamp(-1.0, 1.0)).collect())
    }
}

// --- reading the files ---------------------------------------------------------

/// `#define NAME value` lines of nano_q8_meta.h.
fn parse_meta(text: &str) -> Result<HashMap<String, i64>> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let mut w = line.split_whitespace();
        if let (Some("#define"), Some(name), Some(v), None) = (w.next(), w.next(), w.next(), w.next())
            && let Ok(v) = v.parse()
        {
            out.insert(name.to_string(), v);
        }
    }
    ensure!(out.contains_key("NANO_FRONT_BYTES"), "nano_q8_meta.h does not look like a nano meta header");
    Ok(out)
}

/// An array from the npz: its shape and values as f64.
struct Array {
    shape: Vec<usize>,
    data: Vec<f64>,
}

/// numpy's .npz: a zip of .npy files, stored (not deflated), maybe zip64.
fn read_npz(bytes: &[u8]) -> Result<HashMap<String, Array>> {
    let u16_at = |o: usize| -> Result<usize> {
        Ok(u16::from_le_bytes(bytes.get(o..o + 2).context("npz truncated")?.try_into()?) as usize)
    };
    let u32_at = |o: usize| -> Result<u32> { Ok(u32::from_le_bytes(bytes.get(o..o + 4).context("npz truncated")?.try_into()?)) };
    let u64_at = |o: usize| -> Result<u64> { Ok(u64::from_le_bytes(bytes.get(o..o + 8).context("npz truncated")?.try_into()?)) };
    let mut out = HashMap::new();
    let mut o = 0;
    while o + 4 <= bytes.len() && u32_at(o)? == 0x0403_4b50 {
        let flags = u16_at(o + 6)?;
        let method = u16_at(o + 8)?;
        let mut size = u64::from(u32_at(o + 22)?);
        let (name_len, extra_len) = (u16_at(o + 26)?, u16_at(o + 28)?);
        let name = String::from_utf8_lossy(bytes.get(o + 30..o + 30 + name_len).context("npz truncated")?).into_owned();
        let extra = o + 30 + name_len;
        if size == u64::from(u32::MAX) {
            // zip64 extra field (id 1): uncompressed size, then compressed size
            let mut e = extra;
            while e + 4 <= extra + extra_len {
                let (id, len) = (u16_at(e)?, u16_at(e + 2)?);
                if id == 1 {
                    size = u64_at(e + 4 + 8)?;
                }
                e += 4 + len;
            }
        }
        ensure!(method == 0 && flags & 8 == 0, "npz member {name} is compressed; expected a stored npz");
        let start = extra + extra_len;
        let end = start + usize::try_from(size)?;
        let body = bytes.get(start..end).context("npz truncated")?;
        out.insert(name.trim_end_matches(".npy").to_string(), read_npy(body).with_context(|| format!("npz member {name}"))?);
        o = end;
    }
    ensure!(!out.is_empty(), "not an npz file");
    Ok(out)
}

/// One .npy: little-endian float16/32/64 or int64, C order.
fn read_npy(b: &[u8]) -> Result<Array> {
    ensure!(b.len() >= 10 && &b[..6] == b"\x93NUMPY", "not an npy array");
    let (hlen, hstart) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        _ => (u32::from_le_bytes(b.get(8..12).context("npy truncated")?.try_into()?) as usize, 12),
    };
    let header = std::str::from_utf8(b.get(hstart..hstart + hlen).context("npy truncated")?)?;
    let field = |key: &str| -> Result<&str> {
        let at = header.find(key).with_context(|| format!("npy header lacks {key}"))? + key.len();
        Ok(header[at..].trim_start_matches([' ', ':', '\'']))
    };
    ensure!(field("'fortran_order'")?.starts_with("False"), "Fortran-order npy arrays are not supported");
    let descr = &field("'descr'")?[..3];
    let shape_text = field("'shape'")?;
    let shape: Vec<usize> = shape_text[1..shape_text.find(')').context("npy shape")?]
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse())
        .collect::<Result<_, _>>()?;
    let n: usize = shape.iter().product();
    let raw = &b[hstart + hlen..];
    let width = match descr {
        "<f2" => 2,
        "<f4" => 4,
        "<f8" | "<i8" => 8,
        d => bail!("npy dtype {d} is not supported"),
    };
    ensure!(raw.len() >= n * width, "npy data truncated");
    let data = raw
        .chunks_exact(width)
        .take(n)
        .map(|c| match descr {
            "<f2" => f16_to_f64(u16::from_le_bytes([c[0], c[1]])),
            "<f4" => f64::from(f32::from_le_bytes(c.try_into().unwrap())),
            "<f8" => f64::from_le_bytes(c.try_into().unwrap()),
            _ => i64::from_le_bytes(c.try_into().unwrap()) as f64,
        })
        .collect();
    Ok(Array { shape, data })
}

fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = f64::from(h & 0x3ff);
    sign * match exp {
        0 => frac * 2f64.powi(-24),
        31 if frac == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + frac / 1024.0) * 2f64.powi(e - 15),
    }
}

// --- the front end: ids -> durations -> mel-100 ------------------------------------

/// A residual block with its scale folded into the second conv.
struct Block {
    w0: Vec<f32>,
    b0: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
}

/// `nano._front_plan`: embeddings folded through the input projections.
struct Front {
    v: usize,
    hd: usize,
    ha: usize,
    dur_k: usize,
    ac_k: usize,
    max_dur: i64,
    dur_emb: Vec<f32>,
    dur_feat: Vec<f32>,
    dur_b: Vec<f32>,
    dur_blocks: Vec<Block>,
    dur_out_w: Vec<f32>,
    dur_out_b: f32,
    tok_emb: Vec<f32>,
    tok_feat: Vec<f32>,
    tok_b: Vec<f32>,
    tok_blocks: Vec<Block>,
    fr_tok: Vec<f32>,
    fr_feat: Vec<f32>,
    fr_b: Vec<f32>,
    fr_blocks: Vec<Block>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
}

impl Front {
    fn load(blob: &[u8], m: &HashMap<String, i64>) -> Result<Self> {
        let need = |k: &str| -> Result<usize> {
            m.get(k).and_then(|&v| usize::try_from(v).ok()).with_context(|| format!("nano_q8_meta.h lacks {k}"))
        };
        ensure!(blob.len() == need("NANO_FRONT_BYTES")?, "front_q8.bin is {} bytes, the header says otherwise", blob.len());
        ensure!(m.get("NANO_LOCAL_FEATURES") == Some(&1), "only local-feature nano voices (heart-nano) are supported");
        ensure!(m.get("NANO_WEIGHT_FORMAT").copied().unwrap_or(0) == 0, "expected int8 front weights");
        ensure!(need("NANO_MELS")? == MELS, "expected 100 mel channels");
        let f32s = |off: usize, n: usize| -> Result<Vec<f32>> {
            let b = blob.get(off..off + 4 * n).context("front_q8.bin: read past the end")?;
            Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
        };
        // int8 rows padded to n16, dequantised in float32 and trimmed to `inputs`
        let q8 = |name: &str, out: usize, inputs: usize| -> Result<(Vec<f32>, Vec<f32>)> {
            let off = need(&format!("NOFF_{name}_W8"))?;
            let n16 = need(&format!("NANO_{name}_N16"))?;
            ensure!(inputs <= n16 && off + out * n16 <= blob.len(), "front_q8.bin: bad layer {name}");
            let scale = f32s(need(&format!("NOFF_{name}_SCALE"))?, out)?;
            let bias = f32s(need(&format!("NOFF_{name}_BIAS"))?, out)?;
            let mut w = vec![0f32; out * inputs];
            for o in 0..out {
                for i in 0..inputs {
                    w[o * inputs + i] = f32::from(blob[off + o * n16 + i] as i8) * scale[o];
                }
            }
            Ok((w, bias))
        };
        let blocks = |prefix: &str, depth: usize, hid: usize, k: usize| -> Result<Vec<Block>> {
            (0..depth)
                .map(|b| {
                    let (w0, b0) = q8(&format!("{prefix}{b}_C0"), hid, hid * k)?;
                    let (w1, b1) = q8(&format!("{prefix}{b}_C1"), hid, hid * k)?;
                    let s = f32s(need(&format!("NOFF_{prefix}{b}_SCALE_F32"))?, 1)?[0];
                    Ok(Block { w0, b0, w1: w1.iter().map(|w| w * s).collect(), b1: b1.iter().map(|b| b * s).collect() })
                })
                .collect()
        };
        let (v, hd, ha, mels) = (need("NANO_VOCAB")?, need("NANO_DUR_HIDDEN")?, need("NANO_AC_HIDDEN")?, MELS);
        // (W[:, :hid] @ E^T) -> [hid, V], accumulated in f64
        let fold = |w: &[f32], cols: usize, e: &[f32], hid: usize| -> Vec<f32> {
            let mut out = vec![0f32; hid * v];
            for h in 0..hid {
                for t in 0..v {
                    let acc: f64 = (0..hid).map(|j| f64::from(w[h * cols + j]) * f64::from(e[t * hid + j])).sum();
                    out[h * v + t] = acc as f32;
                }
            }
            out
        };
        // W[:, from..from+n] -> [rows, n]
        let cols = |w: &[f32], cols: usize, rows: usize, from: usize, n: usize| -> Vec<f32> {
            (0..rows).flat_map(|r| (0..n).map(move |c| (r, c))).map(|(r, c)| w[r * cols + from + c]).collect()
        };
        let dur_e = f32s(need("NOFF_DUR_EMB_F32")?, v * hd)?;
        let ac_e = f32s(need("NOFF_AC_EMB_F32")?, v * ha)?;
        let (proj, proj_b) = q8("DUR_PROJ", hd, hd + 3)?;
        let (tproj, tproj_b) = q8("AC_TPROJ", ha, ha + 2)?;
        let (fproj, fproj_b) = q8("AC_FPROJ", ha, ha + 3)?;
        let (dout, dout_b) = q8("DUR_OUT", 1, hd)?;
        let (aout, aout_b) = q8("AC_OUT", mels, ha)?;
        Ok(Self {
            v,
            hd,
            ha,
            dur_k: need("NANO_DUR_KERNEL")?,
            ac_k: need("NANO_AC_KERNEL")?,
            max_dur: need("NANO_DUR_MAX_DURATION")? as i64,
            dur_emb: fold(&proj, hd + 3, &dur_e, hd),
            dur_feat: cols(&proj, hd + 3, hd, hd, 3),
            dur_b: proj_b,
            dur_blocks: blocks("DUR_B", need("NANO_DUR_DEPTH")?, hd, need("NANO_DUR_KERNEL")?)?,
            dur_out_w: dout,
            dur_out_b: dout_b[0],
            tok_emb: fold(&tproj, ha + 2, &ac_e, ha),
            tok_feat: cols(&tproj, ha + 2, ha, ha, 2),
            tok_b: tproj_b,
            tok_blocks: blocks("AC_TB", need("NANO_AC_TOKEN_DEPTH")?, ha, need("NANO_AC_KERNEL")?)?,
            fr_tok: cols(&fproj, ha + 3, ha, 0, ha),
            fr_feat: cols(&fproj, ha + 3, ha, ha, 3),
            fr_b: fproj_b,
            fr_blocks: blocks("AC_FB", need("NANO_AC_DEPTH")?, ha, need("NANO_AC_KERNEL")?)?,
            out_w: aout,
            out_b: aout_b,
        })
    }

    /// `nano.duration_forward`, local features: frames per token.
    fn durations(&self, ids: &[usize], length_scale: f64) -> Vec<usize> {
        let (n, hd, v) = (ids.len(), self.hd, self.v);
        let mut x = vec![0f32; hd * n];
        for h in 0..hd {
            let fb = self.dur_feat[h * 3 + 2] + self.dur_b[h];
            for (i, &id) in ids.iter().enumerate() {
                x[h * n + i] = self.dur_emb[h * v + id] + fb;
            }
        }
        let x = residual_stack(x, hd, n, &self.dur_blocks, self.dur_k);
        (0..n)
            .map(|i| {
                let acc: f64 = (0..hd).map(|h| f64::from(self.dur_out_w[h]) * f64::from(x[h * n + i])).sum();
                let logd = acc as f32 + self.dur_out_b;
                let d = (f64::from(f64::from(logd).exp() as f32).max(1.0) * length_scale) as f32;
                round_half_even(f64::from(d)).clamp(1, self.max_dur) as usize
            })
            .collect()
    }

    /// `nano.acoustic_plan` + `acoustic_frames`: mel [100, T] channel-major.
    fn mel(&self, ids: &[usize], durs: &[usize]) -> (Vec<f32>, usize) {
        let (n, ha, v) = (ids.len(), self.ha, self.v);
        let lmax = (self.max_dur as f64).ln_1p();
        let mut x = vec![0f32; ha * n];
        for (i, (&id, &d)) in ids.iter().zip(durs).enumerate() {
            let hint = (f64::from((d as f64).ln_1p() as f32) / lmax) as f32;
            for h in 0..ha {
                x[h * n + i] = (self.tok_emb[h * v + id] + self.tok_feat[h * 2 + 1] * hint) + self.tok_b[h];
            }
        }
        let tok_x = residual_stack(x, ha, n, &self.tok_blocks, self.ac_k);
        let mut tok_f = vec![0f32; ha * n];
        for h in 0..ha {
            for i in 0..n {
                let acc: f64 = (0..ha).map(|j| f64::from(self.fr_tok[h * ha + j]) * f64::from(tok_x[j * n + i])).sum();
                tok_f[h * n + i] = acc as f32 + self.fr_b[h];
            }
        }
        let frames: usize = durs.iter().sum();
        let mut tok_of = Vec::with_capacity(frames);
        let mut dpos = Vec::with_capacity(frames);
        for (i, &d) in durs.iter().enumerate() {
            for j in 0..d {
                tok_of.push(i);
                dpos.push(if d > 1 { (j as f64 / (d - 1) as f64) as f32 } else { 0.0 });
            }
        }
        let mut fx = vec![0f32; ha * frames];
        for h in 0..ha {
            let wd = self.fr_feat[h * 3 + 2];
            for t in 0..frames {
                fx[h * frames + t] = tok_f[h * n + tok_of[t]] + wd * dpos[t];
            }
        }
        let fx = residual_stack(fx, ha, frames, &self.fr_blocks, self.ac_k);
        let mut mel = vec![0f32; MELS * frames];
        conv_same(&fx, ha, frames, &self.out_w, &self.out_b, 1, &mut mel);
        (mel, frames)
    }
}

/// 'same' conv over x [C, T], zero padding, weights [Cout, C*K] (k fastest).
fn conv_same(x: &[f32], c: usize, t: usize, w: &[f32], b: &[f32], k: usize, out: &mut [f32]) {
    let pad = k / 2;
    let mut acc = vec![0f64; t];
    for (o, bo) in b.iter().enumerate() {
        acc.fill(0.0);
        for ci in 0..c {
            let xr = &x[ci * t..(ci + 1) * t];
            for kk in 0..k {
                let wv = f64::from(w[(o * c + ci) * k + kk]);
                // output s reads input s + kk - pad
                let lo = pad.saturating_sub(kk);
                let hi = (t + pad).saturating_sub(kk).min(t);
                for s in lo..hi {
                    acc[s] += wv * f64::from(xr[s + kk - pad]);
                }
            }
        }
        for s in 0..t {
            out[o * t + s] = acc[s] as f32 + bo;
        }
    }
}

/// Residual blocks with `x * (1 + tanh(x/2)) / 2` (the reference's SiLU), float32 steps.
fn residual_stack(mut x: Vec<f32>, c: usize, t: usize, blocks: &[Block], k: usize) -> Vec<f32> {
    let mut h = vec![0f32; c * t];
    let mut y = vec![0f32; c * t];
    for bl in blocks {
        conv_same(&x, c, t, &bl.w0, &bl.b0, k, &mut h);
        for v in &mut h {
            let th = f64::from(*v * 0.5).tanh() as f32;
            *v = ((1.0 + th) * *v) * 0.5;
        }
        conv_same(&h, c, t, &bl.w1, &bl.b1, k, &mut y);
        for (yv, xv) in y.iter_mut().zip(&x) {
            *yv += xv;
        }
        std::mem::swap(&mut x, &mut y);
    }
    x
}

/// np.round: half to even.
fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    let r = if d > 0.5 || (d == 0.5 && f % 2.0 != 0.0) { f + 1.0 } else { f };
    r as i64
}

// --- the decoder: mel -> controls -> harmonics + noise ----------------------------

struct DspBlock {
    k: usize,
    left: usize,
    right: usize,
    hid: usize,
    dw_w: Vec<f64>,
    dw_b: Vec<f64>,
    n_w: Vec<f64>,
    n_b: Vec<f64>,
    p1_w: Vec<f64>,
    p1_b: Vec<f64>,
    p2_w: Vec<f64>,
    p2_b: Vec<f64>,
    gamma: Vec<f64>,
}

struct Dsp {
    c: usize,
    k_in: usize,
    in_l: usize,
    in_r: usize,
    hb: usize,
    nb: usize,
    noise_fft: usize,
    inp_w: Vec<f64>,
    inp_b: Vec<f64>,
    norm_w: Vec<f64>,
    norm_b: Vec<f64>,
    head_w: Vec<f64>,
    head_b: Vec<f64>,
    theta: Vec<f64>,
    blocks: Vec<DspBlock>,
    /// minimum-phase response of each harmonic band, [hb, 513]
    mpm: Vec<f32>,
    /// noise band -> bin interpolation, [nb, noise_fft/2+1]
    nim: Vec<f32>,
    mel_scale: f64,
    erf: Vec<f64>,
    fft_table: Fft,
    fft_noise: Fft,
}

impl Dsp {
    fn load(z: &HashMap<String, Array>) -> Result<Self> {
        let get = |name: &str, shape: &[usize]| -> Result<Vec<f64>> {
            let a = z.get(name).with_context(|| format!("dsp_decoder.npz lacks {name}"))?;
            ensure!(a.shape == shape, "dsp tensor {name} has shape {:?}, expected {shape:?}", a.shape);
            Ok(a.data.clone())
        };
        let int = |name: &str| -> Result<Vec<usize>> {
            Ok(z.get(name).with_context(|| format!("dsp_decoder.npz lacks {name}"))?.data.iter().map(|&v| v as usize).collect())
        };
        let pads = int("pads")?;
        ensure!(pads.len() >= 2 && pads.len() % 2 == 0, "bad dsp pads");
        ensure!(int("minphase")? == [1] && int("mp_noclamp")? == [1], "only minphase + mp_noclamp decoders are supported");
        let bands = int("bands")?;
        ensure!(bands.len() == 2, "bad dsp bands");
        let (hb, nb) = (bands[0], bands[1]);
        let noise_fft = int("noise_fft")?[0];
        ensure!(noise_fft.is_power_of_two() && noise_fft % HOP == 0, "bad noise_fft {noise_fft}");
        let inp = z.get("inp_w").context("dsp_decoder.npz lacks inp_w")?;
        ensure!(inp.shape.len() == 3, "bad inp_w");
        let (c, k_in) = (inp.shape[0], inp.shape[2]);
        ensure!(k_in == pads[0] + pads[1] + 1, "inp_w kernel does not match its pads");
        let mut blocks = Vec::new();
        for b in 0..(pads.len() - 2) / 2 {
            let p = |s: &str| format!("b{b}_{s}");
            let k = z.get(&p("dw_w")).with_context(|| format!("dsp_decoder.npz lacks {}", p("dw_w")))?.shape[2];
            let hid = z.get(&p("p1_w")).with_context(|| format!("dsp_decoder.npz lacks {}", p("p1_w")))?.shape[0];
            let (left, right) = (pads[2 + 2 * b], pads[3 + 2 * b]);
            ensure!(k == left + right + 1, "block {b} kernel does not match its pads");
            blocks.push(DspBlock {
                k,
                left,
                right,
                hid,
                dw_w: get(&p("dw_w"), &[c, 1, k])?,
                dw_b: get(&p("dw_b"), &[c])?,
                n_w: get(&p("n_w"), &[c])?,
                n_b: get(&p("n_b"), &[c])?,
                p1_w: get(&p("p1_w"), &[hid, c])?,
                p1_b: get(&p("p1_b"), &[hid])?,
                p2_w: get(&p("p2_w"), &[c, hid])?,
                p2_b: get(&p("p2_b"), &[c])?,
                gamma: get(&p("gamma"), &[c])?,
            });
        }
        let fft_full = Fft::new(N_FFT);
        let mpm = minphase_matrix(hb, &fft_full).into_iter().map(|v| v as f32).collect();
        let nim = band_interp_matrix(nb, noise_fft).into_iter().map(|v| v as f32).collect();
        Ok(Self {
            c,
            k_in,
            in_l: pads[0],
            in_r: pads[1],
            hb,
            nb,
            noise_fft,
            inp_w: get("inp_w", &[c, MELS, k_in])?,
            inp_b: get("inp_b", &[c])?,
            norm_w: get("norm_w", &[c])?,
            norm_b: get("norm_b", &[c])?,
            head_w: get("head_w", &[2 + hb + nb, c])?,
            head_b: get("head_b", &[2 + hb + nb])?,
            theta: get("theta", &[N_HARM])?,
            blocks,
            mpm,
            nim,
            mel_scale: (2595.0 / 10f64.ln()) / (2595.0 * (1.0 + (SR / 2.0) / 700.0).log10()) * (hb - 1) as f64,
            erf: erf_table(),
            fft_table: Fft::new(TABLE),
            fft_noise: Fft::new(noise_fft),
        })
    }

    /// Exact-erf GELU read from a table (step 1e-4 on [-6, 6]), as the reference.
    fn gelu(&self, x: f64) -> f64 {
        let c = (x / std::f64::consts::SQRT_2).clamp(-6.0, 6.0);
        let u = c * 1e4 + 60000.0;
        let i = u.trunc() as usize;
        let f = u - i as f64;
        0.5 * x * (1.0 + self.erf[i] * (1.0 - f) + self.erf[i + 1] * f)
    }

    /// `nano_dsp.controls`: mel [100, T] -> head outputs [T, 2 + hb + nb], f64.
    fn controls(&self, mel: &[f32], t_len: usize) -> Vec<f64> {
        let c = self.c;
        let mut x0 = vec![0f64; t_len * MELS];
        for ch in 0..MELS {
            for t in 0..t_len {
                x0[t * MELS + ch] = (f64::from(mel[ch * t_len + t]) - MEL_MEAN) / MEL_STD;
            }
        }
        let xp = pad_rows(&x0, t_len, MELS, self.in_l, self.in_r);
        let mut x = vec![0f64; t_len * c];
        for t in 0..t_len {
            for o in 0..c {
                let mut acc = 0.0;
                for j in 0..self.k_in {
                    let xr = (t + j) * MELS;
                    let wr = o * MELS * self.k_in + j;
                    for ch in 0..MELS {
                        acc += xp[xr + ch] * self.inp_w[wr + ch * self.k_in];
                    }
                }
                x[t * c + o] = acc + self.inp_b[o];
            }
        }
        let mut y = vec![0f64; t_len * c];
        let mut yn = vec![0f64; c];
        for bl in &self.blocks {
            let xq = pad_rows(&x, t_len, c, bl.left, bl.right);
            for t in 0..t_len {
                for ch in 0..c {
                    let a: f64 = (0..bl.k).map(|j| xq[(t + j) * c + ch] * bl.dw_w[ch * bl.k + j]).sum();
                    y[t * c + ch] = a + bl.dw_b[ch];
                }
            }
            let mut z = vec![0f64; bl.hid];
            for t in 0..t_len {
                layer_norm(&y[t * c..(t + 1) * c], &bl.n_w, &bl.n_b, &mut yn);
                for (o, zo) in z.iter_mut().enumerate() {
                    let s: f64 = (0..c).map(|ch| yn[ch] * bl.p1_w[o * c + ch]).sum();
                    *zo = self.gelu(s + bl.p1_b[o]);
                }
                for ch in 0..c {
                    let s: f64 = (0..bl.hid).map(|o| z[o] * bl.p2_w[ch * bl.hid + o]).sum();
                    x[t * c + ch] += bl.gamma[ch] * (s + bl.p2_b[ch]);
                }
            }
        }
        let r = 2 + self.hb + self.nb;
        let mut head = vec![0f64; t_len * r];
        for t in 0..t_len {
            layer_norm(&x[t * c..(t + 1) * c], &self.norm_w, &self.norm_b, &mut yn);
            for o in 0..r {
                let s: f64 = (0..c).map(|ch| yn[ch] * self.head_w[o * c + ch]).sum();
                head[t * r + o] = s + self.head_b[o];
            }
        }
        head
    }

    /// `nano_dsp.render`: mel [100, T] -> (T - 1) * 256 samples (unclipped).
    fn render(&self, mel: &[f32], t_len: usize, seed: u64) -> Vec<f64> {
        let (hb, nb) = (self.hb, self.nb);
        let r = 2 + hb + nb;
        let h = self.controls(mel, t_len);
        let sw = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let nfft = self.noise_fft;
        let nbin = nfft / 2 + 1;
        let n = (t_len - 1) * HOP;
        let mut f0 = vec![0f64; t_len];
        let row = TABLE + 3;
        let mut tabs = vec![0f32; t_len * row];
        let mut bands = vec![0f32; hb];
        let mut ph = vec![0f32; N_BINS];
        let mut sr = vec![0f64; TABLE / 2 + 1];
        let mut si = vec![0f64; TABLE / 2 + 1];
        let mut tab = vec![0f64; TABLE];
        let mut env = vec![0f32; nbin];
        let (mut wr, mut wi) = (vec![0f32; nbin], vec![0f32; nbin]);
        let (mut xr, mut xi) = (vec![0f64; nbin], vec![0f64; nbin]);
        let mut td = vec![0f64; nfft];
        // np.hanning(nfft + 1)[:nfft]
        let win: Vec<f64> = (0..nfft).map(|i| 0.5 + 0.5 * (PI * (2.0 * i as f64 - nfft as f64) / nfft as f64).cos()).collect();
        let ola_len = (t_len - 1) * HOP + nfft;
        let mut ola = vec![0f64; ola_len];
        let mut norm = vec![0f64; ola_len];
        let fade_den = 1.0 / (0.05 * SR / 2.0);
        let fade_top = 0.95 * SR / 2.0;
        let bin_per_hz = N_FFT as f64 / SR;
        for (t, f0_t) in f0.iter_mut().enumerate() {
            let hr = t * r;
            *f0_t = F0_REF * (F0_SCALE * h[hr]).exp();
            let voiced = (1.0 / (1.0 + (-h[hr + 1]).exp())) as f32;
            for k in 0..hb {
                bands[k] = h[hr + 2 + k] as f32;
            }
            // phase response at the bins: bands @ mpm (float32)
            for (q, p) in ph.iter_mut().enumerate() {
                let acc: f64 = (0..hb).map(|k| f64::from(bands[k]) * f64::from(self.mpm[k * N_BINS + q])).sum();
                *p = acc as f32;
            }
            sr[0] = 0.0;
            si[0] = 0.0;
            for k in 1..=N_HARM {
                let kf = *f0_t * k as f64;
                let pos = ((kf / 700.0).ln_1p() * self.mel_scale).clamp(0.0, (hb - 1) as f64) as f32;
                let lo = (pos.trunc() as usize).min(hb - 2);
                let a = f64::from(pos) - lo as f64;
                let la = f64::from(bands[lo]) + f64::from(bands[lo + 1] - bands[lo]) * a;
                let fade = ((fade_top - kf) * fade_den).clamp(0.0, 1.0) as f32;
                let amp = la.min(4.0).exp() * f64::from(fade * voiced);
                let p2 = (kf * bin_per_hz).clamp(0.0, (N_BINS - 1) as f64) as f32;
                let l2 = (p2.trunc() as usize).min(N_BINS - 2);
                let a2 = f64::from(p2) - l2 as f64;
                let th = f64::from(ph[l2]) + f64::from(ph[l2 + 1] - ph[l2]) * a2 + self.theta[k - 1];
                let g = (TABLE / 2) as f64 * amp;
                let ang = th - PI / 2.0;
                sr[k] = g * ang.cos();
                si[k] = g * ang.sin();
            }
            for k in N_HARM + 1..=TABLE / 2 {
                sr[k] = 0.0;
                si[k] = 0.0;
            }
            self.fft_table.irfft(&sr, &si, &mut tab);
            let base = t * row;
            tabs[base] = tab[TABLE - 1] as f32;
            for i in 0..TABLE {
                tabs[base + 1 + i] = tab[i] as f32;
            }
            tabs[base + TABLE + 1] = tab[0] as f32;
            tabs[base + TABLE + 2] = tab[1] as f32;
            // noise: the envelope times this frame's white spectrum, one iSTFT frame
            for (q, e) in env.iter_mut().enumerate() {
                let s: f64 = (0..nb).map(|k| f64::from(h[hr + 2 + hb + k] as f32) * f64::from(self.nim[k * nbin + q])).sum();
                *e = f64::from(s as f32).min(4.0).exp() as f32;
            }
            white_frame(sw, t as u64, &mut wr, &mut wi);
            for q in 0..nbin {
                xr[q] = f64::from(env[q]) * f64::from(wr[q]);
                xi[q] = f64::from(env[q]) * f64::from(wi[q]);
            }
            self.fft_noise.irfft(&xr, &xi, &mut td);
            let o0 = t * HOP;
            for i in 0..nfft {
                ola[o0 + i] += td[i] * win[i];
                norm[o0 + i] += win[i] * win[i];
            }
        }
        let pad = nfft / 2;
        let mut out = vec![0f64; n];
        let mut cum = 0.0f64;
        for (s, o) in out.iter_mut().enumerate() {
            let pp = s as f64 / HOP as f64;
            let lo = (pp.floor() as usize).min(t_len - 1);
            let hi = (lo + 1).min(t_len - 1);
            let al = (pp - lo as f64).clamp(0.0, 1.0);
            cum += TWO_PI * (f0[lo] * (1.0 - al) + f0[hi] * al) / SR;
            let x = (cum % TWO_PI) * (TABLE as f64 / TWO_PI);
            let ii = (x.trunc() as usize).min(TABLE - 1);
            let ff = (x - ii as f64) as f32;
            let c_lo = cubic(&tabs[lo * row + ii..], ff);
            let c_hi = cubic(&tabs[hi * row + ii..], ff);
            let harm = c_lo + (c_hi - c_lo) * al as f32;
            let (nm, nz) = (norm[s + pad], ola[s + pad]);
            *o = f64::from(harm) + if nm > 1e-11 { nz / nm } else { nz };
        }
        out
    }
}

/// Catmull-Rom read of one wavetable row, in float32.
fn cubic(p: &[f32], f: f32) -> f32 {
    let (p0, p1, p2, p3) = (p[0], p[1], p[2], p[3]);
    let inner = 3.0 * (p1 - p2) + p3 - p0;
    let mid = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + f * inner;
    let outer = (p2 - p0) + f * mid;
    p1 + (0.5 * f) * outer
}

/// Replicate-pad [T, C] rows at the utterance edges.
fn pad_rows(x: &[f64], t_len: usize, c: usize, left: usize, right: usize) -> Vec<f64> {
    let mut out = vec![0f64; (t_len + left + right) * c];
    for t in 0..t_len + left + right {
        let src = t.saturating_sub(left).min(t_len - 1);
        out[t * c..(t + 1) * c].copy_from_slice(&x[src * c..(src + 1) * c]);
    }
    out
}

fn layer_norm(x: &[f64], w: &[f64], b: &[f64], out: &mut [f64]) {
    let n = x.len() as f64;
    let mu = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n;
    let s = (var + 1e-5).sqrt();
    for c in 0..x.len() {
        out[c] = (x[c] - mu) / s * w[c] + b[c];
    }
}

/// erf on [-6, 6 + 1e-4] in steps of 1e-4, from the all-positive series
/// (Abramowitz & Stegun 7.1.6), as the reference builds its table.
fn erf_table() -> Vec<f64> {
    (0..120_002)
        .map(|i| {
            let x = (i as f64 - 60000.0) * 1e-4;
            if x == 0.0 {
                return 0.0;
            }
            let x2 = x * x;
            let (mut term, mut sum) = (x, x);
            for n in 1..1000 {
                term *= 2.0 * x2 / (2 * n + 1) as f64;
                sum += term;
                if term.abs() < 1e-17 * sum.abs() {
                    break;
                }
            }
            (2.0 / PI.sqrt() * (-x2).exp() * sum).clamp(-1.0, 1.0)
        })
        .collect()
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One frame of standard-normal complex noise (counter-based splitmix64 + Box-Muller).
fn white_frame(sw: u64, frame: u64, re: &mut [f32], im: &mut [f32]) {
    let unit = |z: u64| (z >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
    for (j, (r_out, i_out)) in re.iter_mut().zip(im.iter_mut()).enumerate() {
        let k = sw ^ (frame << 20) ^ j as u64;
        let u1 = unit(splitmix64(k));
        let u2 = unit(splitmix64(k ^ 0xD1B5_4A32_D192_ED03));
        let r = (-2.0 * (-u1).ln_1p()).sqrt();
        *r_out = (r * (TWO_PI * u2).cos()) as f32;
        *i_out = (r * (TWO_PI * u2).sin()) as f32;
    }
}

/// Mel-spaced band centres in Hz (`nano_dsp._mel_centres`).
fn mel_centres(n: usize) -> Vec<f64> {
    let mmax = 2595.0 * (1.0 + (SR / 2.0) / 700.0).log10();
    let step = mmax / (n - 1) as f64;
    (0..n)
        .map(|i| {
            let m = if i == n - 1 { mmax } else { i as f64 * step };
            700.0 * (10f64.powf(m / 2595.0) - 1.0)
        })
        .collect()
}

/// [bands, nfft/2+1]: linear-in-mel interpolation from bands to bins.
fn band_interp_matrix(bands: usize, nfft: usize) -> Vec<f64> {
    let nb = nfft / 2 + 1;
    let c = mel_centres(bands);
    let mel_top = 2595.0 * (1.0 + c[bands - 1] / 700.0).log10();
    let mut m = vec![0f64; bands * nb];
    for k in 0..nb {
        let f = k as f64 * SR / nfft as f64;
        let mel_f = 2595.0 * (1.0 + f.max(0.0) / 700.0).log10();
        let pos = (mel_f / mel_top * (bands - 1) as f64).clamp(0.0, (bands - 1) as f64);
        let lo = (pos.floor() as usize).min(bands - 2);
        let a = pos - lo as f64;
        m[lo * nb + k] += 1.0 - a;
        m[(lo + 1) * nb + k] += a;
    }
    m
}

/// Minimum-phase response of each band's interpolation row (linear in the envelope).
fn minphase_matrix(bands: usize, fft: &Fft) -> Vec<f64> {
    let him = band_interp_matrix(bands, N_FFT);
    let mut out = vec![0f64; bands * N_BINS];
    let zeros = vec![0f64; N_BINS];
    let mut c = vec![0f64; N_FFT];
    for b in 0..bands {
        fft.irfft(&him[b * N_BINS..(b + 1) * N_BINS], &zeros, &mut c);
        let mut re: Vec<f64> = (0..N_FFT)
            .map(|n| c[n] * if n == 0 || n == N_FFT / 2 { 1.0 } else if n < N_FFT / 2 { 2.0 } else { 0.0 })
            .collect();
        let mut im = vec![0f64; N_FFT];
        fft.run(&mut re, &mut im, -1.0);
        out[b * N_BINS..(b + 1) * N_BINS].copy_from_slice(&im[..N_BINS]);
    }
    out
}

/// Radix-2 complex FFT of one power-of-two size.
struct Fft {
    n: usize,
    rev: Vec<usize>,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Fft {
    fn new(n: usize) -> Self {
        let bits = n.trailing_zeros();
        let rev = (0..n).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let cos = (0..n / 2).map(|k| (TWO_PI * k as f64 / n as f64).cos()).collect();
        let sin = (0..n / 2).map(|k| (TWO_PI * k as f64 / n as f64).sin()).collect();
        Self { n, rev, cos, sin }
    }

    /// In place; sign -1 forward, +1 inverse (unnormalised).
    fn run(&self, re: &mut [f64], im: &mut [f64], sign: f64) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut size = 2;
        while size <= n {
            let half = size / 2;
            let step = n / size;
            for start in (0..n).step_by(size) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let xr = re[b] * wr - im[b] * wi;
                    let xi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
            size *= 2;
        }
    }

    /// numpy.fft.irfft of n/2+1 bins (DC and Nyquist imaginary parts ignored).
    fn irfft(&self, xr: &[f64], xi: &[f64], out: &mut [f64]) {
        let n = self.n;
        let h = n / 2;
        let mut re = vec![0f64; n];
        let mut im = vec![0f64; n];
        re[0] = xr[0];
        re[h] = xr[h];
        for k in 1..h {
            re[k] = xr[k];
            im[k] = xi[k];
            re[n - k] = xr[k];
            im[n - k] = -xi[k];
        }
        self.run(&mut re, &mut im, 1.0);
        for k in 0..n {
            out[k] = re[k] / n as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice_dir() -> std::path::PathBuf {
        "./models/sano/heart-nano".into()
    }

    #[test]
    fn small_parts() {
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(3.5), 4);
        assert_eq!(round_half_even(2.4), 2);
        assert_eq!(f16_to_f64(0x3c00), 1.0);
        assert_eq!(f16_to_f64(0xc000), -2.0);
        assert_eq!(f16_to_f64(0x0001), 2f64.powi(-24));
        // irfft of a lone DC bin is flat
        let fft = Fft::new(8);
        let mut out = [0.0; 8];
        fft.irfft(&[8.0, 0.0, 0.0, 0.0, 0.0], &[0.0; 5], &mut out);
        assert!(out.iter().all(|v| (v - 1.0).abs() < 1e-12));
    }

    /// Loads, is shareable across threads, and its pace scales the length.
    /// Needs the voice files: `cargo test --release -- --ignored`
    #[test]
    #[ignore]
    fn loads_and_paces() {
        fn shareable<T: Send + Sync>() {}
        shareable::<HeartNano>();
        let t = std::time::Instant::now();
        let v = HeartNano::load(&voice_dir()).unwrap();
        println!("loaded in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        let ids = v.ids("ɡˈʊd ˈivnɪŋ, ɪnˈɪʃiət.");
        let len = |s: f32| v.synth(&ids, s, DEFAULT_SEED).unwrap().len() as f64;
        let (fast, normal, slow) = (len(0.77), len(1.0), len(1.43));
        println!("0.77: {fast}, 1.0: {normal}, 1.43: {slow} samples");
        assert!(fast < normal && normal < slow);
        assert!(v.ids("123☃").is_empty());
        assert!(v.synth(&[], 1.0, DEFAULT_SEED).is_err());
        assert!(v.synth(&[1, 99, 2], 1.0, DEFAULT_SEED).is_err());
    }

    /// Prints loqui's phonemes and our ids for the parity script.
    /// `cargo test --release sano_heart -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn print_ids() {
        use loqui_g2p::{Dialect, G2p, OovFallback};
        let g2p = G2p::new(Dialect::American, OovFallback::Neural).unwrap();
        let v = HeartNano::load(&voice_dir()).unwrap();
        for s in ["Good evening, initiate.", "The vigil begins: twenty five minutes.", "Read the page, then answer my question."] {
            let p = g2p.phonemize(s);
            println!("PH\t{p}\nIDS\t{:?}", v.ids(&p));
        }
    }

    /// Parity with the Python package: reads `<SANO_CHECK_DIR>/heart/heart-<i>.ids`
    /// (ids, one line) and `heart-<i>.f32` (its synthesize_ids audio).
    #[test]
    #[ignore]
    fn matches_the_python_reference() {
        let Ok(refs) = std::env::var("SANO_CHECK_DIR") else {
            eprintln!("SANO_CHECK_DIR not set: skipped");
            return;
        };
        let refs = std::path::PathBuf::from(refs).join("heart");
        let v = HeartNano::load(&voice_dir()).unwrap();
        for i in 0.. {
            let Ok(ids) = std::fs::read_to_string(refs.join(format!("heart-{i}.ids"))) else { break };
            let ids: Vec<i64> = ids.split_whitespace().map(|s| s.parse().unwrap()).collect();
            let want: Vec<f32> = std::fs::read(refs.join(format!("heart-{i}.f32")))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let t = std::time::Instant::now();
            let got = v.synth(&ids, 1.0, DEFAULT_SEED).unwrap();
            let secs = t.elapsed().as_secs_f64();
            assert_eq!(got.len(), want.len(), "sentence {i}: length");
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>();
            let corr = dot(&got, &want) / (dot(&got, &got) * dot(&want, &want)).sqrt();
            let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let audio = got.len() as f64 / f64::from(HeartNano::SAMPLE_RATE);
            println!("sentence {i}: corr {corr:.9}, max |diff| {max:.2e}, {audio:.2} s audio in {:.1} ms (RTF {:.4})", secs * 1e3, secs / audio);
            assert!(corr > 0.999, "sentence {i}: correlation {corr}");
        }
    }
}
