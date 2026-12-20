//! Compute kernels.
//!
//! Deliberately plain: correct, readable, and measured. Every operation here is
//! a target for replacement once profiling says which one dominates. Weights
//! arrive as raw GGUF bytes and are converted to `f32` into a scratch buffer
//! that stays hot in CPU cache, one tensor at a time.

/// Expand little-endian BF16 bytes into `f32`.
pub fn bf16_to_f32(src: &[u8], dst: &mut [f32]) {
    let n = dst.len().min(src.len() / 2);
    for i in 0..n {
        let bits = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        dst[i] = f32::from_bits((bits as u32) << 16);
    }
}

/// Expand F16 bytes into `f32`.
pub fn f16_to_f32(src: &[u8], dst: &mut [f32]) {
    let n = dst.len().min(src.len() / 2);
    for i in 0..n {
        let b = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        dst[i] = f16_to_f32_one(b);
    }
}

pub fn f16_to_f32_one(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal: renormalise into a normal f32. `e` counts the
            // shifts, ending at -k after k shifts, so the biased exponent
            // is 113 - k: mant * 2^-24 exactly.
            let mut m = mant;
            let mut e = 0i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            let mant32 = (m & 0x3ff) << 13;
            let exp32 = ((127 - 15 + e) as u32 + 1) & 0xff;
            (sign << 31) | (exp32 << 23) | mant32
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Decode a GGUF tensor payload into `f32` according to its stored type.
pub fn decode(src: &[u8], dtype: crate::gguf::TensorType, dst: &mut [f32]) {
    use crate::gguf::TensorType as T;
    match dtype {
        T::F32 => {
            let n = dst.len().min(src.len() / 4);
            for i in 0..n {
                dst[i] = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        T::F16 => f16_to_f32(src, dst),
        T::BF16 => bf16_to_f32(src, dst),
        T::Q4K => dequant_q4_k(src, dst),
        T::Q5K => dequant_q5_k(src, dst),
        T::Q6K => dequant_q6_k(src, dst),
        T::Q8_0 => dequant_q8_0(src, dst),
        // Quantised types are rejected at load time for now; see README roadmap.
        other => panic!("decode: {other:?} not yet supported"),
    }
}

/// Decode Q8_0 blocks (34 bytes per 32 elements: f16 scale + 32 i8 quants)
/// into f32, llama.cpp reference layout. `dst.len()` must be a multiple
/// of 32 and `src` must hold that many whole blocks.
pub fn dequant_q8_0(src: &[u8], dst: &mut [f32]) {
    let n_blocks = dst.len() / 32;
    for b in 0..n_blocks {
        let blk = &src[b * 34..b * 34 + 34];
        let d = f16_to_f32_one(u16::from_le_bytes([blk[0], blk[1]]));
        for (i, v) in dst[b * 32..(b + 1) * 32].iter_mut().enumerate() {
            *v = blk[2 + i] as i8 as f32 * d;
        }
    }
}

/// The 6-bit scale/min unpacking of Q4_K and Q5_K, verbatim from the
/// llama.cpp reference: eight 32-element sub-blocks share twelve packed
/// scale bytes.
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Decode Q4_K blocks (144 bytes per 256 elements: f16 super-scales,
/// 12 packed 6-bit scale/min bytes, 128 bytes of 4-bit quants) into f32,
/// llama.cpp reference layout. `dst.len()` must be a multiple of 256.
pub fn dequant_q4_k(src: &[u8], dst: &mut [f32]) {
    let n_blocks = dst.len() / 256;
    for b in 0..n_blocks {
        let blk = &src[b * 144..b * 144 + 144];
        let d = f16_to_f32_one(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let min = f16_to_f32_one(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        for (step, y) in dst[b * 256..(b + 1) * 256].chunks_exact_mut(64).enumerate() {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f64;
            let m1 = min * m as f64;
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc as f64;
            let m2 = min * m as f64;
            let q = &qs[32 * step..32 * step + 32];
            for (l, v) in y[..32].iter_mut().enumerate() {
                *v = (d1 * (q[l] & 0xF) as f64 - m1) as f32;
            }
            for (l, v) in y[32..].iter_mut().enumerate() {
                *v = (d2 * (q[l] >> 4) as f64 - m2) as f32;
            }
            is += 2;
        }
    }
}

/// Decode Q6_K blocks (210 bytes per 256 elements: 128 lower-nibble bytes,
/// 64 upper-bit bytes, 16 i8 scales, one f16 super-scale) into f32,
/// llama.cpp reference layout. `dst.len()` must be a multiple of 256.
pub fn dequant_q6_k(src: &[u8], dst: &mut [f32]) {
    let n_blocks = dst.len() / 256;
    for b in 0..n_blocks {
        let blk = &src[b * 210..b * 210 + 210];
        let d = f16_to_f32_one(u16::from_le_bytes([blk[208], blk[209]])) as f64;
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let mut y = &mut dst[b * 256..(b + 1) * 256];
        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        let mut sc_off = 0usize;
        for _ in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0xF) | (((qh[qh_off + l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 =
                    ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32
                    - 32;
                y[l] = (d * sc[sc_off + is] as i8 as f64 * q1 as f64) as f32;
                y[l + 32] = (d * sc[sc_off + is + 2] as i8 as f64 * q2 as f64) as f32;
                y[l + 64] = (d * sc[sc_off + is + 4] as i8 as f64 * q3 as f64) as f32;
                y[l + 96] = (d * sc[sc_off + is + 6] as i8 as f64 * q4 as f64) as f32;
            }
            y = &mut y[128..];
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
}

/// Decode Q5_K blocks (176 bytes per 256 elements: f16 super-scales,
/// 12 packed 6-bit scale/min bytes, 32 bytes of high bits, 128 bytes of
/// 4-bit quants) into f32, llama.cpp reference layout. `dst.len()` must be
/// a multiple of 256.
pub fn dequant_q5_k(src: &[u8], dst: &mut [f32]) {
    let n_blocks = dst.len() / 256;
    for b in 0..n_blocks {
        let blk = &src[b * 176..b * 176 + 176];
        let d = f16_to_f32_one(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let min = f16_to_f32_one(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut is = 0usize;
        for (step, y) in dst[b * 256..(b + 1) * 256].chunks_exact_mut(64).enumerate() {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f64;
            let m1 = min * m as f64;
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc as f64;
            let m2 = min * m as f64;
            let u1 = 1u8 << (2 * step);
            let u2 = 2u8 << (2 * step);
            let q = &qs[32 * step..32 * step + 32];
            for (l, v) in y[..32].iter_mut().enumerate() {
                *v = (d1 * ((q[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f64 - m1) as f32;
            }
            for (l, v) in y[32..].iter_mut().enumerate() {
                *v = (d2 * ((q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f64 - m2) as f32;
            }
            is += 2;
        }
    }
}

/// Matvec against weights stored as little-endian BF16, without materialising
/// them as `f32`.
///
/// Decoding a whole matrix first costs four times its size in scratch memory
/// and a full extra pass over the data. On a 15360x3840 tensor that is 236 MB
/// of temporary allocation per layer, forty-eight times per token. Fusing the
/// conversion into the multiply keeps the working set to the row being read.
/// Threaded variant. Rows are independent, so this scales linearly with
/// cores — the single largest compute win available without a GPU.
pub fn matvec_bf16_mt(w: &[u8], x: &[f32], out: &mut [f32], n_in: usize, threads: usize) {
    let threads = threads.max(1);
    if threads == 1 || out.len() < 64 {
        for (j, o) in out.iter_mut().enumerate() {
            let base = j * n_in * 2;
            if base + n_in * 2 > w.len() {
                break;
            }
            *o = dot_bf16(&w[base..base + n_in * 2], x);
        }
        return;
    }

    let rows = out.len();
    let per = rows.div_ceil(threads);
    let row_bytes = n_in * 2;

    std::thread::scope(|scope| {
        for (t, slot) in out.chunks_mut(per).enumerate() {
            let start_row = t * per;
            let w = &w[start_row * row_bytes..];
            scope.spawn(move || {
                for (j, o) in slot.iter_mut().enumerate() {
                    let base = j * row_bytes;
                    if base + row_bytes > w.len() {
                        break;
                    }
                    *o = dot_bf16(&w[base..base + row_bytes], x);
                }
            });
        }
    });
}

/// Dot product of a BF16 row with an `f32` vector, converted on the fly.
#[inline]
pub fn dot_bf16(a: &[u8], b: &[f32]) -> f32 {
    let n = (a.len() / 2).min(b.len());
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        let byte = base * 2;
        for k in 0..8 {
            let bits = u16::from_le_bytes([a[byte + k * 2], a[byte + k * 2 + 1]]);
            acc[k] += f32::from_bits((bits as u32) << 16) * b[base + k];
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for i in chunks * 8..n {
        let bits = u16::from_le_bytes([a[i * 2], a[i * 2 + 1]]);
        sum += f32::from_bits((bits as u32) << 16) * b[i];
    }
    sum
}

/// Dot product, chunked so the accumulation vectorises.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        for k in 0..8 {
            acc[k] += a[base + k] * b[base + k];
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for i in chunks * 8..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Root-mean-square normalisation in place, then scale by `w`.
pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0f32;
    for v in x.iter() {
        ss += v * v;
    }
    let scale = 1.0 / (ss / n as f32 + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w.iter()) {
        *v *= scale * g;
    }
}

/// Rotate half of each head's dimensions by its position angle (NeoX-style
/// half-split pairing, as Qwen GGUFs store their Q/K rows).
pub fn rope(head: &mut [f32], pos: usize, n_rot: usize, freq_base: f32) {
    let n_rot = n_rot.min(head.len());
    let half = n_rot / 2;
    for i in 0..half {
        let theta = (pos as f32) * (freq_base.powf(-(2.0 * i as f32) / n_rot as f32));
        let (s, c) = theta.sin_cos();
        let a = head[i];
        let b = head[i + half];
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

/// Rotate each head's dimensions by its position angle using interleaved
/// pairs (x[2i], x[2i+1]). Llama-arch GGUFs ship Q/K rows permuted into this
/// order: llama.cpp applies GGML_ROPE_TYPE_NORMAL to them, and HF's
/// rotate_half on the unpermuted rows is equivalent only after the
/// converter's q/k row shuffle. Verified against llama.cpp per-position
/// logits on Llama-3.2-1B (exact to 4 decimals) and against an independent
/// fp32 Python reference.
pub fn rope_interleaved(head: &mut [f32], pos: usize, n_rot: usize, freq_base: f32) {
    let n_rot = n_rot.min(head.len());
    let half = n_rot / 2;
    for i in 0..half {
        let theta = (pos as f32) * (freq_base.powf(-(2.0 * i as f32) / n_rot as f32));
        let (s, c) = theta.sin_cos();
        let a = head[2 * i];
        let b = head[2 * i + 1];
        head[2 * i] = a * c - b * s;
        head[2 * i + 1] = a * s + b * c;
    }
}

/// In-place softmax with temperature. Returns the index of the maximum.
pub fn softmax(x: &mut [f32], temperature: f32) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, v) in x.iter().enumerate() {
        let s = *v / temperature;
        if s > best_v {
            best_v = s;
            best = i;
        }
    }
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v / temperature - best_v).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
    best
}

/// Gaussian error linear unit, tanh approximation.
#[inline]
pub fn gelu(x: f32) -> f32 {
    const K: f32 = 0.797_884_56; // sqrt(2/pi)
    0.5 * x * (1.0 + (K * (x + 0.044_715 * x * x * x)).tanh())
}

/// Softcap logits into `[-cap, cap]`.
#[inline]
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_exact_values() {
        // 1.0 and -2.5 are exactly representable in bf16.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(0x3f80u16).to_le_bytes());
        bytes.extend_from_slice(&(0xc020u16).to_le_bytes());
        let mut out = [0f32; 2];
        bf16_to_f32(&bytes, &mut out);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -2.5);
    }

    #[test]
    fn f16_values() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(0x3c00u16).to_le_bytes()); // 1.0
        bytes.extend_from_slice(&(0x4000u16).to_le_bytes()); // 2.0
        let mut out = [0f32; 2];
        f16_to_f32(&bytes, &mut out);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], 2.0);
    }

    #[test]
    fn f16_subnormals_are_exact() {
        // Subnormal f16 = mant * 2^-24. These appear as quant block scales
        // in real GGUF files; a wrong exponent here halves every weight.
        assert_eq!(f16_to_f32_one(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32_one(0x0101), 257.0 * 2f32.powi(-24));
        assert_eq!(f16_to_f32_one(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_to_f32_one(0x8001), -2f32.powi(-24));
        assert_eq!(f16_to_f32_one(0x0000), 0.0);
    }

    #[test]
    fn dot_matches_naive() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 + i as f32 * 0.25).collect();
        let naive: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-3);
    }

    #[test]
    fn bf16_matvec_matches_decoded_matvec() {
        // 2 rows of 3 inputs, in bf16.
        let vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut bytes = Vec::new();
        for v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let x = [1.0f32, 1.0, 1.0];

        let mut fused = [0f32; 2];
        matvec_bf16_mt(&bytes, &x, &mut fused, 3, 1);
        assert_eq!(fused[0], 6.0);
        assert_eq!(fused[1], 15.0);

        let mut decoded = [0f32; 2];
        for (j, o) in decoded.iter_mut().enumerate() {
            *o = dot(&vals[j * 3..j * 3 + 3], &x);
        }
        assert_eq!(fused, decoded);
    }

    #[test]
    fn bf16_dot_matches_decoded_dot() {
        let vals: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let mut bytes = Vec::new();
        for v in &vals {
            bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let b: Vec<f32> = (0..37).map(|i| 1.0 + i as f32 * 0.25).collect();
        let mut decoded_vals = vec![0f32; vals.len()];
        bf16_to_f32(&bytes, &mut decoded_vals);
        let expected = dot(&decoded_vals, &b);
        let got = dot_bf16(&bytes, &b);
        assert!((got - expected).abs() < 1e-3);
    }

    #[test]
    fn rms_norm_normalises() {
        let mut x = [3.0f32, 4.0];
        let w = [1.0, 1.0];
        rms_norm(&mut x, &w, 0.0);
        // rms of [3,4] is sqrt(12.5); scaled values are 3/rms, 4/rms.
        let rms = (12.5f32).sqrt();
        assert!((x[0] - 3.0 / rms).abs() < 1e-5);
        assert!((x[1] - 4.0 / rms).abs() < 1e-5);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0f32, 2.0, 3.0];
        let best = softmax(&mut x, 1.0);
        assert_eq!(best, 2);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
        assert!(x[2] > x[1] && x[1] > x[0]);
    }

    #[test]
    fn rope_preserves_norm() {
        let mut h = [1.0f32, 2.0, 3.0, 4.0];
        let before: f32 = h.iter().map(|v| v * v).sum();
        rope(&mut h, 7, 4, 10000.0);
        let after: f32 = h.iter().map(|v| v * v).sum();
        assert!((before - after).abs() < 1e-3);
    }

    #[test]
    fn rope_at_zero_is_identity() {
        let mut h = [1.0f32, 2.0, 3.0, 4.0];
        rope(&mut h, 0, 4, 10000.0);
        assert!((h[0] - 1.0).abs() < 1e-6);
        assert!((h[3] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn rope_interleaved_pairs_adjacent_elements() {
        let mut h = [1.0f32, 0.0, 0.0, 2.0];
        rope_interleaved(&mut h, 1, 4, 10000.0);
        let theta = 10000.0f32.powf(-0.0);
        let (s, c) = theta.sin_cos();
        assert!((h[0] - c).abs() < 1e-5);
        assert!((h[1] - s).abs() < 1e-5);
        let theta2 = 10000.0f32.powf(-0.5);
        let (s2, c2) = theta2.sin_cos();
        assert!((h[2] - (-2.0 * s2)).abs() < 1e-5);
        assert!((h[3] - 2.0 * c2).abs() < 1e-5);
    }

    #[test]
    fn softcap_bounds() {
        assert!(softcap(1000.0, 30.0) <= 30.0);
        assert!(softcap(-1000.0, 30.0) >= -30.0);
        assert!((softcap(0.0, 30.0)).abs() < 1e-6);
    }

    /// Quantize `values` into Q8_0 blocks the way a writer would: per 32
    /// elements, d = max|v|/127 as f16, then round(v/d) as i8.
    fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for blk in values.chunks(32) {
            let d = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            bytes.extend_from_slice(&f16_bits(d).to_le_bytes());
            for v in blk {
                let q = (v / d).round().clamp(-127.0, 127.0) as i8;
                bytes.push(q as u8);
            }
        }
        bytes
    }

    fn f16_bits(v: f32) -> u16 {
        // Minimal f32 -> f16 for normal-range test values (no subnormals).
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x007F_FFFF;
        if exp >= 0x1F {
            return sign | 0x7C00;
        }
        if exp <= 0 {
            return sign;
        }
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }

    #[test]
    fn q8_0_roundtrip() {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.25).collect();
        let bytes = quantize_q8_0(&values);
        let mut out = vec![0f32; values.len()];
        dequant_q8_0(&bytes, &mut out);
        for (a, b) in out.iter().zip(values.iter()) {
            assert!(
                (a - b).abs() < 0.05 + 0.005 * b.abs(),
                "{a} vs {b}"
            );
        }
    }

    #[test]
    fn q6_k_block_layout() {
        // One block, d = 1.0, integer scales: the decoded value is exactly
        // scale * quant, so any byte-ordering mistake shows up as a wrong
        // value, not rounding noise.
        let d: f32 = 1.0;
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        let mut sc = [0i8; 16];
        let mut expected = vec![0f32; 256];
        // Distinct quants per nibble slot, distinct scales per sub-block.
        for l in 0..32usize {
            let is = l / 16;
            let q1 = ((l % 31) as i32) - 32;
            let q2 = ((l % 23) as i32) - 32;
            let q3 = ((l % 17) as i32) - 32;
            let q4 = ((l % 13) as i32) - 32;
            // The stored 6-bit value is q + 32, split low nibble into ql and
            // the top 2 bits into qh.
            let (e1, e2, e3, e4) = (
                (q1 + 32) as u8,
                (q2 + 32) as u8,
                (q3 + 32) as u8,
                (q4 + 32) as u8,
            );
            ql[l] = (e1 & 0xF) | ((e3 & 0xF) << 4);
            ql[l + 32] = (e2 & 0xF) | ((e4 & 0xF) << 4);
            qh[l] = ((e1 >> 4) & 3) | (((e2 >> 4) & 3) << 2)
                | (((e3 >> 4) & 3) << 4) | (((e4 >> 4) & 3) << 6);
            let s = |k: usize| k as i8 * 3 + 1;
            sc[is] = s(is);
            sc[is + 2] = s(is + 2);
            sc[is + 4] = s(is + 4);
            sc[is + 6] = s(is + 6);
            let e = |q: i32, k: usize| d * s(k) as f32 * q as f32;
            expected[l] = e(q1, is);
            expected[l + 32] = e(q2, is + 2);
            expected[l + 64] = e(q3, is + 4);
            expected[l + 96] = e(q4, is + 6);
            // Second half of the block: sc[8..16], ql[64..128], qh[32..64].
            let is2 = 8 + l / 16;
            let r1 = ((l % 29) as i32) - 32;
            let r2 = ((l % 19) as i32) - 32;
            let r3 = ((l % 11) as i32) - 32;
            let r4 = ((l % 7) as i32) - 32;
            let (f1, f2, f3, f4) = (
                (r1 + 32) as u8,
                (r2 + 32) as u8,
                (r3 + 32) as u8,
                (r4 + 32) as u8,
            );
            ql[l + 64] = (f1 & 0xF) | ((f3 & 0xF) << 4);
            ql[l + 96] = (f2 & 0xF) | ((f4 & 0xF) << 4);
            qh[l + 32] = ((f1 >> 4) & 3) | (((f2 >> 4) & 3) << 2)
                | (((f3 >> 4) & 3) << 4) | (((f4 >> 4) & 3) << 6);
            sc[is2] = s(is2);
            sc[is2 + 2] = s(is2 + 2);
            sc[is2 + 4] = s(is2 + 4);
            sc[is2 + 6] = s(is2 + 6);
            expected[128 + l] = e(r1, is2);
            expected[160 + l] = e(r2, is2 + 2);
            expected[192 + l] = e(r3, is2 + 4);
            expected[224 + l] = e(r4, is2 + 6);
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&ql);
        bytes.extend_from_slice(&qh);
        bytes.extend_from_slice(&sc.iter().map(|s| *s as u8).collect::<Vec<u8>>());
        bytes.extend_from_slice(&f16_bits(d).to_le_bytes());
        assert_eq!(bytes.len(), 210);
        let mut out = vec![0f32; 256];
        dequant_q6_k(&bytes, &mut out);
        assert_eq!(out, expected);
    }

    #[test]
    fn q5_k_block_layout() {
        // Same construction as q4_k_block_layout, plus the high bit plane:
        // d = 1.0, every min = 0, qh gates +16 per element.
        let d: f32 = 1.0;
        let sc: [u8; 8] = [1, 5, 9, 13, 17, 21, 25, 29];
        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = sc[j] & 63 | ((sc[j + 4] >> 4) << 6);
            scales[j + 4] = 0;
            scales[j + 8] = sc[j + 4] & 0xF;
        }
        let mut qs = [0u8; 128];
        let mut qh = [0u8; 32];
        let mut expected = vec![0f32; 256];
        for step in 0..4usize {
            let u1 = 1u8 << (2 * step);
            let u2 = 2u8 << (2 * step);
            for l in 0..32usize {
                let lo = 1 + ((l * 7 + step) % 14) as u8;
                let hi = 2 + ((l * 5 + step) % 13) as u8;
                let b1 = if (l * 3 + step) % 5 == 0 { u1 } else { 0 };
                let b2 = if (l * 11 + step) % 7 == 0 { u2 } else { 0 };
                qh[l] |= b1 | b2;
                qs[32 * step + l] = (lo & 0xF) | ((hi & 0xF) << 4);
                let v1 = lo + if b1 != 0 { 16 } else { 0 };
                let v2 = hi + if b2 != 0 { 16 } else { 0 };
                expected[64 * step + l] = d * sc[2 * step] as f32 * v1 as f32;
                expected[64 * step + 32 + l] = d * sc[2 * step + 1] as f32 * v2 as f32;
            }
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16_bits(d).to_le_bytes());
        bytes.extend_from_slice(&f16_bits(0.0).to_le_bytes());
        bytes.extend_from_slice(&scales);
        bytes.extend_from_slice(&qh);
        bytes.extend_from_slice(&qs);
        assert_eq!(bytes.len(), 176);
        let mut out = vec![0f32; 256];
        dequant_q5_k(&bytes, &mut out);
        assert_eq!(out, expected);
    }

    #[test]
    fn q4_k_block_layout() {
        // d = 1.0, every min = 0: decoded values are scale * nibble exactly.
        // Scale byte packing (inverse of get_scale_min_k4, with min = 0):
        // q[0..4] = sc[0..4] | sc[4..8] high 2 bits << 6
        // q[4..8] = 0 (mins)
        // q[8..12] low nibble = sc[4..8] low 4 bits
        let d: f32 = 1.0;
        let sc: [u8; 8] = [1, 5, 9, 13, 17, 21, 25, 29];
        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = sc[j] & 63 | ((sc[j + 4] >> 4) << 6);
            scales[j + 4] = 0;
            scales[j + 8] = sc[j + 4] & 0xF;
        }
        let mut qs = [0u8; 128];
        let mut expected = vec![0f32; 256];
        for step in 0..4usize {
            for l in 0..32usize {
                let lo = 1 + ((l * 7 + step) % 14) as u8;
                let hi = 2 + ((l * 5 + step) % 13) as u8;
                qs[32 * step + l] = (lo & 0xF) | ((hi & 0xF) << 4);
                expected[64 * step + l] = d * sc[2 * step] as f32 * lo as f32;
                expected[64 * step + 32 + l] = d * sc[2 * step + 1] as f32 * hi as f32;
            }
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16_bits(d).to_le_bytes());
        bytes.extend_from_slice(&f16_bits(0.0).to_le_bytes());
        bytes.extend_from_slice(&scales);
        bytes.extend_from_slice(&qs);
        assert_eq!(bytes.len(), 144);
        let mut out = vec![0f32; 256];
        dequant_q4_k(&bytes, &mut out);
        assert_eq!(out, expected);
    }

    #[test]
    fn q4_k_with_min_offsets() {
        // Non-zero mins: decoded = d * scale * q - min * m, with the min
        // scales packed through the same six-bit layout.
        let d: f32 = 2.0;
        let sc = [3u8, 6, 11, 14, 19, 22, 27, 30];
        let mn = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = sc[j] & 63 | ((sc[j + 4] >> 4) << 6);
            scales[j + 4] = mn[j] & 63 | ((mn[j + 4] >> 4) << 6);
            scales[j + 8] = (sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4);
        }
        let mut qs = [0u8; 128];
        let mut expected = vec![0f32; 256];
        for step in 0..4usize {
            for l in 0..32usize {
                let lo = (l % 15) as u8 + 1;
                let hi = ((l + 3) % 15) as u8 + 1;
                qs[32 * step + l] = (lo & 0xF) | ((hi & 0xF) << 4);
                expected[64 * step + l] = (d as f64 * sc[2 * step] as f64 * lo as f64
                    - d as f64 * mn[2 * step] as f64)
                    as f32;
                expected[64 * step + 32 + l] = (d as f64 * sc[2 * step + 1] as f64 * hi as f64
                    - d as f64 * mn[2 * step + 1] as f64)
                    as f32;
            }
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16_bits(d).to_le_bytes());
        bytes.extend_from_slice(&f16_bits(d).to_le_bytes());
        bytes.extend_from_slice(&scales);
        bytes.extend_from_slice(&qs);
        let mut out = vec![0f32; 256];
        dequant_q4_k(&bytes, &mut out);
        assert_eq!(out, expected);
    }
}
