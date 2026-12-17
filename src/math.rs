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

fn f16_to_f32_one(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal: renormalise into a normal f32.
            let mut m = mant;
            let mut e = -1i32;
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
        // Quantised types are rejected at load time for now; see README roadmap.
        other => panic!("decode: {other:?} not yet supported"),
    }
}

/// Matvec against weights stored as little-endian BF16, without materialising
/// them as `f32`.
///
/// Decoding a whole matrix first costs four times its size in scratch memory
/// and a full extra pass over the data. On a 15360x3840 tensor that is 236 MB
/// of temporary allocation per layer, forty-eight times per token. Fusing the
/// conversion into the multiply keeps the working set to the row being read.
pub fn matvec_bf16(w: &[u8], x: &[f32], out: &mut [f32], n_in: usize) {
    matvec_bf16_mt(w, x, out, n_in, 1)
}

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

/// `out[j] = sum_i w[j * n_in + i] * x[i]` for every output row `j`.
///
/// `w` is row-major with `n_in` contiguous values per row, matching the GGUF
/// layout where `dims[0]` is the input width.
pub fn matvec(w: &[f32], x: &[f32], out: &mut [f32], n_in: usize) {
    for (j, o) in out.iter_mut().enumerate() {
        let row = &w[j * n_in..j * n_in + n_in];
        *o = dot(row, x);
    }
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

/// Rotate half of each head's dimensions by its position angle.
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
        matvec_bf16(&bytes, &x, &mut fused, 3);
        assert_eq!(fused[0], 6.0);
        assert_eq!(fused[1], 15.0);

        let mut decoded = [0f32; 2];
        matvec(&vals, &x, &mut decoded, 3);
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
    fn matvec_shape() {
        // 2 rows of 3 inputs.
        let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = [1.0, 1.0, 1.0];
        let mut out = [0f32; 2];
        matvec(&w, &x, &mut out, 3);
        assert_eq!(out[0], 6.0);
        assert_eq!(out[1], 15.0);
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
    fn softcap_bounds() {
        assert!(softcap(1000.0, 30.0) <= 30.0);
        assert!(softcap(-1000.0, 30.0) >= -30.0);
        assert!((softcap(0.0, 30.0)).abs() < 1e-6);
    }
}
