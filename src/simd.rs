//! Vectorized row dot products against packed weights.
//!
//! The scalar endpoint decodes a weight row to `f32` and multiplies one
//! element at a time. These routines fold the unpacking into the multiply:
//! each AVX2 dot walks the packed blocks, widens the quants in registers,
//! and accumulates with FMA, so the weights never exist as a materialized
//! `f32` row. Every routine has a scalar reference it is tested against,
//! and the executor falls back to that reference when the CPU lacks AVX2
//! and FMA.

use crate::math;
use crate::planner::DType;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Whether the AVX2 paths may run on this machine. Checked once.
pub fn available() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// Sums of the input vector over fixed sub-blocks, precomputed once per
/// matvec: the min-terms of Q4_K and Q5_K need `Σx` over the same
/// 32-element windows for every row.
pub struct PreSums {
    sum32: Vec<f32>,
}

impl PreSums {
    pub fn new(x: &[f32]) -> Self {
        let sum32 = x.chunks(32).map(|c| c.iter().sum()).collect();
        Self { sum32 }
    }
}

/// Dot one packed row against `x`, dispatching on the stored dtype.
/// `x` holds exactly the row's column values.
pub fn dot(dtype: DType, row: &[u8], x: &[f32], pre: &PreSums) -> f32 {
    if available() {
        unsafe {
            match dtype {
                DType::F32 => return dot_f32_avx2(row, x),
                DType::Q8_0 => return dot_q8_0_avx2(row, x),
                DType::Q4K => return dot_q4_k_avx2(row, x, pre),
                DType::Q5K => return dot_q5_k_avx2(row, x, pre),
                DType::Q6K => return dot_q6_k_avx2(row, x),
                DType::F16 | DType::Bf16 | DType::U8 => {}
            }
        }
    }
    dot_scalar(dtype, row, x)
}

fn dot_scalar(dtype: DType, row: &[u8], x: &[f32]) -> f32 {
    match dtype {
        DType::F32 => row
            .chunks_exact(4)
            .zip(x.iter())
            .map(|(c, xi)| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * xi)
            .sum(),
        DType::F16 => dot_decoded(row, x, math::f16_to_f32),
        DType::Bf16 => dot_decoded(row, x, math::bf16_to_f32),
        DType::U8 => row.iter().zip(x.iter()).map(|(b, xi)| *b as f32 * xi).sum(),
        DType::Q8_0 => {
            let mut v = vec![0f32; row.len() / 34 * 32];
            math::dequant_q8_0(row, &mut v);
            v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum()
        }
        DType::Q4K => {
            let mut v = vec![0f32; row.len() / 144 * 256];
            math::dequant_q4_k(row, &mut v);
            v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum()
        }
        DType::Q5K => {
            let mut v = vec![0f32; row.len() / 176 * 256];
            math::dequant_q5_k(row, &mut v);
            v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum()
        }
        DType::Q6K => {
            let mut v = vec![0f32; row.len() / 210 * 256];
            math::dequant_q6_k(row, &mut v);
            v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum()
        }
    }
}

fn dot_decoded(row: &[u8], x: &[f32], decode: fn(&[u8], &mut [f32])) -> f32 {
    let n = row.len() / 2;
    let mut v = vec![0f32; n];
    decode(row, &mut v[..n]);
    v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum()
}

// --- AVX2 ------------------------------------------------------------------

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    _mm_cvtss_f32(s)
}

/// Widen the low or high nibble of 8 bytes into 8 f32 lanes.
#[target_feature(enable = "avx2,fma")]
unsafe fn widen_nibbles(bytes: __m128i, high: bool) -> __m256 {
    let b = if high {
        _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f))
    } else {
        _mm_and_si128(bytes, _mm_set1_epi8(0x0f))
    };
    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let rp = row.as_ptr() as *const f32;
    let xp = x.as_ptr();
    let lanes = x.len() / 8;
    for k in 0..lanes {
        let w = _mm256_loadu_ps(rp.add(k * 8));
        let xv = _mm256_loadu_ps(xp.add(k * 8));
        acc = _mm256_fmadd_ps(w, xv, acc);
    }
    let mut total = hsum(acc);
    for k in lanes * 8..x.len() {
        let w = f32::from_le_bytes(row[k * 4..k * 4 + 4].try_into().unwrap());
        total += w * x[k];
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_avx2(row: &[u8], x: &[f32]) -> f32 {
    let nb = row.len() / 34;
    let xp = x.as_ptr();
    let mut total = 0f32;
    for b in 0..nb {
        let base = b * 34;
        let d = math::f16_to_f32_one(u16::from_le_bytes([row[base], row[base + 1]]));
        let mut acc = _mm256_setzero_ps();
        for k in 0..4 {
            let q = _mm_loadl_epi64(row.as_ptr().add(base + 2 + k * 8) as *const __m128i);
            let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            let xv = _mm256_loadu_ps(xp.add(b * 32 + k * 8));
            acc = _mm256_fmadd_ps(w, xv, acc);
        }
        total += hsum(acc) * d;
    }
    total
}

/// One 32-element sub-block of a Q4_K/Q5_K block: the quants come from the
/// 32 bytes at `qs` (low nibbles when `high` is false, high otherwise), the
/// optional 5th bit from `qh[l] & bit`, FMA'd against 32 elements of `x`.
/// Returns `Σ q·x` over the sub-block.
#[target_feature(enable = "avx2,fma")]
unsafe fn k_sub_dot(qs: *const u8, high: bool, qh: *const u8, bit: u8, xp: *const f32) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for half in 0..4 {
        let bytes = _mm_loadl_epi64(qs.add(half * 8) as *const __m128i);
        let mut w = widen_nibbles(bytes, high);
        if !qh.is_null() {
            let qhb = _mm_loadl_epi64(qh.add(half * 8) as *const __m128i);
            let sel = _mm256_cvtepu8_epi32(_mm_and_si128(qhb, _mm_set1_epi8(bit as i8)));
            let gate = _mm256_castsi256_ps(_mm256_cmpgt_epi32(sel, _mm256_setzero_si256()));
            let add16 = _mm256_and_ps(gate, _mm256_set1_ps(16.0));
            w = _mm256_add_ps(w, add16);
        }
        let xv = _mm256_loadu_ps(xp.add(half * 8));
        acc = _mm256_fmadd_ps(w, xv, acc);
    }
    hsum(acc)
}

/// Common walk over Q4_K/Q5_K rows. Both store four groups of 32 quant
/// bytes per block; sub-block `2j` is the low nibbles of group `j`,
/// sub-block `2j+1` the high nibbles. Q5_K adds one gated high bit per
/// element. The value of element i is `d·sc·q − dmin·m`, so the dot is
/// `d·sc·Σq·x − dmin·m·Σx` per sub-block.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_k_quants(
    row: &[u8],
    x: &[f32],
    pre: &PreSums,
    bb: usize,
    qh_offset: usize,
    qs_offset: usize,
    five_bit: bool,
) -> f32 {
    let nb = row.len() / bb;
    let xp = x.as_ptr();
    let mut total = 0f64;
    for b in 0..nb {
        let blk = &row[b * bb..b * bb + bb];
        let d = math::f16_to_f32_one(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let min = math::f16_to_f32_one(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let scales = &blk[4..16];
        let qh = blk.as_ptr().add(qh_offset);
        let qs = blk.as_ptr().add(qs_offset);
        for j in 0..4usize {
            let (sc0, m0) = math::get_scale_min_k4(2 * j, scales);
            let (sc1, m1) = math::get_scale_min_k4(2 * j + 1, scales);
            let (qh_ptr, bit_lo, bit_hi) = if five_bit {
                (qh, 1u8 << (2 * j), 2u8 << (2 * j))
            } else {
                (std::ptr::null(), 0u8, 0u8)
            };
            let sub_lo = k_sub_dot(
                qs.add(32 * j),
                false,
                qh_ptr,
                bit_lo,
                xp.add(b * 256 + 64 * j),
            );
            let sub_hi = k_sub_dot(
                qs.add(32 * j),
                true,
                qh_ptr,
                bit_hi,
                xp.add(b * 256 + 64 * j + 32),
            );
            total += d * sc0 as f64 * sub_lo as f64
                - min * m0 as f64 * pre.sum32[b * 8 + 2 * j] as f64;
            total += d * sc1 as f64 * sub_hi as f64
                - min * m1 as f64 * pre.sum32[b * 8 + 2 * j + 1] as f64;
        }
    }
    total as f32
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_avx2(row: &[u8], x: &[f32], pre: &PreSums) -> f32 {
    dot_k_quants(row, x, pre, 144, 0, 16, false)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_k_avx2(row: &[u8], x: &[f32], pre: &PreSums) -> f32 {
    dot_k_quants(row, x, pre, 176, 16, 48, true)
}

/// One 16-element sub-block of a Q6_K block: 16 six-bit quants (low or high
/// ql nibbles plus a 2-bit qh field, minus 32) FMA'd against `x`. Returns
/// `Σ (q6−32)·x` over the sub-block.
#[target_feature(enable = "avx2,fma")]
unsafe fn q6_sub_dot(ql: *const u8, qh: *const u8, k: usize, high_nibble: bool, xp: *const f32) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let shift = _mm256_set1_epi32((2 * k) as i32);
    for half in 0..2 {
        let bytes = _mm_loadl_epi64(ql.add(half * 8) as *const __m128i);
        let nibbles = if high_nibble {
            _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f))
        } else {
            _mm_and_si128(bytes, _mm_set1_epi8(0x0f))
        };
        let nib_i32 = _mm256_cvtepu8_epi32(nibbles);
        let qhb = _mm_loadl_epi64(qh.add(half * 8) as *const __m128i);
        let bits = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_cvtepu8_epi32(qhb), shift),
            _mm256_set1_epi32(3),
        );
        let six_bit = _mm256_add_epi32(
            _mm256_or_si256(nib_i32, _mm256_slli_epi32(bits, 4)),
            _mm256_set1_epi32(-32),
        );
        let w = _mm256_cvtepi32_ps(six_bit);
        let xv = _mm256_loadu_ps(xp.add(half * 8));
        acc = _mm256_fmadd_ps(w, xv, acc);
    }
    hsum(acc)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    let nb = row.len() / 210;
    let xp = x.as_ptr();
    let mut total = 0f64;
    for b in 0..nb {
        let blk = &row[b * 210..b * 210 + 210];
        let d = math::f16_to_f32_one(u16::from_le_bytes([blk[208], blk[209]])) as f64;
        let sc = &blk[192..208];
        let ql = blk.as_ptr();
        let qh = blk.as_ptr().add(128);
        for h in 0..2usize {
            let ql_off = 64 * h;
            let qh_off = 32 * h;
            for k in 0..4usize {
                for is in 0..2usize {
                    // Element e = 128h + 32k + 16is .. +16: ql bytes at
                    // ql_off + 16is + 32(k%2), nibble high when k >= 2,
                    // scale sc[8h + 2k + is].
                    let sub = q6_sub_dot(
                        ql.add(ql_off + 16 * is + 32 * (k % 2)),
                        qh.add(qh_off + 16 * is),
                        k,
                        k >= 2,
                        xp.add(b * 256 + 128 * h + 32 * k + 16 * is),
                    );
                    total += d * sc[8 * h + 2 * k + is] as i8 as f64 * sub as f64;
                }
            }
        }
    }
    total as f32
}

// --- q8_K-activation integer dots -------------------------------------------
//
// The f32-activation kernels above widen quants to f32 and run a horizontal
// sum per 16 elements. These kernels instead quantize the activation vector
// once per matvec to ggml's q8_K layout (one f32 scale per 256-element
// block, int8 values, per-16 sums) and walk the packed weight blocks with
// integer maddubs/madd pipelines, reducing horizontally only once per row.
// This is the same arithmetic llama.cpp's CPU backend performs, so results
// move toward llama.cpp's numerics: dot products carry a ~2^-8 relative
// activation-quantization error instead of being exact in f32.

/// One quantized activation row: ggml's `block_q8_K`, flattened.
pub struct ActQ8K {
    /// `blocks * 256` int8 values; block b's values start at `b * 256`.
    pub qs: Vec<i8>,
    /// One scale per 256-element block.
    pub d: Vec<f32>,
    /// `blocks * 16` sums of 16 consecutive int8 values per block.
    pub bsums: Vec<i16>,
}

/// Quantize a whole activation vector to q8_K. Requires a multiple of 256
/// elements; callers fall back to the f32-activation kernels otherwise.
pub fn quantize_q8_k(x: &[f32]) -> ActQ8K {
    assert!(x.len() % 256 == 0, "q8_K needs a multiple of 256 elements");
    let blocks = x.len() / 256;
    let mut qs = vec![0i8; blocks * 256];
    let mut d = vec![0f32; blocks];
    let mut bsums = vec![0i16; blocks * 16];
    for b in 0..blocks {
        let xb = &x[b * 256..(b + 1) * 256];
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in xb {
            let a = v.abs();
            if a > amax {
                amax = a;
                max = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0f32 / max;
        let q = &mut qs[b * 256..(b + 1) * 256];
        for (qj, &xj) in q.iter_mut().zip(xb.iter()) {
            *qj = nearest_int(iscale * xj).min(127) as i8;
        }
        for j in 0..16 {
            let sum: i32 = q[j * 16..j * 16 + 16].iter().map(|&v| v as i32).sum();
            bsums[b * 16 + j] = sum as i16;
        }
        d[b] = 1.0 / iscale;
    }
    ActQ8K { qs, d, bsums }
}

/// Round to nearest (even), the magic-number trick ggml uses.
fn nearest_int(fval: f32) -> i32 {
    (fval + 12582912.0f32) as i32 - 12582912
}

/// Full row dot against a q8_K-quantized activation. `block0` is the row's
/// first 256-element activation block (nonzero only when a tile starts
/// mid-tensor, which whole-row tiles never do).
pub fn dot_q4_k_q8k(row: &[u8], act: &ActQ8K, block0: usize) -> f32 {
    debug_assert!(available());
    unsafe { dot_q4_k_q8k_avx2(row, act, block0) }
}

/// The Q6_K variant.
pub fn dot_q6_k_q8k(row: &[u8], act: &ActQ8K, block0: usize) -> f32 {
    debug_assert!(available());
    unsafe { dot_q6_k_q8k_avx2(row, act, block0) }
}

/// ggml's `get_scale_shuffle_k4` table, built to the same definition:
/// row `i` interleaves the two scale bytes `2i` and `2i+1` across 32 lanes.
const fn build_k4_shuffle() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 8 {
        let mut k = 0;
        while k < 32 {
            t[i * 32 + k] = (2 * i + (k % 2)) as u8;
            k += 1;
        }
        i += 1;
    }
    t
}

/// ggml's `get_scale_shuffle` table: row `i` is eight copies of byte `2i`
/// then eight copies of byte `2i+1`.
const fn build_shuffle() -> [u8; 128] {
    let mut t = [0u8; 128];
    let mut i = 0;
    while i < 8 {
        let mut k = 0;
        while k < 16 {
            t[i * 16 + k] = (2 * i + (k / 8)) as u8;
            k += 1;
        }
        i += 1;
    }
    t
}

static K4_SHUFFLE: [u8; 256] = build_k4_shuffle();
static K_SHUFFLE: [u8; 128] = build_shuffle();

#[target_feature(enable = "avx2")]
unsafe fn scale_shuffle_k4(i: usize) -> __m256i {
    _mm256_loadu_si256(K4_SHUFFLE.as_ptr().add(i * 32) as *const __m256i)
}

#[target_feature(enable = "avx2")]
unsafe fn scale_shuffle(i: usize) -> __m128i {
    _mm_loadu_si128(K_SHUFFLE.as_ptr().add(i * 16) as *const __m128i)
}

/// Q4_K row dot with q8_K activations. Port of ggml's
/// `ggml_vec_dot_q4_K_q8_k` AVX2 path (MIT): scales and mins decoded with
/// the utmp bit layout, four 64-element maddubs rounds per block, mins
/// folded through the per-16 activation sums.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_q8k_avx2(row: &[u8], act: &ActQ8K, block0: usize) -> f32 {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let nb = row.len() / 144;
    let m4 = _mm256_set1_epi8(0xF);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for i in 0..nb {
        let blk = &row[i * 144..i * 144 + 144];
        let yd = act.d[block0 + i];
        let d = yd * math::f16_to_f32_one(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = -yd * math::f16_to_f32_one(u16::from_le_bytes([blk[2], blk[3]]));
        let utmp: [u32; 4] = [
            u32::from_le_bytes(blk[4..8].try_into().unwrap()),
            u32::from_le_bytes(blk[8..12].try_into().unwrap()),
            u32::from_le_bytes(blk[12..16].try_into().unwrap()),
            0,
        ];
        let mut utmp = utmp;
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));
        let q8sums = _mm256_loadu_si256(act.bsums.as_ptr().add((block0 + i) * 16) as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        let mut sumi = _mm256_setzero_si256();
        let mut q4 = blk.as_ptr().add(16);
        let mut q8 = act.qs.as_ptr().add((block0 + i) * 256);
        for j in 0..4usize {
            let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j));
            let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));
            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
            let q8h = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    let acc_m2 = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    let acc_m3 = _mm_add_ss(acc_m2, _mm_movehdup_ps(acc_m2));
    hsum(acc) + _mm_cvtss_f32(acc_m3)
}

/// Q6_K row dot with q8_K activations. Port of ggml's `ggml_vec_dot_q6_K_q8_K`
/// AVX2 path (MIT): signed per-16 scales folded through the activation sums
/// (the `q8sclsub` term), unsigned 6-bit quants times signed int8.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_q8k_avx2(row: &[u8], act: &ActQ8K, block0: usize) -> f32 {
    let nb = row.len() / 210;
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let m12 = _mm256_set1_epi8(12);
    let m48 = _mm256_set1_epi8(48);
    let mc0 = _mm256_set1_epi8(-64);
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let blk = &row[i * 210..i * 210 + 210];
        let d = act.d[block0 + i] * math::f16_to_f32_one(u16::from_le_bytes([blk[208], blk[209]]));
        let q8sums =
            _mm256_loadu_si256(act.bsums.as_ptr().add((block0 + i) * 16) as *const __m256i);
        let scales = _mm_loadu_si128(blk.as_ptr().add(192) as *const __m128i);
        let scales_16 = _mm256_cvtepi8_epi16(scales);
        let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        let mut sumi = _mm256_setzero_si256();
        let mut q4 = blk.as_ptr();
        let mut qh = blk.as_ptr().add(128);
        let mut q8 = act.qs.as_ptr().add((block0 + i) * 256);
        let mut is = 0usize;
        for _j in 0..2usize {
            let q4bits1 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bits2 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bits_h = _mm256_loadu_si256(qh as *const __m256i);
            qh = qh.add(32);

            let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m12), 2);
            let q4h_2 = _mm256_and_si256(q4bits_h, m48);
            let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, mc0), 2);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            let q4_2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15),
                q4h_2,
            );
            let q4_3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15),
                q4h_3,
            );

            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);

            let mut p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let mut p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let mut p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let mut p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let scale_0 = _mm_shuffle_epi8(scales, scale_shuffle(is));
            let scale_1 = _mm_shuffle_epi8(scales, scale_shuffle(is + 1));
            let scale_2 = _mm_shuffle_epi8(scales, scale_shuffle(is + 2));
            let scale_3 = _mm_shuffle_epi8(scales, scale_shuffle(is + 3));
            is += 4;

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }
        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random bytes in [0, 256).
    fn rand_bytes(seed: u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| {
                let h = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(i as u64)
                    .wrapping_mul(2862933555777941757);
                ((h >> 33) % 256) as u8
            })
            .collect()
    }

    fn rand_x(seed: u64, n: usize) -> Vec<f32> {
        rand_bytes(seed, n * 4)
            .chunks_exact(4)
            .map(|c| {
                let h = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                (h % 8192) as f32 / 128.0 - 32.0
            })
            .collect()
    }

    /// Exact for the tame normal values used here.
    fn f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = (((b >> 23) & 0xff) as i32 - 127 + 15) as u16;
        let mant = ((b >> 13) & 0x3ff) as u16;
        sign | (exp << 10) | mant
    }

    /// Overwrite an f16 field with a tame value: random bytes would decode
    /// to NaN or huge exponents and swamp the comparison.
    fn set_f16(bytes: &mut [u8], at: usize, value: f32) {
        let bits = f16_bits(value).to_le_bytes();
        bytes[at] = bits[0];
        bytes[at + 1] = bits[1];
    }

    #[test]
    fn avx2_q8k_dots_match_the_scalar_references() {
        if !available() {
            return;
        }
        // Two assertions per kernel. Against `ref_q8` — the exact value the
        // quantized activation defines — the kernel must be tight: any real
        // bug shows there. Against the f32-activation reference only a loose
        // bound holds, because q8_K stores one scale per 256 elements and
        // these random inputs cancel hard enough to amplify the format's
        // inherent ~2^-8 activation error to a few percent of the dot.
        for trial in 0..4u64 {
            // Q4_K
            let n = 512;
            let mut row = rand_bytes(300 + trial, 144 * (n / 256));
            for b in 0..n / 256 {
                set_f16(&mut row, b * 144, 0.5);
                set_f16(&mut row, b * 144 + 2, 0.25);
            }
            let x = rand_x(400 + trial, n);
            let act = quantize_q8_k(&x);
            let mut v = vec![0f32; n];
            math::dequant_q4_k(&row, &mut v);
            let reference: f32 = v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            let ref_q8: f32 = v
                .chunks(256)
                .enumerate()
                .map(|(b, ch)| {
                    ch.iter()
                        .zip(act.qs[b * 256..].iter())
                        .map(|(w, q)| w * act.d[b] * *q as f32)
                        .sum::<f32>()
                })
                .sum();
            let mag: f32 = v.iter().zip(x.iter()).map(|(w, xi)| (w * xi).abs()).sum();
            let got = dot_q4_k_q8k(&row, &act, 0);
            assert!(
                (got - ref_q8).abs() < 1e-3 * ref_q8.abs().max(1.0),
                "q4_k q8k trial {trial}: {got} vs quantized-exact {ref_q8}"
            );
            assert!(
                (got - reference).abs() < 0.02 * mag,
                "q4_k q8k trial {trial}: {got} vs f32 reference {reference} (magnitude {mag})"
            );

            // Q6_K
            let mut row = rand_bytes(700 + trial, 210 * (n / 256));
            for b in 0..n / 256 {
                set_f16(&mut row, b * 210 + 208, 0.125);
            }
            let x = rand_x(800 + trial, n);
            let act = quantize_q8_k(&x);
            let mut v = vec![0f32; n];
            math::dequant_q6_k(&row, &mut v);
            let reference: f32 = v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            let ref_q8: f32 = v
                .chunks(256)
                .enumerate()
                .map(|(b, ch)| {
                    ch.iter()
                        .zip(act.qs[b * 256..].iter())
                        .map(|(w, q)| w * act.d[b] * *q as f32)
                        .sum::<f32>()
                })
                .sum();
            let mag: f32 = v.iter().zip(x.iter()).map(|(w, xi)| (w * xi).abs()).sum();
            let got = dot_q6_k_q8k(&row, &act, 0);
            assert!(
                (got - ref_q8).abs() < 1e-3 * ref_q8.abs().max(1.0),
                "q6_k q8k trial {trial}: {got} vs quantized-exact {ref_q8}"
            );
            assert!(
                (got - reference).abs() < 0.02 * mag,
                "q6_k q8k trial {trial}: {got} vs f32 reference {reference} (magnitude {mag})"
            );
        }
    }

    #[test]
    fn q8k_quantization_matches_its_definition() {
        let x: Vec<f32> = (0..256).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect();
        let act = quantize_q8_k(&x);
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((act.d[0] - amax / 127.0).abs() < 1e-6 * amax);
        for (j, &q) in act.qs.iter().enumerate() {
            let approx = (act.d[0] * q as f32 - x[j]).abs();
            assert!(approx <= act.d[0] * 0.5 + 1e-4, "element {j}: {approx}");
        }
        for j in 0..16 {
            let sum: i32 = act.qs[j * 16..j * 16 + 16].iter().map(|&v| v as i32).sum();
            assert_eq!(act.bsums[j] as i32, sum);
        }
    }

    #[test]
    fn avx2_dots_match_the_scalar_references() {
        if !available() {
            return;
        }
        // Q8_0
        for trial in 0..4u64 {
            let n = 256;
            let mut row = rand_bytes(100 + trial, 34 * (n / 32));
            for b in 0..n / 32 {
                set_f16(&mut row, b * 34, 0.5);
            }
            let x = rand_x(200 + trial, n);
            let mut v = vec![0f32; n];
            math::dequant_q8_0(&row, &mut v);
            let reference: f32 = v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            let got = unsafe { dot_q8_0_avx2(&row, &x) };
            assert!(
                (got - reference).abs() < 1e-3 * reference.abs().max(1.0),
                "q8_0 trial {trial}: {got} vs {reference}"
            );
        }
        // Q4_K
        for trial in 0..4u64 {
            let n = 512;
            let mut row = rand_bytes(300 + trial, 144 * (n / 256));
            for b in 0..n / 256 {
                set_f16(&mut row, b * 144, 0.5);
                set_f16(&mut row, b * 144 + 2, 0.25);
            }
            let x = rand_x(400 + trial, n);
            let pre = PreSums::new(&x);
            let mut v = vec![0f32; n];
            math::dequant_q4_k(&row, &mut v);
            let reference: f32 = v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            let got = unsafe { dot_q4_k_avx2(&row, &x, &pre) };
            assert!(
                (got - reference).abs() < 1e-3 * reference.abs().max(1.0),
                "q4_k trial {trial}: {got} vs {reference}"
            );
        }
        // Q5_K
        for trial in 0..4u64 {
            let n = 512;
            let mut row = rand_bytes(500 + trial, 176 * (n / 256));
            for b in 0..n / 256 {
                set_f16(&mut row, b * 176, 0.5);
                set_f16(&mut row, b * 176 + 2, 0.25);
            }
            let x = rand_x(600 + trial, n);
            let pre = PreSums::new(&x);
            let mut v = vec![0f32; n];
            math::dequant_q5_k(&row, &mut v);
            let reference: f32 = v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            let got = unsafe { dot_q5_k_avx2(&row, &x, &pre) };
            assert!(
                (got - reference).abs() < 1e-3 * reference.abs().max(1.0),
                "q5_k trial {trial}: {got} vs {reference}"
            );
        }
        // Q6_K
        for trial in 0..4u64 {
            let n = 512;
            let mut row = rand_bytes(700 + trial, 210 * (n / 256));
            for b in 0..n / 256 {
                set_f16(&mut row, b * 210 + 208, 0.125);
            }
            let x = rand_x(800 + trial, n);
            let pre = PreSums::new(&x);
            let mut v = vec![0f32; n];
            math::dequant_q6_k(&row, &mut v);
            let reference: f32 = v.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            let got = unsafe { dot_q6_k_avx2(&row, &x) };
            assert!(
                (got - reference).abs() < 1e-3 * reference.abs().max(1.0),
                "q6_k trial {trial}: {got} vs {reference}"
            );
            let _ = pre;
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    #[test]
    fn dot_throughput_baseline() {
        if !available() {
            return;
        }
        let rows = 512;
        let row_q4 = vec![0x3cu8; 144 * 64 * rows];
        let row_q6 = vec![0x3cu8; 210 * 64 * rows];
        let x: Vec<f32> = (0..256 * 64 * rows).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
        let pre = PreSums::new(&x);
        let iters = 200;
        let t = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            for r in 0..rows {
                unsafe {
                    sink += dot_q4_k_avx2(
                        &row_q4[r * 144 * 64..(r + 1) * 144 * 64],
                        &x[r * 256 * 64..(r + 1) * 256 * 64],
                        &pre,
                    );
                }
            }
        }
        let dt = t.elapsed().as_secs_f64();
        let elems = iters * rows * 256 * 64;
        println!(
            "q4_k: {:.2} G elem/s, {:.2} GB/s of packed weights, sink {}",
            elems as f64 / dt / 1e9,
            (iters * rows * 144 * 64) as f64 / dt / 1e9,
            sink
        );
        let t = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            for r in 0..rows {
                unsafe {
                    sink += dot_q6_k_avx2(
                        &row_q6[r * 210 * 64..(r + 1) * 210 * 64],
                        &x[r * 256 * 64..(r + 1) * 256 * 64],
                    );
                }
            }
        }
        let dt = t.elapsed().as_secs_f64();
        println!(
            "q6_k: {:.2} G elem/s, {:.2} GB/s of packed weights, sink {}",
            elems as f64 / dt / 1e9,
            (iters * rows * 210 * 64) as f64 / dt / 1e9,
            sink
        );
        let act = quantize_q8_k(&x);
        let t = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            for r in 0..rows {
                sink += dot_q4_k_q8k(
                    &row_q4[r * 144 * 64..(r + 1) * 144 * 64],
                    &act,
                    r * 64,
                );
            }
        }
        let dt = t.elapsed().as_secs_f64();
        println!(
            "q4_k q8k: {:.2} G elem/s, {:.2} GB/s of packed weights, sink {}",
            elems as f64 / dt / 1e9,
            (iters * rows * 144 * 64) as f64 / dt / 1e9,
            sink
        );
        let t = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            for r in 0..rows {
                sink += dot_q6_k_q8k(
                    &row_q6[r * 210 * 64..(r + 1) * 210 * 64],
                    &act,
                    r * 64,
                );
            }
        }
        let dt = t.elapsed().as_secs_f64();
        println!(
            "q6_k q8k: {:.2} G elem/s, {:.2} GB/s of packed weights, sink {}",
            elems as f64 / dt / 1e9,
            (iters * rows * 210 * 64) as f64 / dt / 1e9,
            sink
        );
    }
}


