//! CPU mirror of the shader's terrain height function (`heightAt` in
//! `shaders/universe.frag`). Used for altitude readout, speed scaling and
//! ground collision. Noise reads the same gradient lattice the GPU samples
//! and the crater hash is bit-identical to the shader's.

use std::sync::OnceLock;

use crate::seed::{Planet, Rng};

type V3 = [f32; 3];

#[inline]
fn pcg3d(c: [i32; 3]) -> [u32; 3] {
    let mut v = [c[0] as u32, c[1] as u32, c[2] as u32];
    for x in v.iter_mut() {
        *x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    }
    let mix = |v: &mut [u32; 3]| {
        v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[2]));
        v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
        v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
    };
    mix(&mut v);
    for x in v.iter_mut() {
        *x ^= *x >> 16;
    }
    mix(&mut v);
    v
}

#[inline]
fn hash33(c: [i32; 3]) -> V3 {
    let h = pcg3d(c);
    let s = 1.0 / 16_777_216.0;
    [(h[0] >> 8) as f32 * s, (h[1] >> 8) as f32 * s, (h[2] >> 8) as f32 * s]
}

#[inline]
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Edge length of the periodic noise lattice shared with the GPU.
pub const NOISE_SIZE: usize = 64;
const NOISE_SEED: u64 = 0x0153_EED0_F0A1_5E00;

/// Seeded lattice gradients, RGBA8 per cell (A unused). Uploaded to the GPU
/// as a 3D texture and read identically here.
pub fn noise_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut rng = Rng::new(NOISE_SEED);
        let n = NOISE_SIZE * NOISE_SIZE * NOISE_SIZE;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            let h = rng.next_u64();
            out.extend_from_slice(&[(h >> 56) as u8, (h >> 48) as u8, (h >> 40) as u8, 255]);
        }
        out
    })
}

#[inline]
fn lattice_grad(t: &[u8], c: [i32; 3]) -> V3 {
    let m = NOISE_SIZE as i32 - 1;
    let i = (((c[2] & m) as usize * NOISE_SIZE + (c[1] & m) as usize) * NOISE_SIZE + (c[0] & m) as usize) * 4;
    [t[i] as f32 / 255.0 * 2.0 - 1.0, t[i + 1] as f32 / 255.0 * 2.0 - 1.0, t[i + 2] as f32 / 255.0 * 2.0 - 1.0]
}

/// Mirror of `noise3` in the shader: Perlin gradient noise, quintic fade.
fn noise3(p: V3) -> f32 {
    let t = noise_table();
    let i = p.map(f32::floor);
    let f = [p[0] - i[0], p[1] - i[1], p[2] - i[2]];
    let u = f.map(|f| f * f * f * (f * (f * 6.0 - 15.0) + 10.0));
    let c = [i[0] as i32, i[1] as i32, i[2] as i32];
    let corner = |dx: i32, dy: i32, dz: i32| {
        let g = lattice_grad(t, [c[0] + dx, c[1] + dy, c[2] + dz]);
        dot(g, [f[0] - dx as f32, f[1] - dy as f32, f[2] - dz as f32])
    };
    let x00 = mix(corner(0, 0, 0), corner(1, 0, 0), u[0]);
    let x10 = mix(corner(0, 1, 0), corner(1, 1, 0), u[0]);
    let x01 = mix(corner(0, 0, 1), corner(1, 0, 1), u[0]);
    let x11 = mix(corner(0, 1, 1), corner(1, 1, 1), u[0]);
    mix(mix(x00, x10, u[1]), mix(x01, x11, u[1]), u[2]) * 1.6
}

/// GLSL `mat3(...) * p * 2.03` with the same column-major matrix.
fn octave_step(p: V3) -> V3 {
    let c0 = [0.00, 0.80, 0.60];
    let c1 = [-0.80, 0.36, -0.48];
    let c2 = [-0.60, -0.48, 0.64];
    let r = add(add(scale(c0, p[0]), scale(c1, p[1])), scale(c2, p[2]));
    scale(r, 2.03)
}

fn fbm(mut p: V3, octaves: f32, gain: f32) -> f32 {
    let (mut sum, mut amp) = (0.0, 0.5);
    for i in 0..12 {
        let fi = i as f32;
        if fi >= octaves {
            break;
        }
        let w = (octaves - fi).clamp(0.0, 1.0);
        sum += noise3(p) * amp * w;
        amp *= gain;
        p = octave_step(p);
    }
    sum
}

fn ridged(mut p: V3, octaves: f32, gain: f32) -> f32 {
    let (mut sum, mut amp, mut prev) = (0.0, 0.5, 1.0);
    for i in 0..14 {
        let fi = i as f32;
        if fi >= octaves {
            break;
        }
        let w = (octaves - fi).clamp(0.0, 1.0);
        let v = noise3(p);
        let mut r = 1.0 - (v * v + 0.02).sqrt();
        r *= r;
        let n = mix(r, 0.45 + 0.35 * v, smoothstep(2.5, 4.5, fi));
        sum += n * amp * prev * w;
        prev = (n * 1.6).clamp(0.0, 1.0);
        amp *= gain;
        p = octave_step(p);
    }
    sum
}

fn craters(p: V3) -> f32 {
    let i = p.map(f32::floor);
    let f = [p[0] - i[0], p[1] - i[1], p[2] - i[2]];
    let o = f.map(|f| if f >= 0.5 { 0 } else { -1 });
    let (mut bowl, mut rims) = (0.0f32, 0.0f32);
    for z in 0..=1 {
        for y in 0..=1 {
            for x in 0..=1 {
                let cell = [o[0] + x, o[1] + y, o[2] + z];
                let c = [
                    i[0] as i32 + cell[0] + 7919,
                    i[1] as i32 + cell[1] + 104_729,
                    i[2] as i32 + cell[2] + 1_299_709,
                ];
                let h = hash33(c);
                if h[2] > 0.55 {
                    continue;
                }
                let centre = [
                    cell[0] as f32 + 0.15 + 0.7 * h[0],
                    cell[1] as f32 + 0.15 + 0.7 * h[1],
                    cell[2] as f32 + 0.15 + 0.7 * h[2],
                ];
                let r = 0.2 + 0.2 * h[0];
                let dv = [centre[0] - f[0], centre[1] - f[1], centre[2] - f[2]];
                let d = dot(dv, dv).sqrt() / r;
                if d < 1.6 {
                    let fade = 1.0 - smoothstep(1.2, 1.6, d);
                    bowl = bowl.min(if d < 1.0 { (d * d - 1.0) * 0.9 } else { 0.0 });
                    rims = rims.max((-(d - 1.0) * (d - 1.0) * 14.0).exp() * 0.35 * fade);
                }
            }
        }
    }
    bowl + rims
}

/// Normalised terrain height at unit direction `n` (planet-local).
pub fn height_at(planet: &Planet, n: V3, octaves: f32) -> f32 {
    let mut q = add(scale(n, 2.0), planet.noise_offset);
    let q0 = q;
    let q17 = scale(q, 1.7);
    let w = [
        noise3(q17),
        noise3(add(q17, [5.2, 1.3, 7.1])),
        noise3(add(q17, [2.9, 8.3, 3.7])),
    ];
    q = add(q, scale(w, planet.warp * 0.5));

    let continents = fbm(q, 5.0, 0.5) * 1.7;
    let mask = smoothstep(-0.05, 0.55, continents);
    let mountains = ridged(scale(q, 2.5), octaves, planet.roughness);
    let mut h = continents * 0.55 + mountains * mix(0.12, 0.85, mask) - 0.18;

    if planet.crater_strength > 0.01 {
        h += craters(scale(q0, 5.0)) * planet.crater_strength * 0.35;
        if octaves > 6.0 {
            h += craters(add(scale(q0, 17.0), [31.0; 3])) * planet.crater_strength * 0.12;
        }
    }
    h.clamp(-1.4, 1.5)
}

/// Radius of the walkable surface (terrain or sea, whichever is higher)
/// in the direction `n`.
pub fn ground_radius(planet: &Planet, n: V3) -> f64 {
    let mut h = height_at(planet, n, 10.0);
    if planet.sea_level > -1.5 {
        h = h.max(planet.sea_level);
    }
    planet.radius * (1.0 + planet.terrain_amp as f64 * h as f64)
}
