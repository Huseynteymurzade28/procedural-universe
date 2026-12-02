//! Deterministic seeding, spatial hashing and on-the-fly universe generation.
//!
//! Everything in the universe is a pure function of `(universe_seed, sector)`.
//! Nothing is cached: star systems are regenerated from their coordinates
//! whenever they are needed and dropped as soon as they go out of scope, so
//! unvisited (or no-longer-visible) sectors cost zero memory.

/// Edge length of one cubic sector in world units.
pub const SECTOR_SIZE: f64 = 200_000.0;

/// Probability that a sector contains a star system.
const SYSTEM_DENSITY: f64 = 0.42;

// ---------------------------------------------------------------------------
// Hashing primitives
// ---------------------------------------------------------------------------

/// SplitMix64 finalizer: a fast, high-quality 64-bit bijective mixer.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Combine two 64-bit values into one well-distributed hash.
#[inline]
pub fn hash2(a: u64, b: u64) -> u64 {
    splitmix64(a ^ splitmix64(b).rotate_left(23))
}

/// Spatial hash of `(seed, x, y, z)`. Each axis is mixed with a distinct odd
/// constant before chaining, so permuted coordinates hash differently.
#[inline]
pub fn hash3(seed: u64, x: i64, y: i64, z: i64) -> u64 {
    let mut h = splitmix64(seed ^ 0xA076_1D64_78BD_642F);
    h = splitmix64(h ^ (x as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB));
    h = splitmix64(h ^ (y as u64).wrapping_mul(0x8EBC_6AF0_9C88_C6E3));
    h = splitmix64(h ^ (z as u64).wrapping_mul(0x5899_65CC_7537_4CC3));
    h
}

/// Small deterministic random stream (SplitMix64 sequence).
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derive an independent child stream keyed by `salt`.
    pub fn fork(&self, salt: u64) -> Self {
        Self::new(hash2(self.state, salt))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    #[inline]
    pub fn f32(&mut self) -> f32 {
        self.f64() as f32
    }

    #[inline]
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    #[inline]
    pub fn rangef(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    /// Uniform integer in `[0, n)`.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 32) * n as u64 >> 32) as usize
    }

    #[inline]
    pub fn chance(&mut self, p: f64) -> bool {
        self.f64() < p
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    /// Unit vector uniformly distributed on the sphere.
    pub fn unit_vec(&mut self) -> [f64; 3] {
        let z = self.range(-1.0, 1.0);
        let a = self.range(0.0, std::f64::consts::TAU);
        let r = (1.0 - z * z).sqrt();
        [r * a.cos(), r * a.sin(), z]
    }
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Sector {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl Sector {
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    pub fn offset(self, dx: i64, dy: i64, dz: i64) -> Self {
        Self::new(self.x + dx, self.y + dy, self.z + dz)
    }
}

/// A position in the infinite universe: an integer sector plus a
/// double-precision offset inside it. Positions are never converted to a single
/// global float; only differences between nearby positions are, which keeps
/// precision independent of how far the explorer has travelled.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct UniversePos {
    pub sector: Sector,
    pub local: [f64; 3],
}

impl UniversePos {
    pub fn new(sector: Sector, local: [f64; 3]) -> Self {
        let mut p = Self { sector, local };
        p.normalize();
        p
    }

    /// Move whole sectors out of `local` so it stays in `[0, SECTOR_SIZE)`.
    pub fn normalize(&mut self) {
        let mut s = [self.sector.x, self.sector.y, self.sector.z];
        for (si, l) in s.iter_mut().zip(self.local.iter_mut()) {
            let shift = (*l / SECTOR_SIZE).floor();
            if shift != 0.0 {
                *si += shift as i64;
                *l -= shift * SECTOR_SIZE;
            }
        }
        self.sector = Sector::new(s[0], s[1], s[2]);
    }

    pub fn translate(&mut self, d: [f64; 3]) {
        for i in 0..3 {
            self.local[i] += d[i];
        }
        self.normalize();
    }

    /// Vector from `self` to `other`, exact for any realistic sector distance.
    pub fn delta_to(&self, other: &UniversePos) -> [f64; 3] {
        let ds = [
            (other.sector.x - self.sector.x) as f64,
            (other.sector.y - self.sector.y) as f64,
            (other.sector.z - self.sector.z) as f64,
        ];
        [
            ds[0] * SECTOR_SIZE + (other.local[0] - self.local[0]),
            ds[1] * SECTOR_SIZE + (other.local[1] - self.local[1]),
            ds[2] * SECTOR_SIZE + (other.local[2] - self.local[2]),
        ]
    }

    /// Human-readable galactic coordinate.
    pub fn describe(&self) -> String {
        format!(
            "{:+}:{:+}:{:+} / {:.0} {:.0} {:.0}",
            self.sector.x, self.sector.y, self.sector.z, self.local[0], self.local[1], self.local[2]
        )
    }
}

pub fn length(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

// ---------------------------------------------------------------------------
// Planets & stars
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanetClass {
    Terran,
    Oceanic,
    Desert,
    Arctic,
    Volcanic,
    Barren,
    Toxic,
    Crystalline,
}

impl PlanetClass {
    pub fn name(self) -> &'static str {
        match self {
            PlanetClass::Terran => "TERRAN",
            PlanetClass::Oceanic => "OCEANIC",
            PlanetClass::Desert => "DESERT",
            PlanetClass::Arctic => "ARCTIC",
            PlanetClass::Volcanic => "VOLCANIC",
            PlanetClass::Barren => "BARREN",
            PlanetClass::Toxic => "TOXIC",
            PlanetClass::Crystalline => "CRYSTALLINE",
        }
    }

    pub fn id(self) -> u32 {
        self as u32
    }
}

#[derive(Clone, Debug)]
pub struct Star {
    pub seed: u64,
    pub pos: UniversePos,
    pub radius: f64,
    pub temperature_k: f32,
    pub color: [f32; 3],
    /// Luminosity relative to a sun-like reference star.
    pub luminosity: f32,
}

#[derive(Clone, Debug)]
pub struct Planet {
    pub seed: u64,
    pub index: usize,
    pub pos: UniversePos,
    pub radius: f64,
    pub class: PlanetClass,
    /// Surface gravity in g.
    pub gravity: f32,
    /// Surface pressure in atmospheres.
    pub pressure: f32,
    /// Mean surface temperature in kelvin.
    pub temperature_k: f32,

    // --- shader parameters ---------------------------------------------
    /// Terrain displacement amplitude as a fraction of radius.
    pub terrain_amp: f32,
    /// Sea level in normalised terrain height units [-1, 1]; < -1 means dry.
    pub sea_level: f32,
    /// Atmosphere shell thickness as a fraction of radius.
    pub atmo_height: f32,
    pub atmo_density: f32,
    pub crater_strength: f32,
    pub warp: f32,
    pub roughness: f32,
    /// Latitude (|y| of the unit normal) above which ice caps form.
    pub ice_line: f32,
    pub cloud_cover: f32,
    /// Ocean surface emits light (lava seas).
    pub ocean_emissive: f32,
    pub rayleigh: [f32; 3],
    pub mie: f32,
    pub ocean_color: [f32; 3],
    pub strata: [[f32; 3]; 4],
    pub snow_color: [f32; 3],
    /// Noise-space offset so every planet samples a different part of noise.
    pub noise_offset: [f32; 3],
}

impl Planet {
    /// Representative colour for far-away rendering.
    pub fn base_color(&self) -> [f32; 3] {
        let land = mix3(self.strata[1], self.strata[0], 0.5);
        if self.sea_level > -1.0 {
            let w = ((self.sea_level + 1.0) * 0.5).clamp(0.0, 1.0);
            mix3(land, self.ocean_color, w)
        } else {
            land
        }
    }
}

#[derive(Clone, Debug)]
pub struct StarSystem {
    pub sector: Sector,
    pub seed: u64,
    pub star: Star,
    pub planets: Vec<Planet>,
}

impl StarSystem {
    /// Generate the star system in `sector`, if any. Pure function of inputs.
    pub fn generate(universe_seed: u64, sector: Sector) -> Option<StarSystem> {
        let seed = hash3(universe_seed, sector.x, sector.y, sector.z);
        let mut rng = Rng::new(seed);
        let origin = sector == Sector::default();
        if !origin && !rng.chance(SYSTEM_DENSITY) {
            return None;
        }

        // ---- star ---------------------------------------------------------
        let mut srng = rng.fork(0x57A2);
        let star_local = [
            srng.range(0.35, 0.65) * SECTOR_SIZE,
            srng.range(0.35, 0.65) * SECTOR_SIZE,
            srng.range(0.35, 0.65) * SECTOR_SIZE,
        ];
        let temperature_k = if srng.chance(0.12) {
            srng.rangef(9000.0, 28000.0)
        } else {
            srng.rangef(2600.0, 8500.0)
        };
        let star_radius = srng.range(1800.0, 4200.0) * (temperature_k as f64 / 5778.0).powf(0.35);
        let luminosity =
            ((star_radius / 3000.0).powi(2) * (temperature_k as f64 / 5778.0).powi(4)) as f32;
        let star = Star {
            seed: srng.next_u64(),
            pos: UniversePos::new(sector, star_local),
            radius: star_radius,
            temperature_k,
            color: blackbody(temperature_k),
            luminosity,
        };

        // ---- planets ------------------------------------------------------
        let count = 1 + rng.below(3);
        let mut planets = Vec::with_capacity(count);
        let mut orbit = star_radius * 5.0 + rng.range(6000.0, 14000.0);
        for index in 0..count {
            let prng = rng.fork(0x9_1A4E + index as u64);
            planets.push(Planet::generate(prng, &star, index, orbit));
            orbit += rng.range(9000.0, 20000.0);
        }

        Some(StarSystem { sector, seed, star, planets })
    }

    /// Visit every system in the cube of sectors around `center`. Systems are
    /// generated on demand and dropped right after the callback returns.
    pub fn for_each_near(universe_seed: u64, center: Sector, radius: i64, mut f: impl FnMut(StarSystem)) {
        for dz in -radius..=radius {
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    if let Some(sys) = StarSystem::generate(universe_seed, center.offset(dx, dy, dz)) {
                        f(sys);
                    }
                }
            }
        }
    }

    /// Deterministically pick a sector containing a system, reachable from
    /// `from` by a random hyperspace jump. `jump` is a counter so repeated
    /// jumps from the same place go to different destinations.
    pub fn random_jump(universe_seed: u64, from: Sector, jump: u64) -> StarSystem {
        let mut rng = Rng::new(hash2(hash3(universe_seed, from.x, from.y, from.z), jump ^ 0x1D5));
        loop {
            let target = from.offset(
                rng.below(2001) as i64 - 1000,
                rng.below(2001) as i64 - 1000,
                rng.below(2001) as i64 - 1000,
            );
            if let Some(sys) = StarSystem::generate(universe_seed, target) {
                return sys;
            }
        }
    }
}

impl Planet {
    fn generate(mut rng: Rng, star: &Star, index: usize, orbit: f64) -> Planet {
        let seed = rng.next_u64();
        let dir = rng.unit_vec();
        let mut pos = star.pos;
        pos.translate([dir[0] * orbit, dir[1] * orbit, dir[2] * orbit]);

        let radius = rng.range(900.0, 2600.0);
        let density = rng.rangef(0.6, 1.4);
        let gravity = density * (radius as f32 / 1600.0);

        // Equilibrium temperature from stellar flux, plus greenhouse warming.
        let flux = star.luminosity / ((orbit / 25_000.0) as f32).powi(2);
        let t_eq = 278.0 * flux.powf(0.25) * rng.rangef(0.85, 1.15);
        let pressure = if rng.chance(0.18) {
            rng.rangef(0.0, 0.04)
        } else {
            (rng.rangef(0.2, 2.2) * gravity.sqrt()).powf(1.4)
        };
        let temperature_k = t_eq * (1.0 + 0.12 * pressure.min(8.0).sqrt());
        let water = rng.f32();

        let class = if temperature_k > 620.0 {
            PlanetClass::Volcanic
        } else if pressure < 0.05 {
            if rng.chance(0.35) {
                PlanetClass::Crystalline
            } else {
                PlanetClass::Barren
            }
        } else if pressure > 2.6 && rng.chance(0.6) {
            PlanetClass::Toxic
        } else if temperature_k < 235.0 {
            PlanetClass::Arctic
        } else if temperature_k > 330.0 || water < 0.25 {
            PlanetClass::Desert
        } else if water > 0.7 {
            PlanetClass::Oceanic
        } else {
            PlanetClass::Terran
        };

        let mut crng = rng.fork(0xC010);
        let mineral = Minerals::roll(&mut crng);

        let (sea_level, ocean_color, ocean_emissive) = match class {
            PlanetClass::Terran => (rng.rangef(-0.15, 0.1), hsv(rng.rangef(0.5, 0.62), 0.8, 0.35), 0.0),
            PlanetClass::Oceanic => (rng.rangef(0.25, 0.5), hsv(rng.rangef(0.45, 0.66), 0.85, 0.3), 0.0),
            PlanetClass::Arctic => (rng.rangef(-0.2, 0.15), [0.75, 0.86, 0.95], 0.0),
            PlanetClass::Volcanic => (rng.rangef(-0.35, -0.05), [1.0, 0.28, 0.04], 1.0),
            PlanetClass::Toxic => (rng.rangef(-0.2, 0.2), hsv(rng.rangef(0.13, 0.3), 0.9, 0.45), 0.08),
            PlanetClass::Desert if rng.chance(0.25) => (-0.55, hsv(rng.rangef(0.45, 0.55), 0.7, 0.35), 0.0),
            _ => (-2.0, [0.0, 0.0, 0.0], 0.0),
        };

        let terrain_amp = rng.rangef(0.012, 0.045) / gravity.max(0.4).sqrt()
            * if class == PlanetClass::Crystalline { 1.6 } else { 1.0 };
        let crater_strength = match class {
            PlanetClass::Barren => rng.rangef(0.6, 1.0),
            PlanetClass::Crystalline | PlanetClass::Volcanic => rng.rangef(0.2, 0.6),
            PlanetClass::Desert => rng.rangef(0.0, 0.4),
            _ => rng.rangef(0.0, 0.15),
        } / (1.0 + pressure);

        let atmo_density = if pressure < 0.05 { pressure * 4.0 } else { (pressure.ln_1p() * 0.9).min(2.5) };
        let atmo_height = rng.rangef(0.06, 0.11) * (1.0 + 0.25 * pressure.min(4.0)) / gravity.max(0.5).sqrt();

        // Rayleigh scattering: physical lambda^-4 law blended with a tint from
        // the atmosphere's chemistry for exotic skies.
        let earth = [0.17, 0.40, 1.0];
        let tint = match class {
            PlanetClass::Toxic => hsv(rng.rangef(0.1, 0.25), 0.8, 1.0),
            PlanetClass::Volcanic => hsv(rng.rangef(0.0, 0.08), 0.7, 1.0),
            PlanetClass::Desert => hsv(rng.rangef(0.02, 0.1), 0.5, 1.0),
            _ => hsv(rng.f32(), 0.6, 1.0),
        };
        let alien = match class {
            PlanetClass::Terran | PlanetClass::Oceanic | PlanetClass::Arctic => rng.rangef(0.0, 0.35),
            _ => rng.rangef(0.35, 0.9),
        };
        let rayleigh = mix3(earth, tint, alien);
        let mie = rng.rangef(0.05, 0.3) * if class == PlanetClass::Desert { 2.5 } else { 1.0 };

        // Vegetation absorbs the star's peak emission: hue opposes star colour.
        let star_hue = rgb_hue(star.color);
        let veg_hue = (star_hue + 0.5 + rng.rangef(-0.12, 0.12)).rem_euclid(1.0);
        let vegetation = hsv(veg_hue, rng.rangef(0.45, 0.8), rng.rangef(0.18, 0.35));

        let low = match class {
            PlanetClass::Terran | PlanetClass::Oceanic => vegetation,
            PlanetClass::Toxic => mix3(vegetation, mineral.primary, 0.6),
            PlanetClass::Volcanic => [0.05, 0.04, 0.04],
            PlanetClass::Arctic => [0.82, 0.88, 0.95],
            _ => mineral.primary,
        };
        let beach = mix3(mineral.secondary, [0.86, 0.8, 0.62], 0.5);
        let mid = mineral.secondary;
        let high = match class {
            PlanetClass::Volcanic => [0.12, 0.09, 0.08],
            PlanetClass::Crystalline => hsv(rng.f32(), 0.5, 0.75),
            _ => mineral.tertiary,
        };
        let snow_color = match class {
            PlanetClass::Volcanic => [0.25, 0.22, 0.2],
            PlanetClass::Toxic => hsv(rng.rangef(0.12, 0.2), 0.3, 0.9),
            _ => [0.92, 0.95, 1.0],
        };
        let ice_line = match class {
            PlanetClass::Arctic => rng.rangef(0.0, 0.3),
            PlanetClass::Volcanic | PlanetClass::Desert => 1.5,
            _ => (1.0 - (290.0 - temperature_k).max(0.0) / 120.0 + 0.6).clamp(0.55, 1.5),
        };
        let cloud_cover = if pressure < 0.1 || class == PlanetClass::Desert {
            0.0
        } else {
            rng.rangef(0.15, 0.65) * (pressure.min(3.0) / 3.0 + 0.5).min(1.0)
        };

        Planet {
            seed,
            index,
            pos,
            radius,
            class,
            gravity,
            pressure,
            temperature_k,
            terrain_amp,
            sea_level,
            atmo_height,
            atmo_density,
            crater_strength,
            warp: rng.rangef(0.2, 1.2),
            roughness: rng.rangef(0.42, 0.58),
            ice_line,
            cloud_cover,
            ocean_emissive,
            rayleigh,
            mie,
            ocean_color,
            strata: [beach, low, mid, high],
            snow_color,
            noise_offset: [rng.rangef(-60.0, 60.0), rng.rangef(-60.0, 60.0), rng.rangef(-60.0, 60.0)],
        }
    }
}

/// Crustal mineral composition, expressed directly as surface colours.
struct Minerals {
    primary: [f32; 3],
    secondary: [f32; 3],
    tertiary: [f32; 3],
}

impl Minerals {
    fn roll(rng: &mut Rng) -> Self {
        // (hue, saturation, value) of common rock-forming chemistries.
        const PALETTE: [(f32, f32, f32); 8] = [
            (0.03, 0.65, 0.45), // iron oxide
            (0.08, 0.45, 0.55), // ochre / clay
            (0.13, 0.7, 0.7),   // sulfur
            (0.08, 0.12, 0.5),  // silicate
            (0.0, 0.0, 0.18),   // basalt / carbon
            (0.45, 0.45, 0.4),  // copper carbonate
            (0.75, 0.3, 0.4),   // manganese
            (0.58, 0.2, 0.55),  // cobalt-blue clay
        ];
        let mut c = || {
            let (h, s, v) = *rng.pick(&PALETTE);
            hsv(
                (h + rng.rangef(-0.03, 0.03)).rem_euclid(1.0),
                (s * rng.rangef(0.7, 1.2)).min(1.0),
                v * rng.rangef(0.75, 1.15),
            )
        };
        Minerals { primary: c(), secondary: c(), tertiary: c() }
    }
}

// ---------------------------------------------------------------------------
// Colour helpers
// ---------------------------------------------------------------------------

pub fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

pub fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
    let f = |n: f32| {
        let k = (n + h * 6.0).rem_euclid(6.0);
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [f(5.0), f(3.0), f(1.0)]
}

fn rgb_hue(c: [f32; 3]) -> f32 {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let d = max - min;
    if d < 1e-5 {
        return 0.0;
    }
    let h = if max == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0)
    } else if max == c[1] {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    };
    h / 6.0
}

/// Approximate sRGB colour of a black body at temperature `t` kelvin,
/// normalised so the brightest channel is 1.
pub fn blackbody(t: f32) -> [f32; 3] {
    let t = t.clamp(1000.0, 40000.0) / 100.0;
    let r = if t <= 66.0 { 255.0 } else { 329.698_73 * (t - 60.0).powf(-0.133_204_76) };
    let g = if t <= 66.0 {
        99.470_8 * t.ln() - 161.119_57
    } else {
        288.122_16 * (t - 60.0).powf(-0.075_514_85)
    };
    let b = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        138.517_73 * (t - 10.0).ln() - 305.044_8
    };
    let c = [r.clamp(0.0, 255.0), g.clamp(0.0, 255.0), b.clamp(0.0, 255.0)];
    let m = c[0].max(c[1]).max(c[2]).max(1.0);
    [c[0] / m, c[1] / m, c[2] / m]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashing_is_deterministic_and_axis_sensitive() {
        assert_eq!(hash3(7, 1, 2, 3), hash3(7, 1, 2, 3));
        assert_ne!(hash3(7, 1, 2, 3), hash3(7, 3, 2, 1));
        assert_ne!(hash3(7, 1, 2, 3), hash3(8, 1, 2, 3));
    }

    #[test]
    fn systems_regenerate_identically() {
        for x in -20..20 {
            let s = Sector::new(x, x * 3, -x);
            let a = StarSystem::generate(42, s);
            let b = StarSystem::generate(42, s);
            match (a, b) {
                (Some(a), Some(b)) => {
                    assert_eq!(a.seed, b.seed);
                    assert_eq!(a.planets.len(), b.planets.len());
                    assert_eq!(a.planets[0].radius, b.planets[0].radius);
                }
                (None, None) => {}
                _ => panic!("non-deterministic system generation"),
            }
        }
    }

    #[test]
    fn positions_normalize_across_sectors() {
        let mut p = UniversePos::new(Sector::default(), [10.0, 10.0, 10.0]);
        p.translate([-20.0, SECTOR_SIZE * 2.5, 0.0]);
        assert_eq!(p.sector, Sector::new(-1, 2, 0));
        let o = UniversePos::new(Sector::default(), [0.0; 3]);
        let d = o.delta_to(&p);
        assert!((d[0] + 10.0).abs() < 1e-6 && (d[1] - (SECTOR_SIZE * 2.5 + 10.0)).abs() < 1e-6);
    }
}
