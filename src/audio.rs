//! Real-time generative ambient synthesizer (FM drones, additive pads, FM
//! bells and filtered pink/brown wind), driven entirely by planet parameters.
//! No samples are loaded: every sound is computed in the audio callback.

use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig};

use crate::seed::{hash2, Planet, PlanetClass, Rng};

// ---------------------------------------------------------------------------
// Musical mapping
// ---------------------------------------------------------------------------

const IONIAN: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const DORIAN: [i32; 7] = [0, 2, 3, 5, 7, 9, 10];
const PHRYGIAN: [i32; 7] = [0, 1, 3, 5, 7, 8, 10];
const LYDIAN: [i32; 7] = [0, 2, 4, 6, 7, 9, 11];
const MIXOLYDIAN: [i32; 7] = [0, 2, 4, 5, 7, 9, 10];
const AEOLIAN: [i32; 7] = [0, 2, 3, 5, 7, 8, 10];
const LOCRIAN: [i32; 7] = [0, 1, 3, 5, 6, 8, 10];
const WHOLE_TONE: [i32; 7] = [0, 2, 4, 6, 8, 10, 12];
const PENTATONIC: [i32; 7] = [0, 2, 4, 7, 9, 12, 14];

/// Everything the synthesizer needs to know about the current world.
#[derive(Clone, Debug)]
pub struct Soundscape {
    pub seed: u64,
    pub mode_name: &'static str,
    pub scale: [i32; 7],
    /// Drone root frequency in Hz.
    pub root_hz: f32,
    /// Slow modulation rate in Hz.
    pub lfo_hz: f32,
    /// FM ratio and index for drones and bells.
    pub fm_ratio: f32,
    pub fm_index: f32,
    /// Wind loudness [0,1] and filter centre frequency.
    pub wind: f32,
    pub wind_cutoff: f32,
    /// 0 = pink (airy), 1 = brown (rumbling).
    pub wind_brown: f32,
    /// Mean seconds between pad chord changes.
    pub pad_period: f32,
    /// Probability per second of a bell note.
    pub bell_rate: f32,
    /// Spectral rolloff of additive pads (higher = darker).
    pub rolloff: f32,
}

impl Soundscape {
    /// Deep-space soundscape used between star systems.
    pub fn void(seed: u64) -> Self {
        Soundscape {
            seed: hash2(seed, 0x701D),
            mode_name: "LYDIAN",
            scale: LYDIAN,
            root_hz: 41.2,
            lfo_hz: 0.03,
            fm_ratio: 2.0,
            fm_index: 0.6,
            wind: 0.05,
            wind_cutoff: 260.0,
            wind_brown: 0.9,
            pad_period: 14.0,
            bell_rate: 0.04,
            rolloff: 1.8,
        }
    }

    pub fn from_planet(p: &Planet) -> Self {
        let mut rng = Rng::new(hash2(p.seed, 0xA0D10));
        let t = p.temperature_k;
        let (mode_name, scale) = match p.class {
            PlanetClass::Crystalline => ("WHOLE-TONE", WHOLE_TONE),
            PlanetClass::Volcanic => {
                if rng.chance(0.5) {
                    ("LOCRIAN", LOCRIAN)
                } else {
                    ("PHRYGIAN", PHRYGIAN)
                }
            }
            _ if t < 235.0 => ("LYDIAN", LYDIAN),
            _ if t > 330.0 => ("PHRYGIAN", PHRYGIAN),
            PlanetClass::Oceanic => ("PENTATONIC", PENTATONIC),
            _ => *rng.pick(&[
                ("DORIAN", DORIAN),
                ("AEOLIAN", AEOLIAN),
                ("MIXOLYDIAN", MIXOLYDIAN),
                ("IONIAN", IONIAN),
            ]),
        };
        // Heavier worlds drone lower.
        let semis = (10.0 - p.gravity * 8.0).clamp(-7.0, 12.0) + rng.rangef(-2.0, 2.0);
        let root_hz = 55.0 * 2f32.powf(semis.round() / 12.0);
        let (fm_ratio, fm_index) = match p.class {
            PlanetClass::Crystalline => (3.51, 2.2),
            PlanetClass::Toxic => (1.414, 1.6),
            PlanetClass::Volcanic => (0.5, 2.8),
            PlanetClass::Barren => (2.0, 0.4),
            _ => (*rng.pick(&[1.0, 2.0, 3.0]), rng.rangef(0.5, 1.4)),
        };
        let pressure = p.pressure;
        Soundscape {
            seed: p.seed,
            mode_name,
            scale,
            root_hz,
            lfo_hz: (0.02 + (t / 300.0) * 0.08).clamp(0.015, 0.35) * rng.rangef(0.7, 1.3),
            fm_ratio,
            fm_index,
            wind: (pressure / 2.5).clamp(0.0, 1.0).sqrt() * 0.8,
            wind_cutoff: (180.0 + t * 1.6).clamp(150.0, 2400.0),
            wind_brown: (p.gravity * 0.6).clamp(0.1, 0.9),
            pad_period: rng.rangef(6.0, 16.0),
            bell_rate: match p.class {
                PlanetClass::Crystalline => 0.5,
                PlanetClass::Barren => 0.05,
                _ => rng.rangef(0.08, 0.3),
            },
            rolloff: 1.0 + (pressure.min(4.0) * 0.3) + rng.rangef(0.0, 0.5),
        }
    }
}

// ---------------------------------------------------------------------------
// Shared control block (UI thread -> audio thread)
// ---------------------------------------------------------------------------

struct Shared {
    pending: Mutex<Option<Soundscape>>,
    /// Camera speed factor [0,1] as f32 bits: adds rushing wind.
    motion: AtomicU32,
    volume: AtomicU32,
    muted: AtomicBool,
}

pub struct Audio {
    _stream: cpal::Stream,
    shared: Arc<Shared>,
}

impl Audio {
    /// Open the default output device. Returns `None` (with a message) if no
    /// audio device is available, so the visuals still run.
    pub fn start(initial: Soundscape) -> Option<Audio> {
        let host = cpal::default_host();
        let device = host.default_output_device()?;
        let supported = match device.default_output_config() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("audio: no output config: {e}");
                return None;
            }
        };
        let shared = Arc::new(Shared {
            pending: Mutex::new(None),
            motion: AtomicU32::new(0f32.to_bits()),
            volume: AtomicU32::new(0.8f32.to_bits()),
            muted: AtomicBool::new(false),
        });
        let config: StreamConfig = supported.config();
        eprintln!("audio: {} Hz, {} ch, {}", config.sample_rate, config.channels, supported.sample_format());
        let stream = match supported.sample_format() {
            SampleFormat::F32 => build::<f32>(&device, config, initial, shared.clone()),
            SampleFormat::I16 => build::<i16>(&device, config, initial, shared.clone()),
            SampleFormat::U16 => build::<u16>(&device, config, initial, shared.clone()),
            SampleFormat::I32 => build::<i32>(&device, config, initial, shared.clone()),
            SampleFormat::F64 => build::<f64>(&device, config, initial, shared.clone()),
            other => {
                eprintln!("audio: unsupported sample format {other}");
                return None;
            }
        };
        match stream {
            Ok(stream) => {
                if let Err(e) = stream.play() {
                    eprintln!("audio: cannot start stream: {e}");
                    return None;
                }
                Some(Audio { _stream: stream, shared })
            }
            Err(e) => {
                eprintln!("audio: cannot open stream: {e}");
                None
            }
        }
    }

    pub fn set_soundscape(&self, s: Soundscape) {
        if let Ok(mut p) = self.shared.pending.lock() {
            *p = Some(s);
        }
    }

    pub fn set_motion(&self, m: f32) {
        self.shared.motion.store(m.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn toggle_mute(&self) -> bool {
        !self.shared.muted.fetch_xor(true, Ordering::Relaxed)
    }
}

fn build<T>(
    device: &cpal::Device,
    config: StreamConfig,
    initial: Soundscape,
    shared: Arc<Shared>,
) -> Result<cpal::Stream, cpal::Error>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let mut synth = Synth::new(config.sample_rate as f32, initial);
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            if let Ok(mut p) = shared.pending.try_lock() {
                if let Some(s) = p.take() {
                    synth.retarget(s);
                }
            }
            let motion = f32::from_bits(shared.motion.load(Ordering::Relaxed));
            let vol = if shared.muted.load(Ordering::Relaxed) {
                0.0
            } else {
                f32::from_bits(shared.volume.load(Ordering::Relaxed))
            };
            for frame in data.chunks_mut(channels) {
                let (l, r) = synth.next(motion, vol);
                for (i, s) in frame.iter_mut().enumerate() {
                    *s = T::from_sample(if i % 2 == 0 { l } else { r });
                }
            }
        },
        |e| eprintln!("audio stream error: {e}"),
        None,
    )
}

// ---------------------------------------------------------------------------
// DSP building blocks
// ---------------------------------------------------------------------------

/// Exponential smoother for click-free parameter changes.
#[derive(Clone, Copy)]
struct Smooth {
    value: f32,
    coef: f32,
}

impl Smooth {
    fn new(value: f32, seconds: f32, sr: f32) -> Self {
        Smooth { value, coef: 1.0 - (-1.0 / (seconds * sr)).exp() }
    }

    #[inline]
    fn tick(&mut self, target: f32) -> f32 {
        self.value += (target - self.value) * self.coef;
        self.value
    }
}

/// Chamberlin state-variable filter (band-pass + low-pass outputs).
#[derive(Default, Clone, Copy)]
struct Svf {
    low: f32,
    band: f32,
}

impl Svf {
    #[inline]
    fn tick(&mut self, input: f32, cutoff: f32, q: f32, sr: f32) -> (f32, f32) {
        let f = 2.0 * (std::f32::consts::PI * (cutoff / sr).min(0.2)).sin();
        self.low += f * self.band;
        let high = input - self.low - q * self.band;
        self.band += f * high;
        (self.low, self.band)
    }
}

/// Paul Kellet's economy pink-noise filter plus a leaky-integrator brown.
#[derive(Default, Clone, Copy)]
struct Noise {
    b0: f32,
    b1: f32,
    b2: f32,
    brown: f32,
}

impl Noise {
    #[inline]
    fn tick(&mut self, white: f32) -> (f32, f32) {
        self.b0 = 0.99765 * self.b0 + white * 0.099_046;
        self.b1 = 0.96300 * self.b1 + white * 0.296_516_4;
        self.b2 = 0.57000 * self.b2 + white * 1.052_691_3;
        let pink = (self.b0 + self.b1 + self.b2 + white * 0.1848) * 0.2;
        self.brown = (self.brown + white * 0.02) * 0.996;
        (pink, self.brown * 3.0)
    }
}

struct Delay {
    buf: Vec<f32>,
    pos: usize,
    damp: f32,
}

impl Delay {
    fn new(len: usize) -> Self {
        Delay { buf: vec![0.0; len.max(1)], pos: 0, damp: 0.0 }
    }

    #[inline]
    fn read(&self) -> f32 {
        self.buf[self.pos]
    }

    #[inline]
    fn write(&mut self, v: f32) {
        // One-pole low-pass in the feedback path darkens each echo.
        self.damp += (v - self.damp) * 0.35;
        self.buf[self.pos] = self.damp;
        self.pos = (self.pos + 1) % self.buf.len();
    }
}

/// Schroeder all-pass diffuser.
struct AllPass {
    buf: Vec<f32>,
    pos: usize,
}

impl AllPass {
    fn new(len: usize) -> Self {
        AllPass { buf: vec![0.0; len.max(1)], pos: 0 }
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let d = self.buf[self.pos];
        let y = d - 0.6 * x;
        self.buf[self.pos] = x + 0.6 * y;
        self.pos = (self.pos + 1) % self.buf.len();
        y
    }
}

const PARTIALS: usize = 6;
const PAD_VOICES: usize = 4;
const BELLS: usize = 4;

#[derive(Clone, Copy, Default)]
struct PadVoice {
    freq: f32,
    target_freq: f32,
    phases: [f32; PARTIALS],
    env: f32,
    gate: bool,
    pan: f32,
    detune: f32,
}

#[derive(Clone, Copy, Default)]
struct Bell {
    freq: f32,
    phase_c: f32,
    phase_m: f32,
    env: f32,
    pan: f32,
}

// ---------------------------------------------------------------------------
// The synthesizer
// ---------------------------------------------------------------------------

struct Synth {
    sr: f32,
    inv_sr: f32,
    scape: Soundscape,
    rng: Rng,
    time: f64,

    root: Smooth,
    wind_amt: Smooth,
    wind_cut: Smooth,
    fm_index: Smooth,
    motion: Smooth,
    master: Smooth,

    drone_phase: [f32; 4],
    lfo_phase: f32,
    lfo2_phase: f32,

    pads: [PadVoice; PAD_VOICES],
    pad_timer: f32,
    degree: i32,

    bells: [Bell; BELLS],
    next_bell: usize,

    noise_l: Noise,
    noise_r: Noise,
    svf_l: Svf,
    svf_r: Svf,

    delay_l: Delay,
    delay_r: Delay,
    ap: [AllPass; 2],
}

impl Synth {
    fn new(sr: f32, scape: Soundscape) -> Self {
        let rng = Rng::new(hash2(scape.seed, 0x5E7));
        let mut s = Synth {
            sr,
            inv_sr: 1.0 / sr,
            root: Smooth::new(scape.root_hz, 4.0, sr),
            wind_amt: Smooth::new(scape.wind, 3.0, sr),
            wind_cut: Smooth::new(scape.wind_cutoff, 3.0, sr),
            fm_index: Smooth::new(scape.fm_index, 5.0, sr),
            motion: Smooth::new(0.0, 0.6, sr),
            master: Smooth::new(0.0, 2.0, sr),
            scape,
            rng,
            time: 0.0,
            drone_phase: [0.0; 4],
            lfo_phase: 0.0,
            lfo2_phase: 0.25,
            pads: [PadVoice::default(); PAD_VOICES],
            pad_timer: 0.5,
            degree: 0,
            bells: [Bell::default(); BELLS],
            next_bell: 0,
            noise_l: Noise::default(),
            noise_r: Noise::default(),
            svf_l: Svf::default(),
            svf_r: Svf::default(),
            delay_l: Delay::new((sr * 0.437) as usize),
            delay_r: Delay::new((sr * 0.611) as usize),
            ap: [AllPass::new((sr * 0.0131) as usize), AllPass::new((sr * 0.0173) as usize)],
        };
        for (i, v) in s.pads.iter_mut().enumerate() {
            v.pan = -0.6 + 0.4 * i as f32;
            v.detune = 1.0 + (i as f32 - 1.5) * 0.0021;
        }
        s
    }

    fn retarget(&mut self, scape: Soundscape) {
        // Re-seed the generative stream but keep phases/envelopes running so
        // transitions between worlds are seamless.
        self.rng = Rng::new(hash2(scape.seed, 0x5E7 ^ self.time as u64));
        self.scape = scape;
        self.pad_timer = self.pad_timer.min(1.5);
    }

    /// Frequency of scale degree `deg` (may span octaves) above the root.
    fn degree_hz(&self, root: f32, deg: i32) -> f32 {
        let n = self.scape.scale.len() as i32;
        let oct = deg.div_euclid(n);
        let semis = self.scape.scale[deg.rem_euclid(n) as usize] + 12 * oct;
        root * 2f32.powf(semis as f32 / 12.0)
    }

    fn change_chord(&mut self, root: f32) {
        // Random walk over scale degrees, voiced as stacked thirds.
        let step = *self.rng.pick(&[-3, -2, -1, 1, 2, 3, 4]);
        self.degree = (self.degree + step).clamp(-2, 9);
        let voice = self.rng.below(PAD_VOICES);
        for (i, v) in self.pads.iter_mut().enumerate() {
            if i == voice || v.freq == 0.0 {
                v.gate = true;
            } else if self.rng.chance(0.3) {
                v.gate = false;
            }
        }
        let base = self.degree;
        for i in 0..PAD_VOICES {
            let deg = base + 2 * i as i32 + 7;
            let f = self.degree_hz(root, deg);
            let v = &mut self.pads[i];
            if v.freq == 0.0 {
                v.freq = f;
            }
            v.target_freq = f;
        }
        let jitter = self.rng.rangef(0.6, 1.5);
        self.pad_timer = self.scape.pad_period * jitter;
    }

    fn strike_bell(&mut self, root: f32) {
        let deg = 14 + self.rng.below(10) as i32;
        let f = self.degree_hz(root, deg);
        let pan = self.rng.rangef(-0.8, 0.8);
        let b = &mut self.bells[self.next_bell];
        *b = Bell { freq: f, phase_c: 0.0, phase_m: 0.0, env: 1.0, pan };
        self.next_bell = (self.next_bell + 1) % BELLS;
    }

    #[inline]
    fn next(&mut self, motion_target: f32, volume: f32) -> (f32, f32) {
        let dt = self.inv_sr;
        self.time += dt as f64;
        let root = self.root.tick(self.scape.root_hz);
        let index = self.fm_index.tick(self.scape.fm_index);
        let motion = self.motion.tick(motion_target);
        let master = self.master.tick(volume);

        self.lfo_phase = (self.lfo_phase + self.scape.lfo_hz * dt).fract();
        self.lfo2_phase = (self.lfo2_phase + self.scape.lfo_hz * 0.37 * dt).fract();
        let lfo = (self.lfo_phase * TAU).sin();
        let lfo2 = (self.lfo2_phase * TAU).sin();

        // --- FM drone: root + fifth, each a carrier/modulator pair --------
        let mut drone = 0.0;
        for (k, mult) in [1.0f32, 1.5].iter().enumerate() {
            let fc = root * mult * (1.0 + 0.002 * lfo2 * (k as f32 * 2.0 - 1.0));
            let fm = fc * self.scape.fm_ratio;
            let pm = &mut self.drone_phase[k * 2 + 1];
            *pm = (*pm + fm * dt).fract();
            let modv = (*pm * TAU).sin() * index * (0.6 + 0.4 * lfo);
            let pc = &mut self.drone_phase[k * 2];
            *pc = (*pc + fc * dt).fract();
            drone += (*pc * TAU + modv).sin() * if k == 0 { 0.22 } else { 0.12 };
        }

        // --- additive pads --------------------------------------------------
        self.pad_timer -= dt;
        if self.pad_timer <= 0.0 {
            self.change_chord(root);
        }
        let (mut pad_l, mut pad_r) = (0.0, 0.0);
        let glide = 1.0 - (-dt / 1.5).exp();
        let attack = dt / 4.0;
        let release = dt / 7.0;
        for v in self.pads.iter_mut() {
            if v.freq == 0.0 {
                continue;
            }
            v.freq += (v.target_freq - v.freq) * glide;
            v.env = if v.gate { (v.env + attack).min(1.0) } else { (v.env - release).max(0.0) };
            if v.env <= 0.0 {
                continue;
            }
            let mut s = 0.0;
            for (k, ph) in v.phases.iter_mut().enumerate() {
                let n = (k + 1) as f32;
                *ph = (*ph + v.freq * v.detune * n * dt).fract();
                let shimmer = 1.0 + 0.3 * (lfo * n + k as f32).sin();
                s += (*ph * TAU).sin() * shimmer / n.powf(self.scape.rolloff);
            }
            s *= v.env * 0.06;
            pad_l += s * (1.0 - v.pan) * 0.5;
            pad_r += s * (1.0 + v.pan) * 0.5;
        }

        // --- FM bells -------------------------------------------------------
        if self.rng.chance((self.scape.bell_rate * dt) as f64) {
            self.strike_bell(root);
        }
        let (mut bell_l, mut bell_r) = (0.0, 0.0);
        let decay = (-dt / 2.2).exp();
        for b in self.bells.iter_mut() {
            if b.env < 1e-4 {
                continue;
            }
            b.env *= decay;
            b.phase_m = (b.phase_m + b.freq * self.scape.fm_ratio * 1.0007 * dt).fract();
            b.phase_c = (b.phase_c + b.freq * dt).fract();
            let m = (b.phase_m * TAU).sin() * index * 1.5 * b.env;
            let s = (b.phase_c * TAU + m).sin() * b.env * 0.07;
            bell_l += s * (1.0 - b.pan) * 0.5;
            bell_r += s * (1.0 + b.pan) * 0.5;
        }

        // --- wind -------------------------------------------------------------
        let wind_amt = self.wind_amt.tick(self.scape.wind) + motion * 0.35;
        let cutoff = self.wind_cut.tick(self.scape.wind_cutoff) * (1.0 + 0.6 * lfo2) * (1.0 + motion * 2.0);
        let wl = self.rng.f32() * 2.0 - 1.0;
        let wr = self.rng.f32() * 2.0 - 1.0;
        let (pl, bl) = self.noise_l.tick(wl);
        let (pr, br) = self.noise_r.tick(wr);
        let brown = self.scape.wind_brown;
        let nl = pl * (1.0 - brown) + bl * brown;
        let nr = pr * (1.0 - brown) + br * brown;
        let (_, wind_l) = self.svf_l.tick(nl, cutoff, 0.5, self.sr);
        let (_, wind_r) = self.svf_r.tick(nr, cutoff * 1.07, 0.5, self.sr);
        let wind_l = wind_l * wind_amt * 0.5;
        let wind_r = wind_r * wind_amt * 0.5;

        // --- space: diffused ping-pong delay -------------------------------
        let dry_l = drone + pad_l + bell_l + wind_l;
        let dry_r = drone + pad_r + bell_r + wind_r;
        let el = self.delay_l.read();
        let er = self.delay_r.read();
        let send = self.ap[0].tick((pad_l + bell_l) * 0.8 + drone * 0.15);
        let send_r = self.ap[1].tick((pad_r + bell_r) * 0.8 + drone * 0.15);
        self.delay_l.write(send + er * 0.62);
        self.delay_r.write(send_r + el * 0.62);

        let out_l = soft_clip((dry_l + el * 0.55) * master);
        let out_r = soft_clip((dry_r + er * 0.55) * master);
        (out_l, out_r)
    }
}

#[inline]
fn soft_clip(x: f32) -> f32 {
    let x = x.clamp(-3.0, 3.0);
    x * (27.0 + x * x) / (27.0 + 9.0 * x * x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seed::{Sector, StarSystem};

    #[test]
    fn synth_output_is_finite_and_bounded() {
        let sys = StarSystem::generate(5, Sector::default()).unwrap();
        let mut s = Synth::new(48_000.0, Soundscape::from_planet(&sys.planets[0]));
        let mut peak = 0.0f32;
        for i in 0..48_000 * 20 {
            if i == 48_000 * 5 {
                s.retarget(Soundscape::void(9));
            }
            let (l, r) = s.next(0.5, 1.0);
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
        }
        assert!(peak <= 1.0 && peak > 0.01, "peak {peak}");
    }
}
