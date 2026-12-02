//! Zero-asset procedural universe & demoscene engine.
//!
//! The whole universe (stars, planets, terrain, skies, names, inscriptions and
//! music) is a pure function of a single 64-bit seed. No textures, models,
//! fonts or audio files exist on disk; shaders are embedded in the binary.

mod audio;
mod camera;
mod hud;
mod linguistics;
mod renderer;
mod seed;
mod terrain;

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

use audio::{Audio, Soundscape};
use camera::{add, cross, dot, len, mul, norm, sub, Camera, Quat, V3};
use hud::Hud;
use linguistics::Lore;
use renderer::{Renderer, SceneUniforms, MAX_BODIES};
use seed::{hash2, splitmix64, Planet, Sector, Star, StarSystem, UniversePos};

const DEFAULT_SEED: u64 = 0x5EED_2026_DE30_5CE0;
const MOUSE_SENSITIVITY: f64 = 0.0022;

// ---------------------------------------------------------------------------
// Per-frame view of the neighbourhood (regenerated every frame, never stored)
// ---------------------------------------------------------------------------

struct Body {
    rel: V3,
    radius: f64,
    color: [f32; 3],
    is_star: bool,
    light_rel: V3,
}

struct Neighbourhood {
    /// System and planet index of the nearest planet.
    active: Option<(StarSystem, usize)>,
    /// Star lighting the scene (the active planet's sun, else the nearest).
    star: Option<Star>,
    bodies: Vec<Body>,
}

impl Neighbourhood {
    fn scan(seed: u64, cam: &UniversePos) -> Self {
        let mut best_planet: Option<(f64, Sector, usize)> = None;
        let mut best_star: Option<(f64, Star)> = None;
        let mut bodies = Vec::new();
        StarSystem::for_each_near(seed, cam.sector, 2, |sys| {
            let star_rel = cam.delta_to(&sys.star.pos);
            let star_dist = len(star_rel) - sys.star.radius;
            if best_star.as_ref().is_none_or(|(d, _)| star_dist < *d) {
                best_star = Some((star_dist, sys.star.clone()));
            }
            bodies.push(Body {
                rel: star_rel,
                radius: sys.star.radius,
                color: sys.star.color,
                is_star: true,
                light_rel: star_rel,
            });
            for p in &sys.planets {
                let rel = cam.delta_to(&p.pos);
                let d = len(rel) - p.radius;
                if best_planet.is_none_or(|(bd, _, _)| d < bd) {
                    best_planet = Some((d, sys.sector, p.index));
                }
                bodies.push(Body { rel, radius: p.radius, color: p.base_color(), is_star: false, light_rel: star_rel });
            }
        });

        // Regenerate the winner from its coordinates instead of keeping copies.
        let active = best_planet
            .and_then(|(_, sector, idx)| StarSystem::generate(seed, sector).map(|s| (s, idx)));
        let star = match &active {
            Some((sys, _)) => Some(sys.star.clone()),
            None => best_star.map(|(_, s)| s),
        };
        Neighbourhood { active, star, bodies }
    }

    fn planet(&self) -> Option<&Planet> {
        self.active.as_ref().map(|(s, i)| &s.planets[*i])
    }
}

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

struct Options {
    seed: u64,
    audio: bool,
    scale: Option<f32>,
    jumps: u64,
    orbit: f64,
    /// Save a screenshot after this many seconds, then quit.
    capture: Option<(String, f32)>,
    capture_size: Option<(u32, u32)>,
    hud: bool,
}

impl Options {
    fn parse() -> Self {
        let mut o = Options { seed: DEFAULT_SEED, audio: true, scale: None, jumps: 0, orbit: 2.8, capture: None, capture_size: None, hud: true };
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            match a.as_str() {
                "--seed" | "-s" => {
                    if let Some(v) = args.next() {
                        o.seed = parse_seed(&v);
                    }
                }
                "--scale" => o.scale = args.next().and_then(|v| v.parse().ok()),
                "--no-audio" => o.audio = false,
                "--capture" => {
                    let path = args.next().unwrap_or_else(|| "capture.ppm".into());
                    let secs = args.next().and_then(|v| v.parse().ok()).unwrap_or(5.0);
                    o.capture = Some((path, secs));
                }
                "--capture-size" => {
                    o.capture_size = args.next().and_then(|v| {
                        let (w, h) = v.split_once('x')?;
                        Some((w.parse().ok()?, h.parse().ok()?))
                    });
                }
                "--no-hud" => o.hud = false,
                "--jump" => o.jumps = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
                "--orbit" => o.orbit = args.next().and_then(|v| v.parse().ok()).unwrap_or(2.8f64).max(1.01),
                "--help" | "-h" => {
                    println!(
                        "procedural-universe [--seed <hex|dec|text>] [--jump <n>] [--orbit <radii>] [--scale 0.25..1] [--no-audio] [--capture <file.ppm> <secs>] [--capture-size WxH] [--no-hud]"
                    );
                    std::process::exit(0);
                }
                other => eprintln!("ignoring unknown argument {other}"),
            }
        }
        o
    }
}

fn parse_seed(v: &str) -> u64 {
    let hex = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X"));
    if let Some(h) = hex {
        if let Ok(n) = u64::from_str_radix(&h.replace('_', ""), 16) {
            return n;
        }
    } else if let Ok(n) = v.parse::<u64>() {
        return n;
    }
    // Any other text becomes a seed via hashing.
    v.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| splitmix64(h ^ b as u64))
}

struct Transmission {
    planet_seed: u64,
    started: f32,
}

struct State {
    renderer: Renderer,
    audio: Option<Audio>,
    hud: Hud,
    seed: u64,
    camera: Camera,
    keys: HashSet<KeyCode>,
    mouse_delta: (f64, f64),
    grabbed: bool,
    start: Instant,
    last_frame: Instant,
    fps: f32,
    jumps: u64,
    lore: Option<(u64, Lore)>,
    soundscape_key: u64,
    transmission: Option<Transmission>,
    altitude: f64,
    speed: f64,
    /// Arrival distance from planet centre, in planet radii.
    orbit: f64,
    capture: Option<(String, f32)>,
    capture_size: Option<(u32, u32)>,
    screenshots: u32,
    /// Dynamic resolution: adjust the internal render scale to hold ~60 FPS.
    auto_scale: bool,
    scale_timer: f64,
    /// Highest scale known to hold the frame rate (vsync hides headroom, so
    /// the scaler probes upward carefully and remembers where it failed).
    scale_ceiling: f32,
}

impl State {
    fn new(renderer: Renderer, audio: Option<Audio>, seed: u64, auto_scale: bool) -> Self {
        let mut s = State {
            renderer,
            audio,
            hud: Hud::new(),
            seed,
            camera: Camera::new(UniversePos::default(), Quat::IDENTITY),
            keys: HashSet::new(),
            mouse_delta: (0.0, 0.0),
            grabbed: false,
            start: Instant::now(),
            last_frame: Instant::now(),
            fps: 60.0,
            jumps: 0,
            lore: None,
            soundscape_key: u64::MAX,
            transmission: None,
            altitude: 0.0,
            speed: 0.0,
            orbit: 2.8,
            capture: None,
            capture_size: None,
            screenshots: 0,
            auto_scale,
            scale_timer: 0.0,
            scale_ceiling: 1.0,
        };
        let home = StarSystem::generate(seed, Sector::default()).expect("origin sector always has a system");
        s.arrive_at(&home, 0);
        s
    }

    /// Place the camera in a high orbit around a planet, looking at its
    /// day/night terminator.
    fn arrive_at(&mut self, system: &StarSystem, planet_index: usize) {
        let planet = &system.planets[planet_index];
        let to_star = norm(planet.pos.delta_to(&system.star.pos));
        let side = norm(cross(to_star, [0.0, 1.0, 0.0]));
        let dir = norm(add(mul(to_star, 0.55), add(mul(side, 0.8), [0.0, 0.25, 0.0])));
        let mut pos = planet.pos;
        pos.translate(mul(dir, planet.radius * self.orbit));
        let (fwd, up) = if self.orbit < 1.3 {
            // Low arrival: skim the surface looking toward the horizon.
            let tangent = norm(cross(dir, side));
            (norm(sub(tangent, mul(dir, 0.12))), dir)
        } else {
            (norm(sub(mul(dir, -1.0), mul(side, 0.25))), norm(cross(side, dir)))
        };
        self.camera = Camera::new(pos, Quat::look(fwd, up));
    }

    fn hyperjump(&mut self) {
        self.jumps += 1;
        let sys = StarSystem::random_jump(self.seed, self.camera.pos.sector, self.jumps);
        let idx = (hash2(sys.seed, self.jumps) % sys.planets.len() as u64) as usize;
        self.arrive_at(&sys, idx);
    }

    fn new_universe(&mut self) {
        self.seed = splitmix64(self.seed ^ 0x6E65_7775_6E69);
        self.jumps = 0;
        let home = StarSystem::generate(self.seed, Sector::default()).expect("origin system");
        self.arrive_at(&home, 0);
    }

    fn time(&self) -> f32 {
        self.start.elapsed().as_secs_f32()
    }

    fn key(&self, k: KeyCode) -> bool {
        self.keys.contains(&k)
    }

    fn axis(&self, pos: KeyCode, neg: KeyCode) -> f64 {
        (self.key(pos) as i32 - self.key(neg) as i32) as f64
    }

    fn frame(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().clamp(1e-4, 0.1);
        self.last_frame = now;
        self.fps += (1.0 / dt as f32 - self.fps) * 0.05;
        self.adapt_resolution(dt);

        let env = Neighbourhood::scan(self.seed, &self.camera.pos);
        self.fly(dt, &env);
        let env = Neighbourhood::scan(self.seed, &self.camera.pos);
        self.update_world_feedback(&env);
        self.update_hud(&env);
        let uniforms = self.uniforms(&env);
        let time = self.time();
        self.renderer.render(&uniforms, &self.hud, time);
        self.maybe_capture(event_loop);
    }

    /// `--capture`: render offscreen and quit. Also called from the idle hook,
    /// because a hidden window may never receive redraw events.
    fn maybe_capture(&mut self, event_loop: &ActiveEventLoop) {
        let time = self.time();
        let Some((path, at)) = self.capture.clone() else { return };
        if time < at {
            // Keep world state (e.g. the transmission timer) running even if
            // a hidden window receives no redraws.
            let env = Neighbourhood::scan(self.seed, &self.camera.pos);
            self.update_world_feedback(&env);
            return;
        }
        if let Some((w, h)) = self.capture_size {
            self.renderer.prepare_offscreen(w, h);
        }
        let env = Neighbourhood::scan(self.seed, &self.camera.pos);
        self.update_world_feedback(&env);
        self.update_hud(&env);
        let uniforms = self.uniforms(&env);
        match self.renderer.capture(&uniforms, &self.hud, time, std::path::Path::new(&path)) {
            Ok(()) => eprintln!("saved {path} ({:.0} fps)", self.fps),
            Err(e) => eprintln!("capture failed: {e}"),
        }
        self.capture = None;
        event_loop.exit();
    }

    fn screenshot(&mut self, env_time: f32) {
        self.screenshots += 1;
        let path = format!("universe-{:016x}-{}.ppm", self.seed, self.screenshots);
        let env = Neighbourhood::scan(self.seed, &self.camera.pos);
        let uniforms = self.uniforms(&env);
        match self.renderer.capture(&uniforms, &self.hud, env_time, std::path::Path::new(&path)) {
            Ok(()) => eprintln!("saved {path}"),
            Err(e) => eprintln!("screenshot failed: {e}"),
        }
    }

    fn adapt_resolution(&mut self, dt: f64) {
        self.scale_timer += dt;
        if !self.auto_scale || self.scale_timer < 0.75 {
            return;
        }
        self.scale_timer = 0.0;
        let s = self.renderer.render_scale();
        self.scale_ceiling = (self.scale_ceiling + 0.004).min(1.0);
        if self.fps < 54.0 {
            self.scale_ceiling = s * 0.97;
            self.renderer.set_render_scale(s * 0.9);
        } else if self.fps > 58.5 && s * 1.04 < self.scale_ceiling {
            self.renderer.set_render_scale(s * 1.04);
        }
    }

    fn fly(&mut self, dt: f64, env: &Neighbourhood) {
        // --- rotation ---------------------------------------------------------
        let (mx, my) = std::mem::take(&mut self.mouse_delta);
        let roll_in = self.axis(KeyCode::KeyE, KeyCode::KeyQ);
        self.camera.roll_vel += (roll_in * 1.6 - self.camera.roll_vel) * (1.0 - (-dt * 6.0).exp());
        self.camera
            .rotate_local(-mx * MOUSE_SENSITIVITY, -my * MOUSE_SENSITIVITY, self.camera.roll_vel * dt);

        // --- altitude & speed -----------------------------------------------
        let mut altitude = f64::MAX;
        let mut ground = None;
        if let Some(p) = env.planet() {
            let rel = self.camera.pos.delta_to(&p.pos);
            let r = len(rel);
            let up = mul(rel, -1.0 / r);
            let g = if r < p.radius * 3.0 {
                terrain::ground_radius(p, [up[0] as f32, up[1] as f32, up[2] as f32])
            } else {
                p.radius
            };
            altitude = r - g;
            ground = Some((up, g, r, p.radius * p.atmo_height as f64));
        }
        if let Some(s) = &env.star {
            altitude = altitude.min(len(self.camera.pos.delta_to(&s.pos)) - s.radius * 1.2);
        }
        let altitude = altitude.max(0.0);
        let boost = if self.key(KeyCode::ShiftLeft) || self.key(KeyCode::ShiftRight) { 10.0 } else { 1.0 };
        let cruise = (altitude * 0.9).clamp(3.0, 90_000.0) * boost;

        // --- translation (smoothed) ------------------------------------------
        let input = [
            self.axis(KeyCode::KeyD, KeyCode::KeyA),
            self.axis(KeyCode::Space, KeyCode::KeyC)
                + if self.key(KeyCode::ControlLeft) { -1.0 } else { 0.0 },
            self.axis(KeyCode::KeyS, KeyCode::KeyW),
        ];
        let dir = self.camera.orient.rotate(input);
        let target = if len(dir) > 0.0 { mul(norm(dir), cruise) } else { [0.0; 3] };
        let k = 1.0 - (-dt * 4.0).exp();
        self.camera.vel = add(self.camera.vel, mul(sub(target, self.camera.vel), k));
        // Never move faster than the current altitude allows (prevents
        // tunnelling into a planet after decelerating from deep space).
        let max_speed = (altitude * 3.0).max(5.0) * boost;
        if len(self.camera.vel) > max_speed {
            self.camera.vel = mul(norm(self.camera.vel), max_speed);
        }
        self.camera.pos.translate(mul(self.camera.vel, dt));
        self.speed = len(self.camera.vel);
        self.altitude = altitude;

        // --- ground collision & gentle auto-levelling in atmosphere ---------
        if let Some((up, g, r, atmo)) = ground {
            let clearance = (g * 0.0004).max(0.8);
            let r_new = r + dot(mul(self.camera.vel, dt), up);
            if r_new < g + clearance {
                self.camera.pos.translate(mul(up, g + clearance - r_new));
                let vn = dot(self.camera.vel, up);
                if vn < 0.0 {
                    self.camera.vel = sub(self.camera.vel, mul(up, vn));
                }
            }
            if altitude < atmo && roll_in == 0.0 {
                let fwd = self.camera.forward();
                let want = sub(up, mul(fwd, dot(up, fwd)));
                if len(want) > 1e-3 {
                    let want = norm(want);
                    let cam_up = self.camera.up();
                    let angle = dot(cross(cam_up, want), fwd).atan2(dot(cam_up, want));
                    self.camera.rotate_local(0.0, 0.0, -angle * (1.0 - (-dt * 1.2).exp()));
                }
            }
        }
    }

    fn update_world_feedback(&mut self, env: &Neighbourhood) {
        let time = self.time();
        // Lore for the current planet (recomputed only when it changes).
        if let Some((sys, idx)) = &env.active {
            let p = &sys.planets[*idx];
            if self.lore.as_ref().is_none_or(|(s, _)| *s != p.seed) {
                self.lore = Some((p.seed, linguistics::lore_for(sys, p)));
            }
            let rel = len(self.camera.pos.delta_to(&p.pos));
            if rel < p.radius * 2.2 && self.transmission.as_ref().is_none_or(|t| t.planet_seed != p.seed) {
                self.transmission = Some(Transmission { planet_seed: p.seed, started: time });
            }
        }

        // Soundscape follows the nearest world, or the void between stars.
        let (key, scape) = match env.planet() {
            Some(p) if len(self.camera.pos.delta_to(&p.pos)) < p.radius * 14.0 => (p.seed, Soundscape::from_planet(p)),
            _ => (self.seed, Soundscape::void(self.seed)),
        };
        if let Some(a) = &self.audio {
            if key != self.soundscape_key {
                a.set_soundscape(scape);
            }
            let motion = (self.speed / (self.altitude + 50.0) / 2.0) as f32;
            a.set_motion(motion);
        }
        self.soundscape_key = key;
    }

    fn update_hud(&mut self, env: &Neighbourhood) {
        let time = self.time();
        let pos = &self.camera.pos;
        let mut lines = vec![
            format!("SEED 0x{:016X}   SECTOR {:+} {:+} {:+}", self.seed, pos.sector.x, pos.sector.y, pos.sector.z),
            format!("LOCAL {:>8.0} {:>8.0} {:>8.0}", pos.local[0], pos.local[1], pos.local[2]),
        ];
        match (env.planet(), &self.lore) {
            (Some(p), Some((seed, lore))) if *seed == p.seed => {
                let star = env.star.as_ref().map(|s| s.temperature_k).unwrap_or(0.0);
                let scape = Soundscape::from_planet(p);
                lines.push(format!("SYSTEM  {}  [{}]  STAR {:.0}K", lore.system_name, lore.designation, star));
                lines.push(format!("PLANET  {}  -  {}", lore.planet_name, p.class.name()));
                lines.push(format!("REGIONS {}", lore.regions.join(", ")));
                lines.push(format!(
                    "GRAV {:.2}g  PRES {:.2}atm  TEMP {:.0}K  R {:.0}",
                    p.gravity, p.pressure, p.temperature_k, p.radius
                ));
                lines.push(format!("MUSIC {} {:.1}Hz", scape.mode_name, scape.root_hz));
            }
            _ => lines.push("DEEP SPACE".into()),
        }
        lines.push(format!("ALT {:.0}  SPEED {:.0} u/s", self.altitude, self.speed));
        let (iw, ih) = self.renderer.internal_size();
        lines.push(format!(
            "{:.0} FPS  RENDER {}x{} ({:.0}% {}){}",
            self.fps,
            iw,
            ih,
            self.renderer.render_scale() * 100.0,
            if self.auto_scale { "AUTO" } else { "MANUAL" },
            if self.audio.is_none() { "  NO AUDIO" } else { "" }
        ));
        self.hud.panels[0].lines = lines;

        // Native transmission when entering orbit.
        let insc = &mut self.hud.panels[1];
        insc.scale_boost = 1;
        insc.lines.clear();
        insc.alpha = 0.0;
        if let (Some(t), Some((seed, lore))) = (&self.transmission, &self.lore) {
            if t.planet_seed == *seed {
                let age = time - t.started;
                insc.alpha = (age / 1.5).min(1.0) * (1.0 - ((age - 16.0) / 3.0).clamp(0.0, 1.0));
                let header = format!(":: TRANSMISSION FROM {} ::", lore.planet_name.to_uppercase());
                // Typewriter reveal.
                let reveal = ((age - 1.0).max(0.0) * 24.0) as usize;
                let l1 = &lore.inscription[0];
                let l2 = &lore.inscription[1];
                let s1: String = l1.chars().take(reveal).collect();
                let s2: String = l2.chars().take(reveal.saturating_sub(l1.len())).collect();
                let width = header.len().max(l1.len()).max(l2.len());
                insc.lines = vec![center(&header, width), String::new(), center_pad(&s1, l1.len(), width), center_pad(&s2, l2.len(), width)];
            }
        }

        let help = &mut self.hud.panels[2];
        help.alpha = 0.75;
        help.lines = vec![if self.grabbed {
            "WASD move  MOUSE look  Q/E roll  SPACE/C up-down  SHIFT boost  TAB jump  N new seed  H hud  M mute  [ ] res  F11 full  F12 shot  ESC".into()
        } else {
            "CLICK to capture mouse  -  TAB jump  N new seed  H hud  M mute  F11 fullscreen  ESC quit".into()
        }];
    }

    fn uniforms(&self, env: &Neighbourhood) -> SceneUniforms {
        let mut u = SceneUniforms::zeroed();
        let (iw, ih) = self.renderer.internal_size();
        u.res = [iw as f32, ih as f32, self.time(), (self.camera.fov_y * 0.5).tan() as f32];
        u.right = v4(self.camera.right(), 0.0);
        u.up = v4(self.camera.up(), 0.0);
        u.fwd = v4(self.camera.forward(), 0.0);

        let pos = &self.camera.pos;
        if let Some(p) = env.planet() {
            u.planet = v4(pos.delta_to(&p.pos), p.radius as f32);
            u.terrain = [p.terrain_amp, p.sea_level, p.atmo_height, p.atmo_density];
            u.shape = [p.crater_strength, p.warp, p.roughness, p.ice_line];
            u.noise = [p.noise_offset[0], p.noise_offset[1], p.noise_offset[2], p.class.id() as f32];
            u.misc = [p.cloud_cover, p.ocean_emissive, p.mie, 1.0];
            u.rayleigh = c4(p.rayleigh);
            u.ocean = c4(p.ocean_color);
            u.snow = c4(p.snow_color);
            for (dst, src) in u.strata.iter_mut().zip(p.strata.iter()) {
                *dst = c4(*src);
            }
        }
        if let Some(s) = &env.star {
            let rel = pos.delta_to(&s.pos);
            u.star = v4(rel, s.radius as f32);
            let flux = match env.planet() {
                Some(p) => s.luminosity / (len(p.pos.delta_to(&s.pos)) as f32 / 25_000.0).powi(2),
                None => 1.0,
            };
            u.star_color = [s.color[0], s.color[1], s.color[2], (2.6 * flux.powf(0.12)).clamp(1.8, 3.6)];
        } else {
            u.star = [0.0, 1e9, 0.0, 1.0];
        }

        // Distant bodies, largest apparent size first.
        let active_planet = env.planet().map(|p| pos.delta_to(&p.pos));
        let active_star = env.star.as_ref().map(|s| pos.delta_to(&s.pos));
        let same = |a: V3, b: Option<V3>| b.is_some_and(|b| len(sub(a, b)) < 1e-3);
        let mut bodies: Vec<&Body> = env
            .bodies
            .iter()
            .filter(|b| !(same(b.rel, active_planet) || same(b.rel, active_star)))
            .collect();
        bodies.sort_by(|a, b| (b.radius / len(b.rel)).total_cmp(&(a.radius / len(a.rel))));
        bodies.truncate(MAX_BODIES);
        for (i, b) in bodies.iter().enumerate() {
            u.bodies[i] = v4(b.rel, b.radius as f32);
            u.body_color[i] = [b.color[0], b.color[1], b.color[2], if b.is_star { 1.0 } else { 0.0 }];
            u.body_light[i] = v4(b.light_rel, 0.0);
        }

        let hue_a = (self.seed & 0xFFFF) as f32 / 65535.0;
        let hue_b = (hue_a + 0.25 + ((self.seed >> 16) & 0xFF) as f32 / 255.0 * 0.3).fract();
        u.space = [hue_a, hue_b, bodies.len() as f32, 1.0];
        u.quality = [0.0, 220.0, 0.0, 0.0];
        u
    }

    fn set_grab(&mut self, grab: bool) {
        let w = self.renderer.window();
        if grab {
            let ok = w
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| w.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            w.set_cursor_visible(!ok);
            self.grabbed = ok;
        } else {
            let _ = w.set_cursor_grab(CursorGrabMode::None);
            w.set_cursor_visible(true);
            self.grabbed = false;
        }
    }

    fn on_key(&mut self, code: KeyCode, pressed: bool, repeat: bool, event_loop: &ActiveEventLoop) {
        if pressed {
            self.keys.insert(code);
        } else {
            self.keys.remove(&code);
        }
        if !pressed || repeat {
            return;
        }
        match code {
            KeyCode::Tab => self.hyperjump(),
            KeyCode::KeyN => self.new_universe(),
            KeyCode::KeyH => self.hud.visible = !self.hud.visible,
            KeyCode::KeyM => {
                if let Some(a) = &self.audio {
                    a.toggle_mute();
                }
            }
            KeyCode::BracketLeft => {
                self.auto_scale = false;
                let s = self.renderer.render_scale() - 0.125;
                self.renderer.set_render_scale(s);
            }
            KeyCode::BracketRight => {
                self.auto_scale = false;
                let s = self.renderer.render_scale() + 0.125;
                self.renderer.set_render_scale(s);
            }
            KeyCode::F12 => {
                let t = self.time();
                self.screenshot(t);
            }
            KeyCode::F11 => {
                let w = self.renderer.window();
                let fs = if w.fullscreen().is_some() { None } else { Some(Fullscreen::Borderless(None)) };
                w.set_fullscreen(fs);
            }
            KeyCode::Escape => {
                if self.grabbed {
                    self.set_grab(false);
                } else {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }
}

fn v4(v: V3, w: f32) -> [f32; 4] {
    [v[0] as f32, v[1] as f32, v[2] as f32, w]
}

fn c4(c: [f32; 3]) -> [f32; 4] {
    [c[0], c[1], c[2], 1.0]
}

fn center(s: &str, width: usize) -> String {
    format!("{:^width$}", s)
}

/// Centre `s` as if it were `full` characters long (keeps a typewriter line
/// from sliding sideways as it reveals).
fn center_pad(s: &str, full: usize, width: usize) -> String {
    let left = width.saturating_sub(full) / 2;
    format!("{}{}", " ".repeat(left), s)
}

use bytemuck::Zeroable;

// ---------------------------------------------------------------------------
// winit glue
// ---------------------------------------------------------------------------

struct App {
    options: Options,
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("procedural universe")
            .with_inner_size(PhysicalSize::new(1280, 720));
        let window = Arc::new(event_loop.create_window(attrs).expect("cannot create window"));
        let mut renderer = pollster::block_on(Renderer::new(window.clone(), event_loop.owned_display_handle()));
        if let Some(s) = self.options.scale {
            renderer.set_render_scale(s);
        }
        let seed = self.options.seed;
        let audio = if self.options.audio {
            let home = StarSystem::generate(seed, Sector::default()).expect("origin system");
            Audio::start(Soundscape::from_planet(&home.planets[0]))
        } else {
            None
        };
        let mut state = State::new(renderer, audio, seed, self.options.scale.is_none());
        state.orbit = self.options.orbit;
        let home = StarSystem::generate(seed, Sector::default()).expect("origin system");
        state.arrive_at(&home, 0);
        for _ in 0..self.options.jumps {
            state.hyperjump();
        }
        state.orbit = 2.8;
        state.capture = self.options.capture.clone();
        state.capture_size = self.options.capture_size;
        state.hud.visible = self.options.hud;
        window.request_redraw();
        self.state = Some(state);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.renderer.resize(size.width, size.height),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    state.on_key(code, event.state == ElementState::Pressed, event.repeat, event_loop);
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                if !state.grabbed {
                    state.set_grab(true);
                }
            }
            WindowEvent::Focused(false) => {
                state.keys.clear();
                state.set_grab(false);
            }
            WindowEvent::RedrawRequested => {
                state.frame(event_loop);
                state.renderer.window().request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_mut() {
            state.maybe_capture(event_loop);
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let (Some(state), DeviceEvent::MouseMotion { delta }) = (self.state.as_mut(), event) {
            if state.grabbed {
                state.mouse_delta.0 += delta.0;
                state.mouse_delta.1 += delta.1;
            }
        }
    }
}

fn main() {
    let options = Options::parse();
    eprintln!("seed 0x{:016X}", options.seed);
    let event_loop = EventLoop::new().expect("cannot create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App { options, state: None };
    event_loop.run_app(&mut app).expect("event loop error");
}
