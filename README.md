# procedural-universe

A zero-asset, deterministic procedural universe and demoscene engine in Rust.
Every star system, planet surface, sky, alien language and piece of music is
computed from a single 64-bit seed. There are no textures, models, fonts or
audio files on disk, and both shaders are embedded in the binary.

## Run

```sh
cargo run --release                      # default seed
cargo run --release -- --seed 0xC0FFEE   # hex, decimal, or any text
cargo run --release -- --jump 5          # start after 5 hyperspace jumps
```

Linux (Wayland or X11) with Vulkan or OpenGL ES 3. Audio goes through ALSA, so
PipeWire and PulseAudio also work. Build dependencies: `alsa-lib` headers
(`libasound2-dev` / `alsa-lib`).

| Option | Meaning |
| --- | --- |
| `--seed <v>` | Universe seed: `0x…` hex, decimal, or any text (hashed) |
| `--jump <n>` | Perform *n* deterministic hyperspace jumps at start |
| `--orbit <r>` | Arrival distance in planet radii (`1.01` = skim the surface) |
| `--scale <s>` | Fixed internal render scale 0.25–1 (disables auto-resolution) |
| `--no-audio` | Disable the synthesizer |
| `--capture <file.ppm> <secs>` | Render a screenshot offscreen after *secs* and quit |

## Controls

| Key | Action |
| --- | --- |
| Click | Capture the mouse |
| Mouse | Look (yaw and pitch) |
| `W` `A` `S` `D` | Fly forward, left, back, right |
| `Space` / `C` (or `Ctrl`) | Up / down |
| `Q` / `E` | Roll |
| `Shift` | 10× boost |
| `Tab` | Hyperspace jump to a random star system |
| `N` | New universe (new seed) |
| `H` | Toggle HUD |
| `M` | Mute audio |
| `[` / `]` | Lower / raise render resolution (manual mode) |
| `F11` | Fullscreen |
| `F12` | Save a screenshot (`universe-<seed>-<n>.ppm`) |
| `Esc` | Release the mouse, then quit |

Flight speed scales with altitude, so the same keys work for skimming
mountains and for crossing between stars. Inside an atmosphere the camera
slowly levels itself to the horizon unless you are rolling.

## Architecture

| File | Role |
| --- | --- |
| `src/seed.rs` | SplitMix64 spatial hash `(seed, x, y, z)` → star systems, planets, physics, palettes. Systems are regenerated from coordinates every frame and never cached. |
| `shaders/universe.frag` | GLSL sphere tracer: fBm with domain warping and a ridged/hybrid multifractal, craters, oceans/lava/ice, cloud shell, single-scattering atmosphere, distant suns and planets, nebula and starfield. |
| `src/renderer.rs` | wgpu: HDR scene pass at an adaptive internal resolution, then a composite pass (upscale, ACES tonemap, dither, HUD). |
| `shaders/composite.wgsl` | Full-screen vertex stage, tonemapping and bitmap-font HUD text. |
| `src/terrain.rs` | CPU mirror of the shader height function, used for altitude, speed and collision. |
| `src/linguistics.rs` | Per-planet phonology, syllable templates and a Markov phoneme table → names and a two-line native transmission. |
| `src/audio.rs` | cpal synthesizer: FM drones, additive pads walking a planet-derived mode, FM bells, pink/brown wind through a state-variable filter, and a ping-pong delay. |
| `src/hud.rs` | 5×7 bitmap font defined in code. |
| `src/camera.rs` | Quaternion 6-DOF camera. |

**Precision.** Positions are an integer sector plus an `f64` offset. The GPU
only ever receives positions relative to the camera, and terrain noise is
evaluated in planet-local space. Precision therefore does not degrade however
far you fly.

**Noise.** At startup the engine generates a 64³ lattice of Perlin gradients
from a fixed seed and uploads it as a 3D texture. The same table drives the CPU
mirror, so the collision terrain matches the rendered terrain.

**Performance.** A dynamic-resolution controller holds about 60 FPS, even on
integrated GPUs, by adjusting the internal render scale.

## Build profiles

- `cargo build --release`: size-optimised demoscene build (`opt-level = "z"`,
  fat LTO, one codegen unit, `panic = "abort"`, stripped).
- `cargo build --profile fast`: the same, but with `opt-level = 3`.

`cargo test` checks determinism and the synthesizer's output bounds, and
compiles and validates both shaders offline with naga.
