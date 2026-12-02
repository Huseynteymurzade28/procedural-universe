<div align="center">

<img src="docs/screenshots/banner.jpg" alt="Three procedurally generated planets" width="100%">

# procedural universe

**An infinite, explorable universe generated from a single 64-bit seed.**

Planets, skies, alien languages and ambient music are all computed in real time.
There are no textures, models, fonts or sound files; the whole universe comes from math.

![Rust](https://img.shields.io/badge/Rust-2021-b7410e?style=flat-square&logo=rust&logoColor=white)
![wgpu](https://img.shields.io/badge/wgpu-30-4b7bec?style=flat-square)
![Platform](https://img.shields.io/badge/Linux-Wayland%20%7C%20X11-2d3436?style=flat-square&logo=linux&logoColor=white)
![Assets](https://img.shields.io/badge/assets%20on%20disk-0%20bytes-20bf6b?style=flat-square)

</div>

---

## ✦ Highlights

- **Infinite and deterministic.** Space is divided into sectors, and each star system is a pure function of `(seed, x, y, z)`. Nothing is stored: systems are regenerated when you approach and forgotten when you leave. The same seed always gives the same universe.
- **Ray-marched worlds.** Planets are sphere-traced signed distance fields built from fBm, domain warping, ridged multifractals and craters, with oceans, lava seas, frozen seas, a cloud shell and single-scattering atmospheres.
- **Colours derived from physics.** The star's temperature sets the sunlight colour, a λ⁻⁴ scattering model sets the sky colour, and crust minerals set the rock strata. Vegetation takes the hue opposite the star's peak colour.
- **Alien languages.** Every planet has its own phonology, syllable rules and Markov phoneme table. It names its star, itself and its regions, and sends a native transmission when you reach orbit.
- **Generative music.** FM drones, additive pads and FM bells, plus filtered pink and brown wind noise. Gravity sets the drone pitch, temperature picks the musical mode, and atmospheric pressure controls the wind.
- **Precise at any distance.** The GPU only receives camera-relative coordinates, which are computed in `f64` from sector-plus-offset positions. Terrain noise is evaluated in planet-local space, so there's no jitter however far you fly.
- **Fast on integrated GPUs.** Dynamic resolution holds about 60 FPS, even on a laptop iGPU.

## ✦ Gallery

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/surface-coast.jpg" alt="Terran coastline"></td>
    <td width="50%"><img src="docs/screenshots/surface-ocean.jpg" alt="Open ocean"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Gourai</b> · terran coastline at dusk · <code>--jump 3 --orbit 1.015</code></sub></td>
    <td align="center"><sub><b>Gaba</b> · oceanic world under a white star · <code>--jump 9 --orbit 1.015</code></sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/surface-crystalline.jpg" alt="Crystalline dunes and craters"></td>
    <td><img src="docs/screenshots/surface-lava.jpg" alt="Lava rivers"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Nenaiaechae</b> · crystalline dunes and impact craters · <code>--jump 10 --orbit 1.015</code></sub></td>
    <td align="center"><sub><b>Shaadaa</b> · volcanic lowlands with lava rivers · <code>--jump 6 --orbit 1.015</code></sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/surface-highlands.jpg" alt="Desert highlands with a moon"></td>
    <td><img src="docs/screenshots/surface-dusk.jpg" alt="Golden dusk"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Khuku</b> · desert highlands, sister planet overhead · <code>--jump 7 --orbit 1.015</code></sub></td>
    <td align="center"><sub><b>Saeas</b> · golden haze of a cold red dwarf · <code>--jump 11 --orbit 1.015</code></sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/orbit-terran.jpg" alt="Terran planet from orbit"></td>
    <td><img src="docs/screenshots/orbit-volcanic.jpg" alt="Volcanic planet from orbit"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Gourai</b> from orbit, sun glinting on the sea · <code>--jump 3</code></sub></td>
    <td align="center"><sub><b>Kiunuae</b> · volcanic world around a 27 000 K star · <code>--jump 5</code></sub></td>
  </tr>
</table>

### HUD and native transmissions

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/hud-orbit.jpg" alt="HUD in orbit"></td>
    <td width="50%"><img src="docs/screenshots/hud-transmission.jpg" alt="Native transmission"></td>
  </tr>
  <tr>
    <td align="center"><sub>Seed, sector, native names, physics and the current musical mode</sub></td>
    <td align="center"><sub>Each planet greets you in its own generated language</sub></td>
  </tr>
</table>

> Every image above was rendered by the engine itself with the default seed `0x5EED2026DE305CE0`, so you can reproduce each one exactly with the command in its caption.

## ✦ Quick start

```sh
git clone https://github.com/Huseynteymurzade28/procedural-universe
cd procedural-universe
cargo run --release
```

On first launch, **click the window** to capture the mouse, then fly with **WASD**. Press **Tab** to jump to a new star system.

**Requirements:** Linux (Wayland or X11) with Vulkan or OpenGL ES 3, and the ALSA headers (`alsa-lib` on Arch, `libasound2-dev` on Debian/Ubuntu). Audio also works through PipeWire and PulseAudio.

```sh
cargo run --release -- --seed 0xC0FFEE              # any hex or decimal number
cargo run --release -- --seed "hello world"         # or any text
cargo run --release -- --jump 3 --orbit 1.02        # start skimming a planet's surface
```

## ✦ Controls

| Key | Action | | Key | Action |
| :-: | --- | --- | :-: | --- |
| `Click` | Capture mouse | | `Tab` | Hyperspace jump (same universe) |
| `Mouse` | Look | | `N` | New universe (new seed) |
| `W A S D` | Fly | | `H` | Toggle HUD |
| `Space` / `C` | Up / down | | `M` | Mute music |
| `Q` / `E` | Roll | | `[` / `]` | Render resolution |
| `Shift` | 10× boost | | `F11` | Fullscreen |
| `Esc` | Release mouse, then quit | | `F12` | Screenshot (`.ppm`) |

Flight speed scales with altitude, so the same keys work for skimming over mountains and for crossing between stars. Inside an atmosphere the camera slowly levels itself to the horizon. Terrain collision uses a CPU copy of the GPU's height function.

> **Tab or N?** `Tab` keeps the seed and moves you to another star system *in the same universe*: go back to those coordinates and you'll find the same planets. `N` replaces the seed itself, which gives you an *entirely different universe*.

## ✦ Command line

| Option | Description |
| --- | --- |
| `--seed <value>` | Universe seed: `0x…` hex, decimal, or any text (hashed) |
| `--jump <n>` | Make *n* deterministic hyperspace jumps on start |
| `--orbit <radii>` | Arrival distance in planet radii (`1.01` = at the surface) |
| `--scale <0.25–1>` | Fixed render scale (turns off dynamic resolution) |
| `--no-audio` | Start without the synthesizer |
| `--no-hud` | Start with the HUD hidden |
| `--capture <file.ppm> <secs>` | Render a frame offscreen after *secs*, save it and quit |
| `--capture-size <W>x<H>` | Resolution for `--capture` |

## ✦ How it works

```
 seed ──► SplitMix64 spatial hash (seed, sector x, y, z)
            │
            ├─► star: temperature → black-body colour, luminosity
            ├─► planets: orbit → flux → temperature, pressure, gravity → class
            │              └─► terrain, ocean, atmosphere and mineral palettes ──► GPU uniforms
            ├─► language: phonology + syllable templates + Markov table ──► names, transmission
            └─► soundscape: mode, drone root, LFO rate, wind ──► cpal audio thread

 every frame: rebuild the 5×5×5 sectors around the camera → nearest planet is ray-marched,
              the rest are drawn as analytic spheres, glowing suns and points
```

| Module | Responsibility |
| --- | --- |
| [`src/seed.rs`](src/seed.rs) | Hashing, sector coordinates, on-the-fly star system and planet generation |
| [`shaders/universe.frag`](shaders/universe.frag) | Sphere tracer: terrain SDF, oceans, clouds, atmospheric scattering, space background |
| [`src/renderer.rs`](src/renderer.rs) | wgpu: HDR scene pass at adaptive resolution, composite pass, offscreen capture |
| [`shaders/composite.wgsl`](shaders/composite.wgsl) | Upscaling, ACES tonemapping, dithering, bitmap-font HUD |
| [`src/terrain.rs`](src/terrain.rs) | CPU copy of the shader's height function (altitude and collision) |
| [`src/linguistics.rs`](src/linguistics.rs) | Procedural phonology and Markov word generation |
| [`src/audio.rs`](src/audio.rs) | Real-time FM/additive synthesizer with filtered noise and a ping-pong delay |
| [`src/hud.rs`](src/hud.rs) | 5×7 bitmap font, defined as code |
| [`src/camera.rs`](src/camera.rs) | Quaternion 6-DOF camera |

**Noise.** At startup the engine generates a 64³ lattice of Perlin gradients from a fixed seed and uploads it as a 3D texture. This replaces eight integer hashes per noise sample with cached texel reads, which is about 5× faster on integrated GPUs. The CPU terrain copy reads the same table.

**Atmosphere.** Single scattering with 12 primary samples, separate Rayleigh and Mie terms, an analytic estimate of sunlight transmittance and the planet's shadow. This produces sunsets, limb glow and distance haze.

## ✦ Build profiles

```sh
cargo build --release          # demoscene profile: opt-level="z", fat LTO, 1 codegen unit, panic=abort, stripped
cargo build --profile fast     # the same with opt-level=3
cargo test                     # determinism, synthesizer bounds, offline naga validation of both shaders
```

<div align="center">
<sub>Made with Rust, wgpu and a lot of noise functions.</sub>
</div>
