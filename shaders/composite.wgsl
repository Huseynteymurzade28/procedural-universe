// Full-screen vertex stage shared by both passes, plus the composite pass:
// upscales the HDR scene, tonemaps, dithers and draws HUD text from glyph bits.

@vertex
fn vs_fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

struct Panel {
    // x, y: top-left in pixels; z: pixel scale; w: alpha
    rect: vec4<f32>,
    color: vec4<f32>,
    // x: offset into text words, y: columns, z: rows
    info: vec4<u32>,
};

struct Params {
    // xy: output size, z: 1 if shader must encode sRGB, w: time
    screen: vec4<f32>,
    panels: array<Panel, 3>,
};

const GLYPH_W: u32 = 5u;
const GLYPH_H: u32 = 7u;
const CELL_W: f32 = 6.0;
const CELL_H: f32 = 10.0;
// The font table (GLYPH_COUNT * GLYPH_H words) precedes the text codes.

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_smp: sampler;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> text: array<u32>;

fn glyph_bit(p: Panel, local: vec2<f32>) -> f32 {
    if (local.x < 0.0 || local.y < 0.0) {
        return 0.0;
    }
    let cell = vec2<u32>(floor(local / vec2<f32>(CELL_W, CELL_H)));
    if (cell.x >= p.info.y || cell.y >= p.info.z) {
        return 0.0;
    }
    let inner = vec2<u32>(local - vec2<f32>(cell) * vec2<f32>(CELL_W, CELL_H));
    if (inner.x >= GLYPH_W || inner.y >= GLYPH_H) {
        return 0.0;
    }
    let code = text[p.info.x + cell.y * p.info.y + cell.x];
    let row = text[code * GLYPH_H + inner.y];
    return f32((row >> (GLYPH_W - 1u - inner.x)) & 1u);
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn ign(p: vec2<f32>) -> f32 {
    // Interleaved gradient noise for dithering.
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_composite(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = frag.xy;
    let uv = px / params.screen.xy;
    var hdr = textureSampleLevel(scene_tex, scene_smp, uv, 0.0).rgb;

    // Gentle vignette.
    let v = uv - 0.5;
    hdr *= 1.0 - dot(v, v) * 0.45;

    var col = aces(hdr);

    for (var i = 0u; i < 3u; i++) {
        let p = params.panels[i];
        if (p.rect.w <= 0.0 || p.info.y == 0u) {
            continue;
        }
        let local = (px - p.rect.xy) / p.rect.z;
        // Soft dark backdrop behind the panel keeps text legible on bright skies.
        let size = vec2<f32>(f32(p.info.y) * CELL_W, f32(p.info.z) * CELL_H);
        let pad = 4.0;
        let outside = max(max(-pad - local, local - size - vec2<f32>(pad - 2.0)), vec2<f32>(0.0));
        let backdrop = 1.0 - smoothstep(0.0, 3.0, length(outside));
        col *= 1.0 - backdrop * p.rect.w * 0.4;
        let fg = glyph_bit(p, local);
        let shadow = glyph_bit(p, local - vec2<f32>(1.0, 1.0)) * (1.0 - fg);
        col = mix(col, col * 0.15, shadow * p.rect.w * 0.8);
        col = mix(col, p.color.rgb, fg * p.rect.w);
    }

    if (params.screen.z > 0.5) {
        col = to_srgb(col);
    }
    col += (ign(px + params.screen.w * 60.0) - 0.5) / 255.0;
    return vec4<f32>(col, 1.0);
}
