#version 450
// Procedural universe fragment shader.
//
// Everything is computed per pixel: sphere-traced fBm/domain-warped planet
// terrain, analytic oceans, a cloud shell, single-scattering atmosphere,
// distant suns and planets, nebulae and a procedural starfield.
//
// Rendering is camera-relative: the camera always sits at the origin and the
// CPU sends positions relative to it (computed in f64), so no large world
// coordinates ever reach the GPU. Terrain noise is evaluated in planet-local
// space, which stays small and precise however far the explorer has flown.

layout(location = 0) out vec4 o_color;

#define MAX_BODIES 32

layout(set = 0, binding = 0) uniform Globals {
    vec4 u_res;        // xy: resolution, z: time, w: tan(fov/2)
    vec4 u_right;
    vec4 u_up;
    vec4 u_fwd;
    vec4 u_planet;     // xyz: centre relative to camera, w: radius
    vec4 u_terrain;    // x: amplitude (fraction of R), y: sea level, z: atmosphere height, w: atmosphere density
    vec4 u_shape;      // x: craters, y: warp, z: roughness, w: ice line
    vec4 u_noise;      // xyz: noise offset, w: class id
    vec4 u_misc;       // x: cloud cover, y: ocean emissive, z: mie, w: has planet
    vec4 u_star;       // xyz: star centre relative to camera, w: radius
    vec4 u_star_color; // rgb, w: intensity
    vec4 u_rayleigh;
    vec4 u_ocean;
    vec4 u_snow;
    vec4 u_strata[4];  // beach, lowland, rock, highland
    vec4 u_space;      // x, y: nebula hues, z: body count, w: exposure
    vec4 u_quality;    // x: octave bias, y: max march steps
    vec4 u_bodies[MAX_BODIES];     // xyz: centre relative to camera, w: radius
    vec4 u_body_color[MAX_BODIES]; // rgb, w: 1 = star, 0 = planet
    vec4 u_body_light[MAX_BODIES]; // xyz: illuminating star relative to camera
};

layout(set = 0, binding = 1) uniform texture3D u_noise_tex;
layout(set = 0, binding = 2) uniform sampler u_noise_smp;

#define NOISE_MASK 63
#define PI 3.14159265
#define CLASS_ARCTIC 3.0
#define CLASS_VOLCANIC 4.0
#define CLASS_CRYSTAL 7.0

// ---------------------------------------------------------------------------
// Hashing & noise (integer hash: no sin(), no precision drift)
// ---------------------------------------------------------------------------

uvec3 pcg3d(uvec3 v) {
    v = v * uvec3(1664525u) + uvec3(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> uvec3(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

vec3 hash33(ivec3 c) {
    uvec3 h = pcg3d(uvec3(c));
    return vec3(h >> uvec3(8u)) * (1.0 / 16777216.0);
}

// Gradient (Perlin) noise. Lattice gradients come from a small seeded 3D
// texture generated at startup (never loaded from disk), replacing eight
// integer hashes per sample with eight cached texel fetches. Range ~[-1, 1].
vec3 latticeGrad(ivec3 c) {
    return texelFetch(sampler3D(u_noise_tex, u_noise_smp), c & ivec3(NOISE_MASK), 0).rgb * 2.0 - 1.0;
}

float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = p - i;
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    ivec3 c = ivec3(i);
    float n000 = dot(latticeGrad(c), f);
    float n100 = dot(latticeGrad(c + ivec3(1, 0, 0)), f - vec3(1.0, 0.0, 0.0));
    float n010 = dot(latticeGrad(c + ivec3(0, 1, 0)), f - vec3(0.0, 1.0, 0.0));
    float n110 = dot(latticeGrad(c + ivec3(1, 1, 0)), f - vec3(1.0, 1.0, 0.0));
    float n001 = dot(latticeGrad(c + ivec3(0, 0, 1)), f - vec3(0.0, 0.0, 1.0));
    float n101 = dot(latticeGrad(c + ivec3(1, 0, 1)), f - vec3(1.0, 0.0, 1.0));
    float n011 = dot(latticeGrad(c + ivec3(0, 1, 1)), f - vec3(0.0, 1.0, 1.0));
    float n111 = dot(latticeGrad(c + ivec3(1, 1, 1)), f - vec3(1.0, 1.0, 1.0));
    float x00 = mix(n000, n100, u.x);
    float x10 = mix(n010, n110, u.x);
    float x01 = mix(n001, n101, u.x);
    float x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z) * 1.6;
}

// Octave rotation breaks up lattice-aligned artifacts.
vec3 octaveStep(vec3 p) {
    mat3 m = mat3(0.00, 0.80, 0.60,
                 -0.80, 0.36, -0.48,
                 -0.60, -0.48, 0.64);
    return m * p * 2.03;
}

// fBm with a fractional octave count (the last octave fades in smoothly so
// level-of-detail changes never pop).
float fbm(vec3 p, float octaves, float gain) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 12; i++) {
        float fi = float(i);
        if (fi >= octaves) {
            break;
        }
        float w = clamp(octaves - fi, 0.0, 1.0);
        sum += noise3(p) * amp * w;
        amp *= gain;
        p = octaveStep(p);
    }
    return sum;
}

// Ridged multifractal: sharp mountain crests, detail weighted by the slope
// of previous octaves.
float ridged(vec3 p, float octaves, float gain) {
    float sum = 0.0;
    float amp = 0.5;
    float prev = 1.0;
    for (int i = 0; i < 14; i++) {
        float fi = float(i);
        if (fi >= octaves) {
            break;
        }
        float w = clamp(octaves - fi, 0.0, 1.0);
        float v = noise3(p);
        // Hybrid multifractal: ridged crests for the large forms, plain fBm
        // for fine octaves (fine ridges read as a scratchy crest network).
        float r = 1.0 - sqrt(v * v + 0.02);
        r = r * r;
        float n = mix(r, 0.45 + 0.35 * v, smoothstep(2.5, 4.5, fi));
        sum += n * amp * prev * w;
        prev = clamp(n * 1.6, 0.0, 1.0);
        amp *= gain;
        p = octaveStep(p);
    }
    return sum;
}

// Impact craters from a jittered 3D cell lattice. A crater's influence
// (< 0.65 cells) never reaches past the nearest neighbour on each axis, so
// only the 2x2x2 block of cells around the sample needs checking.
float craters(vec3 p) {
    vec3 i = floor(p);
    vec3 f = p - i;
    ivec3 o = ivec3(step(vec3(0.5), f)) - ivec3(1);
    float bowl = 0.0;
    float rims = 0.0;
    for (int z = 0; z <= 1; z++) {
        for (int y = 0; y <= 1; y++) {
            for (int x = 0; x <= 1; x++) {
                ivec3 cell = o + ivec3(x, y, z);
                ivec3 c = ivec3(i) + cell;
                vec3 h = hash33(c + ivec3(7919, 104729, 1299709));
                if (h.z > 0.55) {
                    continue;
                }
                vec3 centre = vec3(cell) + 0.15 + 0.7 * h;
                float r = 0.2 + 0.2 * h.x;
                float d = length(centre - f) / r;
                if (d < 1.6) {
                    float fade = 1.0 - smoothstep(1.2, 1.6, d);
                    bowl = min(bowl, d < 1.0 ? (d * d - 1.0) * 0.9 : 0.0);
                    rims = max(rims, exp(-(d - 1.0) * (d - 1.0) * 14.0) * 0.35 * fade);
                }
            }
        }
    }
    return bowl + rims;
}

// ---------------------------------------------------------------------------
// Planet terrain
// ---------------------------------------------------------------------------

// Normalised terrain height at unit direction `n` (roughly [-1.2, 1.5]).
float heightAt(vec3 n, float octaves) {
    vec3 q = n * 2.0 + u_noise.xyz;
    vec3 q0 = q;
    vec3 w = vec3(noise3(q * 1.7),
                  noise3(q * 1.7 + vec3(5.2, 1.3, 7.1)),
                  noise3(q * 1.7 + vec3(2.9, 8.3, 3.7)));
    q += w * u_shape.y * 0.5;

    float continents = fbm(q, 5.0, 0.5) * 1.7;
    float mask = smoothstep(-0.05, 0.55, continents);
    float mountains = ridged(q * 2.5, octaves, u_shape.z);
    float h = continents * 0.55 + mountains * mix(0.12, 0.85, mask) - 0.18;

    if (u_shape.x > 0.01) {
        h += craters(q0 * 5.0) * u_shape.x * 0.35;
        if (octaves > 6.0) {
            h += craters(q0 * 17.0 + 31.0) * u_shape.x * 0.12;
        }
    }
    return clamp(h, -1.4, 1.5);
}

float planetRadius() { return u_planet.w; }
float terrainAmp() { return u_planet.w * u_terrain.x; }
float seaRadius() { return u_planet.w * (1.0 + u_terrain.x * u_terrain.y); }
bool hasOcean() { return u_terrain.y > -1.5; }
float planetClass() { return u_noise.w; }

// Octaves needed so the finest detail is about two pixels wide at distance t.
float lodOctaves(float t, float pixAngle) {
    float pix = max(t * pixAngle, 1e-4);
    float o = log2(planetRadius() / (5.0 * 3.5 * pix)) + u_quality.x;
    return clamp(o, 2.0, 13.0);
}

float sdTerrain(vec3 p, float octaves) {
    float r = length(p);
    float h = heightAt(p / r, octaves);
    return r - planetRadius() - terrainAmp() * h;
}

// Surface normal from the height field: two extra height samples along the
// tangent plane (h0 is already known from shading).
vec3 terrainNormal(vec3 up, float h0, float octaves, float eps) {
    vec3 t1 = normalize(cross(up, abs(up.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 t2 = cross(up, t1);
    float a = eps / planetRadius();
    float h1 = heightAt(normalize(up + t1 * a), octaves);
    float h2 = heightAt(normalize(up + t2 * a), octaves);
    float k = terrainAmp() / eps;
    return normalize(up - t1 * (h1 - h0) * k - t2 * (h2 - h0) * k);
}

// Ray/sphere intersection: (near, far), or (-1, -1) on a miss.
vec2 raySphere(vec3 ro, vec3 rd, float r) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - r * r;
    float disc = b * b - c;
    if (disc < 0.0) {
        return vec2(-1.0);
    }
    float s = sqrt(disc);
    return vec2(-b - s, -b + s);
}

// Sphere-trace the terrain between t0 and t1. Returns hit distance or -1.
float marchTerrain(vec3 ro, vec3 rd, float t0, float t1, float pixAngle) {
    float t = t0;
    float ampR = max(terrainAmp(), 1e-3);
    float dPrev = ampR;
    int maxSteps = int(u_quality.y);
    for (int i = 0; i < 400; i++) {
        if (i >= maxSteps || t > t1) {
            break;
        }
        vec3 p = ro + rd * t;
        // Octaves are limited both by pixel footprint and by how far we
        // still are from the surface: fine detail cannot matter yet.
        float oct = min(lodOctaves(t, pixAngle), log2(ampR / max(dPrev, 1e-4)) + 3.0);
        oct = max(oct, 2.0);
        float d = sdTerrain(p, oct);
        float eps = max(t * pixAngle * 0.6, 1e-3);
        if (d < eps) {
            return t;
        }
        dPrev = d;
        t += max(d * (d > ampR ? 0.9 : 0.6), eps * 0.5);
    }
    return dPrev < ampR * 0.02 && t <= t1 ? t : -1.0;
}

float terrainShadow(vec3 p, vec3 L, float pixAngle) {
    float ampR = terrainAmp();
    float res = 1.0;
    float t = ampR * 0.01;
    for (int i = 0; i < 18; i++) {
        float d = sdTerrain(p + L * t, 4.0);
        res = min(res, 10.0 * d / t);
        if (res < 0.01) {
            break;
        }
        t += clamp(d, ampR * 0.04, ampR * 0.8);
        if (t > ampR * 8.0) {
            break;
        }
    }
    return clamp(res, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Atmosphere (single scattering)
// ---------------------------------------------------------------------------

vec3 betaRayleigh() {
    float H = planetRadius() * u_terrain.z;
    return u_rayleigh.rgb * u_terrain.w * 2.6 / H;
}

vec3 betaMie() {
    float H = planetRadius() * u_terrain.z;
    return vec3(u_misc.z * u_terrain.w * 8.0 / H);
}

// Approximate transmittance from a point at radius r toward the sun.
vec3 sunTransmittance(float r, float mu) {
    float H = planetRadius() * u_terrain.z;
    float hf = max((r - planetRadius()) / H, 0.0);
    float horizon = -sqrt(max(0.0, 1.0 - (planetRadius() * planetRadius()) / (r * r)));
    float vis = smoothstep(horizon - 0.03, horizon + 0.05, mu);
    float airmass = 1.0 / (max(mu - horizon, 0.0) + 0.08);
    vec3 od = betaRayleigh() * exp(-hf / 0.25) * 0.25 * H + betaMie() * exp(-hf / 0.08) * 0.08 * H;
    return exp(-od * min(airmass, 14.0)) * vis;
}

void atmosphere(vec3 ro, vec3 rd, float t0, float t1, vec3 L, vec3 sun,
                out vec3 inscatter, out vec3 trans) {
    inscatter = vec3(0.0);
    trans = vec3(1.0);
    if (u_terrain.w <= 0.0 || t1 <= t0) {
        return;
    }
    float R = planetRadius();
    float H = R * u_terrain.z;
    vec3 bR = betaRayleigh();
    vec3 bM = betaMie();
    const int STEPS = 12;
    float ds = (t1 - t0) / float(STEPS);
    vec3 odR = vec3(0.0);
    vec3 odM = vec3(0.0);
    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);
    for (int i = 0; i < STEPS; i++) {
        vec3 p = ro + rd * (t0 + (float(i) + 0.5) * ds);
        float r = length(p);
        float hf = max((r - R) / H, 0.0);
        float dR = exp(-hf / 0.25);
        float dM = exp(-hf / 0.08);
        odR += bR * dR * ds;
        odM += bM * dM * ds;
        vec3 tl = sunTransmittance(r, dot(p / r, L));
        vec3 t = exp(-(odR + odM * 1.1)) * tl;
        sumR += dR * t * ds;
        sumM += dM * t * ds;
    }
    float mu = dot(rd, L);
    float phaseR = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
    float g = 0.76;
    float phaseM = 3.0 / (8.0 * PI) * ((1.0 - g * g) * (1.0 + mu * mu)) /
                   ((2.0 + g * g) * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
    inscatter = sun * (sumR * bR * phaseR + sumM * bM * phaseM) * 5.0;
    trans = exp(-(odR + odM * 1.1));
}

// ---------------------------------------------------------------------------
// Clouds
// ---------------------------------------------------------------------------

float cloudRadius() {
    return planetRadius() * (1.0 + max(u_terrain.x * 1.7, u_terrain.z * 0.22));
}

float cloudDensity(vec3 n) {
    float a = u_res.z * 0.004;
    float c = cos(a);
    float s = sin(a);
    vec3 m = vec3(c * n.x - s * n.z, n.y, s * n.x + c * n.z);
    vec3 q = m * 3.0 + u_noise.zxy * 0.7 + 13.0;
    float w = fbm(q * 0.8, 3.0, 0.5);
    float f = fbm(q + w * 1.4 + vec3(0.0, u_res.z * 0.002, 0.0), 6.0, 0.55) * 0.5 + 0.5;
    float cover = u_misc.x;
    return smoothstep(1.0 - cover, 1.0 - cover + 0.22, f);
}

// ---------------------------------------------------------------------------
// Surface shading
// ---------------------------------------------------------------------------

vec3 skyAmbient(vec3 up, vec3 L, vec3 sun) {
    float day = clamp(dot(up, L) * 0.6 + 0.4, 0.0, 1.0);
    return (u_rayleigh.rgb * min(u_terrain.w, 1.5) * 0.25 + 0.015) * sun * day * 0.2 + vec3(0.004);
}

vec3 shadeLand(vec3 p, vec3 rd, vec3 L, vec3 sun, float pixAngle, float t) {
    float r = length(p);
    vec3 up = p / r;
    float oct = lodOctaves(t, pixAngle);
    float h = heightAt(up, oct);
    vec3 nrm = terrainNormal(up, h, oct, max(t * pixAngle, 0.002));
    float slope = dot(nrm, up);
    float klass = planetClass();

    float band = noise3(up * 60.0 + h * 3.0) * 0.5 + noise3(up * 400.0) * 0.1 * smoothstep(planetRadius() * 0.06, planetRadius() * 0.01, t);
    float sea = hasOcean() ? u_terrain.y : -1.2;
    vec3 c = u_strata[1].rgb;
    c = mix(u_strata[0].rgb, c, smoothstep(sea + 0.02, sea + 0.09, h + band * 0.03));
    c = mix(c, u_strata[2].rgb, smoothstep(0.2, 0.5, h + band * 0.12));
    c = mix(c, u_strata[3].rgb, smoothstep(0.55, 0.9, h + band * 0.18));
    vec3 rock = mix(u_strata[2].rgb, u_strata[3].rgb, 0.5 + 0.5 * band) * 0.8;
    c = mix(c, rock, smoothstep(0.86, 0.62, slope));
    c *= 0.9 + 0.2 * band;

    float lat = abs(up.y);
    float snow = smoothstep(u_shape.w, u_shape.w + 0.06, lat + max(h, 0.0) * 0.32 + band * 0.04);
    snow *= smoothstep(0.55, 0.8, slope);
    c = mix(c, u_snow.rgb, snow);

    float ndl = max(dot(nrm, L), 0.0);
    // Self-shadowing only matters (and is only affordable) up close.
    float shadowFade = smoothstep(planetRadius() * 0.5, planetRadius() * 0.25, t);
    float shadow = ndl > 0.0
        ? (shadowFade > 0.0 ? mix(1.0, terrainShadow(p + up * terrainAmp() * 0.002, L, pixAngle), shadowFade) : 1.0)
        : 0.0;
    if (u_misc.x > 0.0) {
        shadow *= 1.0 - 0.6 * cloudDensity(normalize(up + L * 0.02));
    }
    vec3 sunLight = sun * sunTransmittance(r, dot(up, L));
    vec3 col = c * (sunLight * ndl * shadow + skyAmbient(up, L, sun) * (0.6 + 0.4 * slope));

    // Specular sheen on ice and crystal.
    vec3 hv = normalize(L - rd);
    float glossy = snow * 0.4 + (klass == CLASS_CRYSTAL ? 1.0 : 0.0);
    col += sunLight * shadow * glossy * pow(max(dot(nrm, hv), 0.0), klass == CLASS_CRYSTAL ? 90.0 : 30.0) * 0.6;

    // Volcanic worlds glow through cracks in their crust.
    if (klass == CLASS_VOLCANIC) {
        float crack = 1.0 - abs(noise3(up * 90.0 + u_noise.xyz));
        float lowland = smoothstep(0.6, 0.1, h);
        crack = smoothstep(0.955, 0.995, crack) * lowland;
        // Thin cracks alias into speckle from afar: fade them into an even glow.
        float near = smoothstep(planetRadius() * 0.5, planetRadius() * 0.1, t);
        col += u_ocean.rgb * mix(0.06 * lowland, crack, near) * 3.0;
    }
    return col;
}

vec3 shadeOcean(vec3 p, vec3 rd, vec3 L, vec3 sun, float t) {
    float r = length(p);
    vec3 up = p / r;
    float time = u_res.z;
    float depth = u_terrain.y - heightAt(up, 6.0);
    vec3 sunLight = sun * sunTransmittance(r, dot(up, L));
    vec3 amb = skyAmbient(up, L, sun);

    if (u_misc.y > 0.5) {
        // Lava sea: emissive with a slowly churning crust.
        float crust = fbm(up * 120.0 + vec3(0.0, time * 0.01, 0.0), 4.0, 0.55);
        float glow = smoothstep(0.25, -0.2, crust);
        float flicker = 0.8 + 0.2 * noise3(up * 30.0 + time * 0.2);
        return mix(vec3(0.04, 0.03, 0.03) * (sunLight * max(dot(up, L), 0.0) + amb),
                   u_ocean.rgb * 4.0 * flicker, glow);
    }

    // Small analytic waves (fade out with distance to prevent shimmering).
    float waveFade = exp(-t / (planetRadius() * 0.08));
    vec3 wp = up * planetRadius() * 0.4;
    vec3 wn = vec3(noise3(wp + vec3(time * 0.4, 0.0, 0.0)),
                   noise3(wp + vec3(0.0, time * 0.35, 11.0)),
                   noise3(wp + vec3(7.0, 0.0, time * 0.3)));
    float waveAmp = planetClass() == CLASS_ARCTIC ? 0.0 : 0.12;
    vec3 nrm = normalize(up + (wn - up * dot(wn, up)) * waveAmp * waveFade);

    if (planetClass() == CLASS_ARCTIC) {
        // Frozen sea: rough pale ice with pressure ridges.
        float ridge = 1.0 - abs(noise3(up * 300.0));
        vec3 ice = u_ocean.rgb * (0.85 + 0.15 * ridge);
        return ice * (sunLight * max(dot(nrm, L), 0.0) + amb);
    }

    float cosI = max(dot(-rd, nrm), 0.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - cosI, 5.0);
    vec3 deep = u_ocean.rgb * 0.25;
    vec3 shallow = mix(u_ocean.rgb * 1.4, u_strata[0].rgb, 0.25);
    vec3 water = mix(shallow, deep, smoothstep(0.0, 0.35, depth));
    vec3 body = water * (sunLight * max(dot(up, L), 0.0) * 0.6 + amb);
    // Reflected sky: zenith tint from Rayleigh colour, whiter toward horizon.
    vec3 rr = reflect(rd, nrm);
    float elev = clamp(dot(rr, up), 0.0, 1.0);
    vec3 zenith = u_rayleigh.rgb / max(max(u_rayleigh.r, u_rayleigh.g), u_rayleigh.b);
    vec3 skyRefl = mix(vec3(0.8) + zenith * 0.2, zenith * 0.6, sqrt(elev));
    float day = clamp(dot(up, L) * 2.0 + 0.3, 0.0, 1.0);
    vec3 refl = skyRefl * sun * day * 0.12 * min(u_terrain.w + 0.2, 1.0);
    vec3 hv = normalize(L - rd);
    float spec = pow(max(dot(nrm, hv), 0.0), 300.0) * 3.0;
    vec3 col = mix(body, refl, fresnel) + sunLight * spec;
    col += u_ocean.rgb * u_misc.y * 0.6; // faint chemical glow (toxic seas)
    return col;
}

// ---------------------------------------------------------------------------
// Space background
// ---------------------------------------------------------------------------

vec3 hueColor(float h) {
    return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
}

vec3 starfield(vec3 rd, float pixAngle) {
    vec3 col = vec3(0.0);
    for (int layer = 0; layer < 3; layer++) {
        float scale = 90.0 * (1.0 + float(layer) * 1.9);
        vec3 p = rd * scale;
        ivec3 c = ivec3(floor(p));
        vec3 h = hash33(c + ivec3(layer * 977 + int(u_space.x * 1000.0), 0, 0));
        if (h.x < 0.022) {
            vec3 h2 = hash33(c + ivec3(13, 71, 29));
            vec3 sp = normalize(vec3(c) + 0.2 + 0.6 * h2);
            float ang = length(rd - sp);
            float size = pixAngle * (0.7 + h.y * 0.8);
            float b = exp(-(ang * ang) / (size * size)) * (0.05 + pow(h.z, 6.0) * 2.0);
            vec3 tint = mix(vec3(1.0, 0.75, 0.55), vec3(0.65, 0.8, 1.0), h.y);
            col += tint * b;
        }
    }
    return col;
}

vec3 nebula(vec3 rd) {
    float a = u_space.x * 6.2831;
    vec3 gp = normalize(vec3(sin(a), 1.2, cos(a)));
    float band = exp(-pow(dot(rd, gp) * 3.0, 2.0));
    vec3 q = rd * 2.2 + vec3(u_space.x, u_space.y, u_space.x + u_space.y) * 37.0;
    float n1 = fbm(q, 4.0, 0.55) * 0.5 + 0.5;
    float n2 = fbm(q * 2.1 + n1 * 1.5, 3.0, 0.5) * 0.5 + 0.5;
    vec3 c1 = hueColor(u_space.x);
    vec3 c2 = hueColor(u_space.y);
    vec3 neb = mix(c1, c2, n2) * pow(n1, 3.0) * 0.06;
    float dust = smoothstep(0.45, 0.75, n2);
    vec3 milky = vec3(0.9, 0.85, 0.8) * band * (0.025 + 0.03 * n1) * (1.0 - dust * 0.8);
    return neb * (0.4 + band) + milky;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

void main() {
    vec2 res = u_res.xy;
    vec2 uv = (gl_FragCoord.xy - 0.5 * res) / res.y;
    uv.y = -uv.y;
    float tanH = u_res.w;
    vec3 rd = normalize(u_fwd.xyz + (uv.x * u_right.xyz + uv.y * u_up.xyz) * 2.0 * tanH);
    float pixAngle = 2.0 * tanH / res.y;

    vec3 col = vec3(0.0);
    float tHit = 1e30;

    // --- distant bodies (stars glow, planets are lit discs) ---------------
    int count = int(u_space.z);
    vec3 glow = vec3(0.0);
    for (int i = 0; i < MAX_BODIES; i++) {
        if (i >= count) {
            break;
        }
        vec4 b = u_bodies[i];
        vec4 bc = u_body_color[i];
        float dist = length(b.xyz);
        vec3 dir = b.xyz / dist;
        float angR = b.w / dist;
        float ang = length(rd - dir);
        if (bc.w > 0.5) {
            float disc = smoothstep(angR * 1.02, angR * 0.9, ang);
            float halo = angR * angR / (ang * ang + angR * angR * 0.05) * 0.08;
            float point = exp(-ang * ang / (pixAngle * pixAngle * 1.5)) * 2.0;
            glow += bc.rgb * (disc * 30.0 + min(halo, 8.0) + point);
        } else {
            vec2 ts = raySphere(-b.xyz, rd, b.w);
            if (ts.x > 0.0 && ts.x < tHit) {
                vec3 hp = rd * ts.x;
                vec3 n = normalize(hp - b.xyz);
                vec3 Lb = normalize(u_body_light[i].xyz - hp);
                vec3 rim = bc.rgb * pow(1.0 - max(dot(n, -rd), 0.0), 3.0) * 0.3;
                col = bc.rgb * (max(dot(n, Lb), 0.0) * 2.0 + 0.01) + rim * max(dot(n, Lb) + 0.3, 0.0);
                tHit = ts.x;
            } else if (angR < pixAngle) {
                float point = exp(-ang * ang / (pixAngle * pixAngle));
                glow += bc.rgb * point * clamp(angR / pixAngle, 0.15, 1.0) * 0.6;
            }
        }
    }

    // --- active star ------------------------------------------------------
    vec3 sun = u_star_color.rgb * u_star_color.w;
    float starDist = length(u_star.xyz);
    vec3 starDir = u_star.xyz / starDist;
    float starAng = length(rd - starDir);
    float starAngR = u_star.w / starDist;
    vec3 starGlow = u_star_color.rgb * (
        smoothstep(starAngR * 1.02, starAngR * 0.95, starAng) * 40.0 +
        min(starAngR * starAngR / (starAng * starAng + 1e-7) * 0.25, 30.0) +
        exp(-starAng * 6.0) * 0.15);

    // --- active planet ------------------------------------------------------
    vec3 trans = vec3(1.0);
    vec3 inscatter = vec3(0.0);
    bool planetHit = false;
    if (u_misc.w > 0.5) {
        vec3 ro = -u_planet.xyz;
        float R = planetRadius();
        vec3 L = normalize(u_star.xyz - u_planet.xyz);
        float Ra = R * (1.0 + u_terrain.z);
        float Rb = R + terrainAmp() * 1.55;
        vec2 ta = raySphere(ro, rd, max(Ra, Rb));
        if (ta.y > 0.0) {
            float tSurf = -1.0;
            bool ocean = false;
            vec2 tb = raySphere(ro, rd, Rb);
            float tOcean = 1e30;
            if (hasOcean()) {
                vec2 to = raySphere(ro, rd, seaRadius());
                if (to.y > 0.0) {
                    tOcean = to.x > 0.0 ? to.x : 1e30;
                }
            }
            if (tb.y > 0.0) {
                float tEnd = min(tb.y, tOcean);
                tSurf = marchTerrain(ro, rd, max(tb.x, 0.0), tEnd, pixAngle);
            }
            if (tSurf < 0.0 && tOcean < 1e29) {
                tSurf = tOcean;
                ocean = true;
            }
            if (tSurf > 0.0 && tSurf < tHit) {
                vec3 p = ro + rd * tSurf;
                col = ocean ? shadeOcean(p, rd, L, sun, tSurf) : shadeLand(p, rd, L, sun, pixAngle, tSurf);
                tHit = tSurf;
                planetHit = true;
            }

            // Cloud shell.
            if (u_misc.x > 0.0) {
                vec2 tc = raySphere(ro, rd, cloudRadius());
                float t = tc.x > 0.0 ? tc.x : tc.y;
                if (t > 0.0 && t < tHit) {
                    vec3 cp = ro + rd * t;
                    vec3 cn = normalize(cp);
                    float dens = cloudDensity(cn);
                    vec3 cl = sun * sunTransmittance(length(cp), dot(cn, L)) *
                              (max(dot(cn, L), 0.0) * 0.9 + 0.05) + skyAmbient(cn, L, sun) * 2.0;
                    float fade = smoothstep(0.0, 0.12, abs(dot(rd, cn)));
                    vec3 albedo = mix(vec3(1.0), u_snow.rgb, 0.7);
                    col = mix(col, cl * albedo * 0.9, dens * 0.92 * fade);
                }
            }

            float t0 = max(ta.x, 0.0);
            float t1 = min(ta.y, tHit);
            atmosphere(ro, rd, t0, t1, L, sun, inscatter, trans);
        }
    }

    // Daylight washes out the stars.
    float skyGlow = dot(inscatter, vec3(0.333));
    if (tHit > 1e29) {
        col = (nebula(rd) + starfield(rd, pixAngle)) * exp(-skyGlow * 12.0);
    }
    glow *= exp(-skyGlow * 6.0);

    vec3 outCol;
    if (planetHit) {
        outCol = col * trans + inscatter;
    } else {
        bool starVisible = starDist < tHit;
        outCol = (col + glow + (starVisible ? starGlow : vec3(0.0))) * trans + inscatter;
    }
    o_color = vec4(outCol * u_space.w, 1.0);
}
