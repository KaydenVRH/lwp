//! Metal shader wallpapers.
//!
//! Same window plumbing as the video path, but instead of an `AVPlayerLayer`
//! each screen gets a `CAMetalLayer` that a background thread draws a fragment
//! shader into every frame.  The shader sees the ShaderToy-style uniforms
//! `iTime` / `iResolution` / `iFrame` (named `time`, `resolution`, `frame`
//! here), so procedural backgrounds need no video file at all.  `mouse` is the
//! pointer in the drawable's pixels, origin bottom-left like `in.uv`; on a
//! display the pointer isn't on it lies off the frame.

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{msg_send, MainThreadOnly};
use objc2_app_kit::{
    NSAutoresizingMaskOptions, NSApplication, NSApplicationActivationPolicy, NSBackingStoreType,
    NSColor, NSScreen, NSView, NSWindow, NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_foundation::{MainThreadMarker, NSDate, NSRect, NSRunLoop, NSString};
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLDrawable, MTLLibrary,
    MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderPassDescriptor, MTLRenderCommandEncoder,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureUsage, MTLCreateSystemDefaultDevice,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};

use crate::SHOULD_QUIT;

const WINDOW_LEVEL: isize = -10000;

/// Prepended to every user shader.  The user file only has to define
/// `fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]])`.
const PREAMBLE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float2 resolution;
    float  time;
    float  frame;
    float2 mouse;
};

struct VOut {
    float4 position [[position]];
    float2 uv;
};

vertex VOut v_main(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut o;
    o.position = float4(p[vid], 0.0, 1.0);
    o.uv = p[vid] * 0.5 + 0.5;
    return o;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Uniforms {
    resolution: [f32; 2],
    time: f32,
    frame: f32,
    mouse: [f32; 2],
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

// ---- built-ins ------------------------------------------------------------

pub const BUILTINS: &[(&str, &str)] = &[
    (
        "plasma",
        r#"
fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 p = in.uv * 2.0 - 1.0;
    p.x *= u.resolution.x / max(u.resolution.y, 1.0);
    float t = u.time * 0.25;
    float v = sin(p.x * 3.0 + t)
            + sin(p.y * 4.0 - t * 1.3)
            + sin((p.x + p.y) * 2.5 + t * 0.7)
            + sin(length(p) * 6.0 - t * 2.0);
    v *= 0.25;
    float3 col = mix(float3(0.035, 0.045, 0.040), float3(0.09, 0.52, 0.29),
                     smoothstep(-0.55, 0.85, v));
    col += float3(0.015, 0.035, 0.022) * sin(v * 6.2831);
    return float4(col, 1.0);
}
"#,
    ),
    (
        "aurora",
        r#"
static float hash(float2 p) {
    return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453);
}
static float noise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + float2(1.0, 0.0));
    float c = hash(i + float2(0.0, 1.0));
    float d = hash(i + float2(1.0, 1.0));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 uv = in.uv;
    float aspect = u.resolution.x / max(u.resolution.y, 1.0);
    float2 p = float2(uv.x * aspect, uv.y);
    float t = u.time * 0.06;

    float3 col = mix(float3(0.010, 0.016, 0.030), float3(0.020, 0.040, 0.070), uv.y);

    for (int i = 0; i < 3; i++) {
        float fi = float(i);
        float band = 0.62 - fi * 0.13;
        float wobble = noise(float2(p.x * 2.2 + fi * 4.0, t * 2.0 + fi)) * 0.22;
        float d = abs(p.y - (band + wobble + 0.06 * sin(p.x * 3.1 + t * 6.0 + fi)));
        float glow = exp(-d * 26.0);
        float3 tint = mix(float3(0.05, 0.45, 0.32), float3(0.10, 0.25, 0.55), fi / 2.0);
        col += tint * glow * (0.55 - fi * 0.12);
    }

    col += float3(0.010, 0.020, 0.015) * noise(p * 60.0 + t * 10.0);
    return float4(col, 1.0);
}
"#,
    ),
    (
        "rings",
        r#"
fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 p = in.uv * 2.0 - 1.0;
    p.x *= u.resolution.x / max(u.resolution.y, 1.0);
    float t = u.time * 0.35;
    float r = length(p);

    float rings = sin(r * 22.0 - t * 3.0) * 0.5 + 0.5;
    rings = pow(rings, 3.0);
    float core = exp(-r * 2.4);
    float3 col = float3(0.030, 0.034, 0.032);
    col += float3(0.06, 0.42, 0.24) * rings * (1.0 - smoothstep(0.2, 1.1, r));
    col += float3(0.10, 0.30, 0.20) * core * 0.8;
    col *= 1.0 - smoothstep(0.9, 1.5, r) * 0.7;
    return float4(col, 1.0);
}
"#,
    ),
    (
        "stark",
        r#"
// Stark — a workshop hologram. A projected light-grid floor runs to a glowing
// horizon; above it a gyroscope of tilted rings turns around segmented,
// counter-rotating bands and a hexagonal core, with satellites riding the
// rings. Two data panels hang either side (bar columns, scrolling readouts, a
// live waveform, a gauge), motes of light drift up through the projection, and
// every so often the signal tears and fringes like a real projector would.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), w.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), w.x), w.y);
}
static float2 rot(float2 p, float a) {
    float c = cos(a), s = sin(a);
    return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}
static float hair(float d, float w) { return 1.0 - smoothstep(0.0, w, d); }
static float sdBox(float2 p, float2 b) {
    float2 d = abs(p) - b;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}
static float sdChamfer(float2 p, float2 b, float c) {
    return max(sdBox(p, b), (abs(p.x) + abs(p.y) - (b.x + b.y - c)) * 0.7071);
}
static float sdHex(float2 p, float r) {
    const float3 k = float3(-0.866025404, 0.5, 0.577350269);
    p = abs(p);
    p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
    p -= float2(clamp(p.x, -k.z * r, k.z * r), r);
    return length(p) * sign(p.y);
}

// A panel frame: chamfered outline, a header rule, and brackets on two corners.
static float panelFrame(float2 q, float2 b, float px) {
    float f = hair(abs(sdChamfer(q, b, 0.05)), px * 1.4) * 0.55;
    f += hair(abs(q.y - (b.y - 0.07)), px) * step(abs(q.x), b.x - 0.03) * 0.35;
    float2 cq = abs(q) - b - 0.025;
    float br = hair(abs(cq.y), px * 1.6) * step(abs(cq.x + 0.04), 0.04)
             + hair(abs(cq.x), px * 1.6) * step(abs(cq.y + 0.04), 0.04);
    return f + br * 0.9;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float px = 2.0 / max(res.y, 1.0);

    // ---- signal tears: a few rows slip sideways for a moment, every ~10 s
    float slot = floor(t * 1.4);
    float tearing = step(0.94, hash21(float2(slot, 7.1)));
    float bandY = hash21(float2(slot, 3.3));
    float inBand = step(abs(uv.y - bandY), 0.03 + 0.05 * hash21(float2(slot, 9.2)));
    float tear = tearing * inBand;
    uv.x += tear * (hash21(float2(slot, floor(uv.y * 60.0))) - 0.5) * 0.06;

    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;

    float3 cyan  = float3(0.24, 0.84, 1.00);
    float3 ice   = float3(0.86, 0.97, 1.00);
    float3 amber = float3(1.00, 0.34, 0.22);

    // ---- the room: deep blue-black, a slow haze lit by the projection
    float3 col = mix(float3(0.004, 0.008, 0.016), float3(0.010, 0.026, 0.046), smoothstep(-1.0, 0.8, p.y));
    float haze = vnoise(p * 1.3 + float2(t * 0.025, t * 0.01)) * 0.6 + vnoise(p * 3.1 - t * 0.04) * 0.4;
    col += cyan * 0.030 * haze * exp(-length(p - float2(0.0, 0.1)) * 0.9);

    // ---- the light-grid floor, rolling toward you
    float horizon = -0.30;
    float below = horizon - p.y;
    if (below > 0.0) {
        float z = 0.32 / below;
        float2 g = float2(p.x * z * 1.2, z + t * 0.45);
        float2 fw = fwidth(g) * 1.4;
        float2 f = abs(fract(g) - 0.5);
        float lines = max(hair(0.5 - f.x, fw.x), hair(0.5 - f.y, fw.y));
        float fade = exp(-z * 0.22) * smoothstep(0.0, 0.04, below);
        col += cyan * lines * fade * 0.42;
        // the projection's footprint on the floor
        col += cyan * 0.06 * exp(-length(float2(p.x * 0.8, (p.y - horizon) * 3.0)) * 2.0);
    }
    col += cyan * exp(-abs(p.y - horizon) * 70.0) * 0.22 * exp(-abs(p.x) * 0.6);

    // ---- the projection
    float sc = 0.80;
    float2 c = float2(0.0, 0.14);
    float2 q = p - c;
    float r = length(q);
    float a = atan2(q.y, q.x);
    float boot = smoothstep(0.0, 2.5, t);   // rings draw in when it starts

    // segmented bands, alternating direction
    for (int i = 0; i < 5; i++) {
        float fi = float(i);
        float R = sc * (0.20 + fi * 0.085);
        float N = (i % 2 == 0) ? (36.0 + fi * 12.0) : (6.0 + fi * 3.0);
        float speed = ((i % 2 == 0) ? 1.0 : -1.0) * (0.04 + 0.02 * fi);
        float duty = (i % 2 == 0) ? 0.55 : 0.72;
        float seg = step(fract(a / 6.2831853 * N + t * speed), duty);
        seg *= step(fract(a / 6.2831853 + 0.5), boot);
        float d = abs(r - R);
        col += cyan * seg * (hair(d, px * (1.4 + fi * 0.25)) * 0.85 + exp(-d * 70.0) * 0.20);
        // the gaps keep a faint trace of the band, so they read as dashes on a
        // track rather than holes
        col += cyan * (hair(d, px * 1.2) * 0.10 + exp(-d * 70.0) * 0.06);
    }

    // the main ring, with a projector's colour fringe
    {
        float R = sc * 0.66;
        float w = px * 2.2;
        float3 ring = float3(hair(abs(r * 1.004 - R), w), hair(abs(r - R), w), hair(abs(r * 0.996 - R), w));
        col += ring * cyan * 1.1 + cyan * exp(-abs(r - R) * 28.0) * 0.30;
        // an amber arc that blinks, like something needs attention
        float sweep = fract(t * 0.03);
        float da = abs(fract(a / 6.2831853 - sweep + 0.5) - 0.5);
        float blink = 0.55 + 0.45 * step(0.5, fract(t * 1.6));
        col += amber * hair(abs(r - R * 1.035), px * 2.5) * step(da, 0.035) * blink;
    }

    // tick ring: fine ticks, every sixth one longer
    {
        float N = 120.0;
        float ta = fract(a / 6.2831853 * N - t * 0.01);
        float arc = abs(ta - 0.5) / N * 6.2831853 * r;
        float major = step(fract((floor(a / 6.2831853 * N - t * 0.01)) / 6.0), 0.01);
        float R0 = sc * 0.74;
        float len = major > 0.5 ? 0.045 : 0.022;
        float inRing = step(R0, r) * step(r, R0 + len * sc);
        col += cyan * hair(abs(arc - 0.5 / N * 6.2831853 * r), px * 1.2) * inRing * (major > 0.5 ? 0.8 : 0.45);
    }

    // the gyroscope: tilted rings turning about the core, satellites riding them
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float phi = t * (0.07 + 0.03 * fk) * ((k == 1) ? -1.0 : 1.0) + fk * 2.1;
        float R = sc * (0.90 + 0.07 * fk);
        float B = R * (0.22 + 0.16 * fk + 0.06 * sin(t * 0.2 + fk));
        float2 e = rot(q, -phi);
        float d = abs((length(e / float2(R, B)) - 1.0) * min(R, B));
        float front = 0.45 + 0.55 * smoothstep(B * 0.3, -B * 0.3, e.y);
        col += cyan * front * (hair(d, px * 1.5) * 0.75 + exp(-d * 90.0) * 0.20);
        float sa = t * (0.45 + 0.15 * fk) + fk * 1.7;
        float2 sp = rot(float2(R * cos(sa), B * sin(sa)), phi);
        float sd = length(q - sp);
        col += ice * exp(-sd * 140.0) * 1.3 + cyan * exp(-sd * 22.0) * 0.25;
    }

    // radar sweep inside the bands
    {
        float sw = t * 0.5;
        float da = fract((a - sw) / 6.2831853);
        col += cyan * pow(1.0 - da, 6.0) * smoothstep(sc * 0.62, sc * 0.16, r) * 0.12;
    }

    // the core: two hexagons turning against each other, and a heart that breathes
    {
        float h1 = sdHex(rot(q, t * 0.15), sc * 0.12);
        float h2 = sdHex(rot(q, -t * 0.32 + 0.52), sc * 0.072);
        col += cyan * (hair(abs(h1), px * 1.8) * 0.95 + exp(-abs(h1) * 45.0) * 0.3);
        col += cyan * hair(abs(h2), px * 1.4) * 0.7;
        float pulse = 0.78 + 0.22 * sin(t * 2.1);
        col += ice * exp(-r * 30.0 / sc) * 1.25 * pulse;
        col += cyan * exp(-r * 6.5 / sc) * 0.28 * pulse;
    }

    // crosshair through the projection
    float cross = exp(-abs(q.y) * 260.0) + exp(-abs(q.x) * 260.0);
    col += cyan * cross * smoothstep(sc * 1.05, sc * 0.30, r) * smoothstep(sc * 0.13, sc * 0.2, r) * 0.30;

    // ---- the left panel: bar columns and a scrolling readout
    {
        float2 L = float2(-aspect + 0.58, 0.16);
        float2 b = float2(0.36, 0.46);
        float2 lq = p - L;
        if (sdBox(lq, b + 0.06) < 0.0) {
            col += cyan * panelFrame(lq, b, px);
            col += cyan * 0.025 * step(sdChamfer(lq, b, 0.05), 0.0);
            // columns
            float cols = 14.0;
            float x = (lq.x + b.x - 0.04) / (2.0 * b.x - 0.08) * cols;
            float ci = floor(x);
            if (ci >= 0.0 && ci < cols && fract(x) < 0.62) {
                float hgt = 0.35 + 0.65 * (0.5 + 0.5 * sin(t * (0.6 + hash21(float2(ci, 1.0))) + ci * 1.3));
                float top = -b.y + 0.05 + hgt * 0.38;
                float on = step(-b.y + 0.05, lq.y) * step(lq.y, top);
                col += cyan * on * mix(0.18, 0.55, smoothstep(-b.y, top, lq.y));
                col += ice * hair(abs(lq.y - top), px * 1.2) * step(-b.y + 0.05, lq.y) * 0.5;
            }
            // readout rows: dashes standing in for text, scrolling up
            float rowH = 0.034;
            float y = (lq.y - 0.02) / rowH + t * 0.6;
            float ri = floor(y);
            if (lq.y > 0.0 && lq.y < b.y - 0.1 && fract(y) > 0.3 && fract(y) < 0.7) {
                float words = lq.x + b.x - 0.04;
                float wi = floor(words / 0.07);
                float lenR = hash21(float2(ri, 5.0)) * 0.6 + 0.3;
                float on = step(fract(words / 0.07), 0.8) * step(words, lenR * (2.0 * b.x - 0.08)) * step(0.0, words);
                float hot = step(0.86, hash21(float2(ri, wi)));
                col += mix(cyan, amber, hot) * on * 0.38;
            }
        }
    }

    // ---- the right panel: a live waveform and a gauge
    {
        float2 Rc = float2(aspect - 0.58, 0.16);
        float2 b = float2(0.36, 0.46);
        float2 rq = p - Rc;
        if (sdBox(rq, b + 0.06) < 0.0) {
            col += cyan * panelFrame(rq, b, px);
            col += cyan * 0.025 * step(sdChamfer(rq, b, 0.05), 0.0);
            // waveform in the top half, over a fine grid
            float2 wq = rq - float2(0.0, 0.17);
            if (abs(wq.x) < b.x - 0.04 && abs(wq.y) < 0.14) {
                float2 gq = abs(fract(wq * 20.0) - 0.5);
                col += cyan * 0.07 * max(hair(0.5 - gq.x, 0.04), hair(0.5 - gq.y, 0.04));
                float x = wq.x;
                float f = 0.07 * sin(x * 14.0 + t * 2.4) * sin(x * 3.3 - t * 0.7)
                        + 0.025 * sin(x * 41.0 - t * 5.0);
                float d = abs(wq.y - f);
                col += cyan * (hair(d, px * 1.8) * 0.9 + exp(-d * 60.0) * 0.25);
            }
            // gauge in the bottom half
            float2 gq = rq - float2(0.0, -0.20);
            float gr = length(gq);
            float ga = atan2(gq.y, gq.x);
            float fill = 0.55 + 0.35 * sin(t * 0.35);
            float span = fract((ga + 3.14159 * 1.25) / 6.2831853);
            float inArc = step(span, 0.75);
            col += cyan * hair(abs(gr - 0.17), px * 1.2) * inArc * 0.4;
            col += mix(cyan, amber, smoothstep(0.82, 0.9, fill))
                 * hair(abs(gr - 0.17), px * 5.0) * step(span, 0.75 * fill) * 0.9;
            col += ice * exp(-gr * 40.0) * 0.4;
        }
    }

    // ---- motes of light drifting up through the projection
    {
        float2 mp = p * 6.0 + float2(0.0, -t * 0.35);
        float2 id = floor(mp);
        float2 fq = fract(mp) - 0.5;
        float h = hash21(id);
        if (h > 0.78) {
            float2 off = float2(hash21(id + 3.1), hash21(id + 7.7)) - 0.5;
            float d = length(fq - off * 0.7);
            float tw = 0.5 + 0.5 * sin(t * (1.0 + h * 3.0) + h * 40.0);
            col += cyan * exp(-d * 30.0) * 0.35 * tw * exp(-length(p - c) * 0.7);
        }
    }

    // ---- the projector: a scan band, scanlines, flicker, fringe on tears
    float scan = exp(-pow((uv.y - fract(-t * 0.06)) * 22.0, 2.0));
    col += cyan * scan * 0.045;
    col *= 0.90 + 0.10 * sin(uv.y * res.y * 1.4);
    col *= 0.95 + 0.05 * sin(t * 7.3) * sin(t * 2.9);
    if (tear > 0.5) {
        col = float3(col.r * 1.6 + 0.02, col.g * 0.85, col.b * 1.25);
        col += cyan * 0.06;
    }
    col += (hash21(uv * res + fract(t)) - 0.5) * 0.012;
    float2 vq = (in.uv - 0.5) * 2.0;
    col *= 1.0 - 0.45 * dot(vq, vq) * 0.5;

    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "arcane",
        r#"
// Arcane — the astrolabe. A great sigil hangs in a violet night: rings of
// runes turning against each other round a heptagram, two gyroscope hoops
// tumbling through it with moons riding them, and a heart of light at the
// centre that every so often sends a pulse of power out through the rings.
// Ley lines of light run in from the edges of the sky, carrying sparks into
// it, and motes drift up past it like dust in a beam.
//
// Written to be cheap: everything is evaluated in closed form at each pixel
// (no loops over particles or trails, one octave of noise), and the sigil is
// only worked out where it can be seen.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), w.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), w.x), w.y);
}
static float2 rot(float2 p, float a) {
    float c = cos(a), s = sin(a);
    return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}
static float hair(float d, float w) { return 1.0 - smoothstep(0.0, w, d); }
static float sdSeg(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

// A star polygon {n/k} of radius r, as n chords: each is a line at a fixed
// distance from the centre, so the distance to it is two dot products.
static float star(float2 p, float r, int n, int k, float turn) {
    float h = r * cos(3.14159265 * float(k) / float(n));
    float reach = r * sin(3.14159265 * float(k) / float(n));
    float d = 1e3;
    // step the chord's normal round by rotation rather than a sin and cos each
    float a0 = turn + 3.14159265 * float(k) / float(n);
    float2 nrm = float2(cos(a0), sin(a0));
    float step = 6.2831853 / float(n);
    float2 by = float2(cos(step), sin(step));
    for (int i = 0; i < n; i++) {
        float along = dot(p, float2(-nrm.y, nrm.x));
        d = min(d, length(float2(dot(p, nrm) - h, max(abs(along) - reach, 0.0))));
        nrm = float2(nrm.x * by.x - nrm.y * by.y, nrm.x * by.y + nrm.y * by.x);
    }
    return d;
}

// One rune: three strokes picked from a 3x3 lattice by the cell's hash.
static float rune(float2 uv, float seed) {
    float d = 1e3;
    for (int s = 0; s < 3; s++) {
        float h = hash21(float2(seed, float(s) * 7.3));
        float h2 = hash21(float2(seed * 1.7, float(s) * 3.1 + 1.0));
        float2 a = floor(float2(h * 3.0, fract(h * 13.0) * 3.0)) / 2.0;
        float2 b = floor(float2(h2 * 3.0, fract(h2 * 11.0) * 3.0)) / 2.0;
        if (length(a - b) > 0.1) d = min(d, sdSeg(uv, a, b));
    }
    return d;
}

// A band of runes between radii r0 and r1, n to the turn, turning.
static float runeBand(float r, float a, float r0, float r1, float n, float turn, float seed, float t) {
    if (r < r0 || r > r1) return 0.0;
    float ang = fract(a / 6.2831853 + turn) * n;
    float cell = floor(ang);
    float2 ruv = (float2(fract(ang), (r - r0) / (r1 - r0)) - 0.5) * 1.3 + 0.5;
    float d = rune(ruv, cell + seed);
    float lit = 0.65 + 0.35 * sin(t * 1.3 + cell * 0.9 + seed);
    return (hair(d, 0.06) * 0.85 + exp(-d * 16.0) * 0.12) * lit;
}

// A hoop tumbling about the centre: an ellipse whose minor axis breathes as it
// turns, tilted, with a moon riding it trailing light. Returns the light.
static float hoop(float2 q, float R, float tilt, float spin, float moon, float px, thread float &near) {
    float2 o = rot(q, -tilt);
    float b = R * max(abs(cos(spin)), 0.06);
    float2 e = o / float2(R, b);
    float k = length(e);
    // distance to the ellipse, to first order: near enough for a hairline
    float d = abs(k - 1.0) * k / max(length(e / float2(R, b)), 1e-3);
    float line = hair(d, px * 1.4) * 0.55 + exp(-d * 70.0) * 0.12;
    // where along the hoop this point is, and how far behind the moon
    float along = atan2(e.y * sign(cos(spin)), e.x);
    float behind = fract((moon - along) / 6.2831853);
    float trail = exp(-behind * 9.0) * exp(-d * 120.0) * 0.9;
    float2 mp = rot(float2(cos(moon), sin(moon) * sign(cos(spin))) * float2(R, b), tilt);
    float md = length(q - mp);
    near = md;
    return line + trail;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 violet = float3(0.71, 0.42, 1.00);
    float3 rose   = float3(1.00, 0.48, 0.85);
    float3 spark  = float3(0.55, 0.95, 1.00);
    float3 white  = float3(1.00, 0.95, 1.00);

    float2 E = float2(aspect * 0.40, 0.02);
    float2 q = p - E;
    float r = length(q);

    // ---- the night: indigo, warming to violet round the sigil
    float3 col = mix(float3(0.016, 0.006, 0.034), float3(0.040, 0.016, 0.075), smoothstep(-1.0, 1.0, p.y));
    col += violet * 0.10 * exp(-r * 1.3);
    // nebula: a few slow clouds, their edges broken by one octave of noise
    {
        float n = vnoise(p * 1.6 + float2(t * 0.02, -t * 0.01));
        float2 c1 = float2(-aspect * 0.55 + 0.1 * sin(t * 0.03), 0.55);
        float2 c2 = float2(-aspect * 0.1, -0.7 + 0.06 * cos(t * 0.025));
        float2 c3 = E + float2(0.3, 0.55);
        float cloud = exp(-dot(p - c1, p - c1) * 1.6) * 0.9 + exp(-dot(p - c2, p - c2) * 2.2) * 0.6;
        float cloud2 = exp(-dot(p - c3, p - c3) * 2.5);
        col += violet * 0.20 * cloud * (0.35 + 0.9 * n);
        col += rose * 0.10 * cloud2 * (0.4 + 0.8 * n);
    }
    // stars
    {
        float2 sp = p * 34.0;
        float2 id = floor(sp);
        float h = hash21(id);
        if (h > 0.96) {
            float2 off = float2(hash21(id + 1.3), hash21(id + 4.1)) - 0.5;
            float d = length(fract(sp) - 0.5 - off * 0.6);
            float tw = 0.45 + 0.55 * sin(t * (1.2 + h * 4.0) + h * 80.0);
            col += mix(white, spark, step(0.993, h)) * exp(-d * 16.0) * 0.6 * tw;
        }
    }

    // ---- ley lines: threads of light from the edges of the sky into the
    // sigil, sparks running along them (they end at its heart)
    for (int i = 0; i < (p.x < E.x ? 3 : 0); i++) {
        float fi = float(i);
        // each thread leaves the left edge at its own height and bends into E
        float y0 = -0.75 + fi * 0.62;
        float s = clamp((p.x + aspect) / (E.x + aspect), 0.0, 1.0);
        float y = mix(y0, E.y, s * s * (3.0 - 2.0 * s)) + 0.05 * sin(p.x * 2.3 + t * 0.4 + fi * 2.0) * (1.0 - s);
        float d = abs(p.y - y);
        float fade = smoothstep(1.0, 0.75, s) * smoothstep(0.0, 0.15, s);
        float run = fract(t * (0.12 + fi * 0.03) - s * 3.0 + fi * 0.3);
        // a comet: bright at its head, soft ahead of it, a tail behind
        float head = smoothstep(1.0, 0.93, run);
        float pulse = exp(-run * 14.0) * head + 0.25;
        float3 tint = (i == 1) ? rose : violet;
        // the wide glow swells in just behind the comet and fades from zero at
        // either end, so it shows no edge; only the hairline and the spark
        // carry the comet's sharp head
        float swell = 0.3 + exp(-run * 4.0) * smoothstep(0.0, 0.1, run);
        col += tint * (hair(d, px * 1.2) * 0.45 * pulse + exp(-d * 45.0) * 0.10 * swell) * fade;
        col += white * exp(-d * 250.0) * exp(-run * 30.0) * head * fade * 0.9;
    }

    // ---- the sigil
    float pulse = 0.85 + 0.15 * sin(t * 1.4);
    if (r < 1.05) {
        float a = atan2(q.y, q.x);
        float glow = 0.0;
        // rings
        glow += hair(abs(r - 0.86), px * 1.6) * 0.9 + exp(-abs(r - 0.86) * 45.0) * 0.18;
        glow += hair(abs(r - 0.82), px * 1.2) * 0.6;
        glow += hair(abs(r - 0.64), px * 1.4) * 0.8 + exp(-abs(r - 0.64) * 50.0) * 0.12;
        glow += hair(abs(r - 0.52), px * 1.2) * 0.5;
        glow += hair(abs(r - 0.30), px * 1.4) * 0.7;
        // ticks round the outside, a long one every sixth
        {
            float x = a / 6.2831853 * 120.0 + t * 0.004;
            float tk = fract(x);
            float major = step(fmod(floor(x) + 120.0, 6.0), 0.5);
            float len = mix(0.025, 0.045, major);
            float d = abs(tk - 0.5) * r * 6.2831853 / 120.0;
            glow += hair(d, px * 1.0) * step(0.86, r) * step(r, 0.86 + len) * 0.7;
        }
        // rune bands, turning opposite ways
        glow += runeBand(r, a, 0.66, 0.80, 44.0, t * 0.012, 0.0, t);
        glow += runeBand(r, a, 0.32, 0.42, 22.0, -t * 0.02, 100.0, t) * 0.9;
        // a heptagram, and a hexagram inside it, turning slowly
        float st = star(q, 0.64, 7, 3, t * 0.03);
        glow += hair(st, px * 1.5) * 0.75 + exp(-st * 55.0) * 0.14;
        float hx = star(q, 0.30, 6, 2, -t * 0.05);
        glow += hair(hx, px * 1.3) * 0.6 + exp(-hx * 65.0) * 0.12;

        float3 ink = mix(violet, rose, smoothstep(0.35, 0.95, r));
        col += ink * glow * pulse;

        // the hoops, tumbling, with their moons
        // (a hoop never reaches past its radius, so further out only its
        // moon's glow can be seen, and that fades long before)
        float n1 = 9.0, n2 = 9.0, h1 = 0.0, h2 = 0.0;
        if (r < 0.98) h1 = hoop(q, 0.74, 0.5 + t * 0.03, t * 0.21, t * 0.5, px, n1);
        if (r < 0.82) h2 = hoop(q, 0.58, -0.9 - t * 0.04, t * 0.17 + 1.3, -t * 0.62 + 2.0, px, n2);
        col += spark * h1 * 0.7 + rose * h2 * 0.65;
        col += (spark * exp(-n1 * 70.0) + rose * exp(-n2 * 70.0)) * 1.4;
        col += (spark * exp(-n1 * 12.0) + rose * exp(-n2 * 12.0)) * 0.1;

        // the heart: a white-hot core in a violet bloom
        col += white * exp(-r * 38.0) * 1.3 * pulse;
        col += violet * exp(-r * 7.0) * 0.45 * pulse;
        col += rose * exp(-r * 3.0) * 0.08;

        // every eleven seconds a pulse of power rolls out through the rings
        float wave = fract(t / 11.0) * 11.0;
        float wr = wave * 0.55;
        float wf = exp(-wave * 0.9) * smoothstep(0.0, 0.1, wave);
        col += mix(white, violet, 0.4) * (hair(abs(r - wr), px * 3.0) * 0.6 + exp(-abs(r - wr) * 25.0) * 0.25) * wf;
        // and the rings it crosses flare
        col += ink * glow * exp(-abs(r - wr) * 12.0) * wf * 1.2;
    } else {
        col += violet * exp(-(r - 1.05) * 4.0) * 0.015;
    }

    // ---- motes drifting up, thicker round the sigil
    {
        float2 mp = p * 11.0;
        mp.y -= t * 0.9;
        mp.x += sin(p.y * 2.5 + t * 0.5) * 0.5;
        float2 id = floor(mp);
        float h = hash21(id + 7.0);
        float2 d2 = fract(mp) - 0.5 - (float2(hash21(id + 2.7), hash21(id + 9.1)) - 0.5) * 0.7;
        float d = length(d2);
        float near = exp(-r * 1.4);
        float keep = step(1.0 - (0.06 + 0.5 * near), h);
        float tw = 0.5 + 0.5 * sin(t * (2.0 + h * 5.0) + h * 50.0);
        float3 tint = h > 0.985 ? spark : (h > 0.93 ? rose : violet);
        col += tint * exp(-d * 30.0) * keep * tw * (0.6 + near);
    }

    // ---- vignette, grain
    float2 vq = (in.uv - 0.5) * 2.0;
    col *= 1.0 - 0.35 * dot(vq, vq) * 0.5;
    col += (fract(sin(dot(uv * res, float2(12.9898, 78.233)) + fract(t) * 7.0) * 43758.5453) - 0.5) * 0.008;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "neon",
        r#"
// Neon — a synthwave city at night. A sunset sky over a huge striped sun; a
// cyberpunk skyline stands in front of it, windows flickering and neon signs
// on the roofs; wireframe mountains frame it; a magenta grid floor rolls toward
// you with the sun reflected in it. Washed in scanlines and grain, with a VHS
// tracking band that rolls through now and then.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), w.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), w.x), w.y);
}
static float hair(float d, float w) { return 1.0 - smoothstep(0.0, w, d); }

// A ridge line: jagged, made of a few octaves of noise.
static float ridge(float x, float seed) {
    float h = 0.0, a = 0.5, f = 1.6;
    for (int i = 0; i < 4; i++) {
        h += a * abs(vnoise(float2(x * f, seed)) * 2.0 - 1.0);
        f *= 2.1;
        a *= 0.5;
    }
    return h;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;

    // ---- VHS tracking: a band rolling up the picture now and then, tearing it
    float roll = fract(t * 0.045);
    float bandOn = step(0.82, fract(t * 0.045 * 3.0 + 0.3)) ;
    float inBand = exp(-pow((uv.y - roll) * 30.0, 2.0)) * bandOn;
    uv.x += inBand * (vnoise(float2(uv.y * 80.0, t * 20.0)) - 0.5) * 0.04;

    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 magenta = float3(1.00, 0.18, 0.59);
    float3 cyan    = float3(0.00, 0.94, 1.00);
    float3 yellow  = float3(1.00, 0.82, 0.25);
    float3 orange  = float3(1.00, 0.45, 0.20);
    float3 night   = float3(0.043, 0.016, 0.094);

    float horizon = -0.12;
    float3 col;

    if (p.y > horizon) {
        // ---- the sky: purple-black overhead into magenta and orange at the horizon
        float h = (p.y - horizon) / (1.0 - horizon);
        col = mix(float3(0.55, 0.10, 0.35), float3(0.18, 0.04, 0.26), smoothstep(0.0, 0.35, h));
        col = mix(col, night, smoothstep(0.3, 0.9, h));
        col += orange * 0.35 * exp(-h * 9.0);
        // stars
        float2 sp = p * 30.0;
        float2 id = floor(sp);
        float sh = hash21(id);
        if (sh > 0.97) {
            float2 off = float2(hash21(id + 1.3), hash21(id + 4.1)) - 0.5;
            float d = length(fract(sp) - 0.5 - off * 0.6);
            float tw = 0.5 + 0.5 * sin(t * (1.0 + sh * 4.0) + sh * 60.0);
            col += float3(1.0, 0.85, 1.0) * exp(-d * 16.0) * 0.6 * tw * smoothstep(0.25, 0.7, h);
        }

        // ---- the sun: yellow into magenta, stripes cut out of its lower half,
        // drifting down
        float2 sc = float2(0.0, horizon + 0.36);
        float R = 0.46;
        float d = length(p - sc);
        float sunY = (p.y - sc.y) / R;
        float3 sun = mix(magenta, yellow, smoothstep(-0.9, 0.7, sunY));
        float stripes = 1.0;
        if (sunY < 0.2) {
            float k = (0.2 - sunY);
            float bands = fract((sunY - t * 0.035) * 9.0);
            stripes = step(k * 0.55, bands);
        }
        float disc = (1.0 - smoothstep(R - px * 2.0, R, d)) * stripes;
        col = mix(col, sun, disc);
        col += mix(magenta, orange, 0.5) * exp(-max(d - R, 0.0) * 5.0) * 0.35;

        // ---- wireframe mountains, left and right, the middle left open
        for (int m = 0; m < 2; m++) {
            float fm = float(m);
            float side = smoothstep(0.25, 1.1, abs(p.x));
            float top = horizon + (0.08 + 0.32 * ridge(p.x * 0.9 + fm * 7.0, fm * 3.0)) * side * (1.0 - fm * 0.35);
            if (p.y < top) {
                float3 rock = mix(float3(0.06, 0.02, 0.11), float3(0.10, 0.03, 0.16), fm);
                col = rock;
                // contour lines running across the slope
                float lines = hair(abs(fract((top - p.y) * 22.0) - 0.5) - 0.46, 0.04);
                col += (fm == 0.0 ? cyan : magenta) * lines * 0.10 * smoothstep(horizon, top, p.y);
            }
            col += (fm == 0.0 ? cyan : magenta) * hair(abs(p.y - top), px * 1.6) * side * 0.9;
            col += (fm == 0.0 ? cyan : magenta) * exp(-abs(p.y - top) * 60.0) * side * 0.15;
        }

        // ---- the skyline, standing in front of the sun
        float bw = 0.055;
        float bx = floor(p.x / bw);
        float bh = hash21(float2(bx, 2.0));
        float centre = exp(-pow(p.x / 1.4, 2.0));
        float height = (0.05 + 0.30 * bh * bh) * (0.35 + 0.9 * centre);
        float gap = step(0.08, fract(p.x / bw)) * step(fract(p.x / bw), 0.94);
        if (p.y < horizon + height && gap > 0.5) {
            col = float3(0.035, 0.012, 0.07);
            // windows: a grid, some lit, a few flickering
            float2 w = float2(fract(p.x / bw) * 6.0, (p.y - horizon) * 90.0);
            float2 wi = floor(w);
            float2 wf = fract(w);
            float lit = step(0.62, hash21(wi + bx * 13.0 + floor(t * 0.15 + hash21(wi + bx) * 4.0) * 0.0));
            float flick = step(0.15, fract(sin(dot(wi, float2(12.9, 78.2)) + bx) * 43758.5 + t * 0.7));
            float pane = step(0.25, wf.x) * step(wf.x, 0.75) * step(0.3, wf.y) * step(wf.y, 0.7);
            float3 wc = hash21(wi + bx) > 0.7 ? cyan : yellow;
            col += wc * pane * lit * mix(0.35, 0.8, flick) * step(wi.x, 4.5) * step(0.5, wi.x);
            // a neon sign on some roofs
            float top = horizon + height;
            if (bh > 0.6) {
                float sign = hair(abs(p.y - (top - 0.012)), px * 2.5) * step(0.2, fract(p.x / bw)) * step(fract(p.x / bw), 0.8);
                float on = step(0.08, fract(t * 0.5 + bh * 7.0));
                col += (hash21(float2(bx, 9.0)) > 0.5 ? magenta : cyan) * sign * on * 1.3;
            }
        }
        // the skyline's rim catching the sunset
        col += magenta * hair(abs(p.y - (horizon + height)), px * 1.5) * gap * 0.35;
    } else {
        // ---- the floor: a magenta grid rolling toward you
        float below = horizon - p.y;
        float z = 0.3 / below;
        float2 g = float2(p.x * z * 1.1, z + t * 0.9);
        float2 fw = fwidth(g) * 1.4;
        float2 f = abs(fract(g) - 0.5);
        float lines = max(hair(0.5 - f.x, fw.x), hair(0.5 - f.y, fw.y));
        float fade = exp(-z * 0.12);
        col = float3(0.05, 0.01, 0.09) * (1.0 - smoothstep(0.0, 1.0, below));
        col += magenta * lines * fade * 0.85;
        col += magenta * lines * fade * exp(-below * 4.0) * 0.6;
        // the sun reflected on the floor, broken up by the grid
        float streak = exp(-pow(p.x / 0.35, 2.0)) * exp(-below * 2.2);
        col += mix(yellow, magenta, smoothstep(0.0, 0.4, below)) * streak * 0.35 * (0.7 + 0.3 * sin(below * 120.0 - t * 4.0));
    }
    // the horizon's glow
    col += mix(magenta, cyan, 0.5 + 0.5 * sin(p.x * 0.5)) * exp(-abs(p.y - horizon) * 45.0) * 0.45;

    // ---- the tape: scanlines, grain, the tracking band's static, vignette
    col *= 0.88 + 0.12 * sin(uv.y * res.y * 1.5);
    col += (hash21(uv * res + fract(t * 7.0)) - 0.5) * 0.035;
    col += inBand * (hash21(float2(uv.x * 400.0, t * 60.0)) * 0.25);
    col = float3(col.r + inBand * 0.08, col.g, col.b + inBand * 0.06);
    float2 vq = (in.uv - 0.5) * 2.0;
    col *= 1.0 - 0.35 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "eclipse-classic",
        r#"
// Eclipse — totality. A black moon hangs over the sun high in a midnight sky,
// the corona blazing round it in white and gold, its streamers fraying and
// slowly turning, a rose prominence licking at the rim. All round the horizon
// the sky glows like a sunset that has nowhere to set. The stars are out:
// a band of the galaxy behind, a constellation drawn in silver hairlines,
// thin orbits with planets creeping round the eclipse, and now and then a
// shooting star — or, for a breath, a bead of sunlight on the moon's edge.
// Shafts of light are thrown out across the whole sky; now and then the
// corona throws off a billowing shell of light; the diamond ring blazes with
// a lens streak and a string of flare ghosts; shadow bands ripple through the
// sunset; planets trail light along their orbits.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), w.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), w.x), w.y);
}
static float fbm(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) { v += a * vnoise(p); p = p * 2.03 + 17.0; a *= 0.5; }
    return v;
}
// fewer octaves, for soft things where the fine ones cannot be seen
static float fbm3(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 3; i++) { v += a * vnoise(p); p = p * 2.03 + 17.0; a *= 0.5; }
    return v * 1.14;
}
static float sdSeg(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}
static float hair(float d, float w) { return 1.0 - smoothstep(0.0, w, d); }

// One layer of stars: a cell grid, a star in some cells, twinkling.
static float3 stars(float2 p, float scale, float density, float t, float3 tint) {
    float2 sp = p * scale;
    float2 id = floor(sp);
    float h = hash21(id);
    if (h < density) return float3(0.0);
    float2 off = float2(hash21(id + 1.3), hash21(id + 4.1)) - 0.5;
    float d = length(fract(sp) - 0.5 - off * 0.7);
    float tw = 0.55 + 0.45 * sin(t * (0.8 + h * 3.0) + h * 90.0);
    float size = 14.0 + 30.0 * hash21(id + 9.7);
    float3 c = mix(tint, float3(1.0, 0.9, 0.75), step(0.985, hash21(id + 2.2)));
    return c * exp(-d * size) * tw;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 gold   = float3(0.95, 0.78, 0.42);
    float3 silver = float3(0.78, 0.84, 0.98);
    float3 ember  = float3(1.00, 0.55, 0.28);
    float3 rose   = float3(1.00, 0.40, 0.55);
    float3 white  = float3(1.00, 0.98, 0.94);

    // ---- the sky at totality: midnight above, a ring of sunset at the horizon
    float3 col = mix(float3(0.012, 0.018, 0.045), float3(0.004, 0.006, 0.018), smoothstep(-0.6, 1.0, p.y));
    float horizon = exp(-max(p.y + 0.95, 0.0) * 3.2);
    col += mix(ember * 0.55, gold * 0.35, smoothstep(-1.0, -0.6, p.y)) * horizon * 0.55;
    col += float3(0.05, 0.07, 0.16) * exp(-max(p.y + 0.6, 0.0) * 2.0) * 0.6;
    // shadow bands: the faint ripples that race over the ground at totality,
    // here running through the sunset glow
    {
        float low = smoothstep(-0.5, -1.0, p.y);
        float bands = sin(p.y * 70.0 + p.x * 14.0 - t * 2.2 + 2.0 * sin(p.x * 3.0 + t * 0.4));
        col += mix(gold, ember, 0.4) * 0.05 * low * smoothstep(0.3, 1.0, bands);
    }

    // ---- the galaxy: a faint band running corner to corner
    {
        float2 g = float2(p.x * 0.8 + p.y * 0.6, -p.x * 0.6 + p.y * 0.8);
        float bw = (g.y + 0.15 + 0.12 * sin(g.x * 1.3)) / 0.32;
        float band = exp(-bw * bw);
        // off the band there is nothing to see, so skip its noise there
        if (band > 0.004) {
            float dust = fbm(g * 2.2 + float2(t * 0.004, 0.0));
            float lanes = smoothstep(0.35, 0.75, fbm3(g * 4.5 + 3.0));
            col += mix(silver * 0.05, float3(0.10, 0.08, 0.14), dust) * band * (0.5 + 0.8 * dust) * (1.0 - 0.6 * lanes);
            col += stars(p, 90.0, 0.80, t, silver) * band * 0.5;
        }
    }
    col += stars(p, 26.0, 0.955, t, silver) * 0.9;
    col += stars(p + 3.7, 48.0, 0.965, t, silver) * 0.55;

    // ---- the eclipse
    float2 E = float2(aspect * 0.42, 0.38);
    float R = 0.19;
    float2 q = p - E;
    float r = length(q);
    float a = atan2(q.y, q.x);

    // the corona: soft light falling away, frayed into turning streamers
    float outside = max(r - R, 0.0);
    // noise sampled round the circle, not along the angle, so there's no seam
    float2 dir = q / max(r, 1e-4);
    float2 turn = float2(cos(t * 0.006), sin(t * 0.006));
    float2 dr = float2(dir.x * turn.x - dir.y * turn.y, dir.x * turn.y + dir.y * turn.x);
    // far out the corona has faded to nothing, so its noise is only worked
    // out near the sun, and eased away before the cut
    float corona = 0.0;
    if (outside < 1.6) {
        float streak = fbm3(dr * 2.2 + float2(outside * 3.0 - t * 0.03, 0.0));
        float rays = fbm3(dr * 7.0 + 1.7);
        rays *= rays;
        corona = exp(-outside * 9.0) * 0.9 + exp(-outside * 3.2) * (0.25 + 0.9 * rays) * (0.6 + 0.6 * streak);
        // long polar plumes, the way a real corona is stretched
        corona += exp(-outside * 2.0) * pow(abs(cos(a - 0.35)), 18.0) * 0.35 * (0.6 + 0.6 * streak);
        corona *= smoothstep(1.6, 1.2, outside);
    }
    float breathe = 0.92 + 0.08 * sin(t * 0.35);
    float3 cor = mix(white, gold, smoothstep(0.0, 0.08, outside));
    cor = mix(cor, ember, smoothstep(0.08, 0.5, outside));
    col += cor * corona * breathe * step(R, r);

    // shafts of light thrown out across the whole sky, turning slowly
    {
        float sh = pow(0.5 + 0.5 * sin(a * 9.0 + t * 0.05 + 1.3 * sin(a * 4.0 - t * 0.03)), 6.0)
                 + 0.6 * pow(0.5 + 0.5 * sin(a * 15.0 - t * 0.04 + 2.0), 10.0);
        float fall = exp(-outside * 0.9) * smoothstep(0.0, 0.3, outside);
        col += mix(gold, ember, smoothstep(0.3, 1.6, outside)) * sh * fall * 0.11 * breathe;
    }

    // a coronal mass ejection: every half minute a shell of light breaks off
    // the corona somewhere and billows out, fraying as it goes
    {
        float cycle = 29.0;
        float k = floor((t + 11.0) / cycle);
        float local = t + 11.0 - k * cycle;
        float life = clamp(local / 6.0, 0.0, 1.0);
        if (local < 6.0 && r > R) {
            float ang = 6.2831853 * hash21(float2(k, 7.7));
            float facing = dot(dir, float2(cos(ang), sin(ang)));
            float spread = exp(-(1.0 - facing) * (30.0 - 18.0 * life));
            float front = R + 0.04 + life * 1.1;
            float width = 0.04 + 0.2 * life;
            float rr = (r - front) / width;
            float fray = 0.55 + 0.9 * vnoise(dr * 9.0 + float2(r * 6.0, k));
            float shell = exp(-rr * rr) * spread * fray;
            // its leading edge, a crisp shock front
            shell += exp(-abs(r - front - width * 0.6) * 90.0) * spread * 0.8;
            // and the bright core it trails back to the sun
            float stem = exp(-(r - R) * 6.0) * spread * smoothstep(front, R, r);
            float fade = sin(3.14159 * life) * smoothstep(0.0, 0.05, life);
            col += mix(white, mix(gold, ember, life), smoothstep(0.0, 0.5, life)) * (shell * 0.75 + stem * 0.35) * fade;
        }
    }

    // the chromosphere: a thin hot rim, and a rose prominence licking at it
    col += white * hair(abs(r - R), px * 2.5) * 0.9 * step(R - px * 2.0, r);
    {
        float pa = 2.4;
        float d = abs(a - pa);
        float tongue = exp(-pow(d / 0.09, 2.0)) * exp(-outside * 22.0);
        tongue *= 0.6 + 0.4 * vnoise(float2(outside * 60.0 - t * 0.4, 0.0));
        col += rose * tongue * 1.4;
        // looped prominences standing on the rim, flickering
        for (int l = 0; l < 3; l++) {
            float la = 0.55 + float(l) * 2.05;
            float lr = 0.026 + 0.012 * float(l);
            float2 lc = E + R * float2(cos(la), sin(la));
            float ld = abs(length(p - lc) - lr);
            float flick = 0.65 + 0.35 * sin(t * (0.7 + 0.3 * float(l)) + float(l) * 2.0);
            col += rose * (exp(-ld * 380.0) * 0.9 + exp(-ld * 60.0) * 0.12) * flick * step(R, r);
        }
    }

    // the moon's face: night, with the faintest earthshine
    if (r < R) {
        float shine = fbm(q * 9.0 + 2.0);
        col = float3(0.006, 0.008, 0.016) + silver * 0.018 * shine * (1.0 - r / R);
    }

    // Baily's beads: every so often a bead of sunlight flashes on the edge
    {
        float cycle = 19.0;
        float k = floor(t / cycle);
        float local = t - k * cycle;
        float flash = exp(-pow((local - 3.0) / 0.5, 2.0));
        float ba = 6.2831853 * hash21(float2(k, 3.3));
        float2 bp = E + R * float2(cos(ba), sin(ba));
        float bd = length(p - bp);
        col += white * flash * (exp(-bd * 90.0) * 2.5 + exp(-bd * 14.0) * 0.4);
        // the diamond's spikes
        float2 bq = p - bp;
        col += white * flash * smoothstep(R * 0.99, R * 1.06, r)
             * (exp(-abs(bq.y) * 400.0) * exp(-abs(bq.x) * 9.0)
              + exp(-abs(bq.x) * 400.0) * exp(-abs(bq.y) * 9.0)) * 0.6;
        // an anamorphic streak right across the sky, and the sky lifting
        col += mix(gold, white, 0.5) * flash * exp(-abs(bq.y) * 160.0) * exp(-abs(bq.x) * 0.9) * 0.45
             * smoothstep(R * 0.97, R * 1.03, r);
        col += gold * flash * 0.035 * exp(-length(bq) * 0.8);
    }

    // lens flare: ghosts strung from the eclipse through the middle of the
    // view, faint always, blazing for the diamond ring
    {
        float cycle = 19.0;
        float local = t - floor(t / cycle) * cycle;
        float flash = exp(-pow((local - 3.0) / 0.6, 2.0));
        float gain = 0.05 + 0.9 * flash;
        float2 axis = -E;
        for (int g = 0; g < 4; g++) {
            float fg = float(g);
            float2 gc = E + axis * (0.55 + fg * 0.42);
            float gr = 0.03 + 0.035 * fract(fg * 0.618 + 0.3) + 0.015 * fg;
            float gd = length(p - gc);
            float disc = smoothstep(gr, gr * 0.7, gd) * 0.35 + exp(-abs(gd - gr) * 120.0) * 0.6;
            float3 tint = (g == 1) ? rose : ((g == 2) ? silver : gold);
            col += tint * disc * gain * 0.35;
        }
    }

    // ---- orbits round the eclipse, planets creeping along them
    for (int o = 0; o < 3; o++) {
        float fo = float(o);
        float2 radii = float2(0.42 + fo * 0.2, 0.16 + fo * 0.07);
        float tilt = -0.32;
        float2 oq = float2(q.x * cos(tilt) + q.y * sin(tilt), -q.x * sin(tilt) + q.y * cos(tilt));
        float e = length(oq / radii) - 1.0;
        float ring = hair(abs(e) * min(radii.x, radii.y), px * 1.2);
        // behind the moon, the orbit is hidden
        ring *= step(R * 1.02, r);
        col += silver * ring * (0.16 - fo * 0.03);
        float ang = t * (0.05 - fo * 0.012) + fo * 2.2;
        float2 pl = float2(cos(ang) * radii.x, sin(ang) * radii.y);
        float pd = length(oq - pl);
        float3 pc = (o == 1) ? gold : silver;
        // a trail of light along the orbit behind the planet
        // (only near the orbit: elsewhere the trail is nothing)
        float off = abs(e) * min(radii.x, radii.y);
        if (off < 0.02) {
            float along = atan2(oq.y / radii.y, oq.x / radii.x);
            float behind = fract((ang - along) / 6.2831853);
            col += pc * exp(-behind * 22.0) * exp(-off * 350.0) * 0.5 * step(R * 1.02, r);
        }
        col += pc * (exp(-pd * 220.0) * 1.2 + exp(-pd * 30.0) * 0.08 + exp(-pd * 9.0) * 0.04) * step(R, length(float2(
            pl.x * cos(-tilt) + pl.y * sin(-tilt), -pl.x * sin(-tilt) + pl.y * cos(-tilt))));
    }

    // ---- a constellation, drawn in silver hairlines low on the left
    {
        float2 C = float2(-aspect * 0.55, -0.25);
        float2 s0 = C + float2(-0.25, 0.10), s1 = C + float2(-0.05, 0.22), s2 = C + float2(0.12, 0.12);
        float2 s3 = C + float2(0.30, 0.20), s4 = C + float2(0.22, -0.05), s5 = C + float2(0.40, -0.12);
        float d = sdSeg(p, s0, s1);
        d = min(d, sdSeg(p, s1, s2));
        d = min(d, sdSeg(p, s2, s3));
        d = min(d, sdSeg(p, s2, s4));
        d = min(d, sdSeg(p, s4, s5));
        col += silver * hair(d, px * 1.1) * 0.13;
        float2 ss[6] = { s0, s1, s2, s3, s4, s5 };
        for (int i = 0; i < 6; i++) {
            float sd = length(p - ss[i]);
            float tw = 0.75 + 0.25 * sin(t * 1.3 + float(i) * 1.7);
            col += mix(silver, white, 0.5) * (exp(-sd * 260.0) * 1.4 + exp(-sd * 40.0) * 0.08) * tw;
        }
    }

    // ---- a shooting star now and then
    {
        float cycle = 7.0;
        float k = floor(t / cycle);
        float local = t - k * cycle;
        float life = clamp(local / 0.9, 0.0, 1.0);
        float on = step(local, 0.9) * step(0.2, hash21(float2(k, 9.1)));
        float2 from = float2((hash21(float2(k, 1.0)) - 0.5) * aspect * 1.6, 0.55 + 0.35 * hash21(float2(k, 2.0)));
        float2 dir = normalize(float2(0.9, -0.38));
        float2 head = from + dir * life * 0.9;
        float2 tail = head - dir * 0.28;
        float d = sdSeg(p, tail, head);
        float along = clamp(dot(p - tail, dir) / 0.28, 0.0, 1.0);
        col += mix(silver, white, along) * hair(d, px * 2.0) * along * on * sin(3.14159 * life) * 1.4;
    }

    // ---- grain and vignette
    // grain from a sine hash: the cell hash runs in columns at full resolution
    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.012;
    float2 vq = (in.uv - 0.5) * 2.0;
    col *= 1.0 - 0.3 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "eclipse",
        r#"
// Solar Slate — the Eclipse panels, as a sky. Tablets of dark slate glass hang
// at three depths above the dark curve of a planet, each tilted a little,
// casting a soft shadow away from the sun, with a crescent bitten from one
// corner and a moonlit hairline round it that warms to gold where it faces the
// sun. Behind the glass of the nearer ones, faint as on a panel: lists with
// toggles, calendars with today ringed in gold, players with an eclipse for
// cover art and a bar creeping along. The sun is low on the right, a crescent
// with a moon across it, its corona fraying out, its light thrown in shafts
// and a string of flare ghosts. Every 10 s the diamond ring flashes on its
// edge and a ring of sunlight rolls out from it across the sky, washing each
// slate gold as it passes. Beads of light run round a few slates, gold dust
// drifts up, and now and then a star falls.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), w.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), w.x), w.y);
}
static float sdSeg(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}
static float sdRoundBox(float2 p, float2 b, float r) {
    float2 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}
static float2 rot(float2 p, float a) {
    float c = cos(a), s = sin(a);
    return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}
// a rounded stroke of ink: a line of text, a bar
static float stroke(float2 x, float2 a, float2 b, float w, float ink) {
    return smoothstep(ink, -ink, sdSeg(x, a, b) - w);
}

// What's on a slate, faint behind its glass, in its own coordinates (x from
// the centre, b its half-size): a list, a calendar or a player.
static float3 slate_ink(float2 x, float2 b, float kind, float2 id, float ink, float t,
                        float3 gold, float3 ember, float3 silver, float3 white) {
    float3 c = float3(0.0);
    float top = b.y - 0.045;
    float left = -b.x + 0.045;

    if (kind > 0.8) {
        // a player: cover art (an eclipse, of course), a title, controls,
        // and a bar creeping along
        float side = min(b.x * 1.1, b.y * 0.9);
        float2 artC = float2(left - 0.015 + side * 0.5, top + 0.01 - side * 0.5);
        float art = sdRoundBox(x - artC, float2(side * 0.5), 0.02);
        float in_art = smoothstep(ink, -ink, art);
        float2 ap = (x - artC) / side;
        float3 cover = mix(float3(0.10, 0.07, 0.12), ember * 0.5, smoothstep(0.5, -0.5, ap.y));
        float moon = length(ap - float2(0.06, 0.08)) - 0.2;
        float sun = length(ap - float2(0.06, 0.08)) - 0.215;
        cover = mix(cover, gold * 1.4, smoothstep(0.01, 0.0, sun) * smoothstep(-0.01, 0.0, moon));
        cover += gold * 0.35 * exp(-max(sun, 0.0) * 18.0);
        cover = mix(cover, float3(0.02, 0.02, 0.04), smoothstep(0.005, -0.005, moon));
        c += cover * in_art * 0.55;
        float below = top - side - 0.03;
        if (below > -b.y + 0.12) {
            c += white * stroke(x, float2(left, below), float2(left + b.x * 0.9, below), 0.005, ink) * 0.22;
            c += silver * stroke(x, float2(left, below - 0.028), float2(left + b.x * 0.55, below - 0.028), 0.0035, ink) * 0.14;
        } else {
            // a wide slate: the words go beside the art
            float tx = artC.x + side * 0.5 + 0.035;
            c += white * stroke(x, float2(tx, top - 0.01), float2(min(tx + 0.18, b.x - 0.04), top - 0.01), 0.005, ink) * 0.22;
            c += silver * stroke(x, float2(tx, top - 0.04), float2(min(tx + 0.1, b.x - 0.04), top - 0.04), 0.0035, ink) * 0.14;
        }
        // the bar
        float by = -b.y + 0.05;
        float prog = fract(t * 0.012 + hash21(id + 0.7));
        float bx = mix(left, b.x - 0.045, prog);
        c += silver * stroke(x, float2(left, by), float2(b.x - 0.045, by), 0.003, ink) * 0.1;
        c += gold * stroke(x, float2(left, by), float2(bx, by), 0.004, ink) * 0.5;
        c += white * smoothstep(ink, -ink, length(x - float2(bx, by)) - 0.01) * 0.5;
        // previous, play, next
        float cy = by + 0.045;
        c += silver * smoothstep(ink, -ink, length(x - float2(-0.06, cy)) - 0.008) * 0.18;
        c += silver * smoothstep(ink, -ink, length(x - float2(0.06, cy)) - 0.008) * 0.18;
        float2 tp = x - float2(0.0, cy);
        float tri = max(abs(tp.y) * 1.6 + tp.x * 0.9 - 0.014, -tp.x - 0.012);
        c += gold * smoothstep(ink, -ink, tri) * 0.5;
        return c;
    }

    // a header: a gold mark and a title, and a hairline under it
    c += gold * smoothstep(ink, -ink, length(x - float2(left, top)) - 0.012) * 0.55;
    c += white * stroke(x, float2(left + 0.04, top), float2(left + 0.04 + mix(0.08, 0.2, hash21(id + 3.3)), top),
                        0.004, ink) * 0.16;
    float ruleY = top - 0.04;
    c += silver * smoothstep(ink, 0.0, abs(x.y - ruleY)) * step(abs(x.x), b.x - 0.03) * 0.08;

    if (kind > 0.55) {
        // a calendar: a month of days, today ringed in gold
        float w = (2.0 * b.x - 0.07) / 7.0;
        float hr = min(w, 0.055);
        float2 g = float2((x.x - (-b.x + 0.035)) / w, (ruleY - 0.02 - x.y) / hr);
        float2 cell = floor(g);
        if (cell.x >= 0.0 && cell.x < 7.0 && cell.y >= 0.0 && cell.y < 5.0
            && ruleY - 0.02 - (cell.y + 1.0) * hr > -b.y + 0.02) {
            float2 centre = float2(-b.x + 0.035 + (cell.x + 0.5) * w, ruleY - 0.02 - (cell.y + 0.5) * hr);
            float day = length(x - centre);
            float n = cell.y * 7.0 + cell.x;
            float today = floor(hash21(id + 8.8) * 30.0);
            c += silver * smoothstep(ink, -ink, day - 0.0055) * (n < 31.0 ? 0.2 : 0.05);
            if (n == today) {
                c += gold * smoothstep(ink * 1.5, 0.0, abs(day - min(w, hr) * 0.36)) * 0.8;
                c += gold * smoothstep(ink, -ink, day - 0.007) * 0.6;
            }
        }
        return c;
    }

    // a list: rows with a toggle and a line or two of text
    for (int k = 0; k < 4; k++) {
        float fk = float(k);
        float y = top - 0.1 - fk * 0.075;
        if (y < -b.y + 0.05) break;
        float hk = hash21(id + fk * 3.7);
        float row = sdRoundBox(x - float2(0.0, y), float2(b.x - 0.035, 0.026), 0.012);
        c += silver * smoothstep(ink, -ink, row) * 0.018;
        float2 knob = float2(left + 0.02, y);
        float on = step(0.45, hk);
        c += mix(silver * 0.5, gold, on) * smoothstep(ink, -ink, sdRoundBox(x - knob, float2(0.022, 0.011), 0.011))
             * (0.08 + 0.12 * on);
        c += white * smoothstep(ink, -ink, length(x - knob - float2(on > 0.5 ? 0.011 : -0.011, 0.0)) - 0.007) * 0.12;
        float len = mix(0.07, b.x * 1.2, hk);
        c += silver * stroke(x, float2(left + 0.065, y + 0.006), float2(left + 0.065 + len, y + 0.006), 0.0035, ink) * 0.1;
        c += silver * stroke(x, float2(left + 0.065, y - 0.009), float2(left + 0.065 + len * 0.55, y - 0.009), 0.0025, ink)
             * step(0.35, fract(hk * 7.0)) * 0.06;
    }
    return c;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 gold   = float3(0.91, 0.77, 0.42);
    float3 ember  = float3(1.00, 0.62, 0.37);
    float3 silver = float3(0.78, 0.83, 0.96);
    float3 white  = float3(1.00, 0.97, 0.90);

    // the sun, low on the right, and the moon across it
    float2 S = float2(aspect * 0.46, -0.30);
    float R = 0.14;
    float2 sp = p - S;
    float ds = length(sp);
    float2 M = S + float2(-0.055 + 0.02 * sin(t * 0.05), 0.045);
    // the crescent's tips, where the moon's edge crosses the sun's: the thin
    // places, where the beads and the diamond ring show
    float2 T1, T2;
    {
        float Rm = R * 0.97;
        float2 sm = M - S;
        float dsm = length(sm);
        float a = (R * R - Rm * Rm + dsm * dsm) / (2.0 * dsm);
        float hh = sqrt(max(R * R - a * a, 0.0));
        float2 mid = S + sm * (a / dsm);
        float2 perp = float2(-sm.y, sm.x) / dsm;
        T1 = mid + perp * hh;
        T2 = mid - perp * hh;
    }
    // the diamond breaks out at the lower tip
    float2 D = T1.y < T2.y ? T1 : T2;

    // every 10 s: the diamond ring, and a ring of sunlight rolling out
    float wave = fract(t / 10.0);
    float front = wave * 5.2;
    float fade = 1.0 - smoothstep(0.6, 1.0, wave);
    float flash = exp(-pow((wave - 0.025) / 0.018, 2.0));
    float beads = exp(-pow((wave - 0.008) / 0.01, 2.0)) + exp(-pow((wave - 0.998) / 0.01, 2.0));

    // ---- the sky: midnight overhead, warming toward the sun and the horizon
    float3 col = mix(float3(0.030, 0.036, 0.070), float3(0.010, 0.014, 0.034), smoothstep(-1.0, 1.0, p.y));
    col += ember * 0.10 * exp(-ds * 1.1);
    col += gold * 0.05 * smoothstep(0.2, -1.1, p.y);
    col += gold * 0.06 * flash * exp(-ds * 0.8);
    // faint stars, away from the sun
    {
        float2 g = p * 70.0;
        float2 id = floor(g);
        float h = hash21(id);
        if (h > 0.985) {
            float2 c = id + 0.5 + (float2(hash21(id + 3.1), hash21(id + 7.7)) - 0.5) * 0.7;
            float tw = 0.6 + 0.4 * sin(t * (0.6 + h * 2.0) + h * 40.0);
            col += silver * exp(-length(g - c) * 3.5) * 0.5 * tw * smoothstep(0.4, 1.2, ds);
        }
    }
    // a faint nebula drifting across the top of the sky
    {
        float n = vnoise(p * 1.6 + float2(t * 0.01, 0.0)) * 0.6 + vnoise(p * 3.7 - float2(0.0, t * 0.008)) * 0.4;
        float veil = smoothstep(0.45, 0.85, n) * smoothstep(-0.3, 0.8, p.y);
        col += mix(float3(0.10, 0.12, 0.25), ember * 0.5, smoothstep(1.6, 0.3, ds)) * veil * 0.09;
    }
    // a star falling, every 7 s or so
    {
        float k = floor(t / 7.0);
        float tt = t - k * 7.0;
        if (tt < 0.9) {
            float2 a = float2((hash21(float2(k, 1.0)) * 1.6 - 0.8) * aspect, 0.95 - hash21(float2(k, 2.0)) * 0.25);
            float2 dir = normalize(float2(hash21(float2(k, 3.0)) > 0.5 ? 1.0 : -1.0, -0.38));
            float2 head = a + dir * tt * 1.4;
            float along = clamp(dot(p - head, -dir) / 0.3, 0.0, 1.0);
            float dseg = sdSeg(p, head, head - dir * 0.3);
            float life = smoothstep(0.0, 0.1, tt) * smoothstep(0.9, 0.6, tt);
            col += mix(white, silver, along) * exp(-dseg * 700.0) * (1.0 - along) * life * 0.9;
        }
    }
    // shafts of light from the sun, slowly turning
    {
        float a = atan2(sp.y, sp.x);
        float rays = 0.5 + 0.5 * sin(a * 11.0 + t * 0.05) * sin(a * 17.0 - t * 0.04 + 1.3);
        col += gold * (0.07 + 0.05 * flash) * pow(rays, 3.0) * exp(-ds * 0.9) * smoothstep(R, R * 2.5, ds);
    }
    // the ring of sunlight, faint in the sky itself
    col += gold * (exp(-pow((ds - front) / 0.006, 2.0)) * 0.1 + exp(-pow((ds - front) / 0.06, 2.0)) * 0.025)
           * fade * smoothstep(R, R * 1.6, ds);

    // ---- the planet: a dark curve along the foot of the sky, its air lit
    // gold where the sun is low over it
    {
        float Rp = 5.5;
        float2 C = float2(-aspect * 0.1, -0.9 - Rp);
        float dp = length(p - C) - Rp;
        float lit = exp(-length(p - float2(S.x, -0.88)) * 1.1);
        float ground = smoothstep(px * 1.5, -px * 1.5, dp);
        float3 night = mix(float3(0.008, 0.010, 0.022), float3(0.030, 0.026, 0.035), lit * smoothstep(-0.25, 0.0, dp));
        col = mix(col, night, ground);
        col += mix(ember, gold, 0.5) * exp(-max(dp, 0.0) * 22.0) * (0.03 + 0.45 * lit) * (1.0 - ground);
        col += white * exp(-abs(dp) * 500.0) * (0.05 + 0.7 * lit);
        col += gold * exp(-abs(dp) * 60.0) * (0.25 * lit + 0.2 * beads * lit) * (1.0 - ground);
        // a few lights of cities on the night side
        if (ground > 0.5) {
            float2 g = p * 90.0;
            float2 id = floor(g);
            float h = hash21(id + 51.0);
            if (h > 0.97 && dp > -0.18) {
                float2 c = id + 0.5;
                col += ember * exp(-length(g - c) * 4.0) * 0.4 * (0.6 + 0.4 * sin(t * 0.7 + h * 30.0));
            }
        }
    }

    // ---- the sun: a crescent, a moon sliding across it
    {
        float dm = length(p - M) - R * 0.97;
        float sun = smoothstep(px * 1.5, -px * 1.5, ds - R);
        float lit = sun * smoothstep(-px * 1.5, px * 1.5, dm);
        col += gold * 0.55 * exp(-max(ds - R, 0.0) * 9.0);
        col += ember * 0.25 * exp(-max(ds - R, 0.0) * 3.0);
        col = mix(col, float3(0.02, 0.03, 0.06), sun * (1.0 - lit));
        col += mix(gold, white, smoothstep(0.03, 0.0, dm)) * lit * 1.4;
        col += silver * 0.25 * smoothstep(px * 2.0, 0.0, abs(dm)) * sun * (1.0 - lit);
        // the corona's streamers, fraying out from the rim
        if (ds > R && ds < R * 3.2) {
            float a = atan2(sp.y, sp.x);
            float fray = vnoise(float2(a * 9.0, ds * 6.0 - t * 0.15)) * 0.6 + vnoise(float2(a * 23.0, t * 0.05)) * 0.4;
            float reach = (ds - R) / (R * (0.6 + 1.6 * fray));
            col += mix(white, gold, smoothstep(0.0, 0.6, reach)) * exp(-reach * 3.0) * smoothstep(0.35, 0.8, fray) * 0.35;
        }
        // Baily's beads on the edge, a breath before the diamond
        if (beads > 0.01) {
            // strung along the sun's edge from each tip, in the moon's shadow
            float2 mu = normalize(M - S);
            for (int i = 0; i < 8; i++) {
                float fi = float(i);
                float2 tip = i < 4 ? T1 : T2;
                float a0 = atan2(tip.y - S.y, tip.x - S.x);
                // step from the tip toward the covered side
                float2 tdir = tip - S;
                float side = sign(tdir.x * mu.y - tdir.y * mu.x);
                float a = a0 + side * (0.05 + fmod(fi, 4.0) * 0.07);
                float2 bp = S + float2(cos(a), sin(a)) * R * 1.005;
                float flick = 0.6 + 0.4 * sin(t * 40.0 + fi * 2.3);
                col += white * exp(-length(p - bp) * (320.0 - 60.0 * fract(fi * 0.618))) * beads * 1.6 * flick;
                col += gold * exp(-length(p - bp) * 70.0) * beads * 0.3;
            }
        }
        // the diamond ring: a blaze on the edge, and its streak across the lens
        if (flash > 0.01) {
            float2 dd = p - D;
            col += white * exp(-length(dd) * 45.0) * flash * 2.0;
            col += mix(white, gold, 0.4) * exp(-abs(dd.y) * 260.0) * exp(-abs(dd.x) * 1.8) * flash * 0.8;
            col += white * exp(-abs(dd.x) * 300.0) * exp(-abs(dd.y) * 9.0) * flash * 0.5;
            col += gold * exp(-length(dd) * 6.0) * flash * 0.3;
        }
    }
    // lens-flare ghosts, strung from the sun through the middle of the screen
    for (int g = 0; g < 5; g++) {
        float fg = float(g);
        float2 at = S * (0.55 - fg * 0.42);
        float rg = 0.025 + 0.03 * fract(fg * 0.618 + 0.2);
        float dg = length(p - at) - rg;
        float3 tint = g % 2 == 0 ? gold : float3(0.55, 0.7, 1.0);
        float gain = 0.05 + 0.25 * flash;
        col += tint * (smoothstep(px * 3.0, 0.0, dg) * 0.6 + exp(-abs(dg) * 90.0) * 0.4) * gain;
        col += tint * smoothstep(0.0, -rg, dg) * gain * 0.5;
    }

    // ---- the slates, far to near
    for (int l = 0; l < 3; l++) {
        float fl = float(l);
        float scale = 3.0 - fl * 0.85;
        float depth = 0.45 + fl * 0.275;
        float2 drift = float2(t * 0.006 * (fl + 1.0), t * 0.012 * (fl + 1.0));
        float2 q = p * scale + drift + fl * 7.31;
        float2 id = floor(q);
        float h = hash21(id + fl * 13.0);
        if (h < 0.64 - fl * 0.03) continue;
        float h2 = hash21(id + 5.3 + fl);
        float h3 = hash21(id + 9.1 + fl);
        float2 b = float2(mix(0.16, 0.33, h2), mix(0.2, 0.36, h3));
        float2 c = (float2(hash21(id + 2.2), hash21(id + 4.4)) - 0.5) * (0.9 - 2.0 * b);
        c.y += 0.015 * sin(t * 0.35 + h * 6.28);
        float2 x0 = fract(q) - 0.5 - c;
        if (max(abs(x0.x) - b.x, abs(x0.y) - b.y) > 0.14) continue;
        // each hangs at its own slight tilt, swaying a little
        float2 x = rot(x0, (h3 - 0.5) * 0.09 + 0.012 * sin(t * 0.21 + h * 9.0));

        // where the slate is in the sky, and how the sun falls on it
        float2 pw = p - x0 / scale;
        float2 toSun = S - pw;
        float dist = length(toSun);
        float2 dir = toSun / max(dist, 1e-3);
        float prox = exp(-dist * 1.2);
        float band = exp(-pow((dist - front) / 0.22, 2.0)) * fade;

        // the far ones are softer
        float aa = px * scale * (1.2 + (2.0 - fl) * 0.8);
        float d = sdRoundBox(x, b, 0.035);
        // the bite, out of one corner
        float2 cs = float2(h2 > 0.5 ? 1.0 : -1.0, h3 > 0.5 ? 1.0 : -1.0);
        float rb = min(b.x, b.y) * 0.42;
        float db = length(x - cs * b * 1.04) - rb;
        float box = d;
        d = max(d, -db);

        float fill = smoothstep(aa, -aa, d);

        // its shadow, thrown away from the sun onto what's behind
        if (l > 0) {
            float dsh = sdRoundBox(x + dir * (0.022 + 0.01 * fl), b, 0.035);
            // it fades out before the edge of the slate's cell, which is as
            // far as this pixel can see it
            float2 fq = abs(fract(q) - 0.5);
            float reach = smoothstep(0.5, 0.42, max(fq.x, fq.y));
            float sh = (1.0 - smoothstep(-0.02, 0.04, dsh)) * (1.0 - fill) * reach;
            col *= 1.0 - sh * 0.45 * depth;
        }

        float edge = smoothstep(aa * 1.6, 0.0, abs(d));
        float halo = exp(-max(d, 0.0) * scale / 0.05) * (1.0 - fill);
        float2 n = normalize(x / b + 1e-4);
        float face = clamp(dot(n, dir), 0.0, 1.0);

        // slate glass: lighter at the top, washed gold toward the sun and
        // when the light rolls over it, a soft sheen across it
        float3 slate = mix(float3(0.030, 0.038, 0.070), float3(0.075, 0.088, 0.135), 0.5 + 0.5 * x.y / b.y);
        slate += mix(gold, ember, 0.3) * (0.035 + 0.38 * prox) * (0.65 + 0.35 * clamp(dot(x / b, dir), -1.0, 1.0));
        slate += gold * 0.5 * band;
        float sheen = smoothstep(0.35, 0.0, abs(dot(x / b, normalize(float2(1.0, -1.3))) - 0.45));
        slate += silver * 0.025 * sheen;
        float alpha = fill * mix(0.55, 0.88, depth);
        col = mix(col, slate * mix(0.75, 1.0, depth), alpha);

        // what's on it, on the nearer ones, clear of the bite
        if (l > 0) {
            float inside = fill * smoothstep(0.0, 0.03, db) * (0.55 + 0.45 * depth);
            float glow = 0.5 + 1.2 * prox + 1.4 * band;
            float kind = hash21(id + 17.1 + fl);
            col += slate_ink(x, b, kind, id + fl, aa * 0.9, t, gold, ember, silver, white) * inside * glow;
        }
        // the hairline: moonlight, warming to gold where it faces the sun,
        // brightest along the top where the glass catches the sky
        float3 line = mix(silver * 0.55, gold, face * 0.6 + prox);
        float lightness = (0.3 + 0.9 * prox + 1.6 * band) * depth;
        col += line * edge * lightness;
        col += white * edge * smoothstep(b.y * 0.3, b.y, x.y) * 0.18 * depth;
        col += gold * halo * (0.05 + 0.25 * band + 0.1 * prox) * depth;
        // the bite's edge is the moon's limb: gold
        float limb = smoothstep(aa * 1.6, 0.0, abs(db)) * step(box, 0.0);
        col += gold * limb * (0.5 + 1.2 * band) * depth;

        // a bead of light running round a few of them
        if (h > 0.8) {
            float ang = atan2(x.y * b.x, x.x * b.y);
            float run = t * (0.5 + h2 * 0.4) + h * 6.28;
            float gap = abs(fract((ang - run) / 6.2831853 + 0.5) - 0.5) * 6.2831853;
            float bead = exp(-gap * gap * 30.0);
            col += white * bead * edge * 1.6 * depth;
            col += gold * bead * halo * 0.5 * depth;
        }
        // a glint on the corner nearest the sun as the light passes
        float2 near = sign(rot(dir, (h3 - 0.5) * 0.09)) * b;
        col += white * exp(-length(x - near) * scale * 60.0) * band * 2.5 * depth;
    }

    // ---- gold dust drifting up
    {
        float2 g = float2(p.x * 9.0, p.y * 9.0 - t * 0.25);
        float2 id = floor(g);
        float h = hash21(id + 31.0);
        if (h > 0.9) {
            float2 c = id + 0.5 + (float2(hash21(id + 1.3), hash21(id + 2.9)) - 0.5) * 0.7;
            c.x += 0.2 * sin(t * 0.4 + h * 30.0);
            float tw = 0.5 + 0.5 * sin(t * 1.3 + h * 50.0);
            col += gold * exp(-length(g - c) * 14.0) * 0.35 * tw * (0.4 + exp(-ds * 0.7));
        }
    }

    // haze, grain, vignette
    col += ember * 0.02 * vnoise(p * 2.5 + float2(t * 0.02, 0.0));
    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.01;
    float2 vq = (in.uv - 0.5) * 2.0;
    col *= 1.0 - 0.4 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "abyss",
        r#"
// Abyss — the deep. Far above, the surface is a dim shimmer, and shafts of
// light sway down through the water and give out long before the bottom.
// Caustics ripple over the sea floor. Jellyfish drift up through the dark,
// their bells pulsing teal and violet, tentacles trailing; plankton hangs in
// the water at every depth, lit and fading; columns of bubbles rise from vents
// in the floor.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), w.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), w.x), w.y);
}
static float fbm(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) { v += a * vnoise(p); p = p * 2.03 + 17.0; a *= 0.5; }
    return v;
}
static float hair(float d, float w) { return 1.0 - smoothstep(0.0, w, d); }

// The classic water-caustic web: a few rounds of warping, summed.
static float caustic(float2 uv, float t) {
    float2 p = fmod(uv * 6.2831853, 6.2831853) - 250.0;
    float2 i = p;
    float c = 1.0;
    float inten = 0.005;
    for (int n = 0; n < 4; n++) {
        float tn = t * (1.0 - (3.5 / float(n + 1)));
        i = p + float2(cos(tn - i.x) + sin(tn + i.y), sin(tn - i.y) + cos(tn + i.x));
        c += 1.0 / length(float2(p.x / (sin(i.x + tn) / inten), p.y / (cos(i.y + tn) / inten)));
    }
    c /= 4.0;
    c = 1.17 - pow(c, 1.4);
    return pow(abs(c), 8.0);
}

// Plankton: one layer of drifting specks in a cell grid.
static float3 specks(float2 p, float scale, float t, float speed, float3 a, float3 b) {
    float2 sp = p * scale + float2(0.0, -t * speed);
    float2 id = floor(sp);
    float h = hash21(id);
    if (h < 0.86) return float3(0.0);
    float2 off = float2(hash21(id + 1.3), hash21(id + 4.1)) - 0.5;
    off.x += 0.25 * sin(t * 0.6 + h * 40.0);
    float d = length(fract(sp) - 0.5 - off * 0.6);
    float glow = 0.5 + 0.5 * sin(t * (0.6 + h * 2.0) + h * 70.0);
    return mix(a, b, hash21(id + 7.7)) * exp(-d * 22.0) * glow;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 teal     = float3(0.18, 0.90, 0.84);
    float3 jelly    = float3(0.55, 0.48, 1.00);
    float3 plankton = float3(0.36, 1.00, 0.72);
    float3 water    = float3(0.00, 0.20, 0.30);

    // ---- the water: lit from far above, black below
    float depth = 1.0 - uv.y;
    float3 col = mix(float3(0.010, 0.085, 0.13), float3(0.002, 0.010, 0.020), smoothstep(0.0, 0.85, depth));
    // the surface: a faint shimmer at the very top
    float surface = smoothstep(0.82, 1.0, uv.y);
    col += water * 0.5 * surface * (0.6 + 0.4 * vnoise(float2(p.x * 6.0 + t * 0.3, t * 0.2)));

    // ---- shafts of light swaying down from the surface
    {
        float shafts = 0.0;
        for (int i = 0; i < 6; i++) {
            float fi = float(i);
            float x0 = (hash21(float2(fi, 1.0)) - 0.5) * aspect * 2.2;
            float lean = 0.22 + 0.08 * sin(t * 0.12 + fi);
            float x = p.x - x0 - (1.0 - p.y) * lean;
            float w = 0.05 + 0.07 * hash21(float2(fi, 2.0));
            float flick = 0.6 + 0.4 * sin(t * (0.3 + 0.1 * fi) + fi * 3.0);
            shafts += exp(-pow(x / w, 2.0)) * flick;
        }
        float fall = smoothstep(1.0, 0.25, depth) * (0.75 + 0.25 * vnoise(float2(p.x * 3.0, p.y * 2.0 - t * 0.2)));
        col += mix(teal, float3(0.6, 0.95, 1.0), 0.3) * shafts * fall * 0.07;
    }

    // ---- the sea floor, its caustics, and a mist above it
    float floorY = -0.78 + 0.05 * sin(p.x * 1.7) + 0.03 * sin(p.x * 4.3 + 1.0);
    if (p.y < floorY) {
        float below = floorY - p.y;
        float3 sand = mix(float3(0.010, 0.040, 0.050), float3(0.004, 0.012, 0.018), smoothstep(0.0, 0.25, below));
        // the floor recedes away from us, so the web is squashed toward the back
        float2 fq = float2(p.x * 0.55, (0.3 - below) * 1.6);
        float c = caustic(fq, t * 0.3);
        col = sand + mix(teal, float3(0.7, 1.0, 1.0), 0.3) * min(c, 1.5) * 0.55 * smoothstep(0.32, 0.0, below);
    }
    col += teal * 0.04 * exp(-max(p.y - floorY, 0.0) * 6.0);

    // ---- vents: columns of bubbles rising from the floor
    for (int v = 0; v < 3; v++) {
        float fv = float(v);
        float vx = (hash21(float2(fv, 11.0)) - 0.5) * aspect * 1.7;
        // a column's bubbles never stray more than a few hundredths from it,
        // so everywhere else there is nothing to add
        if (abs(p.x - vx) > 0.07 || p.y < floorY - 0.03) continue;
        for (int b = 0; b < 9; b++) {
            float fb = float(b);
            float h = hash21(float2(fv, fb + 20.0));
            float rise = fract(t * (0.05 + 0.03 * h) + h);
            float by = floorY + rise * 2.0;
            float bx = vx + 0.03 * sin(t * 2.0 + fb * 1.7 + fv) * rise;
            float br = 0.006 + 0.01 * hash21(float2(fb, fv + 5.0)) * (0.6 + rise);
            float d = length(p - float2(bx, by)) - br;
            float fade = (1.0 - rise) * smoothstep(0.0, 0.05, rise);
            col += mix(teal, float3(0.8, 1.0, 1.0), 0.5) * (hair(abs(d), px * 1.5) * 0.7 + exp(-abs(d) * 120.0) * 0.12) * fade;
        }
    }

    // ---- plankton at every depth
    col += specks(p, 9.0, t, 0.05, teal, plankton) * 0.55;
    col += specks(p + 2.3, 16.0, t, 0.08, teal, jelly) * 0.35;
    col += specks(p + 5.1, 28.0, t, 0.12, plankton, teal) * 0.25;

    // ---- jellyfish drifting up through the dark
    for (int j = 0; j < 3; j++) {
        float fj = float(j);
        float period = 80.0 + fj * 23.0;
        float rise = fract(t / period + fj * 0.37);
        float2 c = float2((hash21(float2(fj, 3.0)) - 0.5) * aspect * 1.4 + 0.15 * sin(t * 0.07 + fj * 2.0),
                          -1.5 + rise * 3.0);
        float size = 0.07 + 0.05 * hash21(float2(fj, 4.0));
        float vis = smoothstep(0.0, 0.08, rise) * smoothstep(1.0, 0.9, rise);
        // outside the creature's box only its soft glow reaches, and that is
        // cheap to add on its own
        float2 box = (p - c) / size;
        if (abs(box.x) > 2.4 || box.y > 2.0 || box.y < -5.0) {
            col += (j == 1 ? jelly : teal) * exp(-length(box) * 0.8) * 0.08 * vis * 0.85;
            continue;
        }
        // the bell contracts and relaxes
        float beat = 0.5 + 0.5 * sin(t * 1.6 + fj * 2.1);
        float2 q = (p - c) / size;
        q.x *= 1.0 + 0.12 * beat;
        q.y *= 1.0 - 0.1 * beat;
        float3 tint = (j == 1) ? jelly : teal;
        // the bell: a dome, bright at its rim, its margin a scalloped skirt
        // rippling with the beat
        float skirt = -0.1 - 0.08 * (0.5 + 0.5 * sin(q.x * 11.0 + t * 3.0));
        float margin = smoothstep(skirt - 0.06, skirt + 0.04, q.y);
        float dome = length(float2(q.x, max(q.y, 0.0) * 1.3));
        float bell = smoothstep(1.0, 0.82, dome) * margin;
        float rim = exp(-abs(dome - 1.0) * 10.0) * margin;
        float edge = exp(-abs(q.y - skirt) * 18.0) * smoothstep(1.05, 0.7, abs(q.x)) * 0.6;
        float inner = exp(-length(q - float2(0.0, 0.3)) * 2.6);
        // the frilled arms under the bell, brighter than the tentacles
        float frill = 0.0;
        if (q.y < 0.0 && q.y > -1.6) {
            float wob = 0.12 * sin(q.y * 6.0 + t * 2.0);
            frill = exp(-abs(q.x - wob) * 9.0) * smoothstep(-1.6, -0.1, q.y) * 0.5;
        }
        float3 light = tint * (bell * 0.28 + rim * 0.7 + edge + inner * 0.45 + frill) * (0.7 + 0.3 * beat);
        // tentacles trailing below, swaying
        float tent = 0.0;
        if (q.y < 0.0 && q.y > -4.5) {
            for (int k = 0; k < 4; k++) {
                float fk = float(k);
                float x0 = -0.55 + fk * 0.37;
                float sway = 0.18 * sin(q.y * 1.8 + t * 1.3 + fk) * (-q.y) * 0.35;
                float d = abs(q.x - x0 - sway);
                tent += exp(-d * 16.0) * smoothstep(-4.5, -0.2, q.y) * smoothstep(0.0, -0.3, q.y);
            }
        }
        light += tint * tent * 0.16;
        // a soft glow round the whole creature
        light += tint * exp(-length(q) * 0.8) * 0.08;
        col += light * vis;
    }

    // ---- particulate haze, grain, vignette
    col += teal * 0.015 * vnoise(p * 3.0 + float2(0.0, -t * 0.03)) * 0.9;
    // grain from a sine hash: the cell hash runs in columns at full resolution
    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.01;
    float2 vq = (in.uv - 0.5) * 2.0;
    col *= 1.0 - 0.4 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
];

pub fn builtin_source(name: &str) -> Option<&'static str> {
    // Solar Slate became Eclipse's wallpaper, and kept its own name too.
    let name = if name == "solar-slate" { "eclipse" } else { name };
    BUILTINS.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

pub fn builtin_names() -> Vec<&'static str> {
    BUILTINS.iter().map(|(n, _)| *n).collect()
}

// ---- pipeline -------------------------------------------------------------

fn build_gpu(source: &str) -> Result<Gpu, String> {
    unsafe {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device on this Mac")?;
        let queue = device.newCommandQueue().ok_or("could not create a command queue")?;

        let full = format!("{PREAMBLE}\n{source}");
        let ns_src = NSString::from_str(&full);
        let library = device
            .newLibraryWithSource_options_error(&ns_src, None)
            .map_err(|e| format!("shader compile failed:\n{}", e.localizedDescription()))?;

        let vname = NSString::from_str("v_main");
        let fname = NSString::from_str("f_main");
        let vfn = library
            .newFunctionWithName(&vname)
            .ok_or("shader is missing the vertex function v_main")?;
        let ffn = library
            .newFunctionWithName(&fname)
            .ok_or("shader must define: fragment float4 f_main(...)")?;

        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&vfn));
        desc.setFragmentFunction(Some(&ffn));
        {
            let attachments = desc.colorAttachments();
            let a0 = attachments.objectAtIndexedSubscript(0);
            a0.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        }
        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .map_err(|e| format!("pipeline build failed:\n{}", e.localizedDescription()))?;

        Ok(Gpu {
            device,
            queue,
            pipeline,
        })
    }
}

unsafe fn encode_frame(
    gpu: &Gpu,
    texture: &ProtocolObject<dyn MTLTexture>,
    uniforms: &Uniforms,
) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>, String> {
    let pass = MTLRenderPassDescriptor::renderPassDescriptor();
    {
        let attachments = pass.colorAttachments();
        let a0 = attachments.objectAtIndexedSubscript(0);
        a0.setTexture(Some(texture));
        a0.setLoadAction(MTLLoadAction::Clear);
        a0.setStoreAction(MTLStoreAction::Store);
        a0.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        });
    }

    let cb = gpu.queue.commandBuffer().ok_or("no command buffer")?;
    let enc = cb
        .renderCommandEncoderWithDescriptor(&pass)
        .ok_or("no render encoder")?;
    enc.setRenderPipelineState(&gpu.pipeline);
    enc.setFragmentBytes_length_atIndex(
        std::ptr::NonNull::new_unchecked(uniforms as *const Uniforms as *mut c_void),
        std::mem::size_of::<Uniforms>(),
        0,
    );
    enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    enc.endEncoding();
    Ok(cb)
}

// ---- offscreen check ------------------------------------------------------

/// Render exactly one frame offscreen and report what came back, so a shader
/// can be verified without looking at the screen.
pub fn check(source: &str, width: u32, height: u32) -> Result<String, String> {
    let (msg, _buf) = check_with_pixels(source, width, height, 1.0, [0.5, 0.5])?;
    Ok(msg)
}

/// Render `frames` frames offscreen, a thirtieth of a second apart like the
/// live wallpaper, and return the GPU time per frame in milliseconds: the
/// mean and the worst.
pub fn bench(source: &str, width: u32, height: u32, frames: u32) -> Result<(f64, f64), String> {
    let gpu = build_gpu(source)?;
    unsafe {
        let desc = objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::BGRA8Unorm,
            width as usize,
            height as usize,
            false,
        );
        desc.setUsage(MTLTextureUsage::RenderTarget);
        desc.setStorageMode(MTLStorageMode::Private);
        let texture = gpu
            .device
            .newTextureWithDescriptor(&desc)
            .ok_or("could not allocate the bench texture")?;
        let (mut total, mut worst) = (0.0f64, 0.0f64);
        // one frame first, to warm the pipeline up
        for i in 0..=frames {
            let uniforms = Uniforms {
                resolution: [width as f32, height as f32],
                time: 5.0 + i as f32 / 30.0,
                frame: i as f32,
                mouse: [width as f32 * 0.5, height as f32 * 0.5],
            };
            let cb = encode_frame(&gpu, &texture, &uniforms)?;
            cb.commit();
            cb.waitUntilCompleted();
            if i == 0 {
                continue;
            }
            let ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.0;
            total += ms;
            worst = worst.max(ms);
        }
        Ok((total / frames as f64, worst))
    }
}

/// Same as `check`, plus the raw BGRA pixels so a caller can look at the frame.
/// `mouse` puts the pointer as a fraction of the frame, from the bottom left.
pub fn check_with_pixels(
    source: &str,
    width: u32,
    height: u32,
    time: f32,
    mouse: [f32; 2],
) -> Result<(String, Vec<u8>), String> {
    let gpu = build_gpu(source)?;
    unsafe {
        let desc = objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::BGRA8Unorm,
            width as usize,
            height as usize,
            false,
        );
        desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        desc.setStorageMode(MTLStorageMode::Shared);
        let texture = gpu
            .device
            .newTextureWithDescriptor(&desc)
            .ok_or("could not allocate the check texture")?;

        let uniforms = Uniforms {
            resolution: [width as f32, height as f32],
            time,
            frame: 1.0,
            mouse: [mouse[0] * width as f32, mouse[1] * height as f32],
        };
        let cb = encode_frame(&gpu, &texture, &uniforms)?;
        cb.commit();
        cb.waitUntilCompleted();

        let row_bytes = width as usize * 4;
        let mut buf = vec![0u8; row_bytes * height as usize];
        let region = objc2_metal::MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: width as usize,
                height: height as usize,
                depth: 1,
            },
        };
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            std::ptr::NonNull::new_unchecked(buf.as_mut_ptr() as *mut c_void),
            row_bytes,
            region,
            0,
        );

        let mut sum = [0u64; 3];
        let mut min = [255u8; 3];
        let mut max = [0u8; 3];
        for px in buf.chunks_exact(4) {
            for c in 0..3 {
                let v = px[c];
                sum[c] += v as u64;
                min[c] = min[c].min(v);
                max[c] = max[c].max(v);
            }
        }
        let n = (width * height) as u64;
        let mean = [
            sum[0] / n.max(1),
            sum[1] / n.max(1),
            sum[2] / n.max(1),
        ];
        Ok((format!(
            "ok  {}x{}  mean rgb({},{},{})  min({},{},{})  max({},{},{})",
            width,
            height,
            mean[2],
            mean[1],
            mean[0],
            min[2],
            min[1],
            min[0],
            max[2],
            max[1],
            max[0]
        ), buf))
    }
}

/// Coarse luminance map, for looking at a shader without a screenshot.
pub fn ascii_frame(pixels: &[u8], width: u32, height: u32, cols: u32, rows: u32) -> String {
    const RAMP: &[u8] = b" .:-=+*#%@";
    let mut out = String::new();
    for ry in 0..rows {
        for rx in 0..cols {
            let x0 = rx * width / cols;
            let x1 = ((rx + 1) * width / cols).max(x0 + 1);
            let y0 = ry * height / rows;
            let y1 = ((ry + 1) * height / rows).max(y0 + 1);
            let mut sum = 0u32;
            let mut n = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = ((y * width + x) * 4) as usize;
                    let lum = (pixels[i + 2] as u32 * 30
                        + pixels[i + 1] as u32 * 59
                        + pixels[i] as u32 * 11)
                        / 100;
                    sum += lum;
                    n += 1;
                }
            }
            let lum = (sum / n.max(1)) as usize * (RAMP.len() - 1) / 255;
            out.push(RAMP[lum] as char);
        }
        out.push('\n');
    }
    out
}

// ---- live wallpaper -------------------------------------------------------

struct LayerRef(Retained<CAMetalLayer>);
// The layer is created on the main thread and then only touched by its own
// render thread, which is exactly the ownership CAMetalLayer expects.
unsafe impl Send for LayerRef {}

impl LayerRef {
    // A method call, so the closure captures the whole LayerRef (which is Send)
    // instead of its inner field (which is not).
    fn get(&self) -> &CAMetalLayer {
        &self.0
    }
}

struct ScreenWindow {
    window: Retained<NSWindow>,
    layer: LayerRef,
    size: [f64; 2],
    /// Where the display sits, in points from the bottom left of the main one.
    frame: NSRect,
}

unsafe fn create_window(mtm: MainThreadMarker, frame: NSRect, gpu: &Gpu) -> ScreenWindow {
    let win: Retained<NSWindow> = msg_send![
        NSWindow::alloc(mtm),
        initWithContentRect: frame,
        styleMask: NSWindowStyleMask::Borderless,
        backing: NSBackingStoreType::Buffered,
        defer: false,
    ];
    win.setTitle(&NSString::from_str("Live Wallpaper"));
    win.setOpaque(true);
    win.setBackgroundColor(Some(&NSColor::blackColor()));
    win.setLevel(WINDOW_LEVEL);
    win.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );
    win.setIgnoresMouseEvents(true);

    let view: Retained<NSView> = msg_send![NSView::alloc(mtm), initWithFrame: frame];
    view.setWantsLayer(true);
    view.setAutoresizingMask(
        NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewHeightSizable,
    );

    let layer = CAMetalLayer::new();
    layer.setDevice(Some(&gpu.device));
    layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    layer.setFramebufferOnly(true);
    layer.setOpaque(true);

    // Drawn at one pixel per point and scaled up by the compositor: four times
    // fewer pixels than Retina, which these soft, glowing shaders barely show,
    // and it is what keeps a full-screen shader from saturating the GPU the
    // desktop needs. LWP_SHADER_SCALE=2 for full Retina.
    let scale = std::env::var("LWP_SHADER_SCALE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map(|v| v.clamp(0.25, 2.0))
        .unwrap_or(1.0);
    let drawable = objc2_core_foundation::CGSize {
        width: frame.size.width * scale,
        height: frame.size.height * scale,
    };
    layer.setDrawableSize(drawable);
    let bounds = view.bounds();
    let _: () = msg_send![&layer, setFrame: bounds];

    view.setLayer(Some(&layer));
    win.setContentView(Some(&view));
    win.makeKeyAndOrderFront(None);

    ScreenWindow {
        window: win,
        layer: LayerRef(layer),
        size: [drawable.width, drawable.height],
        frame,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventCreate(source: *const c_void) -> *mut c_void;
    fn CGEventGetLocation(event: *mut c_void) -> CGPoint;
    fn CFRelease(cf: *const c_void);
}

/// The pointer in global points, origin top left of the main display. Read
/// through Core Graphics, which is safe off the main thread (and needs no
/// permission, unlike watching mouse events).
fn pointer() -> Option<CGPoint> {
    unsafe {
        let event = CGEventCreate(std::ptr::null());
        if event.is_null() {
            return None;
        }
        let at = CGEventGetLocation(event);
        CFRelease(event);
        Some(at)
    }
}

/// Where the pointer falls on a display, in its drawable's pixels from the
/// bottom left. `main_height` flips Core Graphics' top-left points into
/// AppKit's bottom-left ones.
struct PointerMap {
    frame: NSRect,
    main_height: f64,
    scale: [f64; 2],
}

impl PointerMap {
    fn locate(&self, at: CGPoint) -> [f32; 2] {
        let x = at.x - self.frame.origin.x;
        let y = self.main_height - at.y - self.frame.origin.y;
        [(x * self.scale[0]) as f32, (y * self.scale[1]) as f32]
    }
}

fn spawn_renderer(gpu: Arc<Gpu>, layer: LayerRef, size: [f64; 2], map: PointerMap) {
    thread::spawn(move || {
        let layer = layer.get();
        let start = Instant::now();
        let mut frame: u32 = 0;
        let res = [size[0] as f32, size[1] as f32];
        // A wallpaper needs no more than 30 frames a second; drawing at the
        // display's 120 just burns GPU time the windows on top of it want.
        let fps = std::env::var("LWP_SHADER_FPS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|v| v.clamp(5.0, 120.0))
            .unwrap_or(30.0);
        let period = std::time::Duration::from_secs_f64(1.0 / fps);
        let mut next = Instant::now();
        // The pointer the shader sees eases after the real one, so a flick of
        // the mouse sweeps the colours instead of jumping them.
        let mut mouse = pointer().map(|at| map.locate(at)).unwrap_or([res[0] * 0.5, res[1] * 0.5]);

        while !SHOULD_QUIT.load(Ordering::SeqCst) {
            let now = Instant::now();
            if now < next {
                thread::sleep(next - now);
            }
            next = (next + period).max(Instant::now());
            unsafe {
                let Some(drawable) = layer.nextDrawable() else {
                    thread::sleep(std::time::Duration::from_millis(8));
                    continue;
                };
                let texture = drawable.texture();
                if let Some(at) = pointer() {
                    let target = map.locate(at);
                    let ease = (6.0 / fps as f32).min(1.0);
                    mouse[0] += (target[0] - mouse[0]) * ease;
                    mouse[1] += (target[1] - mouse[1]) * ease;
                }
                let uniforms = Uniforms {
                    resolution: res,
                    time: start.elapsed().as_secs_f32(),
                    frame: frame as f32,
                    mouse,
                };
                match encode_frame(&gpu, &texture, &uniforms) {
                    Ok(cb) => {
                        let _: () = msg_send![&*cb, presentDrawable: &*drawable];
                        cb.commit();
                    }
                    Err(_) => break,
                }
            }
            frame = frame.wrapping_add(1);
        }
    });
}

pub fn run(source: &str, _hide_icons: bool) -> Result<(), String> {
    unsafe {
        libc::signal(libc::SIGTERM, sigterm_handler as *const () as usize);
    }

    let gpu = Arc::new(build_gpu(source)?);

    let mtm = MainThreadMarker::new().ok_or("must run on the main thread")?;
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    app.finishLaunching();

    let screens = NSScreen::screens(mtm);
    let mut windows: Vec<Arc<ScreenWindow>> = screens
        .iter()
        .map(|s| Arc::new(unsafe { create_window(mtm, s.frame(), &gpu) }))
        .collect();

    // The first screen is the main display, whose top edge Core Graphics
    // measures from.
    let main_height = screens.iter().next().map(|s| s.frame().size.height).unwrap_or(0.0);
    for w in &windows {
        let map = PointerMap {
            frame: w.frame,
            main_height,
            scale: [w.size[0] / w.frame.size.width, w.size[1] / w.frame.size.height],
        };
        spawn_renderer(gpu.clone(), LayerRef(w.layer.0.clone()), w.size, map);
    }

    let run_loop = NSRunLoop::currentRunLoop();
    while !SHOULD_QUIT.load(Ordering::SeqCst) {
        let limit = NSDate::dateWithTimeIntervalSinceNow(0.1);
        run_loop.runUntilDate(&limit);
    }

    for w in windows.drain(..) {
        unsafe {
            w.window.setReleasedWhenClosed(false);
            w.window.orderOut(None);
            w.window.close();
        }
    }
    Ok(())
}

extern "C" fn sigterm_handler(_: i32) {
    SHOULD_QUIT.store(true, Ordering::SeqCst);
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn assert_send<T: Send>() {}
    assert_send::<Gpu>();
}

/// Write BGRA pixels (top row first) as a 32-bit BMP — enough for `sips` to turn
/// into a PNG, with no image crate.
pub fn write_bmp(path: &std::path::Path, pixels: &[u8], width: u32, height: u32) -> std::io::Result<()> {
    let row = width as usize * 4;
    let size = 54 + row * height as usize;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    // negative height: rows are stored top-down
    out.extend_from_slice(&(-(height as i32)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&[0u8; 24]);
    for y in 0..height as usize {
        let src = &pixels[y * row..(y + 1) * row];
        for px in src.chunks_exact(4) {
            out.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    }
    std::fs::write(path, out)
}
