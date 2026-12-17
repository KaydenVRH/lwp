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
use std::sync::atomic::{AtomicBool, Ordering};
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
    // a piece of the picture another program has lifted out (kshell pulling
    // a slate forward to become a menu): which cell of which layer, and the
    // times it goes and comes back; pullLayer < 0 when nothing is. Arcane
    // reads it as a summoning instead (pullLayer 9): a menu centred at
    // pullCell, pullSize its half-size, both in the shader's centred space
    // (y up, the height spanning -1…1), opened at pullHide, closed at pullShow.
    float2 pullCell;
    float  pullLayer;
    float  pullHide;
    float  pullShow;
    float  pullPad;
    float2 pullSize;
    float2 spectrumPad;
    // the music kshell is playing, 32 bands 0…1 lowest first (all 0 when
    // nothing is): spectrum[k / 4][k % 4]
    float4 spectrum[8];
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
    pull_cell: [f32; 2],
    pull_layer: f32,
    pull_hide: f32,
    pull_show: f32,
    pull_pad: f32,
    pull_size: [f32; 2],
    spectrum_pad: [f32; 2],
    spectrum: [f32; 32],
}

impl Uniforms {
    fn new(resolution: [f32; 2], time: f32, frame: f32, mouse: [f32; 2]) -> Uniforms {
        Uniforms { resolution, time, frame, mouse, pull_cell: [0.0; 2], pull_layer: -1.0,
                   pull_hide: 0.0, pull_show: 0.0, pull_pad: 0.0, pull_size: [0.0; 2],
                   spectrum_pad: [0.0; 2], spectrum: [0.0; 32] }
    }
}

/// Where a running shader wallpaper tells other programs about its clock:
/// `<unix seconds at time zero> <name> <pid>`, so they can work out what is
/// on screen at any moment.
pub const CLOCK_FILE: &str = "/tmp/lwp/clock";
/// Where another program asks for a piece of the picture to be lifted out:
/// `<layer> <cell x> <cell y> <hide at> <show at> [<width> <height> [<x> <y>]]`
/// in the shader's own time. The size is for a summoning; `x y` is the origin
/// (AppKit points) of the one display it's for — without it, every display.
pub const PULL_FILE: &str = "/tmp/lwp/pull";

/// Where kshell leaves the music it is playing: a little-endian f64 (unix
/// seconds, when the bands were taken), then 32 f32 bands, 0…1, lowest first.
pub const SPECTRUM_FILE: &str = "/tmp/lwp/spectrum";

/// The bands as they should be drawn now: as read, fading to nothing once
/// they are a moment old, so music that stops (or a kshell that dies) leaves
/// no frozen ring behind.
fn spectrum_now(bytes: &[u8], now: f64) -> [f32; 32] {
    let mut out = [0.0f32; 32];
    if bytes.len() < 8 + 32 * 4 {
        return out;
    }
    let stamp = f64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let age = now - stamp;
    let keep = (1.0 - (age - 0.25) / 0.5).clamp(0.0, 1.0) as f32;
    if keep <= 0.0 {
        return out;
    }
    for (k, band) in out.iter_mut().enumerate() {
        let at = 8 + k * 4;
        let v = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        *band = if v.is_finite() { v.clamp(0.0, 1.0) * keep } else { 0.0 };
    }
    out
}

fn read_spectrum() -> [f32; 32] {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    std::fs::read(SPECTRUM_FILE).map(|b| spectrum_now(&b, now)).unwrap_or([0.0; 32])
}

/// The pull request, re-read whenever its file changes.
struct Pull {
    seen: Option<std::time::SystemTime>,
    value: [f32; 7],
    /// The display the request is for, if it names one.
    display: Option<[f64; 2]>,
}

impl Pull {
    fn new() -> Pull {
        Pull { seen: None, value: Self::NONE, display: None }
    }

    const NONE: [f32; 7] = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    fn parse(text: &str) -> Option<[f32; 7]> {
        let v: Vec<f32> = text.split_whitespace().filter_map(|w| w.parse().ok()).collect();
        (v.len() >= 5).then(|| {
            let size = if v.len() >= 7 { [v[5], v[6]] } else { [0.0, 0.0] };
            [v[0], v[1], v[2], v[3], v[4], size[0], size[1]]
        })
    }

    fn display(text: &str) -> Option<[f64; 2]> {
        let v: Vec<f64> = text.split_whitespace().filter_map(|w| w.parse().ok()).collect();
        (v.len() >= 9).then(|| [v[7], v[8]])
    }

    /// The request as the display at `origin` should see it.
    fn for_display(&mut self, origin: [f64; 2]) -> [f32; 7] {
        let value = self.poll();
        match self.display {
            Some(d) if (d[0] - origin[0]).abs() > 1.0 || (d[1] - origin[1]).abs() > 1.0 => Self::NONE,
            _ => value,
        }
    }

    /// A stat a frame; the file is only read when it has changed.
    fn poll(&mut self) -> [f32; 7] {
        let modified = std::fs::metadata(PULL_FILE).and_then(|m| m.modified()).ok();
        if modified != self.seen {
            self.seen = modified;
            let text = std::fs::read_to_string(PULL_FILE).ok();
            self.value = text.as_deref().and_then(Self::parse).unwrap_or(Self::NONE);
            self.display = text.as_deref().and_then(Self::display);
        }
        self.value
    }
}

/// Where another program asks the wallpaper to cover one display's windows for
/// a moment: `<seq> <level> <matte> <until> <x> <y>`. The wallpaper window
/// rises to window level `level` over the display whose frame starts at
/// `x y` (AppKit points), until unix time `until` at the latest — so a
/// program that dies mid-request can't leave the desktop covered. `matte` puts
/// a flat backdrop where the wallpaper was: 0 none, 1 black, 2 white. A
/// translucent window composited over black and then white gives up exactly
/// how see-through each of its pixels is.
///
/// kshell uses this to slide pictures of windows over a wallpaper that keeps
/// moving while it switches workspaces underneath.
pub const COVER_FILE: &str = "/tmp/lwp/cover";
/// The `<seq>` of the last cover request carried out.
pub const COVER_ACK_FILE: &str = "/tmp/lwp/cover-ack";

#[derive(Clone, Copy, Debug, PartialEq)]
struct CoverRequest {
    seq: u64,
    level: isize,
    matte: u8,
    until: f64,
    origin: [f64; 2],
}

impl CoverRequest {
    fn parse(text: &str) -> Option<CoverRequest> {
        let v: Vec<&str> = text.split_whitespace().collect();
        if v.len() < 6 {
            return None;
        }
        Some(CoverRequest {
            seq: v[0].parse().ok()?,
            level: v[1].parse().ok()?,
            matte: v[2].parse().ok()?,
            until: v[3].parse().ok()?,
            origin: [v[4].parse().ok()?, v[5].parse().ok()?],
        })
    }

    /// What a display should show at `now`: the wallpaper's level and the
    /// matte behind it.
    fn for_display(request: Option<CoverRequest>, origin: [f64; 2], now: f64) -> (isize, u8) {
        match request {
            Some(r)
                if r.level != 0
                    && now < r.until
                    && (r.origin[0] - origin[0]).abs() < 1.0
                    && (r.origin[1] - origin[1]).abs() < 1.0 =>
            {
                (r.level, r.matte)
            }
            _ => (WINDOW_LEVEL, 0),
        }
    }
}

/// Carries out cover requests from the main thread, where windows live.
struct Cover {
    seen: Option<std::time::SystemTime>,
    request: Option<CoverRequest>,
    /// Per display: the level and matte currently shown.
    shown: Vec<(isize, u8)>,
    mattes: Vec<Option<Retained<NSWindow>>>,
}

impl Cover {
    fn new(displays: usize) -> Cover {
        Cover {
            seen: None,
            request: None,
            shown: vec![(WINDOW_LEVEL, 0); displays],
            mattes: (0..displays).map(|_| None).collect(),
        }
    }

    unsafe fn poll(&mut self, mtm: MainThreadMarker, windows: &[Arc<ScreenWindow>]) {
        let modified = std::fs::metadata(COVER_FILE).and_then(|m| m.modified()).ok();
        let changed = modified != self.seen;
        if changed {
            self.seen = modified;
            self.request = std::fs::read_to_string(COVER_FILE).ok().and_then(|t| CoverRequest::parse(&t));
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        for (i, w) in windows.iter().enumerate() {
            let want = CoverRequest::for_display(self.request, [w.frame.origin.x, w.frame.origin.y], now);
            let (level, matte) = self.shown[i];
            // The matte sits just above the wallpaper's own level: going up,
            // the wallpaper must be out of its way first, and coming down the
            // matte must be gone first — or the desktop flashes black or white.
            let rising = want.0 > level;
            if rising {
                w.window.setLevel(want.0);
            }
            if want.1 != matte {
                if want.1 == 0 {
                    if let Some(m) = &self.mattes[i] {
                        m.orderOut(None);
                    }
                } else {
                    let m = self.mattes[i].get_or_insert_with(|| create_matte(mtm, w.frame));
                    let colour = if want.1 == 2 { NSColor::whiteColor() } else { NSColor::blackColor() };
                    m.setBackgroundColor(Some(&colour));
                    m.orderFrontRegardless();
                }
            }
            if !rising && want.0 != level {
                w.window.setLevel(want.0);
            }
            w.held.store(want.0 != WINDOW_LEVEL, Ordering::SeqCst);
            self.shown[i] = want;
        }
        if changed {
            if let Some(r) = self.request {
                let _ = std::fs::write(COVER_ACK_FILE, format!("{}\n", r.seq));
            }
        }
    }
}

/// A flat backdrop just above the wallpaper's own level, for while the
/// wallpaper is raised.
unsafe fn create_matte(mtm: MainThreadMarker, frame: NSRect) -> Retained<NSWindow> {
    let win: Retained<NSWindow> = msg_send![
        NSWindow::alloc(mtm),
        initWithContentRect: frame,
        styleMask: NSWindowStyleMask::Borderless,
        backing: NSBackingStoreType::Buffered,
        defer: false,
    ];
    win.setReleasedWhenClosed(false);
    win.setTitle(&NSString::from_str("Live Wallpaper Matte"));
    win.setOpaque(true);
    win.setLevel(WINDOW_LEVEL + 1);
    win.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );
    win.setIgnoresMouseEvents(true);
    win
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// The shader's still pass, if it has one (`f_still`): everything in the
    /// picture that hardly changes, drawn into a texture now and then
    /// instead of every frame. `f_main` reads it as `texture(0)`.
    still: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
}

/// How often a shader's still pass is drawn again, for the slow drift of
/// whatever it holds (clouds over minutes).
const STILL_PERIOD: f64 = 4.0;

/// The still pass's texture: half floats, so soft skies don't band.
const STILL_FORMAT: MTLPixelFormat = MTLPixelFormat::RGBA16Float;

// ---- built-ins ------------------------------------------------------------

/// What Dusk's space wallpapers (`dusk-orbit`, `dusk-nebula`, `dusk-rings`)
/// share: noise, the evening's palette, stars, meteors, a crescent moon, the
/// finish, and reading their still pass.
macro_rules! dusk_space {
    () => {
        r#"
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float hashS(float2 p) {
    return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453);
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
    for (int i = 0; i < 5; i++) { v += a * vnoise(p); p = p * 2.03 + 7.0; a *= 0.5; }
    return v;
}
static float fbm3(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 3; i++) { v += a * vnoise(p); p = p * 2.03 + 7.0; a *= 0.5; }
    return v / 0.875;
}

constant float3 NIGHT  = float3(0.035, 0.026, 0.078);  // deep space
constant float3 INDIGO = float3(0.149, 0.114, 0.290);  // #261d4a
constant float3 PLUM   = float3(0.369, 0.247, 0.471);  // #5e3f78
constant float3 LAV    = float3(0.702, 0.616, 0.949);  // #b39df2
constant float3 ROSE   = float3(0.898, 0.561, 0.714);  // #e58fb6
constant float3 PEACH  = float3(0.957, 0.682, 0.541);  // #f4ae8a
constant float3 GOLD   = float3(0.922, 0.788, 0.498);  // #ebc97f
constant float3 MOON   = float3(1.000, 0.950, 0.900);

// One layer of stars over the plane: brightness 0…1 at p (no twinkle; the
// live pass multiplies its own in), and the star's tint and a seed.
static float starLayer(float2 p, float scale, float density, float px, thread float3 &tint, thread float &seed) {
    float2 sg = p * scale;
    float2 cell = floor(sg);
    float r = hashS(cell + 0.37);
    if (r < 1.0 - density) return 0.0;
    float2 off = float2(hashS(cell + 3.1), hashS(cell + 7.7)) - 0.5;
    float d = length(fract(sg) - 0.5 - off * 0.85) / scale;
    float size = px * (0.7 + 1.4 * hashS(cell + 1.3));
    float hue = hashS(cell + 5.5);
    tint = hue < 0.2 ? mix(MOON, PEACH, 0.5) : (hue > 0.75 ? mix(MOON, LAV, 0.55) : float3(0.95, 0.93, 1.0));
    seed = r * 50.0;
    return smoothstep(size * 1.6, 0.0, d) * (0.35 + 0.65 * hashS(cell + 9.1));
}

// The sky's stars, twinkling: three layers, the finest thicker in `band`.
static float3 stars(float2 p, float px, float t, float band) {
    float3 col = float3(0.0);
    float3 tint; float seed;
    float st = starLayer(p, 48.0, 0.04, px, tint, seed);
    col += tint * st * 1.2 * (0.6 + 0.4 * sin(t * (0.6 + fract(seed) * 1.4) + seed));
    st = starLayer(p + 3.7, 110.0, 0.045, px, tint, seed);
    col += tint * st * 0.6 * (0.55 + 0.45 * sin(t * (0.9 + fract(seed) * 1.2) + seed));
    st = starLayer(p + 9.1, 200.0, 0.015 + 0.07 * band, px, tint, seed);
    col += tint * st * 0.45 * (0.6 + 0.4 * sin(t * 1.3 + seed));
    return col;
}

// A meteor now and then: `period` seconds apart, in the box above `floorY`.
static float3 meteor(float2 p, float t, float aspect, float px, float period, float floorY) {
    float k = floor(t / period);
    float ph = t - k * period;
    float dur = 1.0;
    if (ph >= dur) return float3(0.0);
    float2 a = float2((hash21(float2(k, 1.7)) - 0.5) * aspect * 1.4, 0.35 + 0.5 * hash21(float2(k, 4.2)));
    float2 dir = normalize(float2(hash21(float2(k, 9.1)) > 0.5 ? 1.0 : -1.0, -0.45));
    float sm = ph / dur;
    float2 head = a + dir * sm * 0.6;
    if (head.y < floorY) return float3(0.0);
    float2 rel = p - head;
    float behind = dot(rel, -dir);
    float off = abs(rel.x * dir.y - rel.y * dir.x);
    float trail = smoothstep(px * 1.3, 0.0, off) * step(0.0, behind) * (1.0 - smoothstep(0.0, 0.22, behind));
    float headGlow = exp(-length(rel) / (px * 2.0));
    return mix(PEACH, MOON, 0.6) * (trail * 0.8 + headGlow) * sin(sm * 3.14159);
}

// A small crescent moon with the old moon in its arms, at `at`, radius `R`.
static float3 crescentMoon(float2 p, float2 at, float R, float px, float3 col, thread float &cover) {
    float2 mp = p - at;
    float dm = length(mp);
    float disc = smoothstep(R + px, R - px, dm);
    float bite = smoothstep(R * 0.97 + px, R * 0.97 - px, length(mp - float2(-R * 0.4, R * 0.24)));
    float crescent = disc * (1.0 - bite);
    col = mix(col, mix(INDIGO, LAV, 0.3), disc * bite * 0.3);
    col = mix(col, MOON, crescent * 0.92);
    col += LAV * (exp(-dm * 9.0) * 0.1 + exp(-dm * 2.6) * 0.035);
    cover = disc;
    return col;
}

// Grain against banding, and a soft vignette.
static float3 finish(float3 col, float2 uv, float2 res) {
    col += (hash21(floor(uv * res)) - 0.5) * 0.008;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.18 * dot(vq, vq);
    return max(col, 0.0);
}

// Where the still pass drew `p` (textures count rows from the top).
static float4 stillAt(float2 p, float aspect, texture2d<float> still) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = p / (float2(aspect, 1.0) * 2.0) + 0.5;
    return still.sample(smp, float2(uv.x, 1.0 - uv.y));
}
"#
    };
}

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
// It answers. The runes facing the pointer wake as it passes and the motes
// lean in toward it. And when kshell opens a menu (a pull of layer 9: where,
// how big, when it opened and closed), the heart flares and throws a bolt
// along a ley line of its own to the menu, where a circle of runes writes
// itself into the sky behind it, its seven nodes turning while the menu is
// open; when the menu closes the circle unwinds and the light runs home.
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

// The music at an angle round the sigil (radians, from +x): bass at the top,
// the treble round both sides to the bottom. 0 when nothing is playing.
static float music(constant float4 *bands, float a) {
    float s = fract((a - 1.5707963) / 6.2831853);
    float k = floor(s * 64.0);
    int i = int(k < 32.0 ? k : 63.0 - k);
    return bands[i / 4][i % 4];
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

    // the pointer, in the same space
    float2 m = (u.mouse / max(res, float2(1.0)) - 0.5) * float2(aspect, 1.0) * 2.0;
    float dm = length(p - m);

    // a menu being summoned: where, how big, when
    bool summoned = abs(u.pullLayer - 9.0) < 0.5 && t > u.pullHide - 0.1 && t < u.pullShow + 1.2;
    float2 C = u.pullCell;
    float2 B = max(u.pullSize, float2(0.04));
    float t0 = u.pullHide, t1 = u.pullShow;
    // the heart flares as it casts, and again as the light comes home
    float cast = 0.0;
    if (summoned) {
        // (branches, not step(): exp() of a close a long way off is inf, and
        // inf * 0 paints the sigil black)
        if (t > t0) cast += exp(-(t - t0) * 5.0);
        if (t > t1 + 0.3) cast += exp(-(t - t1 - 0.3) * 5.0) * 0.7;
    }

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
    // the bass, for the heart
    float bass = (u.spectrum[0][0] + u.spectrum[0][1] + u.spectrum[0][2] + u.spectrum[0][3]) * 0.25;
    if (r < 1.12) {
        float a = atan2(q.y, q.x);
        // the music where this point is round the sigil
        float tune = music(u.spectrum, a);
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
            // with music, each tick reaches out with its band: the ring of
            // ticks is the visualiser, white-hot at the tips
            float tickAngle = (floor(x) + 0.5 - t * 0.004) / 120.0 * 6.2831853;
            float v = music(u.spectrum, tickAngle);
            float len = mix(0.025, 0.045, major) + 0.17 * v;
            float d = abs(tk - 0.5) * r * 6.2831853 / 120.0;
            float on = hair(d, px * (1.0 + v)) * step(0.86, r) * step(r, 0.86 + len);
            glow += on * (0.7 + 0.8 * v);
            col += white * on * v * smoothstep(0.86 + len * 0.55, 0.86 + len, r) * 0.9;
        }
        // rune bands, turning opposite ways
        glow += runeBand(r, a, 0.66, 0.80, 44.0, t * 0.012, 0.0, t) * (1.0 + 1.6 * tune);
        glow += runeBand(r, a, 0.32, 0.42, 22.0, -t * 0.02, 100.0, t) * 0.9;
        // a heptagram, and a hexagram inside it, turning slowly
        float st = star(q, 0.64, 7, 3, t * 0.03);
        glow += hair(st, px * 1.5) * 0.75 + exp(-st * 55.0) * 0.14;
        float hx = star(q, 0.30, 6, 2, -t * 0.05);
        glow += hair(hx, px * 1.3) * 0.6 + exp(-hx * 65.0) * 0.12;

        // the runes facing the pointer wake as it comes near, and the whole
        // sigil flares as it casts
        float facing = pow(max(dot(q / max(r, 1e-3), normalize(m - E + 1e-4)), 0.0), 10.0);
        glow *= 1.0 + 0.9 * facing * exp(-max(length(m - E) - 0.9, 0.0) * 1.5) + 1.3 * exp(-dm * 5.0) + 1.2 * cast;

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
        col += white * exp(-r * 38.0) * (1.3 * pulse + 2.5 * cast + 1.2 * bass);
        col += violet * exp(-r * 7.0) * (0.45 * pulse + 0.6 * cast + 0.5 * bass);
        col += rose * exp(-r * 3.0) * 0.08;

        // every eleven seconds a pulse of power rolls out through the rings
        float wave = fract(t / 11.0) * 11.0;
        float wr = wave * 0.55;
        float wf = exp(-wave * 0.9) * smoothstep(0.0, 0.1, wave);
        col += mix(white, violet, 0.4) * (hair(abs(r - wr), px * 3.0) * 0.6 + exp(-abs(r - wr) * 25.0) * 0.25) * wf;
        // and the rings it crosses flare
        col += ink * glow * exp(-abs(r - wr) * 12.0) * wf * 1.2;
    } else {
        col += violet * exp(-(r - 1.12) * 4.0) * 0.015;
    }

    // ---- the summoning
    if (summoned) {
        float3 ink = mix(violet, rose, 0.35);
        float open = smoothstep(t0 + 0.2, t0 + 0.65, t);
        float shut = smoothstep(t1, t1 + 0.4, t);
        // the bolt's way: an arc from the heart to the menu, bowed upward
        float2 dir = C - E;
        float2 perp = normalize(float2(-dir.y, dir.x) + 1e-4);
        if (perp.y < 0.0) perp = -perp;
        float2 K = (E + C) * 0.5 + perp * length(dir) * 0.28;
        float2 lo = min(min(E, C), K) - 0.2, hi = max(max(E, C), K) + 0.2;
        if (all(p > lo) && all(p < hi)) {
            // closest point on the curve, by ten chords
            float d = 1e3, along = 0.0;
            float2 a = E;
            for (int i = 1; i <= 10; i++) {
                float s = float(i) / 10.0;
                float2 b = mix(mix(E, K, s), mix(K, C, s), s);
                float2 pa = p - a, ba = b - a;
                float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
                float dd = length(pa - ba * h);
                if (dd < d) { d = dd; along = (float(i) - 1.0 + h) / 10.0; }
                a = b;
            }
            // out: a comet from the heart, leaving the line lit behind it
            float head = smoothstep(t0, t0 + 0.28, t);
            float lit = step(along, head) * exp(-(head - along) * 4.0) * (1.0 - smoothstep(t0 + 0.3, t0 + 1.4, t));
            // held: a faint thread feeding the circle, sparks running along it
            float feed = open * (1.0 - shut) * (0.12 + 0.5 * exp(-fract(along * 3.0 - t * 0.9) * 8.0));
            // home: the comet runs back as the menu closes
            float back = 1.0 - smoothstep(t1, t1 + 0.3, t);
            float ret = step(t1, t) * step(back, along) * exp(-(along - back) * 4.0) * (1.0 - smoothstep(t1 + 0.3, t1 + 0.6, t));
            float line = lit + feed + ret;
            col += ink * (hair(d, px * 1.8) * 1.0 + exp(-d * 60.0) * 0.35 + exp(-d * 14.0) * 0.08) * line;
            col += white * hair(d, px * 0.9) * (lit + ret) * 0.6;
            // the comets' heads
            for (int k = 0; k < 2; k++) {
                float s = k == 0 ? head : back;
                float on = k == 0 ? step(t0, t) * (1.0 - step(0.999, head)) : step(t1, t) * step(0.001, back);
                float2 hp = mix(mix(E, K, s), mix(K, C, s), s);
                float hd = length(p - hp);
                col += (white * exp(-hd * 70.0) * 2.0 + spark * exp(-hd * 14.0) * 0.45 + violet * exp(-hd * 5.0) * 0.12) * on;
            }
        }

        // the circle behind the menu, a little wider than its corners
        float2 qc = p - C;
        float rr = length(qc);
        float Rc = length(B) * 1.04 + 0.05;
        if (rr > Rc * 0.75 && rr < Rc * 1.3) {
            float ang = atan2(qc.y, qc.x);
            // it writes itself both ways from where the bolt struck, and
            // unwinds back to that point
            float a0 = atan2(-dir.y, -dir.x);
            float from = abs(fract((ang - a0) / 6.2831853 + 0.5) - 0.5) * 2.0;
            float drawn = open * (1.0 - shut);
            float shown = smoothstep(drawn, drawn - 0.04, from) * step(0.001, drawn);
            float breathe = 0.8 + 0.2 * sin(t * 1.6);
            float g = 0.0;
            g += hair(abs(rr - Rc), px * 1.5) * 0.9 + exp(-abs(rr - Rc) * 40.0) * 0.18;
            g += hair(abs(rr - Rc * 0.93), px * 1.2) * 0.55;
            g += runeBand(rr, ang, Rc * 0.935, Rc * 0.995, max(18.0, floor(Rc * 70.0)), t * 0.02, 300.0, t) * 0.8;
            // seven nodes riding outside it, turning
            float spin = t * 0.08 + 0.6 * (1.0 - open);
            float step7 = 6.2831853 / 7.0;
            float k7 = floor((ang - spin) / step7 + 0.5);
            float2 node = float2(cos(spin + k7 * step7), sin(spin + k7 * step7)) * Rc * 1.12;
            float dn = length(qc - node);
            g += hair(abs(dn - 0.012), px * 1.2) * 0.8 + exp(-dn * 70.0) * 0.5;
            g += hair(abs(rr - Rc * 1.12), px) * 0.18;
            col += mix(violet, rose, smoothstep(Rc * 0.9, Rc * 1.15, rr)) * g * shown * breathe;
            // where the bolt struck, a ring of light rolls out
            float since = t - (t0 + 0.28);
            if (since > 0.0) {
                float wr = Rc * (0.75 + since * 1.6);
                col += mix(white, violet, 0.5) * exp(-abs(rr - wr) * 55.0) * exp(-since * 4.0) * 0.8;
            }
        }
    }

    // where the pointer is, a faint glow
    col += mix(violet, spark, 0.3) * exp(-dm * 12.0) * 0.05;

    // ---- motes drifting up, thicker round the sigil, leaning toward the
    // pointer
    {
        float2 pm = p + (m - p) * 0.22 * exp(-dm * 2.5);
        float2 mp = pm * 11.0;
        mp.y -= t * 0.9;
        mp.x += sin(p.y * 2.5 + t * 0.5) * 0.5;
        float2 id = floor(mp);
        float h = hash21(id + 7.0);
        float2 d2 = fract(mp) - 0.5 - (float2(hash21(id + 2.7), hash21(id + 9.1)) - 0.5) * 0.7;
        float d = length(d2);
        float near = exp(-r * 1.4) + 0.8 * exp(-dm * 3.0);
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
// Neon — a rain-soaked street at night. You stand in the middle of the road
// looking down a canyon of towers; blade signs hang off the walls on both
// sides, their glyphs buzzing in magenta, cyan and gold, now and then one
// stuttering; strings of bulbs sag across the street on cables. At the end of
// the street, across a crosswalk, a tower carries a great neon equaliser: the
// music kshell is playing, bass in the middle, in tubes that climb from cyan
// to magenta to gold (with nothing playing it idles in a slow dim swell). The
// road is wet: puddles mirror it all, streaked and broken by rain rings, and
// the rain itself catches the neon as it falls. Searchlights sweep the smog.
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
static float sdSeg(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}
static float sdBox(float2 p, float2 b) {
    float2 d = abs(p) - b;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

constant float3 MAGENTA = float3(1.00, 0.18, 0.59);
constant float3 CYAN    = float3(0.00, 0.94, 1.00);
constant float3 GOLD    = float3(1.00, 0.82, 0.25);
constant float3 VIOLET  = float3(0.56, 0.36, 1.00);
constant float3 NIGHT   = float3(0.043, 0.016, 0.094);
constant float3 SMOG    = float3(0.10, 0.03, 0.12);

constant float HALF  = 5.5;   // half the street, wall to wall
constant float WALLS = 20.0;  // where the walls stop: the cross street
constant float END   = 25.0;  // the tower across it
constant int   SIGNS = 10;
constant float CAMZ  = 9.0;
constant float EQY   = 6.0;   // the equaliser's middle, up the end tower   // where you stand, a little way down the street

// ---- the blade signs, alternating sides down the street
struct Sign { float z; float side; float y0; float h; float3 c; float on; float seed; };

static Sign blade(int i, float t) {
    float fi = float(i);
    float h1 = hash21(float2(fi, 3.1));
    float h2 = hash21(float2(fi, 7.7));
    float h3 = hash21(float2(fi, 1.9));
    Sign s;
    s.side = (i % 2 == 0) ? -1.0 : 1.0;
    s.z = CAMZ + 2.6 + fi * 0.8 + h1 * 0.3;
    s.y0 = 2.6 + h2 * 2.0;
    s.h = 2.4 + h3 * 3.0;
    int pick = int(h1 * 3.0 + h2 * 2.0 + fi) % 4;
    s.c = pick == 0 ? MAGENTA : (pick == 1 ? CYAN : (pick == 2 ? VIOLET : GOLD));
    // steady mostly; now and then one stutters for a moment
    float cyc = fract(t * 0.05 + h3 * 7.0);
    float stutter = step(cyc, 0.05) * step(0.45, fract(sin(t * 47.0 + fi * 13.0) * 4375.5));
    s.on = 1.0 - stutter * 0.9;
    s.seed = fi * 17.0 + 3.0;
    return s;
}

// a made-up glyph: a few strokes on a 3x3 lattice of the unit square
static float glyph(float2 q, float seed) {
    float d = 1e3;
    for (int k = 0; k < 5; k++) {
        float fk = float(k);
        float2 a = floor(float2(hash21(float2(seed, fk * 1.7)), hash21(float2(seed + 3.3, fk * 2.9))) * 2.999) * 0.5;
        float dir = hash21(float2(seed + 9.1, fk));
        float2 step2 = dir < 0.5 ? float2(0.5, 0.0) : float2(0.0, 0.5);
        if (hash21(float2(seed + 5.0, fk)) > 0.6) step2 *= 2.0;
        float2 b = a + step2;
        b = select(b, a - step2, b > 1.0);
        d = min(d, sdSeg(q, a, b));
    }
    return d;
}

// light thrown on a surface at pos by the signs
static float3 spill(float3 pos, thread const Sign *signs, float pulse) {
    float3 l = float3(0.0);
    for (int i = 0; i < SIGNS; i++) {
        Sign s = signs[i];
        float3 c = float3(s.side * (HALF - 0.55), s.y0 + s.h * 0.5, s.z);
        float3 d = pos - c;
        d.y /= max(s.h * 0.35, 1.0);
        l += s.c * s.on / (1.0 + dot(d, d) * 0.9);
    }
    return l * pulse;
}

// the music: band k of 32, lowest first
static float band(constant Uniforms &u, int k) { return u.spectrum[k / 4][k % 4]; }

// ---- the sky: smog lit from below, searchlights, passing aircraft
static float3 skyAt(float3 rd, float t) {
    float e = rd.y;
    float3 col = mix(float3(0.24, 0.06, 0.24), NIGHT, smoothstep(-0.02, 0.45, e));
    float2 cp = rd.xz / max(e + 0.08, 0.06) * 0.6 + float2(t * 0.015, 0.0);
    float cl = vnoise(cp) * 0.6 + vnoise(cp * 2.3 + 4.0) * 0.4;
    col += mix(MAGENTA, VIOLET, 0.4) * smoothstep(0.35, 0.9, cl) * 0.22 * exp(-max(e, 0.0) * 3.0);
    // two searchlights behind the end tower
    for (int k = 0; k < 2; k++) {
        float fk = float(k);
        float ang = sin(t * (0.11 + fk * 0.04) + fk * 2.4) * 0.55 + (fk - 0.5) * 0.5;
        float2 dir = float2(sin(ang), cos(ang));
        float2 from = float2((fk - 0.5) * 0.5, 0.0);
        float2 q = float2(rd.x / max(rd.z, 0.1), e / max(rd.z, 0.1)) - from;
        float along = dot(q, dir);
        float across = abs(q.x * dir.y - q.y * dir.x);
        col += mix(CYAN, float3(0.8, 0.9, 1.0), 0.5) * exp(-across / (0.015 + along * 0.06)) * step(0.0, along) * exp(-along * 1.6) * 0.18;
    }
    // aircraft crossing, a light blinking red
    float2 sp = float2(rd.x / max(rd.z, 0.1), e / max(rd.z, 0.1));
    for (int k = 0; k < 2; k++) {
        float fk = float(k);
        float x = fract(t * 0.012 + fk * 0.53) * 4.0 - 2.0;
        float2 c = float2(x, 0.55 + fk * 0.25);
        float blink = step(0.85, fract(t * 0.9 + fk * 0.3));
        col += float3(1.0, 0.2, 0.25) * exp(-length(sp - c) * 300.0) * blink * 2.0;
        col += float3(0.9, 0.95, 1.0) * exp(-length(sp - c - float2(0.01, 0.0)) * 500.0) * 0.8;
    }
    return col;
}

// ---- the street's walls
static float3 wallAt(float3 h, float side, float fp, float t, float pulse, thread const Sign *signs) {
    float seg = floor((h.z + side * 2.3) / 6.5);
    float hb = 9.0 + 22.0 * hash21(float2(seg, side + 3.0));
    float3 base = float3(0.030, 0.014, 0.055) * (0.7 + 0.6 * hash21(float2(seg, side)));
    float3 col = base;
    float2 aa = float2(fp * 1.5);
    if (h.y < 3.4) {
        // the storefronts: lit glass, mullions, a sill
        float sf = fract((h.z + side * 2.3) / 3.25);
        float shop = floor((h.z + side * 2.3) / 3.25);
        float hs = hash21(float2(shop, side * 5.0));
        float3 glow = hs > 0.66 ? float3(1.0, 0.55, 0.30) : (hs > 0.33 ? CYAN * 0.8 : MAGENTA * 0.8);
        float pane = smoothstep(0.08, 0.08 + aa.x, sf) * smoothstep(0.92, 0.92 - aa.x, sf)
                   * smoothstep(0.6, 0.6 + aa.y, h.y) * smoothstep(3.0, 3.0 - aa.y, h.y);
        float lit = step(0.25, hs);
        col = mix(col, glow * (0.12 + 0.14 * vnoise(float2(h.z * 3.0, h.y * 2.0))) * lit, pane);
        col += glow * hair(abs(h.y - 3.15), 0.05 + fp) * 0.5 * lit;
    } else {
        // the windows, storey by storey
        float2 w = float2((h.z + side * 2.3) / 1.1, (h.y - 3.6) / 1.8);
        float2 wi = floor(w);
        float2 wf = fract(w);
        float2 fw = fwidth(w) + 1e-4;
        float pane = smoothstep(0.2, 0.2 + fw.x, wf.x) * smoothstep(0.8, 0.8 - fw.x, wf.x)
                   * smoothstep(0.25, 0.25 + fw.y, wf.y) * smoothstep(0.8, 0.8 - fw.y, wf.y);
        float hw = hash21(wi + side * 31.0);
        float lit = step(0.78, hw) * (0.5 + 0.5 * vnoise(float2(wi.x * 3.0 + wf.x * 4.0, wi.y * 7.0 + wf.y * 2.0)));
        lit *= 0.75 + 0.25 * step(0.5, fract(wf.y * 6.0));
        float3 wc = hw > 0.95 ? CYAN : (hw > 0.9 ? MAGENTA : float3(1.0, 0.62, 0.38));
        // a few flicker as screens do
        float tv = step(0.97, hash21(wi + 9.0)) * (0.5 + 0.5 * sin(t * 9.0 + hw * 40.0));
        col += wc * pane * (lit * 0.22 + tv * 0.25) * (1.0 - smoothstep(0.0, 1.0, max(fw.x, fw.y) * 2.0) * 0.6);
        // a ledge every storey
        col += base * 1.5 * hair(abs(wf.y - 0.05), fw.y * 1.5 + 0.04);
    }
    // the seams between buildings, and their tops catching the smog's glow
    float sx = fract((h.z + side * 2.3) / 6.5);
    col *= 0.6 + 0.4 * smoothstep(0.0, 0.02 + fp, sx);
    col += mix(MAGENTA, VIOLET, 0.5) * hair(hb - h.y, 0.12 + fp) * 0.35;
    col += spill(h, signs, pulse) * 0.10;
    return col;
}

// ---- the equaliser on the end tower: x -5…5, EQY ± 3.5
static float3 equaliser(float2 b, float fp, float t, float pulse, float music, constant Uniforms &u) {
    float3 col = float3(0.012, 0.006, 0.025);
    float2 c = b - float2(0.0, EQY);
    // the double tube round it
    float fr = sdBox(c, float2(4.9, 3.4));
    col += CYAN * (hair(abs(fr), 0.035 + fp) * 1.2 + exp(-abs(fr) * 9.0) * 0.18) * pulse;
    float fr2 = sdBox(c, float2(4.72, 3.22));
    col += MAGENTA * (hair(abs(fr2), 0.025 + fp) * 0.9 + exp(-abs(fr2) * 12.0) * 0.12) * pulse;
    // 64 columns, the 32 bands mirrored about the middle, bass in the middle
    float x = (b.x + 4.5) / 9.0;
    float y = (b.y - (EQY - 3.0)) / 6.0;
    if (x > 0.0 && x < 1.0 && y > -0.02 && y < 1.02) {
        float fc = x * 64.0;
        float ci = floor(fc);
        int k = int(ci < 32.0 ? 31.0 - ci : ci - 32.0);
        float level = band(u, k);
        // nothing playing: a slow, dim swell so the sign isn't dead
        float idle = 0.10 + 0.07 * sin(t * 0.9 - float(k) * 0.35) + 0.03 * sin(t * 2.3 + float(k) * 1.1);
        level = mix(idle, level, music);
        float rows = 18.0;
        float fy = y * rows;
        float ri = floor(fy);
        float2 cell = float2(fract(fc) - 0.5, fract(fy) - 0.5) * float2(9.0 / 64.0, 6.0 / rows);
        float d = sdBox(cell, float2(9.0 / 64.0 * 0.28, 6.0 / rows * 0.14)) - 0.02;
        float hgt = (ri + 0.5) / rows;
        float3 tube = hgt < 0.5 ? mix(CYAN, VIOLET, hgt * 2.0) : (hgt < 0.82 ? mix(VIOLET, MAGENTA, (hgt - 0.5) / 0.32) : mix(MAGENTA, GOLD, (hgt - 0.82) / 0.18));
        float lit = step(hgt, level);
        float bright = mix(0.55, 1.0, music) * pulse;
        col += tube * hair(d, 0.012 + fp) * (lit * 1.3 * bright + 0.05);
        col += tube * exp(-max(d, 0.0) * 40.0) * lit * 0.25 * bright;
        // the column's glow rising behind the tubes
        col += tube * smoothstep(level, level - 0.3, y) * 0.05 * bright;
    }
    return col;
}

// ---- the end tower's face
static float3 towerAt(float3 h, float fp, float t, float pulse, float music, constant Uniforms &u, thread const Sign *signs) {
    if (abs(h.x) < 5.3 && abs(h.y - EQY) < 3.6) {
        return equaliser(h.xy, fp, t, pulse, music, u);
    }
    float3 col = float3(0.026, 0.012, 0.05);
    float2 w = float2(h.x / 0.9, (h.y - 3.4) / 1.5);
    float2 wi = floor(w);
    float2 wf = fract(w);
    float2 fw = fwidth(w) + 1e-4;
    float pane = smoothstep(0.2, 0.2 + fw.x, wf.x) * smoothstep(0.8, 0.8 - fw.x, wf.x)
               * smoothstep(0.25, 0.25 + fw.y, wf.y) * smoothstep(0.8, 0.8 - fw.y, wf.y);
    float hw = hash21(wi + 77.0);
    float blinds = 0.75 + 0.25 * step(0.5, fract(wf.y * 6.0));
    col += float3(1.0, 0.62, 0.38) * pane * step(0.8, hw) * 0.16 * blinds * (0.6 + 0.4 * vnoise(wi * 3.0 + wf)) * step(3.4, h.y);
    // the arcade at street level
    if (h.y < 2.2) col += mix(GOLD, MAGENTA, 0.5 + 0.5 * sin(h.x * 0.7)) * 0.22 * smoothstep(2.2, 0.4, h.y);
    col += spill(h, signs, pulse) * 0.06;
    col += mix(MAGENTA, VIOLET, 0.5) * hair(30.0 - h.y, 0.15 + fp) * 0.4;
    return col;
}

// ---- one ray through the street, the road excepted: what it meets first
// within tMax, and how far that is (1e9 for the sky)
static float3 scene(float3 ro, float3 rd, float tMax, float pxa, float t, float pulse, float music,
                    constant Uniforms &u, thread const Sign *signs, thread float &dist) {
    dist = 1e9;
    float3 col = float3(0.0);
    int what = 0; // 0 sky, 1 left wall, 2 right wall, 3 tower, 4 sign
    float3 hp = float3(0.0);
    Sign hitSign;
    hitSign.z = 0.0; hitSign.side = 0.0; hitSign.y0 = 0.0; hitSign.h = 0.0;
    hitSign.c = float3(0.0); hitSign.on = 0.0; hitSign.seed = 0.0;

    // walls
    for (int s = 0; s < 2; s++) {
        float side = s == 0 ? -1.0 : 1.0;
        if (rd.x * side <= 0.0) continue;
        float tw = (side * HALF - ro.x) / rd.x;
        float3 h = ro + rd * tw;
        if (tw > 0.0 && tw < dist && h.z < WALLS && h.y > 0.0) {
            float seg = floor((h.z + side * 2.3) / 6.5);
            float hb = 9.0 + 22.0 * hash21(float2(seg, side + 3.0));
            if (h.y < hb) { dist = tw; what = 1 + s; hp = h; }
        }
    }
    // the tower across the cross street
    if (rd.z > 0.0) {
        float tt = (END - ro.z) / rd.z;
        float3 h = ro + rd * tt;
        if (tt < dist && abs(h.x) < 16.0 && h.y < 30.0) { dist = tt; what = 3; hp = h; }
    }
    // the blade signs
    for (int i = 0; i < SIGNS; i++) {
        Sign s = signs[i];
        float ts = (s.z - ro.z) / rd.z;
        if (ts <= 0.0 || ts >= dist) continue;
        float3 h = ro + rd * ts;
        float out = HALF - s.side * h.x;
        if (out > 0.0 && out < 1.1 && h.y > s.y0 && h.y < s.y0 + s.h) {
            dist = ts; what = 4; hp = h; hitSign = s;
        }
    }
    if (dist > tMax) return float3(0.0);

    float fp = dist * pxa;
    if (what == 0) {
        col = skyAt(rd, t);
    } else if (what <= 2) {
        col = wallAt(hp, what == 1 ? -1.0 : 1.0, fp, t, pulse, signs);
    } else if (what == 3) {
        col = towerAt(hp, fp, t, pulse, music, u, signs);
    } else {
        Sign s = hitSign;
        float out = HALF - s.side * hp.x;
        float2 lc = float2(out - 0.55, hp.y - (s.y0 + s.h * 0.5));
        col = float3(0.02, 0.01, 0.035) + s.c * 0.05 * s.on;
        float fr = abs(sdBox(lc, float2(0.46, s.h * 0.5 - 0.07)));
        col += s.c * (hair(fr, 0.025 + fp) * 1.3 + exp(-fr * 22.0) * 0.25) * s.on * pulse;
        // the glyphs, one above another
        float v = hp.y - s.y0 - 0.25;
        float n = floor((s.h - 0.5) / 0.95);
        float ci = floor(v / 0.95);
        if (ci >= 0.0 && ci < n) {
            float2 q = float2((out - 0.17) / 0.76, fract(v / 0.95) * 0.95 / 0.76);
            float dg = glyph(q, s.seed + ci * 5.0) * 0.76;
            float3 core = mix(s.c, float3(1.0), 0.55);
            col += core * hair(dg, 0.03 + fp) * s.on * 1.4 * pulse;
            col += s.c * exp(-dg * 14.0) * 0.45 * s.on * pulse;
        }
    }

    // the cables across the street, bulbs strung along them
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float zc = CAMZ + 2.5 + fk * 3.3;
        float tc = (zc - ro.z) / rd.z;
        if (tc <= 0.0 || tc >= dist) continue;
        float3 h = ro + rd * tc;
        if (abs(h.x) > HALF) continue;
        float sx = h.x / HALF;
        float cy = 7.4 + fk * 0.6 - 1.1 * (1.0 - sx * sx);
        float fc = tc * pxa;
        float dc = abs(h.y - cy);
        col = mix(col, float3(0.01, 0.005, 0.02), hair(dc, 0.02 + fc * 1.5) * 0.9);
        float bx = fract(h.x / 0.7) - 0.5;
        float2 bd = float2(bx * 0.7, h.y - (cy - 0.12));
        float3 bc = fmod(floor(h.x / 0.7) + fk, 3.0) < 1.0 ? GOLD : (fmod(floor(h.x / 0.7) + fk, 3.0) < 2.0 ? MAGENTA : CYAN);
        col += bc * (hair(length(bd), 0.05 + fc) * 1.2 + exp(-length(bd) * 10.0) * 0.25) * pulse;
    }

    // haze: the street's air, thickening with distance, lit by the signs
    float fog = 1.0 - exp(-min(dist, 60.0) * 0.035);
    col = mix(col, SMOG, fog * 0.7);
    // the signs' glow in the air between here and what the ray hit
    for (int i = 0; i < SIGNS; i++) {
        Sign s = signs[i];
        float ts = (s.z - ro.z) / rd.z;
        if (ts <= 0.0 || ts >= dist) continue;
        float3 h = ro + rd * ts;
        float out = HALF - s.side * h.x;
        float dr = max(sdBox(float2(out - 0.55, h.y - (s.y0 + s.h * 0.5)), float2(0.55, s.h * 0.5)), 0.0);
        col += s.c * exp(-dr * 1.6) * 0.09 * s.on * pulse;
    }
    // and the equaliser's
    if (rd.z > 0.0 && dist > END - 0.01) {
        float tt = (END - ro.z) / rd.z;
        float3 h = ro + rd * tt;
        float dr = max(sdBox(h.xy - float2(0.0, EQY), float2(5.0, 3.5)), 0.0);
        col += mix(VIOLET, MAGENTA, 0.5) * exp(-dr * 0.9) * 0.12 * pulse * mix(0.5, 1.0, music);
    }
    return col;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float energy = 0.0;
    for (int k = 0; k < 8; k++) energy += dot(u.spectrum[k], float4(1.0));
    float music = smoothstep(0.1, 1.0, energy);
    float bass = dot(u.spectrum[0], float4(0.25));
    float pulse = 1.0 + 0.35 * bass * music;

    float focal = 1.7;
    float3 ro = float3(0.0, 1.7, CAMZ);
    float3 rd = normalize(float3(p.x, p.y + 0.22, focal));
    float pxa = px / focal;

    Sign signs[SIGNS];
    for (int i = 0; i < SIGNS; i++) signs[i] = blade(i, t);

    float tf = rd.y < 0.0 ? -ro.y / rd.y : 1e9;
    float dist;
    float3 col = scene(ro, rd, tf, pxa, t, pulse, music, u, signs, dist);

    if (tf < dist) {
        // ---- the wet road
        float3 h = ro + rd * tf;
        float fp = tf * pxa;
        bool walk = abs(h.x) > HALF - 1.4 && h.z < WALLS;
        float3 base = walk ? float3(0.035, 0.025, 0.05) : float3(0.018, 0.012, 0.028);
        if (walk) {
            float2 tile = abs(fract(h.xz / 1.1) - 0.5);
            base *= 0.8 + 0.2 * smoothstep(0.47, 0.47 - fp * 2.0, max(tile.x, tile.y));
        } else {
            // the centre line, and a crosswalk before the tower
            float dash = step(0.5, fract(h.z / 3.0)) * hair(abs(h.x), 0.07 + fp);
            base += GOLD * dash * 0.12 * step(h.z, WALLS);
            float zebra = step(WALLS + 0.8, h.z) * step(h.z, WALLS + 3.2) * step(0.5, fract(h.x / 1.0));
            base += float3(0.10, 0.09, 0.12) * zebra;
        }
        // puddles: mirrors where the water stands, streaks elsewhere
        float puddle = smoothstep(0.42, 0.58, vnoise(h.xz * float2(0.45, 0.25) + 3.0));
        // rain rings
        float2 cell = floor(h.xz * 1.6);
        float2 cf = fract(h.xz * 1.6) - 0.5;
        float hr = hash21(cell);
        float ph = fract(t * 1.1 + hr * 7.0);
        float rr = length(cf - (float2(hash21(cell + 1.7), hash21(cell + 4.3)) - 0.5) * 0.5);
        float ring = hair(abs(rr - ph * 0.35), 0.03 + fp * 1.6) * (1.0 - ph) * exp(-tf * 0.08);
        // the reflection: stretched toward you and smeared into
        // streaks as wet asphalt does, sharp where the water stands
        float streak = (vnoise(float2(h.x * 14.0, h.z * 0.35 + t * 0.4)) - 0.5) * mix(0.35, 0.05, puddle);
        float2 wob = float2(vnoise(float2(h.x * 3.0, h.z * 1.5 + t * 0.5)), vnoise(float2(h.x * 2.0 + 9.0, h.z * 1.2))) - 0.5;
        float3 rr3 = float3(rd.x + wob.x * 0.008 + ring * 0.006, -rd.y * 1.7 + 0.09 + streak * 0.2 + ring * 0.02, rd.z);
        rr3 = normalize(rr3);
        float rdist;
        float3 refl = scene(h + float3(0.0, 0.01, 0.0), rr3, 1e9, pxa, t, pulse, music, u, signs, rdist);
        float fres = 0.04 + 0.96 * pow(1.0 - abs(rd.y), 5.0);
        float wet = mix(0.85, 1.25, puddle) * mix(0.75, 1.0, fres);
        float fog = 1.0 - exp(-tf * 0.035);
        col = mix(base + spill(h, signs, pulse) * 0.05, SMOG, fog * 0.7) + refl * wet;
        col += float3(0.6, 0.5, 0.8) * ring * 0.15;
    }

    // ---- the rain, catching the neon
    float lum = dot(col, float3(0.3, 0.5, 0.2));
    for (int l = 0; l < 3; l++) {
        float fl = float(l);
        float sc = 55.0 + fl * 45.0;
        float2 q = float2((p.x + p.y * 0.08) * sc, p.y * (3.0 + fl) + t * (2.2 + fl * 0.8));
        float col_i = floor(q.x);
        float hc = hash21(float2(col_i, fl * 7.0));
        float y = fract(q.y + hc * 13.0);
        float len = 0.10 + 0.08 * hc;
        float streak = smoothstep(0.0, len * 0.3, y) * smoothstep(len, len * 0.5, y) * step(0.55, hc);
        float thin = hair(abs(fract(q.x) - 0.5), 0.18);
        col += (float3(0.55, 0.5, 0.7) * 0.05 + col * 0.6 + lum * 0.4) * streak * thin * (0.45 - fl * 0.1);
    }

    // ---- the lens: a little grain, scanlines, vignette
    col *= 0.94 + 0.06 * sin(uv.y * res.y * 1.5);
    col += (hash21(uv * res + fract(t * 7.0)) - 0.5) * 0.02;
    float2 vq = (in.uv - 0.5) * 2.0;
    col *= 1.0 - 0.3 * dot(vq, vq) * 0.5;
    // a gentle tone curve so the tubes burn without clipping flat
    col = col / (1.0 + col * 0.25);
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "neon-classic",
        r#"
// Neon (classic) — a synthwave city at night. A sunset sky over a huge striped sun; a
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

//~palette
    float3 gold   = float3(0.91, 0.77, 0.42);
    float3 ember  = float3(1.00, 0.62, 0.37);
    float3 silver = float3(0.78, 0.83, 0.96);
    float3 white  = float3(1.00, 0.97, 0.90);
//~/palette

    // the sun, low on the right, and the moon across it
//~sun-place
    float2 S = float2(aspect * 0.46, -0.30);
    float R = 0.14;
//~/sun-place
    float2 sp = p - S;
    float ds = length(sp);
//~moon-place
    float2 M = S + float2(-0.055 + 0.02 * sin(t * 0.05), 0.045);
//~/moon-place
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

//~sky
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

//~/sky
//~planet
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

//~/planet
//~sun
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
//~/sun
    // ---- the music: a ring of bars round the sun, rising with whatever
    // kshell is playing — bass at the top, the treble round both sides to the
    // bottom — gold, white-hot at the tips, with a soft bloom
    {
        float a = atan2(sp.y, sp.x);
        float s = fract((a - 1.5707963) / 6.2831853);
        float seg = floor(s * 64.0);
        int k = int(seg < 32.0 ? seg : 63.0 - seg);
        float v = u.spectrum[k / 4][k % 4];
        if (v > 0.003 && ds > R * 1.3 && ds < R * 4.2) {
            float r0 = R * 1.45;
            float len = R * (0.06 + 1.7 * v);
            // the bar's own angle, and how far across it this point is
            float centre = (seg + 0.5) / 64.0 * 6.2831853 + 1.5707963;
            float across = abs(sin(a - centre)) * ds;
            float hw = 3.14159265 / 64.0 * r0 * 0.32;
            float along = ds - r0;
            float body = smoothstep(px * 1.2, -px * 1.2, across - hw)
                       * smoothstep(-px * 1.5, px * 1.5, along) * smoothstep(px * 1.5, -px * 1.5, along - len);
            float tip = exp(-abs(along - len) * 160.0) * step(across, hw * 1.3);
            float3 tint = mix(gold, white, smoothstep(0.4, 1.0, along / max(len, 1e-3)) * v);
            col += tint * body * (0.12 + 0.4 * v) * smoothstep(0.0, 0.35, along / max(len, 1e-3) + 0.1);
            col += white * tip * v * 1.1;
            col += gold * exp(-max(across - hw, 0.0) * 90.0) * step(0.0, along) * step(along, len) * v * 0.1;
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
        // lifted out of the sky by kshell, to become a menu: fade it away
        // while it's gone, and back in as it returns
        float pulled = 0.0;
        if (abs(u.pullLayer - fl) < 0.5 && abs(id.x - u.pullCell.x) < 0.5 && abs(id.y - u.pullCell.y) < 0.5) {
            pulled = smoothstep(u.pullHide, u.pullHide + 0.12, t) * (1.0 - smoothstep(u.pullShow, u.pullShow + 0.2, t));
            if (pulled > 0.999) continue;
        }
        float3 before = col;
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
            // (only on the glass: round it, where most of the pixels that
            // get this far are, it would be multiplied away)
            if (inside > 0.0) {
                float glow = 0.5 + 1.2 * prox + 1.4 * band;
                float kind = hash21(id + 17.1 + fl);
                col += slate_ink(x, b, kind, id + fl, aa * 0.9, t, gold, ember, silver, white) * inside * glow;
            }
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
        col = mix(col, before, pulled);
    }

//~dust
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

//~/dust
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
        "eclipse-corona",
        r#"
// Eclipse: Corona — totality, close up and nothing in the way. A black moon
// fills the middle of the sky, the sun's corona blazing out round it in long
// streamers that slowly turn and flutter, polar plumes fanning from top and
// bottom, rose-red prominences looping off the limb and a thin pink
// chromosphere hugging it. Every 10 s Baily's beads string the edge and the
// diamond ring breaks out, a ring of light rolling out across the sky. Two
// bright planets stand near the sun, the stars are out, and all round the
// horizon the planet's air glows like a sunset on every side. The music
// rings the sun in bars of gold. No slates: kshell's menus open the Eclipse
// way of old, waxing from behind a sliding moon.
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
    float3 rose   = float3(1.00, 0.36, 0.46);

    float2 S = float2(aspect * 0.1, 0.12);
    float R = 0.24;
    float2 sp = p - S;
    float ds = length(sp);
    float a = atan2(sp.y, sp.x);
    // the moon a hair off centre, drifting, so the beads and the diamond
    // break out on one side
    float2 M = S + float2(0.006 * sin(t * 0.05), -0.004);
    float dm = length(p - M) - R * 1.005;
    float2 D = S + normalize(S - M + float2(1e-4, 1e-4)) * R;

    float wave = fract(t / 10.0);
    float front = wave * 5.2;
    float fade = 1.0 - smoothstep(0.6, 1.0, wave);
    float flash = exp(-pow((wave - 0.025) / 0.018, 2.0));
    float beads = exp(-pow((wave - 0.008) / 0.01, 2.0)) + exp(-pow((wave - 0.998) / 0.01, 2.0));

    // ---- the sky at totality: midnight blue overhead, the corona's light
    // spread through it, stars out
    float3 col = mix(float3(0.018, 0.024, 0.056), float3(0.006, 0.009, 0.026), smoothstep(-1.0, 1.0, p.y));
    col += silver * 0.05 * exp(-ds * 1.2);
    col += gold * 0.04 * flash * exp(-ds * 0.8);
    {
        float2 g = p * 75.0;
        float2 id = floor(g);
        float h = hash21(id);
        if (h > 0.982) {
            float2 c = id + 0.5 + (float2(hash21(id + 3.1), hash21(id + 7.7)) - 0.5) * 0.7;
            float tw = 0.6 + 0.4 * sin(t * (0.6 + h * 2.0) + h * 40.0);
            col += silver * exp(-length(g - c) * 3.5) * 0.5 * tw * smoothstep(0.6, 1.4, ds);
        }
    }
    // two bright planets near the sun
    for (int k = 0; k < 2; k++) {
        float2 at = S + (k == 0 ? float2(-0.62, 0.28) : float2(0.55, -0.42));
        float dp = length(p - at);
        float3 tint = k == 0 ? white : mix(gold, white, 0.5);
        col += tint * (exp(-dp / (px * 2.2)) * 1.2 + exp(-dp * 40.0) * 0.12);
    }
    // a star falling, every 7 s or so
    {
        float k = floor(t / 7.0);
        float tt = t - k * 7.0;
        if (tt < 0.9) {
            float2 a0 = float2((hash21(float2(k, 1.0)) * 1.6 - 0.8) * aspect, 0.95 - hash21(float2(k, 2.0)) * 0.25);
            float2 dir = normalize(float2(hash21(float2(k, 3.0)) > 0.5 ? 1.0 : -1.0, -0.38));
            float2 head = a0 + dir * tt * 1.4;
            float along = clamp(dot(p - head, -dir) / 0.3, 0.0, 1.0);
            float dseg = sdSeg(p, head, head - dir * 0.3);
            float life = smoothstep(0.0, 0.1, tt) * smoothstep(0.9, 0.6, tt);
            col += mix(white, silver, along) * exp(-dseg * 700.0) * (1.0 - along) * life * 0.9 * smoothstep(R * 1.5, R * 3.0, ds);
        }
    }
    // the ring of light rolling out, and the shadow bands behind it
    col += gold * (exp(-pow((ds - front) / 0.008, 2.0)) * 0.12 + exp(-pow((ds - front) / 0.08, 2.0)) * 0.03)
           * fade * smoothstep(R, R * 1.6, ds);

    // ---- the corona: streamers out to three radii, turning and fluttering,
    // plumes fanning from the poles
    if (ds > R * 0.98) {
        float rr = ds / R;
        float turn = t * 0.006;
        float streamers = vnoise(float2((a + turn) * 6.0, 0.5)) * 0.55 + vnoise(float2((a + turn) * 13.0, rr * 0.6 - t * 0.05)) * 0.3
                        + vnoise(float2((a - turn) * 31.0, rr * 2.0 - t * 0.12)) * 0.15;
        float reach = 0.8 + 2.6 * pow(streamers, 2.0);
        float out = (rr - 1.0) / reach;
        float body = exp(-out * 3.2) * smoothstep(0.25, 0.75, streamers);
        float inner = exp(-(rr - 1.0) * 7.0);
        // the plumes: fine straight rays at the top and bottom
        float pole = pow(abs(sin(a)), 6.0);
        float plume = pole * pow(vnoise(float2(a * 70.0, 0.3)), 2.0) * exp(-(rr - 1.0) * 2.2);
        float3 cor = mix(white, gold, smoothstep(0.0, 0.8, out));
        col += cor * (body * 0.55 + inner * 0.55 + plume * 0.35);
        col += ember * exp(-(rr - 1.0) * 1.2) * 0.08;
        // the prominences: rose loops standing off the limb
        for (int k = 0; k < 5; k++) {
            float fk = float(k);
            float pa = hash21(float2(fk, 3.0)) * 6.2831853;
            float span = 0.06 + 0.08 * hash21(float2(fk, 5.0));
            float da = abs(fract((a - pa) / 6.2831853 + 0.5) - 0.5) * 6.2831853;
            if (da > span * 1.4) continue;
            float hgt = R * (0.08 + 0.12 * hash21(float2(fk, 9.0))) * (0.85 + 0.15 * sin(t * 0.3 + fk));
            float arc = hgt * sqrt(max(1.0 - pow(da / span, 2.0), 0.0));
            float d = abs((ds - R) - arc);
            float loop = exp(-d / (px * 2.5)) * step(da, span) + exp(-max(ds - R, 0.0) / (px * 6.0)) * exp(-da / span * 2.0) * 0.4;
            col += rose * loop * (0.6 + 0.4 * vnoise(float2(a * 50.0, t * 0.5)));
        }
        // the chromosphere: a thin pink ring right on the limb
        col += rose * exp(-abs(ds - R) / (px * 2.0)) * 0.7;
    }

    // ---- the moon: black, its earthshine faint, a silver hairline
    {
        float disc = smoothstep(px * 1.5, -px * 1.5, dm);
        float2 mp = (p - M) / R;
        float shine = vnoise(mp * 4.0 + 2.0) * 0.5 + vnoise(mp * 9.0) * 0.5;
        col = mix(col, float3(0.012, 0.016, 0.03) + silver * 0.02 * shine, disc);
        col += silver * 0.18 * smoothstep(px * 2.0, 0.0, abs(dm));
    }
    // Baily's beads, and the diamond ring breaking out
    if (beads > 0.01) {
        float da0 = atan2(D.y - S.y, D.x - S.x);
        for (int i = 0; i < 9; i++) {
            float fi = float(i);
            float aa = da0 + (fi - 4.0) * 0.085;
            float2 bp = S + float2(cos(aa), sin(aa)) * R * 1.003;
            float flick = 0.6 + 0.4 * sin(t * 40.0 + fi * 2.3);
            col += white * exp(-length(p - bp) * 280.0) * beads * 1.5 * flick;
        }
    }
    if (flash > 0.01) {
        float2 dd = p - D;
        col += white * exp(-length(dd) * 35.0) * flash * 2.2;
        col += mix(white, gold, 0.4) * exp(-abs(dd.y) * 200.0) * exp(-abs(dd.x) * 1.4) * flash * 0.9;
        col += white * exp(-abs(dd.x) * 240.0) * exp(-abs(dd.y) * 7.0) * flash * 0.5;
        col += gold * exp(-length(dd) * 5.0) * flash * 0.35;
    }

    // ---- the music: a ring of bars round the corona
    {
        float s = fract((a - 1.5707963) / 6.2831853);
        float seg = floor(s * 64.0);
        int k = int(seg < 32.0 ? seg : 63.0 - seg);
        float v = u.spectrum[k / 4][k % 4];
        float r0 = R * 1.55;
        if (v > 0.003 && ds > r0 * 0.95 && ds < R * 4.0) {
            float len = R * (0.05 + 1.4 * v);
            float centre = (seg + 0.5) / 64.0 * 6.2831853 + 1.5707963;
            float across = abs(sin(a - centre)) * ds;
            float hw = 3.14159265 / 64.0 * r0 * 0.32;
            float along = ds - r0;
            float body = smoothstep(px * 1.2, -px * 1.2, across - hw)
                       * smoothstep(-px * 1.5, px * 1.5, along) * smoothstep(px * 1.5, -px * 1.5, along - len);
            float tip = exp(-abs(along - len) * 160.0) * step(across, hw * 1.3);
            col += mix(gold, white, smoothstep(0.4, 1.0, along / max(len, 1e-3)) * v) * body * (0.12 + 0.4 * v);
            col += white * tip * v * 1.1;
        }
    }

    // ---- the planet: dark, its air glowing like a sunset all round the
    // horizon (the shadow ends there), cities on the night side
    {
        float Rp = 6.0;
        float2 C = float2(-aspect * 0.05, -0.95 - Rp);
        float dpl = length(p - C) - Rp;
        float ground = smoothstep(px * 1.5, -px * 1.5, dpl);
        col = mix(col, float3(0.008, 0.009, 0.02), ground);
        col += mix(ember, gold, 0.4) * exp(-max(dpl, 0.0) * 14.0) * 0.35 * (1.0 - ground);
        col += rose * exp(-max(dpl, 0.0) * 40.0) * 0.12 * (1.0 - ground);
        col += white * exp(-abs(dpl) * 500.0) * 0.4;
        if (ground > 0.5) {
            float2 g = p * 90.0;
            float2 id = floor(g);
            float h = hash21(id + 51.0);
            if (h > 0.965 && dpl > -0.16) {
                float2 c = id + 0.5;
                col += ember * exp(-length(g - c) * 4.0) * 0.45 * (0.6 + 0.4 * sin(t * 0.7 + h * 30.0));
            }
        }
    }

    // lens-flare ghosts, strung from the sun through the middle of the screen
    for (int g = 0; g < 5; g++) {
        float fg = float(g);
        float2 at = S * (0.55 - fg * 0.42) + float2(0.0, -0.3 - fg * 0.12);
        float rg = 0.025 + 0.03 * fract(fg * 0.618 + 0.2);
        float dg = length(p - at) - rg;
        float3 tint = g % 2 == 0 ? gold : float3(0.55, 0.7, 1.0);
        float gain = 0.04 + 0.25 * flash;
        col += tint * (smoothstep(px * 3.0, 0.0, dg) * 0.6 + exp(-abs(dg) * 90.0) * 0.4) * gain;
    }
    // gold dust drifting up
    {
        float2 g = float2(p.x * 9.0, p.y * 9.0 - t * 0.25);
        float2 id = floor(g);
        float h = hash21(id + 31.0);
        if (h > 0.92) {
            float2 c = id + 0.5 + (float2(hash21(id + 1.3), hash21(id + 2.9)) - 0.5) * 0.7;
            c.x += 0.2 * sin(t * 0.4 + h * 30.0);
            float tw = 0.5 + 0.5 * sin(t * 1.3 + h * 50.0);
            col += gold * exp(-length(g - c) * 14.0) * 0.3 * tw * (0.3 + exp(-ds * 0.7));
        }
    }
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
    (
        "forge",
        r#"
// Forge — a river of lava at night. The near ground is a slow flood of molten
// rock crusting over: dark plates of crust drift toward us on it, splitting
// along glowing seams, white-hot where they part widest. Beyond, a volcano
// stands on the skyline with its caldera lit and runnels of lava down its
// flanks, and every so often it erupts — a fountain of fire and a surge of
// light across the smoke. Smoke rolls low and red-lit; embers lift off the
// river and ash drifts down through them; the air over the lava shimmers.
// The pointer is a blast of heat: the crust under it glows and thins.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float2 hash22(float2 p) {
    float n = hash21(p);
    return float2(n, hash21(p + n * 17.31));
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

// Crust plates: the gap between the nearest two cell centres. Small where
// the plates meet, so the seam glows there.
static float2 crust(float2 p, float t) {
    float2 i = floor(p);
    float2 f = fract(p);
    float d1 = 8.0, d2 = 8.0;
    float id = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float2 g = float2(x, y);
            float2 o = hash22(i + g);
            o = 0.5 + 0.38 * sin(t * 0.25 + 6.2831 * o);
            float d = length(g + o - f);
            if (d < d1) { d2 = d1; d1 = d; id = hash21(i + g); }
            else if (d < d2) { d2 = d; }
        }
    }
    return float2(d2 - d1, id);
}

// Molten colour by heat, 0 (dull red) to 1 (white).
static float3 heatColour(float h) {
    float3 c = mix(float3(0.35, 0.02, 0.0), float3(1.0, 0.22, 0.02), smoothstep(0.0, 0.35, h));
    c = mix(c, float3(1.0, 0.62, 0.12), smoothstep(0.3, 0.7, h));
    c = mix(c, float3(1.0, 0.95, 0.75), smoothstep(0.7, 1.0, h));
    return c;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    // the pointer arrives in pixels from the bottom left
    float2 mouse = (u.mouse / max(res, float2(1.0)) - 0.5) * float2(aspect, 1.0) * 2.0;

    float3 molten = float3(1.0, 0.48, 0.10);
    float3 gold   = float3(1.0, 0.82, 0.48);
    float3 ember  = float3(1.0, 0.23, 0.18);

    float horizon = -0.12;

    // ---- the eruption: every 14 s, a few seconds of fire
    float cycle = 14.0;
    float e = fract(t / cycle) * cycle;
    float erupt = smoothstep(0.0, 0.25, e) * smoothstep(4.5, 1.2, e);
    float flash = exp(-e * 3.0) * step(0.0, e);

    // ---- the sky: soot, red-lit from below, smoke rolling over it
    float3 col = mix(float3(0.10, 0.025, 0.012), float3(0.012, 0.006, 0.008), smoothstep(horizon, 1.0, p.y));
    float smoke = fbm(float2(p.x * 1.3 + t * 0.03, p.y * 2.2 - t * 0.02));
    float smoke2 = fbm(float2(p.x * 2.7 - t * 0.05, p.y * 3.1 + 3.0));
    float lit = exp(-max(p.y - horizon, 0.0) * 2.2);
    col += mix(ember, molten, smoke2) * smoothstep(0.3, 0.85, smoke) * lit * (0.32 + 0.35 * erupt + 0.5 * flash);
    // the volcano's plume, leaning off downwind
    float2 plume = p - float2(0.55 * aspect + (p.y - horizon - 0.44) * 0.35, horizon + 0.44);
    float column = smoothstep(0.25, 0.0, abs(plume.x) - plume.y * 0.25) * smoothstep(0.0, 0.1, plume.y)
                 * smoothstep(1.2, 0.3, plume.y);
    col += mix(float3(0.06, 0.03, 0.03), ember * 0.5, exp(-plume.y * 3.0)) * column * (0.6 + 0.4 * smoke2);
    col *= 0.85 + 0.3 * smoke2;

    // ---- the volcano on the skyline
    float vx = 0.55 * aspect;
    float slope = abs(p.x - vx);
    float cone = horizon + 0.55 - slope * 0.85 + min(slope, 1.0) * min(slope, 1.0) * 0.35
               + 0.035 * fbm(float2(p.x * 7.0, 1.0)) - 0.02;
    cone = min(cone, horizon + 0.44);
    float ridge = horizon + 0.08 + 0.06 * fbm(float2(p.x * 1.5, 2.0)) + 0.05 * sin(p.x * 0.9 + 1.0);
    float sky_line = max(cone, ridge);
    if (p.y < sky_line && p.y > horizon) {
        float3 rock = float3(0.025, 0.012, 0.01);
        // the caldera's glow on the slopes, and runnels of lava down them
        float caldera = exp(-length((p - float2(vx, horizon + 0.44)) * float2(1.0, 2.0)) * 5.0);
        rock += molten * caldera * (0.6 + 0.8 * erupt);
        float runnel = 0.0;
        for (int r = 0; r < 3; r++) {
            float fr = float(r);
            float wander = 0.05 * sin(p.y * 18.0 + fr * 2.0) + 0.03 * vnoise(float2(p.y * 30.0, fr));
            float lane = vx + (fr - 1.0) * 0.09 * (horizon + 0.44 - p.y) * 3.0 + wander;
            float d = abs(p.x - lane);
            float flow = 0.6 + 0.4 * sin(p.y * 40.0 + t * 2.0 + fr);
            runnel += exp(-d * 260.0) * flow * smoothstep(horizon, horizon + 0.38, p.y) * step(p.y, cone);
        }
        rock += heatColour(0.55 + 0.3 * erupt) * runnel;
        col = rock;
    }
    // the rim of the caldera glowing, and the fountain when it erupts
    {
        float2 rim = p - float2(vx, horizon + 0.44);
        col += gold * exp(-length(rim * float2(0.6, 3.0)) * 9.0) * (0.5 + 1.5 * erupt);
        if (erupt > 0.01 && rim.y > -0.02 && rim.y < 0.7 && abs(rim.x) < 0.4) {
            float fountain = 0.0;
            for (int k = 0; k < 14; k++) {
                float fk = float(k);
                float h = hash21(float2(fk, floor(t / cycle)));
                float launch = fract(e * 0.55 + h);
                float vxk = (h - 0.5) * 0.5;
                float2 at = float2(vxk * launch, (0.9 + h * 0.5) * launch - 1.4 * launch * launch);
                fountain += exp(-length(rim - at) * 140.0) * (1.0 - launch);
            }
            col += heatColour(0.85) * fountain * erupt * 1.4;
        }
        col += molten * exp(-length(rim * float2(1.0, 0.5)) * 4.0) * erupt * 0.4;
    }

    // ---- the river of lava, crusting over, coming toward us
    if (p.y < horizon) {
        float depth = horizon - p.y;
        // heat shimmer: the air over the lava wavers
        float2 q = p + 0.006 * float2(sin(p.y * 60.0 + t * 4.0), cos(p.x * 40.0 + t * 3.0)) * smoothstep(0.0, 0.3, depth);
        float z = 0.35 / max(horizon - q.y, 0.004);
        float2 plane = float2(q.x * z * 1.1, z - t * 0.18);
        float2 cell = crust(plane * 1.6, t);
        float seam = cell.x;
        float heat = exp(-seam * 9.0);
        // the plates thin out toward us, and a slow surge of heat runs through
        float surge = 0.5 + 0.5 * sin(plane.y * 0.7 + t * 0.6 + plane.x * 0.3);
        float glow = heat * (0.55 + 0.45 * surge);
        // the pointer: a blast of heat on the crust
        float blast = exp(-length((p - mouse) * float2(1.0, 1.6)) * 4.0);
        glow = max(glow, blast * 0.85 * (0.5 + 0.5 * heat));
        float crustTone = 0.02 + 0.03 * cell.y + 0.04 * vnoise(plane * 6.0);
        float3 plate = float3(crustTone * 1.4, crustTone * 0.55, crustTone * 0.4);
        // the plates glow dull red through their own cracks
        plate += ember * 0.08 * vnoise(plane * 14.0 + t * 0.2) * (0.4 + blast);
        float3 lava = heatColour(clamp(glow * 1.15, 0.0, 1.0));
        float far = smoothstep(0.0, 0.25, depth);
        col = mix(plate, lava, smoothstep(0.08, 0.6, glow)) * mix(0.5, 1.0, far);
        // the haze where the river meets the sky
        col += molten * exp(-depth * 18.0) * 0.4;
        col += molten * 0.06 * erupt * exp(-depth * 4.0);
    }

    // ---- embers lifting off the river, ash drifting down
    for (int layer = 0; layer < 3; layer++) {
        float fl = float(layer);
        float scale = 7.0 + fl * 6.0;
        float2 sp = p * scale + float2(sin(t * 0.3 + fl) * 0.6, -t * (0.6 + fl * 0.3));
        float2 id = floor(sp);
        float h = hash21(id + fl * 7.0);
        if (h > 0.82) {
            float2 off = hash22(id) - 0.5;
            float d = length(fract(sp) - 0.5 - off * 0.6);
            float flicker = 0.5 + 0.5 * sin(t * (3.0 + h * 6.0) + h * 50.0);
            float rise = smoothstep(0.7, -0.4, p.y);
            col += mix(molten, gold, h) * exp(-d * 18.0) * flicker * rise * (0.9 - fl * 0.2);
        }
        // ash: grey flecks falling the other way
        float2 ap = p * (scale * 0.8) + float2(-t * 0.15, t * (0.25 + fl * 0.1));
        float2 aid = floor(ap);
        if (hash21(aid + 3.3 + fl) > 0.9) {
            float d = length(fract(ap) - 0.5 - (hash22(aid + 1.7) - 0.5) * 0.5);
            col += float3(0.35, 0.28, 0.26) * exp(-d * 30.0) * 0.25;
        }
    }

    // ---- the flash of an eruption over everything, grain, vignette
    col += molten * flash * 0.12;
    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.012;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.45 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "frost",
        r#"
// Frost — the polar night. Curtains of aurora hang across a starry sky,
// green at their hems and fringed pink above, rippling and folding, and now
// and then the whole display surges brighter. Below, two ranges of icy peaks
// catch the light on their snow; at their feet a frozen lake holds the sky
// in its ice, crazed with cracks, glinting where the light catches. Snow
// sifts down at three depths. Frost has grown in from the edges of the
// glass. The pointer warms the frost away around it.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float2 hash22(float2 p) {
    float n = hash21(p);
    return float2(n, hash21(p + n * 17.31));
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
// Ridged noise for the frost's feathering.
static float ridged(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) { v += a * (1.0 - abs(vnoise(p) * 2.0 - 1.0)); p = p * 2.1 + 9.0; a *= 0.5; }
    return v;
}

// The aurora over a point of sky: curtains, each a wavy hem with rays
// rising off it, green at the hem and pink higher up.
static float3 aurora(float2 p, float t, float surge) {
    float3 green = float3(0.45, 0.97, 0.71);
    float3 pink  = float3(1.0, 0.47, 0.78);
    float3 ice   = float3(0.55, 0.85, 1.0);
    float3 light = float3(0.0);
    for (int i = 0; i < 3; i++) {
        float fi = float(i);
        float x = p.x * (0.8 + fi * 0.25) + fi * 3.7;
        // the hem, folding as it drifts
        float hem = 0.18 + fi * 0.12 + 0.12 * sin(x * 1.3 + t * 0.12 + fi)
                  + 0.16 * (vnoise(float2(x * 0.9 + t * 0.05, fi * 4.0)) - 0.5)
                  + 0.06 * (vnoise(float2(x * 2.3 - t * 0.04, fi * 9.0)) - 0.5);
        float above = p.y - hem;
        if (above < -0.03) continue;
        // rays: fine vertical streaks shimmering along the curtain
        float rays = 0.55 + 0.45 * vnoise(float2(x * 24.0 + t * 0.6, fi * 7.0 + t * 0.1));
        rays *= 0.6 + 0.4 * vnoise(float2(x * 6.0 - t * 0.3, fi));
        float hemGlow = exp(-max(above, 0.0) * 7.0) * smoothstep(-0.03, 0.0, above);
        float height = smoothstep(0.0, 0.05, above) * exp(-above * 2.2);
        float3 c = mix(green, pink, smoothstep(0.05, 0.45, above));
        c = mix(c, ice, 0.15 * fi);
        float fold = 0.6 + 0.4 * sin(x * 3.0 + t * 0.4 + fi * 2.0);
        light += c * (hemGlow * 0.9 + height * 0.55) * rays * fold * (0.75 - fi * 0.18);
    }
    return light * (0.8 + 0.7 * surge);
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    // the pointer arrives in pixels from the bottom left
    float2 mouse = (u.mouse / max(res, float2(1.0)) - 0.5) * float2(aspect, 1.0) * 2.0;

    float3 ice   = float3(0.65, 0.88, 1.0);
    float3 green = float3(0.45, 0.97, 0.71);

    float horizon = -0.38;
    // every 18 s the aurora surges for a few seconds
    float e = fract(t / 18.0) * 18.0;
    float surge = smoothstep(0.0, 1.5, e) * smoothstep(6.0, 2.5, e);

    // ---- the sky: deep blue to black, stars, the aurora
    float3 col = mix(float3(0.02, 0.06, 0.12), float3(0.004, 0.01, 0.025), smoothstep(horizon, 1.0, p.y));
    {
        float2 sp = p * 70.0;
        float2 id = floor(sp);
        float h = hash21(id);
        if (h > 0.985) {
            float d = length(fract(sp) - 0.5 - (hash22(id) - 0.5) * 0.6);
            float twinkle = 0.55 + 0.45 * sin(t * (1.0 + h * 3.0) + h * 80.0);
            col += float3(0.8, 0.9, 1.0) * exp(-d * 9.0) * twinkle * smoothstep(horizon, horizon + 0.3, p.y);
        }
    }
    float3 sky = aurora(p, t, surge);
    col += sky;

    // ---- the mountains: a far range and a near one, sharp-ridged, snow on
    // them lit green by the aurora
    float3 glow = green * (0.12 + 0.12 * surge);
    float farRidge = 1.0 - abs(vnoise(float2(p.x * 1.6 + 4.0, 0.0)) * 2.0 - 1.0);
    farRidge = 0.7 * farRidge + 0.3 * (1.0 - abs(vnoise(float2(p.x * 4.1, 2.0)) * 2.0 - 1.0));
    float far = horizon + 0.08 + 0.3 * farRidge * farRidge;
    float nearRidge = 1.0 - abs(vnoise(float2(p.x * 1.05 - 2.0, 3.0)) * 2.0 - 1.0);
    nearRidge = 0.75 * nearRidge + 0.25 * (1.0 - abs(vnoise(float2(p.x * 3.3 + 1.0, 5.0)) * 2.0 - 1.0));
    float near = horizon + 0.02 + 0.36 * pow(nearRidge, 2.2) + 0.012 * vnoise(float2(p.x * 40.0, 1.0));
    if (p.y < far && p.y > horizon) {
        float snow = smoothstep(far - 0.12, far - 0.005, p.y) * (0.55 + 0.45 * vnoise(p * 24.0));
        col = mix(float3(0.025, 0.05, 0.085), float3(0.3, 0.42, 0.56) + glow, snow * 0.6);
    }
    if (p.y < near && p.y > horizon) {
        // the lit face and the shadowed face of each ridge, snow in the gullies
        // facets running down the slopes on the diagonal
        float face = smoothstep(0.35, 0.65, vnoise(float2(p.x * 7.0 - p.y * 6.0, p.y * 2.5 + 1.0)));
        float gully = vnoise(float2(p.x * 26.0 + p.y * 14.0, p.y * 4.0));
        float snow = smoothstep(near - 0.2, near - 0.005, p.y) * 0.55 + gully * 0.3;
        float3 lit = mix(float3(0.22, 0.32, 0.45), float3(0.55, 0.7, 0.85) + glow * 1.5, face);
        col = mix(float3(0.01, 0.02, 0.04), lit, snow * 0.7);
    }

    // ---- the frozen lake: the sky in the ice, cracks, glints
    if (p.y < horizon) {
        float depth = horizon - p.y;
        float2 m = float2(p.x, horizon + depth * 1.1);
        // the reflection, wavering a hair through the ice
        m.x += 0.01 * sin(depth * 80.0 + t * 0.5);
        float3 mirrored = aurora(m, t, surge) * 0.55;
        // the near peaks, upside down
        float nearMirror = horizon - (near - horizon) * 0.95;
        if (p.y > nearMirror) mirrored = mix(mirrored, float3(0.02, 0.04, 0.07), 0.85);
        float3 sheet = mix(float3(0.03, 0.07, 0.12), float3(0.01, 0.025, 0.05), smoothstep(0.0, 0.6, depth));
        col = sheet + mirrored;
        // the cracks: a perspective web across the ice
        float z = 0.5 / max(depth, 0.01);
        float2 plane = float2(p.x * z, z);
        float2 i0 = floor(plane * 1.4);
        float2 f0 = fract(plane * 1.4);
        float d1 = 8.0, d2 = 8.0;
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                float2 g = float2(x, y);
                float d = length(g + hash22(i0 + g) - f0);
                if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
            }
        }
        float crack = exp(-(d2 - d1) * 40.0);
        col += mix(ice, float3(1.0), 0.4) * crack * 0.22 * smoothstep(0.02, 0.2, depth);
        // glints: points of light catching, here and there
        float2 gp = float2(p.x * 40.0, depth * 90.0);
        float2 gid = floor(gp);
        float gh = hash21(gid + 5.0);
        if (gh > 0.97) {
            float d = length(fract(gp) - 0.5);
            float wink = pow(max(0.0, sin(t * (0.8 + gh * 2.0) + gh * 60.0)), 12.0);
            col += float3(0.85, 0.95, 1.0) * exp(-d * 6.0) * wink * 0.9;
        }
        col += ice * exp(-depth * 30.0) * 0.08;
    }

    // ---- snow, at three depths, drifting
    for (int layer = 0; layer < 3; layer++) {
        float fl = float(layer);
        float scale = 6.0 + fl * 7.0;
        float2 sp = p * scale + float2(sin(t * 0.25 + fl * 2.0 + p.y * 2.0) * 0.8, t * (0.5 + fl * 0.35));
        float2 id = floor(sp);
        float h = hash21(id + fl * 11.0);
        if (h > 0.84) {
            float2 off = hash22(id + 3.0) - 0.5;
            float d = length(fract(sp) - 0.5 - off * 0.5);
            col += float3(0.85, 0.92, 1.0) * exp(-d * (14.0 + fl * 4.0)) * (0.75 - fl * 0.18);
        }
    }

    // ---- frost feathered into the corners of the glass, warmed off round
    // the pointer
    {
        float2 q = abs(uv - 0.5) * 2.0;
        float corner = length(max(q - float2(0.62, 0.5), 0.0)) / 0.5;
        float edge = smoothstep(0.93, 1.0, max(q.x, q.y));
        float reach = max(smoothstep(0.15, 0.75, corner), edge * 0.6);
        if (reach > 0.01) {
            float feather = ridged(uv * float2(aspect, 1.0) * 11.0);
            // fine needles: the feather's crests only
            float frost = smoothstep(0.78, 0.98, feather) * reach;
            frost = max(frost, smoothstep(0.6, 1.0, feather * reach) * 0.5);
            frost *= smoothstep(0.08, 0.35, length(p - mouse));
            col = mix(col, float3(0.8, 0.9, 1.0), frost * 0.4);
        }
    }

    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.01;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.35 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "phosphor",
        r#"
// Phosphor — the desktop is one great green-screen tube. Its glass bulges,
// its corners darken into the bezel, and every line of it is a scanline.
// On it: a vector landscape — a grid floor rolling toward us under a range
// of wireframe peaks, a wireframe planet turning above them — a radar sweep
// with blips that light as the beam passes, an oscilloscope tracing a
// Lissajous knot, and a hex dump streaming up the left side in a 3×5 font.
// A refresh bar rolls down the glass and the picture breathes and flickers
// as old tubes do. The pointer is a light pen: crosshairs where it rests.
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
// A thin glowing line at distance d, `w` wide.
static float beam(float d, float w) { return exp(-abs(d) / w); }

// One hex digit of a 3×5 font: whether cell (x, y) of glyph `n` is lit, y
// counted from the top.
constant int FONT[16] = { 31599, 11415, 29671, 29647, 23497, 31183, 31215, 29257,
                          31727, 31695, 31725, 27566, 31015, 27502, 31207, 31204 };
static float glyphBit(int n, int x, int y) {
    if (x < 0 || x > 2 || y < 0 || y > 4) return 0.0;
    return float((FONT[n] >> (14 - (y * 3 + x))) & 1);
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;

    float3 green = float3(0.22, 1.0, 0.48);
    float3 pale  = float3(0.78, 1.0, 0.85);
    float3 amber = float3(1.0, 0.69, 0.0);

    // ---- the tube: bulging glass, so straight lines bow toward the corners
    float2 c = in.uv * 2.0 - 1.0;
    float2 bowed = c * (1.0 + 0.045 * float2(c.y * c.y, c.x * c.x));
    float2 uv = bowed * 0.5 + 0.5;
    float2 corner = abs(bowed);
    float inside = smoothstep(1.0, 0.985, max(corner.x, corner.y));
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);
    // the pointer arrives in pixels from the bottom left
    float2 mouse = (u.mouse / max(res, float2(1.0)) - 0.5) * float2(aspect, 1.0) * 2.0;

    float lit = 0.0;      // green light
    float hot = 0.0;      // pale, brightest light
    float warm = 0.0;     // amber

    float horizon = -0.08;

    // ---- the grid floor rolling toward us
    if (p.y < horizon) {
        float depth = horizon - p.y;
        float z = 0.35 / max(depth, 0.002);
        float2 g = float2(p.x * z * 1.2, z * 1.4 - t * 0.9);
        float2 gw = fwidth(g);
        float2 line = abs(fract(g - 0.5) - 0.5) / max(gw, 0.0001);
        float grid = 1.0 - min(min(line.x, line.y), 1.0);
        lit += grid * 0.75 * smoothstep(0.0, 0.15, depth) + grid * 0.25;
        lit += 0.18 * exp(-depth * 14.0);
    }

    // ---- wireframe peaks on the horizon, and the planet above them
    float peaks = horizon + 0.2 * pow(1.0 - abs(vnoise(float2(p.x * 1.4 + 3.0, 0.0)) * 2.0 - 1.0), 2.0)
                + 0.05 * (1.0 - abs(vnoise(float2(p.x * 5.0, 1.0)) * 2.0 - 1.0));
    float behind = step(peaks, p.y);
    if (p.y > horizon && p.y < peaks + 0.02) {
        lit += beam(p.y - peaks, px * 1.4) * 0.9;
        // ribs down the slopes
        float rib = abs(fract(p.x * 9.0) - 0.5) / max(fwidth(p.x * 9.0), 0.0001);
        lit += (1.0 - min(rib, 1.0)) * step(p.y, peaks) * 0.35 * smoothstep(horizon, peaks, p.y);
    }
    {
        float2 pc = float2(-0.12 * aspect, 0.4);
        float r = 0.3;
        float2 q = p - pc;
        float d = length(q);
        if (d < r + 0.03 && behind > 0.5) {
            lit += beam(d - r, px * 1.4) * 0.9;
            if (d < r) {
                float y = q.y / r;
                float lat = asin(clamp(y, -1.0, 1.0));
                float span = sqrt(max(1.0 - y * y, 0.0001));
                float lon = asin(clamp(q.x / (r * span), -1.0, 1.0));
                float spin = t * 0.25;
                float latLine = abs(fract(lat / 0.3927 + 0.5) - 0.5) / max(fwidth(lat / 0.3927), 0.0001);
                float lonLine = abs(fract((lon + spin) / 0.5236 + 0.5) - 0.5) / max(fwidth((lon + spin) / 0.5236), 0.0001);
                float wire = 1.0 - min(min(latLine, lonLine), 1.0);
                // the far side is dimmer than the near
                lit += wire * (0.25 + 0.45 * span);
            }
        }
        // a ring round it, tilted: drawn in front of the planet below its
        // middle, and hidden behind it above
        {
            float tilt = q.y - q.x * 0.18;
            float e = length(float2(q.x / (r * 1.7), tilt / (r * 0.34)));
            float ring = (e - 1.0) * r * 0.34;
            float shown = (tilt < 0.0 || d > r) ? 1.0 : 0.0;
            lit += beam(ring, px * 1.6) * 0.75 * shown * behind;
        }
    }

    // ---- the radar, top right
    {
        float2 rc = float2(0.66 * aspect, 0.5);
        float rr = 0.3;
        float2 q = p - rc;
        float d = length(q);
        if (d < rr + 0.02) {
            lit += beam(d - rr, px * 1.5) * 0.9;
            lit += beam(d - rr * 0.66, px) * 0.35 + beam(d - rr * 0.33, px) * 0.35;
            lit += (beam(q.x, px) + beam(q.y, px)) * 0.25 * step(d, rr);
            float a = atan2(q.y, q.x);
            float sweep = t * 1.3;
            float behindBeam = fmod(sweep - a + 62.83185, 6.283185);
            if (d < rr) {
                lit += exp(-behindBeam * 2.2) * 0.55;
                lit += beam(behindBeam * d, px * 1.5) * 0.8;
                // blips: lit as the beam passes, fading after
                for (int b = 0; b < 6; b++) {
                    float fb = float(b);
                    float ba = hash21(float2(fb, 1.0)) * 6.283185;
                    float bd = (0.25 + 0.65 * hash21(float2(fb, 2.0))) * rr;
                    float2 bp = float2(cos(ba), sin(ba)) * bd;
                    float since = fmod(sweep - ba + 62.83185, 6.283185);
                    float glow = exp(-since * 0.9);
                    float spot = exp(-length(q - bp) / (px * 4.0));
                    if (b == 2) warm += spot * glow * 1.4; else hot += spot * glow * 1.2;
                }
            }
        }
    }

    // ---- the oscilloscope, bottom right: a Lissajous knot, slowly turning
    {
        float2 oc = float2(0.66 * aspect, -0.52);
        float2 half_ = float2(0.32, 0.22);
        float2 q = p - oc;
        if (abs(q.x) < half_.x + 0.01 && abs(q.y) < half_.y + 0.01) {
            float frame = min(abs(abs(q.x) - half_.x), abs(abs(q.y) - half_.y));
            lit += beam(frame, px) * 0.5 * step(abs(q.x), half_.x + 0.005) * step(abs(q.y), half_.y + 0.005);
            float2 cell = abs(fract(q / 0.055) - 0.5) / max(fwidth(q / 0.055), 0.0001);
            lit += (1.0 - min(min(cell.x, cell.y), 1.0)) * 0.08;
            float best = 9.0;
            float phase = t * 0.4;
            float2 prev = float2(0.0);
            for (int i = 0; i <= 56; i++) {
                float s = float(i) / 56.0 * 6.283185;
                float2 pt = float2(sin(3.0 * s + phase), sin(2.0 * s)) * half_ * 0.85;
                if (i > 0) {
                    float2 ab = pt - prev;
                    float h = clamp(dot(q - prev, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
                    best = min(best, length(q - prev - ab * h));
                }
                prev = pt;
            }
            hot += beam(best, px * 1.2) * 0.9;
            lit += beam(best, px * 5.0) * 0.4;
        }
    }

    // ---- the hex dump streaming up the left side: an address, then four
    // words, a line at a time
    {
        float fp = 0.0085;                 // one pixel of the font
        float left = -aspect + 0.1;
        float2 cell = float2(4.0, 7.0) * fp;
        float2 q = float2(p.x - left, p.y + t * 0.11);
        float width = cell.x * 24.0;
        if (p.x > left && p.x < left + width && abs(p.y) < 0.92) {
            float column = floor(q.x / cell.x);
            float row = floor(q.y / cell.y);
            int gx = int(floor(fract(q.x / cell.x) * 4.0));
            int gy = 4 - int(floor(fract(q.y / cell.y) * 7.0 - 1.0));
            // address(4) gap word(4) gap word(4) gap word(4) gap word(4)
            float slot = column - 5.0;
            bool gap = column == 4.0 || (slot >= 0.0 && fmod(slot, 5.0) == 4.0);
            if (!gap) {
                int n;
                if (column < 4.0) {
                    // the address: the row number, in hex
                    float r = fmod((row + 8192.0) * 8.0, 65536.0);
                    n = int(fmod(floor(r / pow(16.0, 3.0 - column)), 16.0));
                } else {
                    n = int(hash21(float2(column, row)) * 15.99);
                }
                float bit = glyphBit(n, gx, gy);
                float bright = hash21(float2(row, 9.0)) > 0.92 ? 1.5 : 0.7;
                if (column < 4.0) warm += bit * 0.5; else lit += bit * bright;
            }
        }
    }

    // ---- the light pen: crosshairs at the pointer, blinking
    {
        float2 q = p - mouse;
        float blink = step(0.5, fract(t * 1.2));
        float cross = (beam(q.x, px) * step(abs(q.y), 0.05) + beam(q.y, px) * step(abs(q.x), 0.05)) * step(0.012, length(q));
        hot += cross * (0.5 + 0.5 * blink);
    }

    // ---- the picture on the phosphor
    float3 col = float3(0.004, 0.025, 0.01);
    col += green * lit * 0.85 + pale * hot + amber * warm;
    // glow round everything bright: a soft halo of the scene itself
    col += green * 0.05 * (lit + hot);
    // the refresh bar rolling down the glass
    float bar = fract(uv.y + t * 0.12);
    col += green * 0.05 * smoothstep(0.0, 0.08, bar) * smoothstep(0.16, 0.08, bar);
    // scanlines, and a faint aperture of phosphor stripes
    float scan = 0.72 + 0.28 * sin(uv.y * res.y * 3.14159);
    float mask = 0.9 + 0.1 * sin(in.uv.x * res.x * 2.094);
    col *= scan * mask;
    // the tube breathes and flickers
    col *= 0.94 + 0.04 * sin(t * 1.7) + 0.02 * sin(t * 57.0);
    col += (fract(sin(dot(floor(in.uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.02 * green;
    // darker toward the corners of the glass, and the bezel past them
    float2 vq = bowed;
    col *= 1.0 - 0.35 * dot(vq, vq) * 0.5;
    col *= inside;
    col += float3(0.012, 0.016, 0.014) * (1.0 - inside);
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "sakura",
        r#"
// Sakura — a garden at night in blossom season. A great moon hangs low over
// two ranges of hills with mist lying between them; an old cherry tree
// leans in from the left, its boughs heavy with blossom lit silver on the
// moon's side; under it a pond holds the moon in long broken ripples, and
// paper lanterns drift across the water, each with its own reflection.
// Petals fall all the while, tumbling on the breeze — every twenty seconds
// a gust takes a cloud of them across — and fireflies wink along the bank.
// The pointer is a breath of wind: the petals near it swirl away.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float2 hash22(float2 p) {
    float n = hash21(p);
    return float2(n, hash21(p + n * 17.31));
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
// Distance to a tapering bough from a (radius ra) to b (radius rb).
static float bough(float2 p, float2 a, float2 b, float ra, float rb) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - mix(ra, rb, h);
}

constant float4 BOUGHS[11] = {
    float4(-1.35, -1.05, -1.2, -0.35), float4(-1.2, -0.35, -1.05, 0.15), float4(-1.05, 0.15, -0.7, 0.45),
    float4(-0.7, 0.45, -0.25, 0.62),   float4(-1.05, 0.15, -1.25, 0.62), float4(-1.2, -0.1, -0.75, 0.05),
    float4(-0.75, 0.05, -0.4, 0.18),   float4(-0.7, 0.45, -0.55, 0.8),   float4(-0.25, 0.62, 0.05, 0.78),
    float4(-0.25, 0.62, -0.05, 0.5),   float4(-1.2, -0.35, -1.45, -0.05)
};
constant float2 GIRTH[11] = {
    float2(0.075, 0.055), float2(0.055, 0.04), float2(0.04, 0.025), float2(0.025, 0.012), float2(0.03, 0.012),
    float2(0.03, 0.014), float2(0.014, 0.007), float2(0.02, 0.008), float2(0.012, 0.006), float2(0.01, 0.005),
    float2(0.025, 0.01)
};
constant float3 CLUSTERS[11] = {
    float3(-1.25, 0.62, 0.2), float3(-0.85, 0.5, 0.22), float3(-0.5, 0.64, 0.21), float3(-0.15, 0.68, 0.17),
    float3(0.07, 0.8, 0.13), float3(-0.6, 0.17, 0.15), float3(-0.38, 0.22, 0.1), float3(-0.95, 0.06, 0.14),
    float3(-0.55, 0.86, 0.15), float3(-1.42, 0.0, 0.14), float3(-1.45, 0.38, 0.16)
};

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);
    // the pointer arrives in pixels from the bottom left
    float2 mouse = (u.mouse / max(res, float2(1.0)) - 0.5) * float2(aspect, 1.0) * 2.0;

    float3 petal   = float3(1.0, 0.56, 0.72);
    float3 blush   = float3(1.0, 0.8, 0.88);
    float3 lantern = float3(1.0, 0.75, 0.4);
    float3 wisteria = float3(0.66, 0.55, 1.0);

    float waterline = -0.58;
    float2 moonAt = float2(0.42 * aspect, 0.38);
    float moonR = 0.2;

    // every 20 s a gust takes the petals across
    float g = fract(t / 20.0) * 20.0;
    float gust = smoothstep(0.0, 1.0, g) * smoothstep(5.0, 2.0, g);

    // ---- the sky: indigo overhead, plum warming toward the hills
    float3 col = mix(float3(0.2, 0.07, 0.14), float3(0.035, 0.02, 0.08), smoothstep(-0.3, 1.0, p.y));
    col += wisteria * 0.05 * exp(-abs(p.y + 0.1) * 3.0);
    {
        float2 sp = p * 60.0;
        float2 id = floor(sp);
        float h = hash21(id);
        if (h > 0.988) {
            float d = length(fract(sp) - 0.5 - (hash22(id) - 0.5) * 0.6);
            col += float3(1.0, 0.92, 0.95) * exp(-d * 10.0) * (0.5 + 0.5 * sin(t * (1.0 + h * 2.0) + h * 60.0))
                 * smoothstep(0.0, 0.6, p.y);
        }
    }
    // the moon and its halo
    float md = length(p - moonAt);
    col += float3(1.0, 0.85, 0.85) * exp(-max(md - moonR, 0.0) * 4.0) * 0.18;
    col += lantern * exp(-max(md - moonR, 0.0) * 14.0) * 0.18;
    if (md < moonR) {
        float2 mq = (p - moonAt) / moonR;
        float maria = fbm(mq * 2.5 + 3.0);
        float3 face = mix(float3(1.0, 0.96, 0.9), float3(0.9, 0.82, 0.8), smoothstep(0.45, 0.7, maria));
        col = mix(col, face, smoothstep(moonR, moonR - px * 1.5, md));
    }

    // ---- the hills: a far range in mist, a near one
    float farHill = -0.2 + 0.09 * vnoise(float2(p.x * 0.9 + 7.0, 0.0)) + 0.03 * vnoise(float2(p.x * 3.1, 2.0))
                  + 0.04 * sin(p.x * 1.4);
    float nearHill = -0.42 + 0.08 * vnoise(float2(p.x * 1.3 - 3.0, 1.0)) + 0.02 * vnoise(float2(p.x * 4.0, 3.0))
                   + 0.05 * sin(p.x * 0.8 + 1.0);
    if (p.y < farHill) col = mix(col, float3(0.14, 0.07, 0.15), 0.85);
    float mist = exp(-abs(p.y - farHill + 0.08) * 8.0) * (0.6 + 0.4 * vnoise(float2(p.x * 2.0 + t * 0.03, 4.0)));
    col += float3(0.3, 0.2, 0.32) * mist * 0.35;
    if (p.y < nearHill) col = mix(col, float3(0.06, 0.03, 0.07), 0.92);

    // ---- the pond: the sky in it, the moon in long ripples, lanterns
    if (p.y < waterline) {
        float depth = waterline - p.y;
        float ripple = 0.012 * sin(depth * 120.0 / (0.3 + depth) - t * 1.4) + 0.006 * sin(p.x * 40.0 + t);
        float3 water = mix(float3(0.13, 0.06, 0.13), float3(0.03, 0.015, 0.05), smoothstep(0.0, 0.4, depth));
        // the moon's path across the water, broken by the ripples
        float path = exp(-abs(p.x - moonAt.x + ripple * 3.0) * (9.0 + depth * 18.0));
        float breakup = smoothstep(0.35, 0.75, vnoise(float2(p.x * 30.0, depth * 140.0 - t * 2.0)));
        water += float3(1.0, 0.9, 0.88) * path * breakup * 0.55 * exp(-depth * 1.5);
        // ripple lines catching the sky
        water += wisteria * 0.05 * smoothstep(0.7, 1.0, sin(depth * 160.0 / (0.25 + depth) - t * 1.2 + vnoise(p * 8.0) * 3.0));
        col = water;
        // the lanterns drifting across, and their reflections
        for (int l = 0; l < 6; l++) {
            float fl = float(l);
            float h = hash21(float2(fl, 4.0));
            float lx = (fract(h + t * (0.004 + 0.003 * h)) - 0.5) * aspect * 2.4;
            float ly = waterline - 0.06 - 0.32 * hash21(float2(fl, 5.0));
            float size = 0.03 + 0.05 * (waterline - ly);
            float bob = 0.004 * sin(t * 1.3 + fl * 2.0);
            float2 lq = (p - float2(lx, ly + bob)) / size;
            // a paper lantern: a rounded box, ribbed, glowing from inside
            float2 box = abs(lq) - float2(0.55, 0.75);
            float shape = length(max(box, 0.0)) + min(max(box.x, box.y), 0.0) - 0.25;
            float body = smoothstep(0.06, -0.06, shape);
            float ribs = 0.85 + 0.15 * sin(lq.y * 14.0);
            float flicker = 0.85 + 0.15 * sin(t * 7.0 + fl * 3.0);
            col = mix(col, lantern * 1.15 * flicker * ribs, body);
            col += lantern * exp(-length(lq) * 0.6) * 0.25 * flicker;
            // the reflection: below it, stretched and wavering
            float2 rq = float2((p.x - lx + ripple * 2.0) / size, (ly - p.y) / (size * 2.5));
            col += lantern * exp(-length(rq) * 1.2) * 0.35 * flicker * step(0.0, ly - p.y);
        }
        col += float3(0.3, 0.2, 0.3) * exp(-depth * 40.0) * 0.3;
    }

    // ---- the bank under the tree
    float bank = waterline + 0.04 + 0.08 * smoothstep(-0.4, -1.4, p.x) * (1.0 + 0.3 * sin(p.x * 3.0));
    float onBank = step(p.y, bank) * smoothstep(-0.1, -0.5, p.x);
    col = mix(col, float3(0.03, 0.015, 0.03), onBank);

    // ---- the cherry tree: boughs, then the blossom over them
    // (all of it lies left of here, so the rest of the screen skips it)
    if (p.x < 0.35) {
    float wood = 9.0;
    for (int b = 0; b < 11; b++) {
        wood = min(wood, bough(p, BOUGHS[b].xy, BOUGHS[b].zw, GIRTH[b].x, GIRTH[b].y));
    }
    if (wood < px) {
        float rim = smoothstep(-0.02, 0.0, wood) * 0.4;
        col = mix(float3(0.05, 0.022, 0.035), float3(0.25, 0.15, 0.2), rim);
    }
    if (p.y > -0.25) {
        float sway = 0.01 * sin(t * 0.7 + p.y * 2.0);
        float2 q = p + float2(sway, 0.0);
        // one mass of blossom: the clusters' fields summed, its edge
        // broken up into clumps
        float field = 0.0;
        float2 pull = float2(0.0);
        for (int c = 0; c < 11; c++) {
            float2 off = q - CLUSTERS[c].xy;
            float r = CLUSTERS[c].z * 1.25;
            float k = exp(-dot(off, off) / (r * r) * 2.2);
            field += k;
            pull += off * k;
        }
        float rough = fbm(q * 9.0 + 1.0) - 0.5;
        float clumps = vnoise(q * 28.0) - 0.5;
        float canopy = smoothstep(0.42, 0.62, field + rough * 0.55 + clumps * 0.18);
        float2 facing = normalize(pull + 0.0001);
        if (canopy > 0.001) {
            // blossom: little flowers, brightest where they face the moon
            float2 fp = q * 70.0;
            float2 fid = floor(fp);
            float fh = hash21(fid);
            float flower = exp(-length(fract(fp) - 0.5 - (hash22(fid) - 0.5) * 0.5) * 6.0) * step(0.4, fh);
            float moonward = clamp(dot(facing, normalize(moonAt - q)) * 0.5 + 0.5, 0.0, 1.0);
            float3 bloom = mix(petal * 0.35, petal, 0.4 + 0.6 * moonward);
            bloom = mix(bloom, blush, flower * (0.4 + 0.6 * moonward));
            bloom *= 0.65 + 0.35 * vnoise(q * 20.0);
            col = mix(col, bloom, canopy * 0.95);
            // light glowing through the blossom's edge
            col += petal * 0.12 * canopy * (1.0 - canopy) * 4.0 * moonward;
        }
    }
    }

    // ---- fireflies along the bank
    for (int f = 0; f < 8; f++) {
        float ff = float(f);
        float2 fpos = float2(-1.3 + 1.6 * hash21(float2(ff, 1.0)) + 0.08 * sin(t * 0.4 + ff),
                             waterline + 0.05 + 0.25 * hash21(float2(ff, 2.0)) + 0.05 * sin(t * 0.6 + ff * 2.0));
        float blink = pow(max(0.0, sin(t * (0.7 + 0.4 * hash21(float2(ff, 3.0))) + ff * 5.0)), 8.0);
        col += float3(0.9, 1.0, 0.5) * exp(-length(p - fpos) / (px * 4.0)) * blink * 1.2;
        col += float3(0.6, 0.8, 0.3) * exp(-length(p - fpos) * 30.0) * blink * 0.15;
    }

    // ---- petals falling, tumbling on the breeze, blown off round the pointer
    for (int layer = 0; layer < 3; layer++) {
        float fl = float(layer);
        float scale = 5.0 + fl * 4.0;
        float wind = 0.15 + 0.5 * gust;
        float2 q = p;
        // the pointer's breath
        float2 away = p - mouse;
        q += normalize(away + 0.0001) * 0.08 * exp(-length(away) * 4.0);
        float2 sp = q * scale + float2(-t * (wind + fl * 0.05) * scale * 0.25, t * (0.35 + fl * 0.15) * scale * 0.2);
        sp.x += sin(sp.y * 0.7 + fl) * 0.6;
        float2 id = floor(sp);
        float h = hash21(id + fl * 13.0);
        if (h > (0.955 - 0.05 * gust)) {
            float2 local = fract(sp) - 0.5 - (hash22(id) - 0.5) * 0.4;
            float spin = t * (1.0 + h * 2.0) + h * 30.0;
            float2x2 turn = float2x2(cos(spin), -sin(spin), sin(spin), cos(spin));
            float2 lp = turn * local;
            // tumbling: the petal flattens as it turns edge-on
            lp.x /= max(0.2, abs(cos(spin * 0.7)));
            float size = 0.1 + 0.04 * fl;
            float shape = length(lp * float2(1.0, 0.65)) - size;
            // narrower at its base, like a petal rather than a coin
            shape += lp.y * 0.25;
            float body = smoothstep(px * scale * 1.5, 0.0, shape);
            col = mix(col, mix(petal, blush, h) * (0.7 + 0.3 * fl), body * (0.55 + 0.15 * fl));
        }
    }

    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.01;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.35 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "tempest",
        r#"
// Tempest — an electric storm at twilight over the sea. A great bank of
// cloud glows from within, cell after cell lit by heat lightning in the
// storm's blue and plasma violet; a rose afterglow still burns along the
// horizon under it. Bolts fork down to the water on two clocks of their
// own — drawn toward the pointer — and current crawls along the cloud base
// between them. The sea catches all of it; on a rock to the right a
// lighthouse turns its beam through the rain. The pointer carries a charge.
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
static float segment(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}
// A strike's light: a hard flash, a dip, a second and third pulse, flicker.
static float strikeLight(float since) {
    if (since < 0.0) return 0.0;
    float env = exp(-since * 9.0) + 0.75 * exp(-max(since - 0.16, 0.0) * 12.0) * step(0.16, since)
              + 0.5 * exp(-max(since - 0.34, 0.0) * 14.0) * step(0.34, since);
    return env * (0.75 + 0.25 * step(0.5, fract(since * 37.0)));
}
// The distance to bolt `n` on channel `k`: a jagged walk from the cloud base
// at `x` down to `bottom`, with a fork.
static float boltDistance(float2 p, float n, float k, float x, float top, float bottom) {
    float d = 9.0;
    float2 prev = float2(x, top);
    float2 forkFrom = prev;
    float drift = 0.0;
    for (int i = 1; i <= 20; i++) {
        float fi = float(i);
        float y = mix(top, bottom, fi / 20.0) + (hash21(float2(n, fi + 70.0 + k)) - 0.5) * 0.02;
        drift += (hash21(float2(n, fi + 90.0 + k)) - 0.5) * 0.03;
        float2 next = float2(prev.x + drift * 0.5 + (hash21(float2(n, fi + 10.0 + k)) - 0.5) * 0.07, y);
        d = min(d, segment(p, prev, next));
        if (i == 6) forkFrom = next;
        prev = next;
    }
    float2 fp = forkFrom;
    float side = hash21(float2(n, 30.0 + k)) > 0.5 ? 1.0 : -1.0;
    for (int j = 1; j <= 9; j++) {
        float fj = float(j);
        float2 next = fp + float2(side * (0.01 + 0.05 * hash21(float2(n, fj + 40.0 + k))),
                                  -0.03 - 0.03 * hash21(float2(n, fj + 50.0 + k)));
        d = min(d, segment(p, fp, next) + fj * 0.0012);
        fp = next;
    }
    return d;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);
    // the pointer arrives in pixels from the bottom left
    float2 mouse = (u.mouse / max(res, float2(1.0)) - 0.5) * float2(aspect, 1.0) * 2.0;

    float3 volt   = float3(0.36, 0.66, 1.00);
    float3 flash  = float3(0.93, 0.95, 1.00);
    float3 bolt   = float3(1.00, 0.89, 0.36);
    float3 plasma = float3(0.66, 0.45, 1.00);
    float3 dusk   = float3(1.00, 0.45, 0.62);
    float3 night  = float3(0.014, 0.026, 0.090);
    float3 deep   = float3(0.055, 0.095, 0.300);

    float horizon = -0.38;
    float cloudBase = 0.16;

    // ---- the strikes: two channels, each on its own clock, at an uneven
    // moment in its window, coming down somewhere pulled toward the pointer
    float env[2];
    float strikeX[2];
    float strikeN[2];
    float sky = 0.0;
    for (int k = 0; k < 2; k++) {
        float fk = float(k);
        float period = k == 0 ? 5.3 : 7.9;
        float n = floor((t + fk * 2.7) / period);
        float at = 0.4 + (period - 1.6) * hash21(float2(n, 1.0 + fk * 9.0));
        env[k] = strikeLight(t + fk * 2.7 - n * period - at);
        strikeX[k] = mix((hash21(float2(n, 2.0 + fk * 9.0)) - 0.5) * aspect * 1.7, mouse.x, 0.4);
        strikeN[k] = n + fk * 101.0;
        sky = max(sky, env[k]);
    }

    // ---- the sky: deep blue overhead, a rose-violet afterglow at the horizon
    float3 col = mix(deep, night, smoothstep(horizon, 1.0, p.y));
    col += dusk * 0.32 * exp(-max(p.y - horizon, 0.0) * 5.5);
    col += plasma * 0.10 * exp(-abs(p.y - horizon - 0.25) * 4.0);
    // stars through the breaks at the top
    {
        float2 sp = p * 70.0;
        float2 id = floor(sp);
        float h = hash21(id);
        if (h > 0.985) {
            float d = length(fract(sp) - 0.5);
            col += flash * exp(-d * 9.0) * (0.5 + 0.5 * sin(t * (1.0 + h * 3.0) + h * 50.0)) * smoothstep(0.5, 0.95, p.y);
        }
    }

    // ---- the storm cloud: a rolling bank, lit cell by cell from within
    {
        float2 q = float2(p.x * 0.7 + t * 0.035, p.y * 1.5);
        float c1 = fbm(q + float2(0.0, t * 0.01));
        float c2 = fbm(q * 2.3 - float2(t * 0.06, 0.0) + c1 * 1.6);
        float density = c1 * 0.6 + c2 * 0.55;
        float base = cloudBase + (c1 - 0.5) * 0.35;
        float cloud = smoothstep(0.28, 0.62, density) * smoothstep(base - 0.08, base + 0.18, p.y)
                    * (1.0 - 0.7 * smoothstep(0.62, 1.05, p.y) * smoothstep(0.55, 0.35, c2));
        float3 body = mix(night * 1.2, mix(volt, plasma, 0.35) * 0.42, smoothstep(0.25, 0.8, c2));
        // the afterglow catching the cloud's underside
        body += dusk * 0.22 * smoothstep(base + 0.35, base, p.y) * (0.5 + c2);
        // heat lightning: cells flickering inside the cloud, never all dark
        float heat = 0.0;
        float3 heatColour = float3(0.0);
        for (int c = 0; c < 5; c++) {
            float fc = float(c);
            float period = 2.1 + fc * 0.7;
            float n = floor(t / period + fc * 0.37);
            float since = t - (n - fc * 0.37) * period - period * 0.5 * hash21(float2(n, fc + 200.0));
            float2 at = float2((hash21(float2(n, fc + 210.0)) - 0.5) * aspect * 1.9,
                               cloudBase + 0.15 + 0.55 * hash21(float2(n, fc + 220.0)));
            float pulse = since > 0.0 ? exp(-since * 3.2) * (0.6 + 0.4 * step(0.5, fract(since * 23.0))) : 0.0;
            float reach = exp(-length((p - at) * float2(0.9, 1.4)) * 2.6);
            float glow = pulse * reach;
            heat += glow;
            heatColour += mix(volt, plasma, hash21(float2(n, fc + 230.0))) * glow;
        }
        body += heatColour * (0.8 + 1.4 * c2);
        // and the strikes, brightest near where they come down
        for (int k = 0; k < 2; k++) {
            float near = exp(-abs(p.x - strikeX[k]) * 1.4) * exp(-abs(p.y - cloudBase) * 1.1);
            body += flash * env[k] * (0.25 + 1.0 * near) * (0.4 + 0.6 * c2);
        }
        col = mix(col, body, cloud);
        col += volt * sky * 0.07 + heatColour * 0.06;
    }

    // ---- current crawling along the cloud base, between the strikes
    {
        float period = 3.3;
        float n = floor(t / period);
        float since = t - n * period - 1.2 * hash21(float2(n, 300.0));
        if (since > 0.0 && since < 0.6) {
            float life = exp(-since * 6.0) * (0.6 + 0.4 * step(0.5, fract(since * 31.0)));
            float x0 = (hash21(float2(n, 301.0)) - 0.5) * aspect * 1.6;
            float dir = hash21(float2(n, 302.0)) > 0.5 ? 1.0 : -1.0;
            float2 prev = float2(x0, cloudBase + 0.05 + 0.15 * hash21(float2(n, 303.0)));
            float d = 9.0;
            for (int i = 1; i <= 14; i++) {
                float fi = float(i);
                float2 next = prev + float2(dir * (0.04 + 0.05 * hash21(float2(n, fi + 310.0))),
                                            (hash21(float2(n, fi + 330.0)) - 0.5) * 0.06);
                d = min(d, segment(p, prev, next));
                prev = next;
            }
            col += flash * smoothstep(px * 1.4, 0.0, d) * life;
            col += plasma * exp(-d * 40.0) * life * 0.6;
            col += volt * exp(-d * 7.0) * life * 0.2;
        }
    }

    // ---- the bolts, down to the sea
    for (int k = 0; k < 2; k++) {
        if (env[k] > 0.01) {
            float n = strikeN[k];
            float d = boltDistance(p, n, float(k), strikeX[k] + 0.1 * (hash21(float2(n, 3.0)) - 0.5),
                                   cloudBase, horizon - 0.02);
            float e = env[k];
            col += float3(1.0) * smoothstep(px * 1.8, 0.0, d) * e * 1.8;
            col += mix(flash, bolt, 0.35) * exp(-d * 70.0) * e * 1.0;
            col += volt * exp(-d * 12.0) * e * 0.45;
            col += plasma * exp(-d * 2.5) * e * 0.14;
        }
    }

    // ---- the sea, heaving, the afterglow and the flashes on its crests
    if (p.y < horizon) {
        float depth = horizon - p.y;
        float z = 0.3 / max(depth, 0.004);
        float2 w = float2(p.x * z, z);
        float swell = sin(w.x * 2.1 + w.y * 1.6 - t * 1.1) * 0.35 + sin(w.x * 4.3 - w.y * 2.9 - t * 1.6) * 0.25
                    + sin(w.x * 7.7 + w.y * 4.1 - t * 2.3) * 0.12
                    + (vnoise(w * float2(4.0, 2.5) + float2(0.0, t * 0.6)) - 0.5) * 0.5;
        float3 sea = mix(deep * 0.7, night * 0.45, smoothstep(0.0, 0.55, depth));
        float crest = smoothstep(0.42, 0.62, swell) * smoothstep(0.85, 0.6, swell) + smoothstep(0.62, 0.8, swell) * 0.6;
        // the afterglow laid along the water near the horizon
        sea += dusk * 0.28 * exp(-depth * 6.0) * (0.5 + crest);
        sea += mix(volt, flash, 0.3) * 0.14 * crest * smoothstep(0.0, 0.2, depth);
        sea += flash * sky * (0.15 + 0.45 * crest) * exp(-depth * 2.5);
        for (int k = 0; k < 2; k++) {
            sea += mix(volt, flash, 0.5) * env[k] * exp(-abs(p.x - strikeX[k]) * 12.0) * exp(-depth * 3.5) * (0.5 + crest);
        }
        col = sea;
        col += dusk * exp(-depth * 40.0) * 0.18;
    }

    // ---- the lighthouse on its rock, turning its beam
    {
        float2 base = float2(0.62 * aspect, horizon);
        float rock = base.y + 0.06 - abs(p.x - base.x) * 0.35 + 0.02 * vnoise(float2(p.x * 20.0, 0.0));
        float2 lamp = base + float2(0.0, 0.33);
        float angle = t * 0.8;
        float facing = cos(angle);
        float toward = sin(angle);
        float2 q = p - lamp;
        float dir = facing > 0.0 ? 1.0 : -1.0;
        float along = q.x * dir;
        if (along > 0.0) {
            float spread = 0.05 + along * 0.12;
            float cone = exp(-pow(q.y / spread, 2.0)) * exp(-along * 0.8) * abs(facing);
            float haze = 0.6 + 0.4 * vnoise(float2(along * 3.0 - t, q.y * 10.0));
            col += mix(bolt, flash, 0.5) * cone * haze * 0.3;
        }
        col += mix(bolt, flash, 0.6) * exp(-length(q) / (px * 6.0)) * (0.5 + 0.5 * max(toward, 0.0));
        col += bolt * exp(-length(q) * 9.0) * pow(max(toward, 0.0), 6.0) * 0.6;
        float2 tq = p - base;
        float halfWidth = mix(0.035, 0.022, clamp(tq.y / 0.3, 0.0, 1.0));
        if (tq.y > 0.0 && tq.y < 0.31 && abs(tq.x) < halfWidth) {
            float band = step(0.5, fract(tq.y * 14.0));
            col = mix(night * 1.4, deep * 1.1, band) + dusk * 0.08 * (tq.x < 0.0 ? 1.0 : 0.3) + flash * sky * 0.18;
        }
        if (tq.y >= 0.31 && tq.y < 0.35 && abs(tq.x) < 0.026) {
            col = mix(bolt, flash, 0.6) * (0.6 + 0.4 * max(toward, 0.0));
        }
        if (p.y < rock && p.y > horizon - 0.08) {
            col = night * 0.6 + flash * sky * 0.07;
        }
    }

    // ---- rain, slanting down at three depths, lit by every flash
    {
        float lean = 0.22;
        for (int layer = 0; layer < 3; layer++) {
            float fl = float(layer);
            float2 r = float2(p.x + p.y * lean, p.y);
            float scale = 18.0 + fl * 14.0;
            float2 rp = float2(r.x * scale, r.y * scale * 0.18 + t * (2.2 + fl * 0.8));
            float2 id = floor(rp);
            float h = hash21(id + fl * 5.0);
            if (h > 0.62) {
                float2 f = fract(rp);
                float x = abs(f.x - 0.5 - (h - 0.5) * 0.6);
                float streak = smoothstep(0.06, 0.0, x) * smoothstep(0.0, 0.3, f.y) * smoothstep(1.0, 0.6, f.y);
                col += mix(volt * 0.6 + 0.15, flash, sky) * streak * (0.08 + 0.04 * fl) * (1.0 + sky * 2.0);
            }
        }
    }

    // ---- the pointer's charge: a corona that crackles now and then
    {
        float d = length(p - mouse);
        float crackle = 0.7 + 0.3 * step(0.8, vnoise(float2(t * 9.0, 3.0)));
        col += volt * exp(-d * 14.0) * 0.12 * crackle + plasma * exp(-d * 5.0) * 0.04;
    }

    // ---- the haze where sea meets sky, grain, a light vignette
    col += mix(dusk, flash, sky) * exp(-abs(p.y - horizon) * 16.0) * (0.25 + 0.6 * sky);
    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.012;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.3 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "obsidian",
        r#"
// Obsidian — a slab of polished volcanic glass, seen face on. Its surface is
// knapped: overlapping conchoidal scars, each a shell of ripple rings running
// out from where a flake was struck off. A slow light wheels round the slab
// and its ridges catch it cold white; a second light follows the pointer.
// Deep in the glass, ember-lit fissures breathe (and pulse with the music),
// seen through it, shifting a little with the pointer as if behind glass.
// Now and then a band of light polishes across the whole face.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float2 hash22(float2 p) {
    float n = hash21(p);
    return float2(n, hash21(p + n * 19.19));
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
    for (int i = 0; i < 3; i++) { v += a * vnoise(p); p = p * 2.07 + 11.0; a *= 0.5; }
    return v;
}
// The knapped surface: tiled with flake scars, each the patch nearest one
// flake, rippled with rings round the point it was struck from (just off
// the patch, so the rings fan across it, crowding in toward it). Where two
// scars meet the glass comes to a sharp ridge. Gives the slope of the
// surface and how far p is from a ridge, both in the scars' own units.
static float3 knapped(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float f1 = 9.0, f2 = 9.0;
    float2 s1 = float2(0.0), id1 = float2(0.0);
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        float2 g = float2(x, y);
        float2 r = g + hash22(i + g) - f;
        float d = dot(r, r);
        if (d < f1) { f2 = f1; f1 = d; s1 = r; id1 = i + g; }
        else if (d < f2) { f2 = d; }
    }
    float h = hash21(id1 * 1.31);
    float ang = h * 6.2832;
    // the strike point, out beyond the scar's own site
    float2 c = s1 + float2(cos(ang), sin(ang)) * (0.75 + 0.35 * hash21(id1 + 4.0));
    float2 d = -c;
    float r = max(length(d), 1e-3);
    float k = 26.0 + 16.0 * h;
    float phase = r * k - sqrt(r) * 16.0;
    float env = exp(-r * 0.9) * smoothstep(0.05, 0.3, r);
    float ring = 0.018 * env * (cos(phase) * (k - 8.0 / sqrt(r)) - 1.1 * sin(phase));
    // the scar dished a little toward its strike point, as a flake's is
    float dish = 0.06 * (1.0 - env);
    float2 slope = (ring + dish) * d / r;
    return float3(slope, (sqrt(f2) - sqrt(f1)) * 0.5);
}
// How near the edge between two Voronoi cells p is (0 on it), and an id for
// the pair. One pass: the gap between the nearest and second-nearest cells.
static float2 fissure(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float f1 = 9.0, f2 = 9.0;
    float2 c1 = float2(0.0), c2 = float2(0.0);
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        float2 g = float2(x, y);
        float2 r = g + hash22(i + g) - f;
        float d = dot(r, r);
        if (d < f1) { f2 = f1; c2 = c1; f1 = d; c1 = i + g; }
        else if (d < f2) { f2 = d; c2 = i + g; }
    }
    return float2((sqrt(f2) - sqrt(f1)) * 0.5, hash21(min(c1, c2) * 1.3 + max(c1, c2) * 2.9));
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);
    // the pointer arrives in pixels from the bottom left
    float2 mouse = (u.mouse / max(res, float2(1.0)) - 0.5) * float2(aspect, 1.0) * 2.0;
    float bass = (u.spectrum[0].x + u.spectrum[0].y + u.spectrum[0].z + u.spectrum[0].w) * 0.25;

    float3 sheen = float3(0.67, 0.64, 0.79);
    float3 glint = float3(0.95, 0.95, 0.98);
    float3 ember = float3(1.00, 0.42, 0.17);
    float3 glass = float3(0.008, 0.008, 0.011);

    // ---- the surface: its slope, from the height field
    float scale = 1.35;
    // bent, so the ridges where scars meet curve as conchoidal breaks do
    float2 kp = p * scale + float2(11.0, 3.0);
    kp += (float2(vnoise(kp * 0.9), vnoise(kp * 0.9 + 7.3)) - 0.5) * 0.7;
    float3 knap = knapped(kp);
    // later, smaller flakes struck off over the big scars in patches, so
    // the face isn't tiled evenly
    float later = smoothstep(0.55, 0.63, vnoise(kp * 0.55 + 3.7));
    if (later > 0.0) {
        float3 fine = knapped(kp * 2.3 + float2(5.1, 1.7));
        fine.z /= 2.3;
        knap.xy = mix(knap.xy, fine.xy, later);
        knap.z = mix(knap.z, min(knap.z, fine.z), later);
    }
    // a faint unevenness over it all, so no stretch is quite flat
    float2 slope = knap.xy + (float2(vnoise(p * 7.0), vnoise(p * 7.0 + 5.2)) - 0.5) * 0.04;
    float ridge = knap.z / scale;
    float3 n = normalize(float3(-slope, 1.0));
    float3 v = float3(0.0, 0.0, 1.0);

    // ---- deep in the glass: crooked fissures lit by the heat below,
    // breathing, seen through the surface (bent by its slope)
    float3 col = glass;
    {
        float2 depth = p * 1.1 + (mouse - p) * 0.025 + slope * 0.06 + float2(3.1, 7.7);
        float smoke = fbm(depth * 0.7 + float2(t * 0.01, 0.0));
        float live = smoothstep(0.45, 0.66, smoke);
        if (live > 0.0) {
            float2 bent = depth * 1.6 + (float2(vnoise(depth * 4.0), vnoise(depth * 4.0 + 9.0)) - 0.5) * 0.35;
            float2 f = fissure(bent);
            float breath = 0.55 + 0.45 * sin(t * 0.4 + vnoise(depth * 1.3) * 14.0);
            float lit = live * (breath + bass * 1.4);
            col += mix(ember, float3(1.0, 0.75, 0.5), 0.25) * exp(-f.x * 90.0) * lit * 0.5;
            col += ember * exp(-f.x * 14.0) * lit * 0.07;
        }
        // a smoky violet depth where no heat reaches
        col += sheen * 0.016 * smoke;
    }

    // ---- the polish. A soft light wheels slowly round the slab: each
    // scar's rings take it as bands of sheen on the side that faces it, the
    // steepest of them catching it cold white; the ridges between scars
    // glint where they lie across it. The pointer is a lamp held close.
    float a = t * 0.07;
    float2 dir = float2(cos(a), sin(a));
    float lit = dot(slope, dir);
    col += sheen * (0.018 + 0.11 * smoothstep(0.0, 0.32, lit) + 0.04 * smoothstep(0.0, -0.4, -abs(lit)));
    col += glint * smoothstep(0.2, 0.42, lit) * 0.3;
    float edge = exp(-ridge * 260.0);
    col += mix(sheen, glint, 0.6) * edge * (0.022 + 0.45 * pow(abs(dot(normalize(slope + 1e-4), dir)), 3.0));
    {
        float2 toMouse = mouse - p;
        float near = exp(-dot(toMouse, toMouse) * 2.6);
        float2 towards = toMouse / max(length(toMouse), 1e-3);
        float lm = dot(slope, towards);
        col += (sheen * smoothstep(0.0, 0.3, lm) * 0.12 + glint * smoothstep(0.28, 0.48, lm) * 0.35
                + glint * edge * 0.2) * near;
    }
    // the slab's face, faintly lit in the sheen toward the top
    col += sheen * 0.01 * (0.5 + 0.5 * p.y);

    // ---- now and then, a band of light polishing across the whole face
    {
        float period = 24.0;
        float since = fmod(t + 6.0, period);
        float sweep = mix(-aspect - 1.6, aspect + 1.6, clamp(since / 2.6, 0.0, 1.0));
        float across = (p.x + p.y * 0.55) - sweep + dot(slope, float2(0.6, 0.3)) * 0.8;
        float band = exp(-across * across * 30.0) * step(since, 2.6);
        col += mix(sheen, glint, 0.55) * band * 0.22;
    }

    // ---- flecks: tiny facets that wink as the light crosses them
    {
        float2 sp = p * 90.0;
        float2 id = floor(sp);
        float hh = hash21(id);
        if (hh > 0.993) {
            float d = length(fract(sp) - 0.5);
            float facing = 0.5 + 0.5 * sin(a * 9.0 + hh * 80.0);
            col += glint * exp(-d * 10.0) * pow(facing, 10.0) * 0.5;
        }
    }

    // ---- grain, a vignette into the black
    col += (fract(sin(dot(floor(uv * res) + fract(t * 3.0) * 97.0, float2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.008;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.4 * dot(vq, vq) * 0.5;
    (void)px;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "solitude",
        r#"
// Solitude — a slate dusk, all but still. A dark gradient of sky over
// layered ridges going back into haze, and one faint ember glow low on the
// horizon where the sun has gone. Nothing drifts: the glow breathes over
// half a minute and the haze in the valleys moves no faster than the hour
// hand, so it reads as a picture, not an animation.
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
    for (int i = 0; i < 5; i++) { v += a * vnoise(p); p = p * 2.03 + 7.0; a *= 0.5; }
    return v;
}
// A ridge line across the screen: soft rolling hills with a sharper crest
// on top, its height at x.
static float ridge(float x, float seed, float base, float rise) {
    float h = fbm(float2(x * 0.9 + seed, seed * 3.1));
    float crest = 1.0 - abs(vnoise(float2(x * 2.6 + seed * 1.7, seed)) * 2.0 - 1.0);
    return base + (h - 0.5) * rise + crest * rise * 0.18;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 night = float3(0.031, 0.039, 0.043);  // #080a0b
    float3 slate = float3(0.063, 0.075, 0.082);  // #101315
    float3 haze  = float3(0.204, 0.239, 0.255);  // #343d41
    float3 mist  = float3(0.475, 0.506, 0.525);  // #798186
    float3 ember = float3(0.871, 0.380, 0.271);  // #de6145
    float3 gold  = float3(0.898, 0.655, 0.165);  // #e5a72a

    float horizon = -0.30;
    // where the sun went down, a little off centre
    float2 sun = float2(aspect * 0.34, horizon - 0.04);
    float breath = 0.92 + 0.08 * sin(t * 6.2831 / 31.0);

    // ---- the sky: slate overhead, lighter toward the horizon, warmed
    // only just above where the sun is
    float above = max(p.y - horizon, 0.0);
    float3 col = mix(mix(haze, mist, 0.25) * 0.62, night, pow(smoothstep(0.0, 1.5, above), 0.7));
    float2 ds = (p - sun) * float2(0.45, 1.6);
    float glow = exp(-length(ds) * 3.2) * breath;
    col += ember * glow * 0.24 + gold * exp(-length(ds) * 9.0) * breath * 0.06;
    // a thin band of high cloud catching the last of it
    float band = exp(-pow((p.y - horizon - 0.38 - fbm(float2(p.x * 0.5, 3.0)) * 0.12) * 9.0, 2.0));
    float wisps = smoothstep(0.45, 0.8, fbm(float2(p.x * 1.4 + t * 0.0015, p.y * 6.0)));
    col = mix(col, haze * 0.6 + ember * glow * 0.6, band * wisps * 0.35);

    // ---- the ridges, farthest first, each darker and sharper than the
    // one behind it; the haze lies in the valleys between
    for (int k = 0; k < 4; k++) {
        float fk = float(k);
        float base = horizon - 0.02 - fk * 0.15;
        float h = ridge(p.x * (0.8 + fk * 0.3), 3.0 + fk * 5.7, base, 0.30 + fk * 0.10);
        float into = h - p.y;
        float inside = smoothstep(-px * 1.2, px * 1.2, into);
        float depth = (fk + 1.0) / 4.0;
        float3 rock = mix(mix(haze, mist, 0.35) * 0.48, night * 0.8, depth);
        // the far ridges take the glow on their crests
        float rim = exp(-max(into, 0.0) * 70.0) * (1.0 - depth) * 0.9;
        rock += ember * glow * rim * 0.9;
        // valley haze, settling into the hollow below each ridge
        float vapour = smoothstep(0.18, 0.0, into) * (0.25 - 0.05 * fk)
                     * (0.6 + 0.4 * fbm(float2(p.x * 1.2 + fk * 9.0 + t * 0.002, fk)));
        rock = mix(rock, mix(haze, mist, 0.15) * 0.75, vapour * 0.35);
        col = mix(col, rock, inside);
    }

    // ---- static grain against banding, a vignette into the night
    col += (hash21(floor(uv * res)) - 0.5) * 0.006;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.35 * dot(vq, vq) * 0.5;
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "dusk",
        r#"
// Dusk — the sky just after sunset, over a still lake. Deep plum-indigo
// overhead easing down through lavender into a peach afterglow behind a
// range of far mountains; a thin crescent moon with the old moon in its arms;
// the first stars and the faint band of the galaxy coming out; long ribbons
// of cloud catching the last light. Below the mountains, a pine-dark shore
// with a few lit windows, and the lake giving the whole sky back, broken by
// ripples, a column of moonlight glittering on it. Reeds at the near bank,
// fireflies over the water. It moves like the evening does: the clouds drift
// over minutes, the stars twinkle, the water stirs, the fireflies drift and
// blink, and now and then a meteor falls.
//
// Most of it hardly changes, so it's drawn in two passes: `f_still` paints
// the sky, the galaxy, the moon, the clouds and the land into a texture every
// few seconds (its alpha is where stars can show through), and `f_main` adds
// only what moves — the stars' twinkle, the meteor, the lake (which mirrors
// the still picture), the reeds and the fireflies.
static float hash21(float2 p) {
    p = fract(p * float2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}
static float hashS(float2 p) {
    return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453);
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
    for (int i = 0; i < 5; i++) { v += a * vnoise(p); p = p * 2.03 + 7.0; a *= 0.5; }
    return v;
}
static float fbm3(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 3; i++) { v += a * vnoise(p); p = p * 2.03 + 7.0; a *= 0.5; }
    return v / 0.875;
}
// Sharp crests: folded noise, squared.
static float ridged(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) {
        float n = 1.0 - abs(vnoise(p) * 2.0 - 1.0);
        v += a * n * n;
        p = p * 2.07 + 5.3;
        a *= 0.48;
    }
    return v;
}

constant float3 NIGHT  = float3(0.067, 0.051, 0.137);  // #110d23
constant float3 INDIGO = float3(0.149, 0.114, 0.290);  // #261d4a
constant float3 PLUM   = float3(0.369, 0.247, 0.471);  // #5e3f78
constant float3 LAV    = float3(0.702, 0.616, 0.949);  // #b39df2
constant float3 ROSE   = float3(0.898, 0.561, 0.714);  // #e58fb6
constant float3 PEACH  = float3(0.957, 0.682, 0.541);  // #f4ae8a
constant float3 GOLD   = float3(0.922, 0.788, 0.498);  // #ebc97f
constant float3 MOON   = float3(1.000, 0.950, 0.900);

constant float WATER = -0.40;   // where the lake meets the land

struct Sky {
    float aspect;
    float t;
    float px;
    float2 sun;
    float2 moon;
};

// The far mountains' and the near ranges' heights at x.
static float farRange(float x) { return WATER + 0.05 + pow(ridged(float2(x * 0.42 + 2.0, 1.3)), 1.7) * 0.40; }
static float midRange(float x) { return WATER + 0.02 + pow(ridged(float2(x * 0.8 + 9.0, 4.1)), 1.5) * 0.17; }
static float shore(float x) { return WATER + 0.012 + (fbm3(float2(x * 1.1 + 21.0, 2.0)) - 0.5) * 0.07; }

static float starLayer(float2 p, float scale, float density, float t, float px, thread float3 &tint) {
    float2 sg = p * scale;
    float2 cell = floor(sg);
    float r = hashS(cell);
    if (r < 1.0 - density) return 0.0;
    float2 off = float2(hashS(cell + 3.1), hashS(cell + 7.7)) - 0.5;
    float d = length(fract(sg) - 0.5 - off * 0.6) / scale;
    float size = px * (0.7 + 1.3 * hashS(cell + 1.3));
    float twinkle = 0.6 + 0.4 * sin(t * (0.5 + r * 1.6) + r * 50.0);
    float hue = hashS(cell + 5.5);
    tint = hue < 0.2 ? mix(MOON, PEACH, 0.5) : (hue > 0.8 ? mix(MOON, LAV, 0.6) : float3(0.95, 0.93, 1.0));
    return smoothstep(size * 1.6, 0.0, d) * twinkle * (0.35 + 0.65 * hashS(cell + 9.1));
}

// The sky alone: the afterglow, rays, the galaxy, stars, the moon, clouds and
// (looking straight up, not in the lake) the odd meteor.
static float3 sky(float2 p, thread const Sky &s, bool reflected, thread float &clear) {
    float h = p.y - WATER;
    float t = s.t;
    float3 col = NIGHT;
    col = mix(col, INDIGO, smoothstep(1.5, 0.6, h));
    col = mix(col, PLUM, smoothstep(0.85, 0.15, h) * 0.9);
    col = mix(col, ROSE * 0.85, smoothstep(0.42, 0.0, h) * 0.75);
    float glow = exp(-length((p - s.sun) * float2(0.35, 1.8)) * 2.4);
    col = mix(col, PEACH, clamp(glow * smoothstep(0.6, -0.05, h), 0.0, 1.0) * 0.85);

    // faint rays fanning up from behind the mountains
    float2 rv = p - s.sun;
    float ang = atan2(rv.x, rv.y);
    float rays = smoothstep(0.45, 0.85, vnoise(float2(ang * 9.0 + 3.0, t * 0.015)));
    col += PEACH * rays * exp(-length(rv) * 1.5) * smoothstep(0.0, 0.25, h) * 0.05;

    float dark = smoothstep(0.3, 0.95, h);

    // the galaxy: a faint dusty band across the dark part of the sky
    float2 n = normalize(float2(0.7, 1.0));
    float across = dot(p - float2(0.1, 0.62), n);
    float band = exp(-across * across * 9.0);
    if (!reflected && band * dark > 0.02) {
        float body = fbm(p * 2.6 + 11.0);
        float lanes = smoothstep(0.5, 0.7, fbm3(p * 5.5 + 3.0));
        float milky = band * (0.35 + body) * (1.0 - 0.65 * lanes) * dark;
        col += mix(LAV, ROSE, body) * milky * 0.09;
    }

    // the moon: a thin crescent with the old moon dimly in its arms, a halo
    float2 mp = p - s.moon;
    float dm = length(mp);
    float R = 0.075;
    float disc = smoothstep(R + s.px, R - s.px, dm);
    float bite = smoothstep(R * 0.97 + s.px, R * 0.97 - s.px, length(mp - float2(-0.03, 0.018)));
    float crescent = disc * (1.0 - bite);
    if (disc > 0.0) {
        float earthshine = disc * bite * (0.8 + 0.2 * fbm3(mp * 50.0));
        col = mix(col, mix(INDIGO, LAV, 0.3), earthshine * 0.28);
    }
    col = mix(col, MOON, crescent * 0.92);
    clear *= 1.0 - disc * 0.9;
    col += LAV * (exp(-dm * 9.0) * 0.13 + exp(-dm * 2.6) * 0.045);

    // long ribbons of cloud, lit from below where the sun is, silvered near
    // the moon
    float nearMoon = exp(-dm * 2.5);
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float y0 = WATER + 0.3 + fk * 0.21;
        if (abs(p.y - y0) > 0.1 + 2.5 / (9.0 - fk * 2.0)) continue;   // past where the ribbon can reach
        float nn = fbm3(float2(p.x * (0.7 - fk * 0.12) + t * (0.004 + fk * 0.002) + fk * 13.0, fk * 4.0));
        float rib = exp(-pow((p.y - y0 - (nn - 0.5) * 0.18) * (9.0 - fk * 2.0), 2.0));
        if (rib < 0.003) continue;
        float wisp = smoothstep(0.42, 0.75, fbm(float2(p.x * 2.2 + t * 0.006 + fk * 5.0, p.y * 9.0 + fk)));
        float lit = exp(-length((p - s.sun) * float2(0.3, 1.0)) * 1.3);
        float3 tone = mix(PLUM * 1.1, mix(ROSE, PEACH, lit), 0.35 + lit * 0.55);
        tone = mix(tone, LAV * 0.9, nearMoon * 0.5);
        col = mix(col, tone, rib * wisp * (0.55 - fk * 0.12));
        clear *= 1.0 - rib * wisp * (0.55 - fk * 0.12);
    }
    return col;
}

// What moves in the sky, over the still picture: the stars' twinkle and the
// odd meteor. Multiplied by the still pass's alpha, so land, moon and cloud
// still hide them.
static float3 skyLive(float2 p, thread const Sky &s, bool reflected) {
    float h = p.y - WATER;
    float t = s.t;
    float dark = smoothstep(0.3, 0.95, h);
    if (dark <= 0.0) return float3(0.0);
    float2 n = normalize(float2(0.7, 1.0));
    float across = dot(p - float2(0.1, 0.62), n);
    float band = exp(-across * across * 9.0);
    float3 col = float3(0.0);
    // the stars: a few bright, many dim, crowded in the band
    float3 tint = float3(1.0);
    float st = starLayer(p, 55.0, 0.035, t, s.px, tint);
    col += tint * st * 1.15 * dark;
    st = starLayer(p + 3.7, 130.0, 0.06, t, s.px, tint);
    col += tint * st * 0.55 * dark;
    if (!reflected) {
        st = starLayer(p + 9.1, 240.0, 0.1 * band, t, s.px, tint);
        col += tint * st * 0.5 * dark;
    }

    // a meteor now and then, never in the reflection
    if (!reflected) {
        float period = 31.0;
        float k = floor(t / period);
        float ph = t - k * period;
        float dur = 1.1;
        if (ph < dur) {
            float2 a = float2((hash21(float2(k, 1.7)) - 0.5) * s.aspect * 1.4, 0.45 + 0.4 * hash21(float2(k, 4.2)));
            float2 dir = normalize(float2(hash21(float2(k, 9.1)) > 0.5 ? 1.0 : -1.0, -0.5));
            float sm = ph / dur;
            float2 head = a + dir * sm * 0.6;
            float2 rel = p - head;
            float behind = dot(rel, -dir);
            float off = abs(rel.x * dir.y - rel.y * dir.x);
            float trail = smoothstep(s.px * 1.3, 0.0, off) * step(0.0, behind) * (1.0 - smoothstep(0.0, 0.2, behind));
            float headGlow = exp(-length(rel) / (s.px * 2.0));
            col += float3(1.0, 0.94, 0.92) * (trail * 0.8 + headGlow) * sin(sm * 3.14159) * dark;
        }
    }

    return col;
}

// Pines along a shore line: two staggered rows of narrow tiered spires,
// standing in groves.
static float pines(float2 p, float base, float px) {
    float w = 0.02;
    float best = 0.0;
    for (int j = 0; j < 2; j++) {
        float fj = float(j);
        float sx = p.x / w + fj * 0.5;
        float cx = floor(sx);
        float x0 = (cx + 0.5 - fj * 0.5) * w;
        float grove = smoothstep(0.38, 0.55, vnoise(float2(x0 * 1.8 + 4.0, 1.0)));
        float r = hash21(float2(cx, 3.0 + fj * 7.0));
        if (r > grove * 0.85) continue;
        float hgt = 0.022 + 0.045 * hash21(float2(cx, 5.3 + fj));
        float y = (p.y - base) / hgt;
        if (y < -0.1 || y > 1.0) continue;
        float u = fract(sx) - 0.5 + (hash21(float2(cx, 9.9)) - 0.5) * 0.25;
        float tier = fract(y * 4.5 + r * 3.0);
        float halfW = (1.0 - y) * 0.42 * (0.65 + 0.35 * tier) + 0.04;
        float edge = (abs(u) - halfW) * w;
        best = max(best, smoothstep(px, -px, edge));
    }
    return best;
}

// The land over the sky: the far mountains in haze, the nearer range with a
// few lit windows, and the pine-dark shore.
static float3 land(float2 p, float3 col, thread const Sky &s, bool reflected, thread float &clear) {
    float px = s.px;
    float sunSide = exp(-abs(p.x - s.sun.x) * 1.1);

    float far = farRange(p.x);
    float into = far - p.y;
    float3 rock = mix(PLUM, ROSE, 0.3) * 0.6;
    if (into > -px) rock *= 0.85 + 0.25 * fbm3(float2(p.x * 9.0, p.y * 16.0));
    rock = mix(rock, mix(ROSE, PEACH, sunSide) * 0.72, smoothstep(0.14, 0.0, p.y - WATER) * 0.55);
    rock += PEACH * exp(-max(into, 0.0) * 110.0) * (0.25 + sunSide * 0.7) * 0.6;
    col = mix(col, rock, smoothstep(-px, px, into));
    clear *= 1.0 - smoothstep(-px, px, into);

    float mid = midRange(p.x);
    into = mid - p.y;
    float3 range = mix(PLUM * 0.55, NIGHT, 0.45);
    range = mix(range, mix(PLUM, ROSE, 0.4) * 0.6, smoothstep(0.08, 0.0, p.y - WATER) * 0.5);
    range += ROSE * exp(-max(into, 0.0) * 160.0) * sunSide * 0.18;
    col = mix(col, range, smoothstep(-px, px, into));
    clear *= 1.0 - smoothstep(-px, px, into);

    // windows on the nearer range
    float lw = 0.06;
    float lx = floor(p.x / lw);
    float lr = hash21(float2(lx, 77.0));
    if (lr > 0.8) {
        float cx = (lx + 0.2 + 0.6 * hash21(float2(lx, 5.0))) * lw;
        float cy = midRange(cx) - 0.01 - 0.035 * hash21(float2(lx, 8.0));
        float d = length(p - float2(cx, cy));
        float flick = 0.85 + 0.15 * sin(s.t * (1.3 + lr * 2.0) + lr * 30.0);
        float lamp = exp(-d / (px * 1.1)) + exp(-d * 90.0) * 0.12;
        col += GOLD * lamp * flick * (reflected ? 0.6 : 0.95) * smoothstep(-px, px, into + 0.004);
    }

    float sh = shore(p.x);
    float3 dark = mix(PLUM * 0.3, NIGHT, 0.7);
    float ground = smoothstep(-px, px, sh - p.y);
    float trees = (p.y > sh - 0.005 && p.y < sh + 0.075) ? pines(p, sh, px) : 0.0;
    col = mix(col, dark, max(ground, trees));
    clear *= 1.0 - max(ground, trees);
    return col;
}

static float3 above(float2 p, thread const Sky &s, bool reflected, thread float &clear) {
    float3 col = sky(p, s, reflected, clear);
    // nothing on land reaches higher than this
    return p.y < WATER + 0.47 ? land(p, col, s, reflected, clear) : col;
}

static Sky skyFor(float2 res, float t) {
    float aspect = res.x / max(res.y, 1.0);
    Sky s;
    s.aspect = aspect;
    s.t = t;
    s.px = 2.0 / max(res.y, 1.0);
    s.sun = float2(-aspect * 0.24, WATER + 0.04);
    s.moon = float2(aspect * 0.52, 0.55);
    return s;
}

// The still pass: everything above the water that hardly moves, and in alpha
// how much sky a star there could shine through.
fragment float4 f_still(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    Sky s = skyFor(u.resolution, u.time);
    float2 p = (in.uv - 0.5) * float2(s.aspect, 1.0) * 2.0;
    if (p.y < WATER) return float4(0.0);
    float clear = 1.0;
    float3 col = above(p, s, false, clear);
    return float4(col, clear);
}

// The still picture at `p` (sampled where the still pass drew it: textures
// count rows from the top), with the moving sky added where it shows.
static float3 seen(float2 p, thread const Sky &s, bool reflected, texture2d<float> still) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = p / (float2(s.aspect, 1.0) * 2.0) + 0.5;
    float4 c = still.sample(smp, float2(uv.x, 1.0 - uv.y));
    return c.rgb + skyLive(p, s, reflected) * c.a;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]],
                       texture2d<float> still [[texture(0)]]) {
    float2 res = u.resolution;
    float t = u.time;
    float2 uv = in.uv;
    // the scene's fixed points, kept where every helper can see them
    Sky s = skyFor(res, t);
    float aspect = s.aspect;
    float px = s.px;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;

    float3 col;
    if (p.y >= WATER) {
        col = seen(p, s, false, still);
    } else {
        // ---- the lake: the scene above mirrored, broken by ripples that
        // crowd together toward the far shore
        float depth = WATER - p.y;
        float rows = depth * 70.0 / (1.0 + depth * 7.0);
        float ripple = fbm3(float2(p.x * 2.5 / (depth + 0.08), rows * 2.2 - t * 0.3)) - 0.5;
        float2 q = float2(p.x + ripple * 0.05 * (depth + 0.03), WATER + depth + ripple * 0.025 * depth);
        float near = exp(-depth * 2.6);
        col = seen(q, s, true, still) * mix(0.42, 0.78, near) + INDIGO * 0.12;

        // the afterglow laid on the water under where the sun went
        float streak = 0.6 + 0.8 * smoothstep(0.35, 0.8, vnoise(float2(p.x * 6.0, rows * 6.0 - t * 0.4)));
        col += PEACH * exp(-abs(p.x - s.sun.x) * (1.6 + 5.0 * depth)) * exp(-depth * 4.5) * streak * 0.2;

        // a column of moonlight, glittering
        float g = vnoise(float2(p.x * 22.0, rows * 55.0 - t * 1.1));
        float glitter = smoothstep(0.72, 0.95, g);
        float column = exp(-abs(p.x - s.moon.x) * (9.0 + 14.0 * depth));
        col += MOON * glitter * column * (0.25 + 0.5 * near);
        col += LAV * column * 0.05;

        // the far shore's edge catching the sky
        col += mix(ROSE, PEACH, 0.4) * exp(-depth / (px * 2.0)) * 0.25;
    }

    // ---- the near bank: a dark rise in the corners, reeds swaying on it
    if (p.y < -0.5) {
    float bank = -0.86 + (fbm3(float2(p.x * 1.3, 5.0)) - 0.5) * 0.1
               + smoothstep(-aspect * 0.2, -aspect, p.x) * 0.16 + smoothstep(aspect * 0.55, aspect, p.x) * 0.07;
    float3 earth = NIGHT * 0.62;
    float onBank = smoothstep(-px, px, bank - p.y);
    {
        float rw = 0.011;
        float sx = p.x / rw;
        float cx = floor(sx);
        float r = hash21(float2(cx, 41.0));
        float x0 = (cx + 0.5) * rw;
        float b0 = -0.86 + (fbm3(float2(x0 * 1.3, 5.0)) - 0.5) * 0.1
                 + smoothstep(-aspect * 0.2, -aspect, x0) * 0.16 + smoothstep(aspect * 0.55, aspect, x0) * 0.07;
        float tall = smoothstep(-0.78, -0.7, b0);   // reeds only where the bank rises
        if (r < 0.75 * tall) {
            float hgt = 0.05 + 0.1 * hash21(float2(cx, 2.0));
            float y = (p.y - b0) / hgt;
            if (y > -0.05 && y < 1.0) {
                float sway = sin(t * (0.45 + r * 0.3) + cx * 0.35) * 0.018 * y * y;
                float lean = (hash21(float2(cx, 6.0)) - 0.5) * 0.02 * y;
                float centre = x0 + (hash21(float2(cx, 8.0)) - 0.5) * rw * 0.6 + sway + lean;
                float thick = px * (1.3 - 0.9 * y);
                onBank = max(onBank, smoothstep(thick + px, thick - px, abs(p.x - centre)));
            }
        }
    }
    col = mix(col, earth, onBank);

    // ---- fireflies over the near water and the bank, drifting and blinking
    for (int i = 0; i < 16; i++) {
        float fi = float(i);
        float h1 = hash21(float2(fi, 1.0)), h2 = hash21(float2(fi, 2.0)), h3 = hash21(float2(fi, 3.0));
        float2 home = float2((h1 * 1.7 - 1.0) * aspect, -0.88 + 0.26 * h2);
        float2 drift = float2(sin(t * (0.09 + 0.07 * h3) + fi * 3.0), sin(t * (0.13 + 0.06 * h1) + fi * 5.0))
                     * float2(0.09, 0.035);
        float2 at = home + drift;
        float blink = pow(0.5 + 0.5 * sin(t * (0.35 + 0.35 * h2) + fi * 7.0), 8.0);
        float d = length(p - at);
        col += mix(GOLD, PEACH, h3) * (exp(-d / (px * 2.2)) + exp(-d * 30.0) * 0.18) * blink;
    }
    }

    // ---- grain against banding, a soft vignette
    col += (hash21(floor(uv * res)) - 0.5) * 0.008;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.18 * dot(vq, vq);
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "paper",
        r#"
// Paper — an ink-wash painting on warm cream paper. Mountains laid in
// washes of ink teal, the far ones pale, each wash darker at its wet edge
// and fading into the paper below; a rust sun soaked into the paper beside
// them; bands of mist left as bare paper between the ranges. The paper has
// its tooth and fibres. Only the mist moves, slower than you'd notice.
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
    for (int i = 0; i < 5; i++) { v += a * vnoise(p); p = p * 2.03 + 7.0; a *= 0.5; }
    return v;
}
// A mountain range: peaks rather than hills — ridged noise, sharpened.
static float range(float x, float seed, float base, float rise) {
    float n = 0.0, a = 0.6, f = 1.0;
    for (int i = 0; i < 4; i++) {
        n += a * (1.0 - abs(vnoise(float2(x * f + seed, seed * 1.7 + float(i))) * 2.0 - 1.0));
        f *= 2.1;
        a *= 0.45;
    }
    return base + (n - 0.55) * rise;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 paper = float3(0.957, 0.937, 0.894);  // #f4efe4
    float3 cream = float3(0.922, 0.894, 0.835);  // #ebe4d5
    float3 ink   = float3(0.184, 0.380, 0.439);  // #2f6170
    float3 deep  = float3(0.169, 0.153, 0.137);  // #2b2723
    float3 rust  = float3(0.710, 0.325, 0.180);  // #b5532e
    float3 ochre = float3(0.722, 0.525, 0.173);  // #b8862c

    // ---- the paper: its tooth, long fibres, a little darker at the edges
    float tooth = vnoise(uv * res / 3.0) * 0.5 + vnoise(uv * res / 11.0) * 0.5;
    float fibre = smoothstep(0.72, 0.95, vnoise(float2(p.x * 3.0 + p.y * 40.0, p.y * 3.0 - p.x * 25.0)));
    float3 col = mix(paper, cream, 0.25 + tooth * 0.35 + fibre * 0.25);
    float2 vq = (uv - 0.5) * 2.0;
    col = mix(col, cream * 0.96, smoothstep(0.6, 1.6, dot(vq, vq)) * 0.6);

    // ---- the sun: a rust wash soaked into the paper, its rim darker where
    // the pigment pooled, a pale halo of ochre round it
    float2 sunAt = float2(aspect * 0.42, 0.28);
    float wobble = (fbm(p * 6.0) - 0.5) * 0.025;
    float sd = length(p - sunAt) + wobble;
    float disc = smoothstep(0.2 + px * 2.0, 0.2 - px * 2.0, sd);
    float rim = smoothstep(0.035, 0.0, abs(sd - 0.19)) * disc;
    float pigment = disc * (0.55 + 0.25 * fbm(p * 9.0)) + rim * 0.25;
    col = mix(col, rust, clamp(pigment, 0.0, 1.0) * 0.8);
    col = mix(col, ochre, exp(-max(sd - 0.2, 0.0) * 9.0) * (1.0 - disc) * 0.12);

    // ---- the ranges, farthest and palest first; mist left bare between
    for (int k = 0; k < 4; k++) {
        float fk = float(k);
        float base = -0.02 - fk * 0.2;
        float top = range(p.x * (0.55 + fk * 0.22) + fk * 3.0, 4.0 + fk * 6.3, base, 0.5 - fk * 0.06);
        float into = top - p.y;
        // the wash: edge wobbled by the paper, darkest along its wet edge,
        // fading into bare paper (mist) further down
        float edge = into + (vnoise(p * 60.0) - 0.5) * 0.004 + (fbm(p * 8.0 + fk) - 0.5) * 0.01;
        float inside = smoothstep(-px * 1.5, px * 1.5, edge);
        float wet = exp(-max(edge, 0.0) * 55.0) * 0.45;
        float mistAt = 0.16 + 0.05 * sin(p.x * 1.3 + fk * 2.0)
                     + (fbm(float2(p.x * 1.5 + t * 0.004 * (1.0 + fk * 0.4) + fk * 5.0, fk)) - 0.5) * 0.12;
        float body = 1.0 - smoothstep(mistAt * 0.4, mistAt, edge);
        float strength = (0.16 + fk * 0.16) * (0.5 + 0.5 * fbm(p * 5.0 + fk * 3.0));
        float3 pigmentCol = mix(ink, deep, fk * 0.22);
        float amount = inside * clamp(strength * body + wet * (0.35 + fk * 0.15), 0.0, 0.85);
        col = mix(col, pigmentCol, amount);
    }

    // ---- a flight of three birds, brushed in, far off
    for (int b = 0; b < 3; b++) {
        float fb = float(b);
        float2 bp = p - float2(-aspect * 0.35 + fb * 0.07, 0.42 + fb * 0.035 - fb * fb * 0.02);
        float span = 0.022 - fb * 0.004;
        float wing = abs(bp.x) / span;
        float curve = bp.y + span * 0.6 * (wing - wing * wing * 0.5) - span * 0.15;
        float stroke = smoothstep(px * 2.2, 0.0, abs(curve)) * step(wing, 1.0);
        col = mix(col, deep, stroke * 0.7);
    }

    col += (hash21(floor(uv * res)) - 0.5) * 0.01;
    return float4(clamp(col, 0.0, 1.0), 1.0);
}
"#,
    ),
    (
        "moss",
        r#"
// Moss — a wooded valley in the evening mist. Layered hills of forest go
// back into fog under a soft green-grey sky, their tree lines ragged
// against it; a low terracotta glow warms the far end of the valley, and
// banks of mist lie between the ridges, drifting over minutes. Quiet and
// green, alive only as slowly as weather.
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
    for (int i = 0; i < 5; i++) { v += a * vnoise(p); p = p * 2.03 + 7.0; a *= 0.5; }
    return v;
}
// A row of pines along x: each cell a pointed tree of its own height,
// overlapping its neighbours. The tree tops' height above the ground.
static float pines(float x, float freq, float seed) {
    float top = 0.0;
    float c = floor(x * freq);
    for (int n = -1; n <= 1; n++) {
        float cell = c + float(n);
        float r = hash21(float2(cell, seed));
        float centre = cell + 0.5 + (hash21(float2(cell, seed + 1.3)) - 0.5) * 0.6;
        float tall = 0.35 + 1.3 * r * r;
        float tree = tall - abs(x * freq - centre) * 3.2;
        top = max(top, tree);
    }
    return top / freq;
}
// A forested ridge: rolling hills crowned with pines.
static float ridge(float x, float seed, float base, float rise, float freq) {
    float h = base + (fbm(float2(x * 0.7 + seed, seed * 2.3)) - 0.5) * rise;
    // two rows of trees, one behind the other, so the canopy is dense
    return h + max(pines(x, freq, seed), pines(x + 0.37 / freq, freq * 1.43, seed + 17.0) * 0.85) * 0.9;
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 res = u.resolution;
    float aspect = res.x / max(res.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(res.y, 1.0);

    float3 deep  = float3(0.067, 0.082, 0.067);  // #111511
    float3 moss  = float3(0.086, 0.106, 0.090);  // #161b17
    float3 fern  = float3(0.184, 0.231, 0.192);  // #2f3b31
    float3 sage  = float3(0.616, 0.753, 0.545);  // #9dc08b
    float3 mist  = float3(0.518, 0.565, 0.510);  // #849082
    float3 terra = float3(0.847, 0.541, 0.384);  // #d88a62
    float3 wheat = float3(0.886, 0.788, 0.561);  // #e2c98f

    float horizon = -0.05;
    float h = p.y - horizon;
    float2 glowAt = float2(aspect * 0.18, horizon - 0.02);
    float glow = exp(-length((p - glowAt) * float2(0.4, 1.6)) * 2.2);

    // ---- the sky: green-grey and soft, warmer low over the far valley
    float3 col = mix(mix(fern, mist, 0.45), moss * 1.2, smoothstep(0.0, 1.1, h));
    col = mix(col, mix(terra, wheat, 0.35), glow * smoothstep(0.6, -0.1, h) * 0.7);
    // high, soft cloud
    float cloud = smoothstep(0.45, 0.85, fbm(float2(p.x * 0.8 + t * 0.003, p.y * 2.5 - 1.0)));
    col = mix(col, mix(mist, wheat, glow * 0.4) * 0.8, cloud * smoothstep(0.1, 0.6, h) * 0.25);

    // ---- the ridges, farthest first: fainter, bluer, foggier
    for (int k = 0; k < 5; k++) {
        float fk = float(k);
        float base = horizon - 0.03 - fk * 0.13 - fk * fk * 0.012;
        float trees = 46.0 / (1.0 + fk * 0.75);
        float top = ridge(p.x * (0.8 + fk * 0.15), 2.0 + fk * 4.1, base, 0.26 + fk * 0.08, trees);
        float into = top - p.y;
        float inside = smoothstep(-px * 1.2, px * 1.2, into);
        float depth = fk / 4.0;
        float3 forest = mix(mix(mist, sage, 0.3) * 0.62, deep * 0.8, pow(depth, 0.6));
        // the far ridges take the glow on their crowns
        forest += terra * glow * exp(-max(into, 0.0) * 40.0) * (1.0 - depth) * 0.35;
        // fog sitting in the hollow at each ridge's foot
        float fog = smoothstep(0.07, 0.0, into) * (1.0 - depth * 0.6)
                  * (0.5 + 0.5 * fbm(float2(p.x * 1.1 + fk * 7.0 + t * 0.004 * (1.0 + fk * 0.3), fk)));
        forest = mix(forest, mix(mist, sage, 0.2) * (0.8 - depth * 0.3), fog * 0.3);
        col = mix(col, forest, inside);
    }

    // ---- low mist drifting across the foot of the picture
    float lowMist = smoothstep(-0.55, -1.0, p.y) * fbm(float2(p.x * 0.9 - t * 0.005, p.y * 3.0));
    col = mix(col, mist * 0.45, lowMist * 0.35);

    col += (hash21(floor(uv * res)) - 0.5) * 0.008;
    float2 vq = (uv - 0.5) * 2.0;
    col *= 1.0 - 0.2 * dot(vq, vq);
    return float4(max(col, 0.0), 1.0);
}
"#,
    ),
    (
        "dusk-orbit",
        concat!(dusk_space!(), r#"
// Dusk: Orbit — the evening seen from orbit. The night side of a planet
// fills the foot of the screen, its curved edge lit by a thin atmosphere
// that runs from lavender through rose into the peach of a sun just coming
// up over it on the left, rays fanning from it. City lights glitter on the
// dark ground; above, deep space: the galaxy's band, nebulae in the
// evening's colours, stars, and a crescent moon. The stars and cities
// twinkle, the sunrise breathes, a satellite crosses now and then and
// meteors burn up in the air.

struct Orbit {
    float aspect;
    float px;
    float t;
    float2 C;      // the planet's centre, far below the screen
    float R;       // its radius
    float2 sun;    // just behind the limb
};

static Orbit orbitFor(float2 res, float t) {
    Orbit o;
    o.aspect = res.x / max(res.y, 1.0);
    o.px = 2.0 / max(res.y, 1.0);
    o.t = t;
    o.R = 3.6;
    o.C = float2(o.aspect * 0.12, -0.5 - o.R);
    float sx = -o.aspect * 0.5;
    float dx = sx - o.C.x;
    o.sun = float2(sx, o.C.y + sqrt(max(o.R * o.R - dx * dx, 0.0)) - 0.01);
    return o;
}

// The atmosphere's colour at a point on the limb: the sunrise's peach and
// white near the sun, rose, then lavender fading off on the far side.
static float3 airColour(float2 p, thread const Orbit &o) {
    float k = clamp(length(p - o.sun) / (o.aspect * 1.6), 0.0, 1.0);
    float3 c = mix(MOON, PEACH, smoothstep(0.0, 0.08, k));
    c = mix(c, ROSE, smoothstep(0.08, 0.35, k));
    c = mix(c, LAV, smoothstep(0.35, 0.7, k));
    return c * (1.0 - 0.65 * smoothstep(0.6, 1.0, k));
}

fragment float4 f_still(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    Orbit o = orbitFor(u.resolution, u.time);
    float2 p = (in.uv - 0.5) * float2(o.aspect, 1.0) * 2.0;
    float px = o.px;
    float d = length(p - o.C) - o.R;   // height above the limb
    float3 col;
    float clear = 0.0;
    float sunD = length((p - o.sun) * float2(0.55, 1.6));

    if (d > 0.0) {
        // space: darkest high up, a little indigo near the planet
        col = mix(INDIGO * 0.75, NIGHT, smoothstep(0.0, 1.2, d));
        // the galaxy: a faint dusty band across the dark
        float2 n = normalize(float2(0.8, 1.0));
        float across = dot(p - float2(-0.2, 0.55), n);
        float band = exp(-across * across * 7.0);
        float body = fbm(p * 2.4 + 11.0);
        float lanes = smoothstep(0.5, 0.72, fbm3(p * 5.0 + 3.0));
        col += mix(LAV, ROSE, body) * band * (0.3 + body) * (1.0 - 0.6 * lanes) * 0.11 * smoothstep(0.05, 0.4, d);
        // nebulae in the evening's colours
        float neb = fbm(p * 1.1 + float2(4.0, 1.0) + u.time * 0.002);
        float3 nebCol = mix(PLUM, mix(LAV, ROSE, fbm3(p * 2.0 + 2.0)), 0.6);
        col += nebCol * smoothstep(0.5, 0.85, neb) * 0.16 * smoothstep(0.1, 0.6, d);
        // the air glowing above the limb, brightest toward the sunrise
        float3 air = airColour(p, o);
        col += air * exp(-d * 9.0) * 0.22;
        col += air * exp(-d * 40.0) * 0.35;
        // the sun just behind it: a hot point, a glow, rays, a lens streak
        col += PEACH * exp(-sunD * 3.2) * 0.45;
        col += MOON * exp(-length(p - o.sun) * 30.0) * 0.9;
        float2 rv = p - o.sun;
        float ang = atan2(rv.x, rv.y);
        float rays = smoothstep(0.5, 0.9, vnoise(float2(ang * 10.0 + 3.0, 1.0)));
        col += PEACH * rays * exp(-length(rv) * 2.2) * 0.12;
        col += mix(PEACH, MOON, 0.4) * exp(-abs(p.y - o.sun.y) * 120.0) * exp(-abs(p.x - o.sun.x) * 1.4) * 0.35;
        // a crescent moon high on the right
        float cover;
        col = crescentMoon(p, float2(o.aspect * 0.62, 0.64), 0.06, px, col, cover);
        clear = smoothstep(0.02, 0.2, d) * (1.0 - cover) * (1.0 - clamp(exp(-sunD * 3.0) * 1.5, 0.0, 1.0));
        clear *= 1.0 - 0.6 * lanes * band;
    } else {
        // the night side: dark ground and cloud, foreshortened toward the limb
        float depth = -d;
        float w = depth / (depth + 0.12);
        float2 g = float2((p.x - o.C.x) * (1.2 + w * 2.0), w * 6.0);
        float cloud = smoothstep(0.45, 0.8, fbm(g * 1.7 + 3.0));
        float land = smoothstep(0.42, 0.58, fbm3(g * 0.9 + 17.0));
        col = mix(NIGHT * 0.9, PLUM * 0.16, land * 0.6);
        col = mix(col, mix(INDIGO, LAV, 0.18) * 0.55, cloud * 0.55);
        // the dawn reaching across from the sunrise: clouds catch it first
        float lit = exp(-length((p - o.sun) * float2(0.6, 2.2)) * 2.0);
        col += mix(ROSE, PEACH, lit) * lit * (0.25 + 0.75 * cloud) * 0.55;
        // the air seen edge-on, glowing just inside the limb
        col += airColour(p, o) * exp(-depth * 55.0) * 0.45;
        clear = 0.0;
    }
    // the limb itself: a hairline of lit air
    col += airColour(p, o) * exp(-abs(d) / (px * 1.6)) * 0.85;
    return float4(col, clear);
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]],
                       texture2d<float> still [[texture(0)]]) {
    Orbit o = orbitFor(u.resolution, u.time);
    float t = u.time;
    float px = o.px;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(o.aspect, 1.0) * 2.0;
    float4 c = stillAt(p, o.aspect, still);
    float3 col = c.rgb;
    float d = length(p - o.C) - o.R;

    if (d > 0.0) {
        float2 n = normalize(float2(0.8, 1.0));
        float across = dot(p - float2(-0.2, 0.55), n);
        float band = exp(-across * across * 7.0);
        col += stars(p, px, t, band) * c.a;
        col += meteor(p, t, o.aspect, px, 23.0, o.C.y + o.R) * smoothstep(0.0, 0.05, d);
        // a satellite crossing, glinting as it turns in the sun
        float lap = 70.0;
        float ph = fract(t / lap);
        float2 sat = float2(mix(-o.aspect - 0.1, o.aspect + 0.1, ph), 0.15 + 0.25 * sin(ph * 3.1416));
        float glint = 0.5 + 0.5 * pow(0.5 + 0.5 * sin(t * 2.1), 12.0);
        col += MOON * exp(-length(p - sat) / (px * 1.3)) * 0.7 * glint * c.a;
    } else {
        // city lights on the night side, twinkling, none in the dawn
        float depth = -d;
        float w = depth / (depth + 0.12);
        float2 g = float2((p.x - o.C.x) * (1.2 + w * 2.0), w * 6.0) * float2(26.0, 9.0);
        float2 cell = floor(g);
        float h = hash21(cell + 0.5);
        float town = smoothstep(0.45, 0.6, fbm3(cell * 0.08 + 5.0));
        if (h > 1.0 - 0.45 * town) {
            float2 off = float2(hash21(cell + 2.0), hash21(cell + 6.0)) - 0.5;
            float dl = length((fract(g) - 0.5 - off * 0.5) / float2(26.0, 9.0) * float2(1.0, 1.0));
            float tw = 0.65 + 0.35 * sin(t * (0.7 + h * 2.0) + h * 40.0);
            float dawn = exp(-length((p - o.sun) * float2(0.6, 2.2)) * 2.0);
            float lamp = exp(-dl / (px * 1.3)) + exp(-dl / (px * 4.0)) * 0.25;
            col += mix(GOLD, PEACH, h) * lamp * tw * (1.0 - dawn) * smoothstep(0.0, 0.03, depth) * 1.1;
        }
    }
    // the sunrise breathing
    col += PEACH * exp(-length(p - o.sun) * 14.0) * 0.12 * (0.5 + 0.5 * sin(t * 0.5));
    return float4(finish(col, uv, u.resolution), 1.0);
}
"#),
    ),
    (
        "dusk-nebula",
        concat!(dusk_space!(), r#"
// Dusk: Nebula — deep space in the evening's colours. A nebula of lavender
// and plum billowing across the screen, rose where it thickens and the
// peach of young stars burning at its heart, dark lanes of dust threading
// through it; around it a field of stars, a few bright ones with spikes of
// light. The stars twinkle, the heart breathes, and now and then a meteor
// crosses.

static float2 nebulaWarp(float2 p, float t) {
    return float2(fbm(p * 1.1 + float2(1.7, 9.2) + t * 0.002), fbm(p * 1.1 + float2(8.3, 2.8) - t * 0.002));
}

// The heart of the nebula, where its young stars are.
constant float2 HEART = float2(-0.35, 0.12);

fragment float4 f_still(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float aspect = u.resolution.x / max(u.resolution.y, 1.0);
    float2 p = (in.uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float px = 2.0 / max(u.resolution.y, 1.0);
    float t = u.time;

    // the dark: indigo toward the nebula, black at the edges
    float3 col = mix(NIGHT, INDIGO * 0.55, exp(-length((p - HEART) * float2(0.45, 0.8)) * 1.2));

    // the nebula: warped clouds, thicker toward its heart
    float2 q = nebulaWarp(p, t);
    float n = fbm(p * 1.3 + q * 1.8);
    float n2 = fbm(p * 2.6 + q * 2.4 + 4.0);
    float shape = exp(-length((p - HEART) * float2(0.38, 0.7)) * 0.9);
    float dens = clamp((n - 0.35) * 1.9 * (0.35 + shape), 0.0, 1.0);
    float3 cloud = mix(PLUM * 1.3, LAV, smoothstep(0.25, 0.85, n2));
    cloud = mix(cloud, ROSE, smoothstep(0.45, 0.9, dens) * 0.75);
    cloud = mix(cloud, PEACH, smoothstep(0.7, 1.0, dens) * shape * 0.8);
    col += cloud * dens * 0.85;
    // filaments: bright thin edges where the cloud folds
    float fil = 1.0 - abs(n2 * 2.0 - 1.0);
    col += mix(LAV, ROSE, n) * pow(fil, 10.0) * dens * 0.5;
    // the heart: young stars burning peach and white
    float heart = exp(-length((p - HEART) * float2(0.8, 1.3)) * 3.2);
    col += mix(PEACH, ROSE, 0.25) * heart * (0.35 + 0.8 * dens);
    col += MOON * exp(-length(p - HEART) * 22.0) * 0.35;
    // dust lanes winding through it
    float dust = smoothstep(0.52, 0.72, fbm(p * 2.2 + q * 1.2 + 11.0)) * smoothstep(0.05, 0.4, dens + shape * 0.3);
    col *= 1.0 - 0.7 * dust;

    // a few bright stars with spikes of light
    float spikes = 0.0;
    for (int i = 0; i < 7; i++) {
        float fi = float(i);
        float2 at = float2((hashS(float2(fi, 3.0)) * 2.0 - 1.0) * aspect * 0.95, hashS(float2(fi, 8.0)) * 1.8 - 0.9);
        float2 r = p - at;
        float size = 0.6 + hashS(float2(fi, 5.0));
        float core = exp(-length(r) / (px * 2.2 * size));
        float cross = exp(-abs(r.x) / (px * 0.9)) * exp(-abs(r.y) * 34.0 / size)
                    + exp(-abs(r.y) / (px * 0.9)) * exp(-abs(r.x) * 34.0 / size);
        float3 tint = fi < 2.0 ? mix(MOON, PEACH, 0.4) : (fi < 4.0 ? mix(MOON, LAV, 0.4) : MOON);
        col += tint * (core * 1.2 + cross * 0.35 + exp(-length(r) * 18.0 / size) * 0.08);
        spikes += core;
    }
    float clear = (1.0 - 0.85 * dust) * (1.0 - clamp(dens * 0.35, 0.0, 0.6)) * (1.0 - clamp(spikes, 0.0, 1.0));
    return float4(col, clear);
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]],
                       texture2d<float> still [[texture(0)]]) {
    float aspect = u.resolution.x / max(u.resolution.y, 1.0);
    float px = 2.0 / max(u.resolution.y, 1.0);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(aspect, 1.0) * 2.0;
    float4 c = stillAt(p, aspect, still);
    float3 col = c.rgb;
    // denser stars toward the nebula
    float band = exp(-length((p - HEART) * float2(0.4, 0.7)) * 1.2);
    col += stars(p, px, t, band) * c.a;
    col += meteor(p, t, aspect, px, 29.0, -2.0) * c.a;
    // the heart breathing
    col += PEACH * exp(-length((p - HEART) * float2(0.8, 1.3)) * 4.5) * 0.08 * (0.5 + 0.5 * sin(t * 0.4));
    return float4(finish(col, uv, u.resolution), 1.0);
}
"#),
    ),
    (
        "dusk-rings",
        concat!(dusk_space!(), r#"
// Dusk: Rings — a ringed giant hanging in the evening's sky. Its bands run
// plum, lavender and rose, lit from the upper left so a peach dawn lies along
// its lit edge and its night side fades into the dark; its rings sweep round
// it in bands of peach and lavender with gaps between, the near side across
// its face, the far side behind it, and its shadow falls across them. Two
// small moons, a faint nebula and the stars round it. The stars twinkle, the
// little moon creeps along its orbit, meteors now and then.

struct Giant {
    float aspect;
    float px;
    float2 at;    // its centre
    float R;      // its radius
    float tilt;   // the rings' tilt, radians
    float lean;   // how flattened the rings look: their tip toward us
};

static Giant giantFor(float2 res) {
    Giant g;
    g.aspect = res.x / max(res.y, 1.0);
    g.px = 2.0 / max(res.y, 1.0);
    g.at = float2(g.aspect * 0.22, 0.02);
    g.R = 0.5;
    g.tilt = -0.32;
    g.lean = 0.24;
    return g;
}

// p in the rings' plane: x along them, y across, both in planet radii.
static float2 ringSpace(float2 p, thread const Giant &g) {
    float2 r = (p - g.at) / g.R;
    float c = cos(-g.tilt), s = sin(-g.tilt);
    return float2(r.x * c - r.y * s, r.x * s + r.y * c);
}

// The rings at a point of their plane (radius in planet radii): their
// colour and how opaque they are there.
static float4 ringAt(float rr) {
    if (rr < 1.28 || rr > 2.35) return float4(0.0);
    float bands = 0.55 + 0.45 * sin(rr * 46.0) * sin(rr * 13.0 + 1.0);
    float gap = smoothstep(0.012, 0.0, abs(rr - 1.78)) + smoothstep(0.01, 0.0, abs(rr - 2.08)) * 0.8;
    float a = bands * (1.0 - gap) * smoothstep(1.28, 1.36, rr) * smoothstep(2.35, 2.2, rr);
    float3 c = mix(PEACH, LAV, smoothstep(1.4, 2.2, rr));
    c = mix(c, ROSE, 0.35 * sin(rr * 7.0) * sin(rr * 7.0));
    return float4(c, a * 0.75);
}

fragment float4 f_still(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    Giant g = giantFor(u.resolution);
    float2 p = (in.uv - 0.5) * float2(g.aspect, 1.0) * 2.0;
    float px = g.px;

    // the dark, and a faint nebula behind it all
    float3 col = mix(NIGHT, INDIGO * 0.5, exp(-length(p - g.at) * 0.9));
    float neb = fbm(p * 1.2 + 3.0);
    col += mix(PLUM, ROSE, fbm3(p * 2.0)) * smoothstep(0.55, 0.9, neb) * 0.12;
    float clear = 1.0;

    float2 rp = ringSpace(p, g);
    // the rings' plane, seen at a slant: rr is how far out from the planet
    float rr = length(float2(rp.x, rp.y / g.lean));
    float4 ring = ringAt(rr);
    float2 r = (p - g.at) / g.R;
    float onDisc = smoothstep(1.0 + px / g.R, 1.0 - px / g.R, length(r));
    bool near = rp.y < 0.0;     // the near half of the rings is below the middle
    float3 L = normalize(float3(-0.62, 0.5, 0.6));

    // the far half of the rings, behind the planet
    if (!near && ring.a > 0.0) {
        float lit = 0.55 + 0.45 * smoothstep(-1.0, 1.0, -rp.x);
        col = mix(col, ring.rgb * lit, ring.a * (1.0 - onDisc));
        clear *= 1.0 - ring.a * (1.0 - onDisc);
    }

    // the planet: bands under turbulence, lit from the upper left
    if (onDisc > 0.0) {
        float z = sqrt(max(1.0 - dot(r, r), 0.0));
        float3 nrm = float3(r, z);
        float diffuse = max(dot(nrm, L), 0.0);
        float lat = ringSpace(p, g).y;
        float turb = fbm(float2(rp.x * 2.0, lat * 6.0) + 5.0);
        float b = sin(lat * 14.0 + turb * 3.0) * 0.5 + 0.5;
        float3 bandCol = mix(PLUM * 1.2, LAV, b);
        bandCol = mix(bandCol, ROSE, smoothstep(0.6, 0.9, fbm3(float2(rp.x * 3.0, lat * 11.0))) * 0.5);
        float3 face = bandCol * (0.04 + 0.85 * diffuse);
        // the dawn along its lit edge, the night fading into the dark
        float rim = pow(1.0 - z, 3.0);
        face += PEACH * rim * smoothstep(0.0, 0.5, diffuse) * 0.6;
        face += LAV * rim * 0.12;
        // the rings' shadow, a dark band across it just above the rings
        float shadow = smoothstep(0.05, 0.0, abs(rp.y + 0.16 - rp.x * 0.05)) * smoothstep(0.2, 0.6, diffuse);
        face *= 1.0 - 0.55 * shadow;
        col = mix(col, face, onDisc);
        clear *= 1.0 - onDisc;
    }
    // a thin atmosphere round the disc
    float edge = abs(length(r) - 1.0);
    col += mix(LAV, PEACH, smoothstep(0.0, 1.0, dot(normalize(r + 1e-4), normalize(L.xy)))) * exp(-edge * g.R / (px * 3.0)) * 0.35;

    // the near half of the rings, over its face
    if (near && ring.a > 0.0) {
        float lit = 0.55 + 0.45 * smoothstep(-1.0, 1.0, -rp.x);
        // the planet's shadow falls across the rings behind its night side
        float shade = 1.0 - 0.7 * smoothstep(0.5, 1.0, rp.x) * step(abs(rp.y / g.lean), 1.1);
        col = mix(col, ring.rgb * lit * shade, ring.a);
        clear *= 1.0 - ring.a;
    }

    // a small moon to the left, lit the same way, and a smaller one far out
    for (int i = 0; i < 2; i++) {
        float2 mc = i == 0 ? float2(-g.aspect * 0.45, 0.42) : float2(-g.aspect * 0.08, -0.62);
        float mr = i == 0 ? 0.055 : 0.025;
        float2 mq = (p - mc) / mr;
        float md = length(mq);
        float disc = smoothstep(1.0 + px / mr, 1.0 - px / mr, md);
        if (disc > 0.0) {
            float mz = sqrt(max(1.0 - dot(mq, mq), 0.0));
            float dif = max(dot(float3(mq, mz), L), 0.0);
            float3 mcol = mix(INDIGO * 0.6, MOON * 0.9, dif) * (0.85 + 0.15 * fbm3(mq * 3.0 + float(i)));
            col = mix(col, mcol, disc);
            clear *= 1.0 - disc;
        }
        col += LAV * exp(-md * 0.9) * 0.02;
    }
    return float4(col, clear);
}

fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]],
                       texture2d<float> still [[texture(0)]]) {
    Giant g = giantFor(u.resolution);
    float t = u.time;
    float2 uv = in.uv;
    float2 p = (uv - 0.5) * float2(g.aspect, 1.0) * 2.0;
    float4 c = stillAt(p, g.aspect, still);
    float3 col = c.rgb;
    col += stars(p, g.px, t, 0.25) * c.a;
    col += meteor(p, t, g.aspect, g.px, 26.0, -2.0) * c.a;
    // a tiny moon creeping along its orbit in the rings' plane, hidden behind
    // the planet when it passes
    float ang = t * 0.05;
    float2 orb = float2(cos(ang) * 2.75, sin(ang) * 2.75 * g.lean);
    float cs = cos(g.tilt), sn = sin(g.tilt);
    float2 at = g.at + float2(orb.x * cs - orb.y * sn, orb.x * sn + orb.y * cs) * g.R;
    bool behind = sin(ang) > 0.0 && length((at - g.at) / g.R) < 1.0;
    if (!behind) {
        float d = length(p - at);
        col = mix(col, MOON * 0.85, smoothstep(g.px * 2.2, g.px * 1.2, d));
        col += LAV * exp(-d / (g.px * 4.0)) * 0.15;
    }
    return float4(finish(col, uv, u.resolution), 1.0);
}
"#),
    ),
];

/// Arcane's colour variants: the same astrolabe, recoloured. Each swaps the
/// shader's palette lines (its glow, its highlight, its sparks, its white and
/// its night) for its own.
const ARCANE_PALETTE: &[&str] = &[
    "float3 violet = float3(0.71, 0.42, 1.00);",
    "float3 rose   = float3(1.00, 0.48, 0.85);",
    "float3 spark  = float3(0.55, 0.95, 1.00);",
    "float3 white  = float3(1.00, 0.95, 1.00);",
    "mix(float3(0.016, 0.006, 0.034), float3(0.040, 0.016, 0.075),",
];

const ARCANE_VARIANTS: &[(&str, &[&str])] = &[
    // Bloodmoon: crimson spellfire on a wine-dark night, amber highlights,
    // lilac sparks.
    (
        "arcane-bloodmoon",
        &[
            "float3 violet = float3(1.00, 0.31, 0.43);",
            "float3 rose   = float3(1.00, 0.72, 0.42);",
            "float3 spark  = float3(0.73, 0.55, 1.00);",
            "float3 white  = float3(1.00, 0.95, 0.93);",
            "mix(float3(0.034, 0.005, 0.012), float3(0.078, 0.014, 0.030),",
        ],
    ),
    // Verdant: fey jade on a forest night, gold highlights, rose sparks.
    (
        "arcane-verdant",
        &[
            "float3 violet = float3(0.25, 0.88, 0.63);",
            "float3 rose   = float3(0.96, 0.78, 0.42);",
            "float3 spark  = float3(1.00, 0.62, 0.81);",
            "float3 white  = float3(0.95, 1.00, 0.96);",
            "mix(float3(0.005, 0.026, 0.018), float3(0.014, 0.062, 0.044),",
        ],
    ),
    // Moonsteel: steel-blue spellglow on a graphite night, sand highlights,
    // sage sparks. The quiet one: nothing pink or purple in it.
    (
        "arcane-moonsteel",
        &[
            "float3 violet = float3(0.44, 0.62, 0.85);",
            "float3 rose   = float3(0.85, 0.73, 0.55);",
            "float3 spark  = float3(0.61, 0.81, 0.62);",
            "float3 white  = float3(0.94, 0.96, 1.00);",
            "mix(float3(0.010, 0.013, 0.020), float3(0.030, 0.040, 0.058),",
        ],
    ),
];

/// Phosphor's colour variants: the same machine room on a differently
/// coloured tube. Each swaps its phosphor, the afterglow, the warning lamp and
/// the dark glass.
const PHOSPHOR_PALETTE: &[&str] = &[
    "float3 green = float3(0.22, 1.0, 0.48);",
    "float3 pale  = float3(0.78, 1.0, 0.85);",
    "float3 amber = float3(1.0, 0.69, 0.0);",
    "float3 col = float3(0.004, 0.025, 0.01);",
];

const PHOSPHOR_VARIANTS: &[(&str, &[&str])] = &[
    // Ultraviolet: a hot-pink phosphor and its blush of afterglow on a
    // violet-black tube, an ultraviolet lamp.
    (
        "phosphor-ultraviolet",
        &[
            "float3 green = float3(1.0, 0.31, 0.85);",
            "float3 pale  = float3(1.0, 0.82, 0.96);",
            "float3 amber = float3(0.63, 0.44, 1.0);",
            "float3 col = float3(0.022, 0.004, 0.02);",
        ],
    ),
];

/// Tempest's colour variants: the same storm under another sky. Each swaps the
/// charge, the flash, the bolt's tint, the plasma haze, the afterglow and the
/// two shades of the night.
const TEMPEST_PALETTE: &[&str] = &[
    "float3 volt   = float3(0.36, 0.66, 1.00);",
    "float3 flash  = float3(0.93, 0.95, 1.00);",
    "float3 bolt   = float3(1.00, 0.89, 0.36);",
    "float3 plasma = float3(0.66, 0.45, 1.00);",
    "float3 dusk   = float3(1.00, 0.45, 0.62);",
    "float3 night  = float3(0.014, 0.026, 0.090);",
    "float3 deep   = float3(0.055, 0.095, 0.300);",
];

const TEMPEST_VARIANTS: &[(&str, &[&str])] = &[
    // Supercell: a violet supercell, orchid haze, cyan bolts, a coral sunset.
    (
        "tempest-supercell",
        &[
            "float3 volt   = float3(0.70, 0.49, 1.00);",
            "float3 flash  = float3(0.96, 0.93, 1.00);",
            "float3 bolt   = float3(0.50, 0.94, 1.00);",
            "float3 plasma = float3(1.00, 0.44, 0.82);",
            "float3 dusk   = float3(1.00, 0.52, 0.42);",
            "float3 night  = float3(0.030, 0.012, 0.080);",
            "float3 deep   = float3(0.150, 0.050, 0.300);",
        ],
    ),
    // Firestorm: dry lightning over a wildfire, ember charge, ice-white bolts.
    (
        "tempest-firestorm",
        &[
            "float3 volt   = float3(1.00, 0.42, 0.24);",
            "float3 flash  = float3(1.00, 0.95, 0.90);",
            "float3 bolt   = float3(0.62, 0.87, 1.00);",
            "float3 plasma = float3(0.88, 0.48, 1.00);",
            "float3 dusk   = float3(1.00, 0.62, 0.20);",
            "float3 night  = float3(0.060, 0.018, 0.012);",
            "float3 deep   = float3(0.300, 0.080, 0.040);",
        ],
    ),
    // Aurora: a polar storm, aurora-green charge, pink bolts, a violet glow.
    (
        "tempest-aurora",
        &[
            "float3 volt   = float3(0.24, 0.96, 0.71);",
            "float3 flash  = float3(0.93, 1.00, 0.97);",
            "float3 bolt   = float3(1.00, 0.56, 0.85);",
            "float3 plasma = float3(0.50, 0.72, 1.00);",
            "float3 dusk   = float3(0.62, 0.45, 1.00);",
            "float3 night  = float3(0.008, 0.040, 0.040);",
            "float3 deep   = float3(0.020, 0.150, 0.150);",
        ],
    ),
];

/// Neon's colour variants: the same street under other signs. Each swaps two
/// of the signs' tubes (the gold stays), the deep tube, the night, the sky's
/// glow over the horizon and the smog.
const NEON_PALETTE: &[&str] = &[
    "constant float3 MAGENTA = float3(1.00, 0.18, 0.59);",
    "constant float3 CYAN    = float3(0.00, 0.94, 1.00);",
    "constant float3 VIOLET  = float3(0.56, 0.36, 1.00);",
    "constant float3 NIGHT   = float3(0.043, 0.016, 0.094);",
    "mix(float3(0.24, 0.06, 0.24), NIGHT,",
    "constant float3 SMOG    = float3(0.10, 0.03, 0.12);",
];

const NEON_VARIANTS: &[(&str, &[&str])] = &[
    // Violet: the signs in electric violet and orchid on a violet-black
    // night, the sunset's yellow kept.
    (
        "neon-violet",
        &[
            "constant float3 MAGENTA = float3(0.66, 0.23, 1.00);",
            "constant float3 CYAN    = float3(0.89, 0.47, 1.00);",
            "constant float3 VIOLET  = float3(0.42, 0.36, 1.00);",
            "constant float3 NIGHT   = float3(0.051, 0.012, 0.125);",
            "mix(float3(0.17, 0.05, 0.28), NIGHT,",
            "constant float3 SMOG    = float3(0.08, 0.03, 0.15);",
        ],
    ),
];

/// Each family of variants: the shader they're built from, the lines they
/// swap, and the variants.
const VARIANT_FAMILIES: [(&str, &[&str], &[(&str, &[&str])]); 4] = [
    ("arcane", ARCANE_PALETTE, ARCANE_VARIANTS),
    ("phosphor", PHOSPHOR_PALETTE, PHOSPHOR_VARIANTS),
    ("tempest", TEMPEST_PALETTE, TEMPEST_VARIANTS),
    ("neon", NEON_PALETTE, NEON_VARIANTS),
];

/// The variants' sources, built from their family's once and kept for the
/// life of the process.
/// Eclipse's other skies. Each is the `eclipse` shader with some of its
/// marked sections (`//~tag` … `//~/tag`) swapped for its own — its palette,
/// where its sun and moon stand, its sky, planet, sun and dust — while the
/// slates are left exactly as they are, so kshell's arithmetic for where each
/// slate is (and the menus pulled out of them) holds for all of them.
const ECLIPSE_VARIANTS: &[(&str, &[(&str, &str)])] = &[
    // Blood Moon: a lunar eclipse — the moon copper-red in the planet's shadow, a sliver of light on its limb, the galaxy blazing across a sky gone dark, the slates washed copper.
    (
        "eclipse-bloodmoon",
        &[
            ("palette", r#"    // Blood Moon: copper and crimson, a rose silver for the moonlight
    float3 gold   = float3(0.93, 0.47, 0.30);
    float3 ember  = float3(0.86, 0.20, 0.26);
    float3 silver = float3(0.93, 0.78, 0.80);
    float3 white  = float3(1.00, 0.93, 0.90);
"#),
            ("sun-place", r#"    // the moon, high on the right, deep in the planet's shadow
    float2 S = float2(aspect * 0.42, 0.24);
    float R = 0.13;
"#),
            ("moon-place", r#"    // the shadow's edge, just slipping off one limb
    float2 M = S + float2(-0.03 + 0.012 * sin(t * 0.05), 0.016);
"#),
            ("sky", r#"    // ---- the sky: darker than any night, the eclipse having put the moon
    // out — so the galaxy blazes across it and the stars come out thick
    float3 col = mix(float3(0.026, 0.014, 0.024), float3(0.008, 0.006, 0.014), smoothstep(-1.0, 1.0, p.y));
    col += ember * 0.07 * exp(-ds * 1.3);
    col += ember * 0.05 * smoothstep(0.1, -1.0, p.y);
    {
        // the galaxy: a band of dusty light, its dark lanes, its glowing core
        float2 n = normalize(float2(0.9, 1.0));
        float across = dot(p - float2(-0.3, 0.1), n);
        float band = exp(-across * across * 6.0);
        float body = vnoise(p * 2.2 + 5.0) * 0.6 + vnoise(p * 5.3 + 1.0) * 0.4;
        float lanes = smoothstep(0.55, 0.75, vnoise(p * 4.1 + float2(2.0, 9.0)) * 0.7 + vnoise(p * 9.0) * 0.3);
        float3 dusty = mix(float3(0.55, 0.42, 0.50), gold * 0.8, body);
        col += dusty * band * (0.25 + body) * (1.0 - 0.7 * lanes) * 0.16;
        col += gold * exp(-length((p - float2(-0.75, -0.25)) * float2(1.0, 1.6)) * 2.5) * band * 0.18;
        // stars, thick near the band
        for (int k = 0; k < 2; k++) {
            float sc = k == 0 ? 60.0 : 130.0;
            float2 g = p * sc + float(k) * 17.0;
            float2 id = floor(g);
            float h = hash21(id);
            float density = (k == 0 ? 0.03 : 0.04) + band * (k == 0 ? 0.04 : 0.12);
            if (h > 1.0 - density) {
                float2 c = id + 0.5 + (float2(hash21(id + 3.1), hash21(id + 7.7)) - 0.5) * 0.8;
                float tw = 0.6 + 0.4 * sin(t * (0.6 + h * 2.0) + h * 40.0);
                float3 tint = fract(h * 37.0) < 0.3 ? mix(white, gold, 0.5) : (fract(h * 53.0) < 0.3 ? silver : white);
                col += tint * exp(-length(g - c) * (k == 0 ? 3.2 : 4.5)) * (k == 0 ? 0.6 : 0.35) * tw * smoothstep(0.25, 0.8, ds);
            }
        }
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
    // the ring of copper light, faint in the sky itself
    col += gold * (exp(-pow((ds - front) / 0.006, 2.0)) * 0.1 + exp(-pow((ds - front) / 0.06, 2.0)) * 0.025)
           * fade * smoothstep(R, R * 1.6, ds);
"#),
            ("sun", r#"    // ---- the moon: copper-red in the planet's shadow, its seas dark on it,
    // a sliver of white light on the limb the shadow is leaving
    {
        float disc = smoothstep(px * 1.5, -px * 1.5, ds - R);
        float dm = length(p - M) - R * 1.08;
        float2 mp = sp / R;
        float maria = vnoise(mp * 3.0 + 4.0) * 0.6 + vnoise(mp * 7.0 + 1.0) * 0.4;
        float3 blood = mix(float3(0.42, 0.10, 0.08), float3(0.78, 0.30, 0.16), 0.5 + 0.5 * dot(mp, normalize(float2(0.6, -0.5))));
        blood *= 0.75 + 0.35 * smoothstep(0.35, 0.7, maria);
        // the umbra's edge: brighter, warmer toward the limb that's leaving it
        float rim = smoothstep(-0.03, 0.02, -dm);
        blood = mix(blood, gold * 1.1, (1.0 - rim) * 0.6);
        col = mix(col, blood, disc);
        // the sliver of direct moonlight
        float sliver = disc * smoothstep(-px * 1.5, px * 1.5, dm);
        col += mix(silver, white, 0.6) * sliver * 1.2;
        // the shadow's glow round it
        col += ember * 0.35 * exp(-max(ds - R, 0.0) * 7.0);
        col += gold * 0.12 * exp(-max(ds - R, 0.0) * 2.5);
        // Baily's beads — the last light breaking through the limb's hills
        if (beads > 0.01) {
            float2 mu = normalize(M - S);
            for (int i = 0; i < 8; i++) {
                float fi = float(i);
                float2 tip = i < 4 ? T1 : T2;
                float a0 = atan2(tip.y - S.y, tip.x - S.x);
                float2 tdir = tip - S;
                float side = sign(tdir.x * mu.y - tdir.y * mu.x);
                float a = a0 + side * (0.05 + fmod(fi, 4.0) * 0.07);
                float2 bp = S + float2(cos(a), sin(a)) * R * 1.005;
                col += white * exp(-length(p - bp) * 300.0) * beads * 1.2;
            }
        }
        // as the light breaks out: a star of moonlight on the edge
        if (flash > 0.01) {
            float2 dd = p - D;
            col += white * exp(-length(dd) * 50.0) * flash * 1.4;
            col += mix(white, silver, 0.4) * exp(-abs(dd.y) * 260.0) * exp(-abs(dd.x) * 2.2) * flash * 0.5;
            col += gold * exp(-length(dd) * 7.0) * flash * 0.25;
        }
    }
"#),
        ],
    ),
    // Ring of Fire: an annular eclipse — the moon too small to cover the sun, a blazing ring with flames licking off it, a burning dusk of smoke and rising embers, the slates washed flame orange.
    (
        "eclipse-annular",
        &[
            ("palette", r#"    // Ring of Fire: flame orange and red, a pale flame for the light
    float3 gold   = float3(1.00, 0.56, 0.22);
    float3 ember  = float3(1.00, 0.28, 0.16);
    float3 silver = float3(1.00, 0.84, 0.66);
    float3 white  = float3(1.00, 0.96, 0.86);
"#),
            ("sun-place", r#"    // the sun, a little higher and larger, low over the planet on the right
    float2 S = float2(aspect * 0.44, -0.18);
    float R = 0.16;
"#),
            ("moon-place", r#"    // the moon too small to cover it, nearly centred, drifting through
    float2 M = S + float2(-0.012 + 0.01 * sin(t * 0.05), 0.006);
"#),
            ("sky", r#"    // ---- the sky: a burning dusk — deep ember low down, a smoky violet
    // night above, the air shimmering in the heat of the ring
    float3 col = mix(float3(0.11, 0.035, 0.03), float3(0.022, 0.016, 0.04), smoothstep(-0.9, 0.9, p.y));
    col += ember * 0.16 * exp(-ds * 1.0);
    col += gold * 0.08 * smoothstep(0.2, -1.1, p.y);
    col += gold * 0.06 * flash * exp(-ds * 0.8);
    // smoke drifting across, lit from below by the ring
    {
        float n = vnoise(p * 1.3 + float2(t * 0.012, 0.0)) * 0.6 + vnoise(p * 3.1 - float2(0.0, t * 0.01)) * 0.4;
        float smoke = smoothstep(0.4, 0.85, n) * smoothstep(-0.6, 0.6, p.y);
        col += mix(float3(0.10, 0.05, 0.07), gold * 0.5, exp(-ds * 1.4)) * smoke * 0.18;
    }
    // a few stars high up, where the glow gives out
    {
        float2 g = p * 70.0;
        float2 id = floor(g);
        float h = hash21(id);
        if (h > 0.985) {
            float2 c = id + 0.5 + (float2(hash21(id + 3.1), hash21(id + 7.7)) - 0.5) * 0.7;
            float tw = 0.6 + 0.4 * sin(t * (0.6 + h * 2.0) + h * 40.0);
            col += silver * exp(-length(g - c) * 3.5) * 0.45 * tw * smoothstep(0.6, 1.5, ds) * smoothstep(0.0, 0.6, p.y);
        }
    }
    // embers rising on the heat
    {
        float2 g = float2(p.x * 7.0, p.y * 5.0 - t * 0.35);
        float2 id = floor(g);
        float h = hash21(id + 71.0);
        if (h > 0.93) {
            float2 c = id + 0.5 + (float2(hash21(id + 1.7), hash21(id + 4.1)) - 0.5) * 0.7;
            c.x += 0.25 * sin(t * 0.6 + h * 20.0);
            col += mix(ember, gold, h) * exp(-length(g - c) * 11.0) * 0.5 * smoothstep(0.4, -0.9, p.y);
        }
    }
    // shafts of light from the ring, slowly turning
    {
        float a = atan2(sp.y, sp.x);
        float rays = 0.5 + 0.5 * sin(a * 13.0 + t * 0.05) * sin(a * 19.0 - t * 0.04 + 1.3);
        col += gold * (0.1 + 0.06 * flash) * pow(rays, 3.0) * exp(-ds * 0.85) * smoothstep(R, R * 2.5, ds);
    }
    // the ring of firelight, faint in the sky itself
    col += gold * (exp(-pow((ds - front) / 0.006, 2.0)) * 0.12 + exp(-pow((ds - front) / 0.06, 2.0)) * 0.03)
           * fade * smoothstep(R, R * 1.6, ds);
"#),
            ("sun", r#"    // ---- the ring of fire: the moon too small to cover the sun, the
    // whole of its edge left burning round the black
    {
        float dm = length(p - M) - R * 0.86;
        float sun = smoothstep(px * 1.5, -px * 1.5, ds - R);
        float lit = sun * smoothstep(-px * 1.5, px * 1.5, dm);
        col += gold * 0.7 * exp(-max(ds - R, 0.0) * 8.0);
        col += ember * 0.35 * exp(-max(ds - R, 0.0) * 2.6);
        col = mix(col, float3(0.03, 0.012, 0.01), sun * (1.0 - lit));
        // the ring: white-hot where it's thinnest, flame orange round the rest
        float thin = clamp((R - length(M - S) - R * 0.86) / (R * 0.14), 0.0, 1.0);
        float3 fire = mix(white, gold, smoothstep(0.0, 0.03, dm));
        col += fire * lit * (1.4 + 0.4 * sin(atan2(sp.y, sp.x) * 9.0 + t * 0.6));
        // the black moon's faint rim against the fire
        col += ember * 0.4 * smoothstep(px * 2.0, 0.0, abs(dm)) * sun * (1.0 - lit);
        // flames licking off the ring
        if (ds > R && ds < R * 2.6) {
            float a = atan2(sp.y, sp.x);
            float fray = vnoise(float2(a * 12.0, ds * 9.0 - t * 0.35)) * 0.6 + vnoise(float2(a * 27.0, t * 0.12)) * 0.4;
            float reach = (ds - R) / (R * (0.4 + 1.2 * fray));
            col += mix(gold, ember, smoothstep(0.0, 0.7, reach)) * exp(-reach * 3.0) * smoothstep(0.35, 0.8, fray) * 0.4;
        }
        // Baily's beads where the moon comes nearest the edge
        if (beads > 0.01) {
            float2 mu = normalize(M - S);
            for (int i = 0; i < 6; i++) {
                float fi = float(i);
                float a = atan2(mu.y, mu.x) + (fi - 2.5) * 0.12;
                float2 bp = S + float2(cos(a), sin(a)) * R * 0.99;
                col += white * exp(-length(p - bp) * 300.0) * beads * 1.4;
            }
        }
        if (flash > 0.01) {
            float2 dd = p - D;
            col += white * exp(-length(dd) * 45.0) * flash * 1.6;
            col += mix(white, gold, 0.4) * exp(-abs(dd.y) * 260.0) * exp(-abs(dd.x) * 1.8) * flash * 0.7;
            col += gold * exp(-length(dd) * 6.0) * flash * 0.35;
        }
    }
"#),
        ],
    ),
    // Aurora: the eclipse over an ice world — aurora curtains rippling across the sky, mint with a violet fringe, ice crystals glittering down, the slates washed mint.
    (
        "eclipse-aurora",
        &[
            ("palette", r#"    // Aurora: the aurora's mint and its violet fringe, ice for the light
    float3 gold   = float3(0.50, 0.97, 0.78);
    float3 ember  = float3(0.72, 0.52, 1.00);
    float3 silver = float3(0.74, 0.90, 1.00);
    float3 white  = float3(0.93, 1.00, 0.98);
"#),
            ("sky", r#"    // ---- the sky: a polar night, deep teal low down, and the aurora hung
    // across it in curtains that ripple and breathe
    float3 col = mix(float3(0.016, 0.055, 0.07), float3(0.006, 0.014, 0.034), smoothstep(-1.0, 1.0, p.y));
    col += silver * 0.04 * exp(-ds * 1.1);
    // the curtains: three of them, folded, hanging from a bright lower hem
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float hem = -0.05 + fk * 0.22 + 0.12 * sin(p.x * (0.9 + fk * 0.3) + t * (0.05 + fk * 0.02) + fk * 2.0)
                  + 0.05 * sin(p.x * 3.1 - t * 0.09 + fk);
        float above = p.y - hem;
        if (above < -0.05 || above > 0.9) continue;
        float folds = vnoise(float2(p.x * (5.0 + fk * 2.5) + t * 0.12 + fk * 9.0, t * 0.05));
        folds = smoothstep(0.25, 0.85, folds);
        float rays = pow(vnoise(float2(p.x * 55.0 + fk * 13.0, t * 0.35)), 1.6) * 0.8 + 0.2;
        float body = exp(-max(above, 0.0) * (2.2 + fk * 0.8)) * smoothstep(-0.04, 0.015, above);
        float3 tint = mix(gold, ember, smoothstep(0.08, 0.55, above));
        col += tint * body * (0.15 + 0.85 * folds) * rays * (0.6 - fk * 0.14);
        col += mix(white, gold, 0.4) * exp(-abs(above) * 70.0) * folds * 0.16;
    }
    // stars through it
    {
        float2 g = p * 70.0;
        float2 id = floor(g);
        float h = hash21(id);
        if (h > 0.982) {
            float2 c = id + 0.5 + (float2(hash21(id + 3.1), hash21(id + 7.7)) - 0.5) * 0.7;
            float tw = 0.6 + 0.4 * sin(t * (0.6 + h * 2.0) + h * 40.0);
            col += silver * exp(-length(g - c) * 3.5) * 0.5 * tw * smoothstep(0.4, 1.2, ds);
        }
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
    // the ring of light rolling out, faint in the sky itself
    col += gold * (exp(-pow((ds - front) / 0.006, 2.0)) * 0.1 + exp(-pow((ds - front) / 0.06, 2.0)) * 0.025)
           * fade * smoothstep(R, R * 1.6, ds);
"#),
            ("planet", r#"    // ---- the planet: an ice world, its snow catching the aurora, a thin
    // icy blue air along its edge
    {
        float Rp = 5.5;
        float2 C = float2(-aspect * 0.1, -0.9 - Rp);
        float dp = length(p - C) - Rp;
        float ground = smoothstep(px * 1.5, -px * 1.5, dp);
        float snow = vnoise(float2(p.x * 6.0, dp * 30.0)) * 0.5 + vnoise(float2(p.x * 17.0, dp * 70.0)) * 0.5;
        float3 ice = mix(float3(0.02, 0.05, 0.07), float3(0.10, 0.18, 0.22), smoothstep(-0.25, 0.0, dp) * (0.6 + 0.4 * snow));
        // the aurora's light lying on the snow
        ice += gold * 0.08 * (0.5 + 0.5 * sin(p.x * 2.0 + t * 0.07)) * smoothstep(-0.3, 0.0, dp);
        col = mix(col, ice, ground);
        col += silver * exp(-max(dp, 0.0) * 22.0) * 0.12 * (1.0 - ground);
        col += white * exp(-abs(dp) * 500.0) * 0.35;
    }
"#),
            ("sun", r#"    // ---- the sun: a pale crescent, a moon sliding across it, its corona
    // tinted by the aurora's air
    {
        float dm = length(p - M) - R * 0.97;
        float sun = smoothstep(px * 1.5, -px * 1.5, ds - R);
        float lit = sun * smoothstep(-px * 1.5, px * 1.5, dm);
        float3 pale = float3(1.0, 0.96, 0.85);
        col += pale * 0.35 * exp(-max(ds - R, 0.0) * 9.0);
        col += gold * 0.2 * exp(-max(ds - R, 0.0) * 3.0);
        col = mix(col, float3(0.01, 0.03, 0.05), sun * (1.0 - lit));
        col += mix(pale, white, smoothstep(0.03, 0.0, dm)) * lit * 1.4;
        col += silver * 0.25 * smoothstep(px * 2.0, 0.0, abs(dm)) * sun * (1.0 - lit);
        if (ds > R && ds < R * 3.2) {
            float a = atan2(sp.y, sp.x);
            float fray = vnoise(float2(a * 9.0, ds * 6.0 - t * 0.15)) * 0.6 + vnoise(float2(a * 23.0, t * 0.05)) * 0.4;
            float reach = (ds - R) / (R * (0.6 + 1.6 * fray));
            col += mix(white, gold, smoothstep(0.0, 0.6, reach)) * exp(-reach * 3.0) * smoothstep(0.35, 0.8, fray) * 0.33;
        }
        if (beads > 0.01) {
            float2 mu = normalize(M - S);
            for (int i = 0; i < 8; i++) {
                float fi = float(i);
                float2 tip = i < 4 ? T1 : T2;
                float a0 = atan2(tip.y - S.y, tip.x - S.x);
                float2 tdir = tip - S;
                float side = sign(tdir.x * mu.y - tdir.y * mu.x);
                float a = a0 + side * (0.05 + fmod(fi, 4.0) * 0.07);
                float2 bp = S + float2(cos(a), sin(a)) * R * 1.005;
                col += white * exp(-length(p - bp) * 300.0) * beads * 1.5;
            }
        }
        if (flash > 0.01) {
            float2 dd = p - D;
            col += white * exp(-length(dd) * 45.0) * flash * 2.0;
            col += mix(white, gold, 0.4) * exp(-abs(dd.y) * 260.0) * exp(-abs(dd.x) * 1.8) * flash * 0.8;
            col += gold * exp(-length(dd) * 6.0) * flash * 0.3;
        }
    }
"#),
            ("dust", r#"    // ---- ice crystals glittering as they drift down
    {
        float2 g = float2(p.x * 9.0, p.y * 9.0 + t * 0.18);
        float2 id = floor(g);
        float h = hash21(id + 31.0);
        if (h > 0.9) {
            float2 c = id + 0.5 + (float2(hash21(id + 1.3), hash21(id + 2.9)) - 0.5) * 0.7;
            c.x += 0.2 * sin(t * 0.3 + h * 30.0);
            float tw = pow(0.5 + 0.5 * sin(t * 2.3 + h * 50.0), 4.0);
            col += mix(silver, gold, h) * exp(-length(g - c) * 14.0) * 0.4 * tw;
        }
    }
"#),
        ],
    ),
    // Binary: two suns — the gold one eclipsed, a blue-white companion high on the left throwing its own shafts and cold light, the planet's air lit gold on one side and blue on the other.
    (
        "eclipse-binary",
        &[
            ("palette", r#"    // Binary: a warm gold sun eclipsed, a blue-white companion beyond it
    float3 gold   = float3(1.00, 0.78, 0.42);
    float3 ember  = float3(1.00, 0.50, 0.40);
    float3 silver = float3(0.58, 0.77, 1.00);
    float3 white  = float3(0.96, 0.98, 1.00);
"#),
            ("sky", r#"    // ---- the sky: two suns. The gold one low on the right is eclipsed; its
    // blue-white companion stands high on the left, throwing a cold light
    // and its own shafts across the sky, so the night is gold on one side
    // and blue on the other
    float2 B = float2(-aspect * 0.55, 0.5);
    float db = length(p - B);
    float3 col = mix(float3(0.026, 0.032, 0.066), float3(0.008, 0.012, 0.032), smoothstep(-1.0, 1.0, p.y));
    col += ember * 0.10 * exp(-ds * 1.1);
    col += silver * 0.12 * exp(-db * 1.0);
    col += gold * 0.05 * smoothstep(0.2, -1.1, p.y);
    col += gold * 0.06 * flash * exp(-ds * 0.8);
    // the companion: a hot white core, a blue glow, slow spikes of light
    {
        float2 bp = p - B;
        col += white * exp(-db * 60.0) * 1.4;
        col += silver * exp(-db * 9.0) * 0.45;
        col += silver * exp(-db * 2.4) * 0.1;
        float spikes = exp(-abs(bp.y) * 220.0) * exp(-abs(bp.x) * 2.5) + exp(-abs(bp.x) * 220.0) * exp(-abs(bp.y) * 2.5);
        col += mix(white, silver, 0.5) * spikes * 0.4;
        float a = atan2(bp.y, bp.x);
        float rays = 0.5 + 0.5 * sin(a * 9.0 - t * 0.04) * sin(a * 14.0 + t * 0.03 + 2.0);
        col += silver * 0.08 * pow(rays, 3.0) * exp(-db * 1.2) * smoothstep(0.03, 0.2, db);
        // a corona of its own, breathing
        float cor = vnoise(float2(a * 7.0, db * 10.0 - t * 0.2));
        col += silver * exp(-(db - 0.04) * 25.0) * smoothstep(0.03, 0.05, db) * (0.2 + 0.25 * cor) * (0.85 + 0.15 * sin(t * 0.5));
    }
    // faint stars, away from both suns
    {
        float2 g = p * 70.0;
        float2 id = floor(g);
        float h = hash21(id);
        if (h > 0.985) {
            float2 c = id + 0.5 + (float2(hash21(id + 3.1), hash21(id + 7.7)) - 0.5) * 0.7;
            float tw = 0.6 + 0.4 * sin(t * (0.6 + h * 2.0) + h * 40.0);
            col += mix(silver, white, h) * exp(-length(g - c) * 3.5) * 0.5 * tw * smoothstep(0.4, 1.2, ds) * smoothstep(0.2, 0.8, db);
        }
    }
    // a nebula between them, gold toward one and blue toward the other
    {
        float n = vnoise(p * 1.6 + float2(t * 0.01, 0.0)) * 0.6 + vnoise(p * 3.7 - float2(0.0, t * 0.008)) * 0.4;
        float veil = smoothstep(0.45, 0.85, n) * smoothstep(-0.3, 0.8, p.y);
        float side = smoothstep(-0.6, 0.6, (ds - db) * 0.8);
        col += mix(ember * 0.5, silver * 0.4, side) * veil * 0.11;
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
    // shafts from the eclipsed sun, slowly turning
    {
        float a = atan2(sp.y, sp.x);
        float rays = 0.5 + 0.5 * sin(a * 11.0 + t * 0.05) * sin(a * 17.0 - t * 0.04 + 1.3);
        col += gold * (0.07 + 0.05 * flash) * pow(rays, 3.0) * exp(-ds * 0.9) * smoothstep(R, R * 2.5, ds);
    }
    // the ring of sunlight, faint in the sky itself
    col += gold * (exp(-pow((ds - front) / 0.006, 2.0)) * 0.1 + exp(-pow((ds - front) / 0.06, 2.0)) * 0.025)
           * fade * smoothstep(R, R * 1.6, ds);
"#),
            ("planet", r#"    // ---- the planet: its air lit gold under one sun and blue under the
    // other, cities on the night between
    {
        float Rp = 5.5;
        float2 C = float2(-aspect * 0.1, -0.9 - Rp);
        float dp = length(p - C) - Rp;
        float lit = exp(-length(p - float2(S.x, -0.88)) * 1.1);
        float coldLit = exp(-length(p - float2(B.x, -0.8)) * 1.0);
        float ground = smoothstep(px * 1.5, -px * 1.5, dp);
        float3 night = mix(float3(0.008, 0.010, 0.022), float3(0.030, 0.026, 0.035), lit * smoothstep(-0.25, 0.0, dp));
        night += silver * 0.03 * coldLit * smoothstep(-0.25, 0.0, dp);
        col = mix(col, night, ground);
        col += mix(ember, gold, 0.5) * exp(-max(dp, 0.0) * 22.0) * (0.03 + 0.45 * lit) * (1.0 - ground);
        col += silver * exp(-max(dp, 0.0) * 18.0) * 0.35 * coldLit * (1.0 - ground);
        col += white * exp(-abs(dp) * 500.0) * (0.05 + 0.7 * lit + 0.5 * coldLit);
        col += gold * exp(-abs(dp) * 60.0) * (0.25 * lit + 0.2 * beads * lit) * (1.0 - ground);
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
"#),
        ],
    ),
];

fn eclipse_variant_source(name: &str) -> Option<&'static str> {
    static BUILT: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    let built = BUILT.get_or_init(|| {
        let base = BUILTINS.iter().find(|(n, _)| *n == "eclipse").map(|(_, s)| *s).unwrap_or("");
        ECLIPSE_VARIANTS
            .iter()
            .map(|(n, sections)| {
                let mut src = base.to_string();
                for (tag, body) in sections.iter() {
                    let (open, close) = (format!("//~{tag}\n"), format!("//~/{tag}\n"));
                    if let (Some(i), Some(j)) = (src.find(&open), src.find(&close)) {
                        src = format!("{}{}{}", &src[..i + open.len()], body, &src[j..]);
                    }
                }
                (*n, &*Box::leak(src.into_boxed_str()))
            })
            .collect()
    });
    built.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

fn variant_source(name: &str) -> Option<&'static str> {
    static BUILT: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    let built = BUILT.get_or_init(|| {
        VARIANT_FAMILIES
            .iter()
            .flat_map(|(family, palette, variants)| {
                let base = BUILTINS.iter().find(|(n, _)| n == family).map(|(_, s)| *s).unwrap_or("");
                variants.iter().map(move |(n, lines)| {
                    let mut src = base.to_string();
                    for (from, to) in palette.iter().zip(lines.iter()) {
                        src = src.replace(from, to);
                    }
                    (*n, &*Box::leak(src.into_boxed_str()))
                })
            })
            .collect()
    });
    built.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

pub fn builtin_source(name: &str) -> Option<&'static str> {
    // Solar Slate became Eclipse's wallpaper, and kept its own name too.
    let name = if name == "solar-slate" { "eclipse" } else { name };
    BUILTINS.iter().find(|(n, _)| *n == name).map(|(_, s)| *s).or_else(|| variant_source(name))
        .or_else(|| eclipse_variant_source(name))
}

/// How often a built-in is drawn, when it asks for something other than the
/// usual 30 frames a second. The near-still ones ask for fewer: each frame
/// a wallpaper draws makes the window server composite the whole desktop
/// again, re-blurring every translucent window over it, so a picture that
/// hardly moves shouldn't be redrawn at full rate. `LWP_SHADER_FPS` still
/// overrides it.
pub fn builtin_fps(name: &str) -> Option<f64> {
    match name {
        // the stars twinkle, the water stirs, fireflies drift: 20 is plenty
        "dusk" | "dusk-orbit" | "dusk-rings" => Some(20.0),
        "dusk-nebula" => Some(15.0),
        // totality, close up: the corona turns slowly (20, not 24: a rate
        // that divides the display's, or frames alternate two and three
        // refreshes)
        "eclipse-corona" => Some(20.0),
        // all but still
        "solitude" | "paper" | "moss" => Some(15.0),
        _ => None,
    }
}

pub fn builtin_names() -> Vec<&'static str> {
    BUILTINS
        .iter()
        .map(|(n, _)| *n)
        .chain(VARIANT_FAMILIES.iter().flat_map(|(_, _, variants)| variants.iter().map(|(n, _)| *n)))
        .chain(ECLIPSE_VARIANTS.iter().map(|(n, _)| *n))
        .collect()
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

        let still = match library.newFunctionWithName(&NSString::from_str("f_still")) {
            Some(sfn) => {
                let desc = MTLRenderPipelineDescriptor::new();
                desc.setVertexFunction(Some(&vfn));
                desc.setFragmentFunction(Some(&sfn));
                desc.colorAttachments().objectAtIndexedSubscript(0).setPixelFormat(STILL_FORMAT);
                Some(
                    device
                        .newRenderPipelineStateWithDescriptor_error(&desc)
                        .map_err(|e| format!("still pipeline build failed:\n{}", e.localizedDescription()))?,
                )
            }
            None => None,
        };

        Ok(Gpu {
            device,
            queue,
            pipeline,
            still,
        })
    }
}

/// A texture for a shader's still pass, `size` pixels; `None` when the
/// shader has none.
unsafe fn still_texture(gpu: &Gpu, size: [f64; 2]) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    gpu.still.as_ref()?;
    let desc = objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
        STILL_FORMAT,
        size[0].max(1.0) as usize,
        size[1].max(1.0) as usize,
        false,
    );
    desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
    desc.setStorageMode(MTLStorageMode::Private);
    gpu.device.newTextureWithDescriptor(&desc)
}

/// Draw one frame into `texture`. With a still texture, `f_main` reads it as
/// `texture(0)`; `redraw_still` draws the still pass into it first, in the
/// same command buffer.
unsafe fn encode_frame(
    gpu: &Gpu,
    texture: &ProtocolObject<dyn MTLTexture>,
    uniforms: &Uniforms,
    still: Option<&ProtocolObject<dyn MTLTexture>>,
    redraw_still: bool,
) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>, String> {
    let cb = gpu.queue.commandBuffer().ok_or("no command buffer")?;
    if let (Some(still), Some(pipeline), true) = (still, gpu.still.as_ref(), redraw_still) {
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        let a0 = pass.colorAttachments().objectAtIndexedSubscript(0);
        a0.setTexture(Some(still));
        a0.setLoadAction(MTLLoadAction::DontCare);
        a0.setStoreAction(MTLStoreAction::Store);
        let enc = cb.renderCommandEncoderWithDescriptor(&pass).ok_or("no render encoder")?;
        enc.setRenderPipelineState(pipeline);
        enc.setFragmentBytes_length_atIndex(
            std::ptr::NonNull::new_unchecked(uniforms as *const Uniforms as *mut c_void),
            std::mem::size_of::<Uniforms>(),
            0,
        );
        enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        enc.endEncoding();
    }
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

    let enc = cb
        .renderCommandEncoderWithDescriptor(&pass)
        .ok_or("no render encoder")?;
    enc.setRenderPipelineState(&gpu.pipeline);
    enc.setFragmentBytes_length_atIndex(
        std::ptr::NonNull::new_unchecked(uniforms as *const Uniforms as *mut c_void),
        std::mem::size_of::<Uniforms>(),
        0,
    );
    if let Some(still) = still {
        enc.setFragmentTexture_atIndex(Some(still), 0);
    }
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
        let still = still_texture(&gpu, [width as f64, height as f64]);
        let (mut total, mut worst) = (0.0f64, 0.0f64);
        // one frame first, to warm the pipeline up (and draw the still pass,
        // which the wallpaper only redraws every few seconds)
        for i in 0..=frames {
            let uniforms = Uniforms::new([width as f32, height as f32], 5.0 + i as f32 / 30.0, i as f32,
                                         [width as f32 * 0.5, height as f32 * 0.5]);
            let cb = encode_frame(&gpu, &texture, &uniforms, still.as_deref(), i == 0)?;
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

        let mut uniforms = Uniforms::new([width as f32, height as f32], time, 1.0,
                                         [mouse[0] * width as f32, mouse[1] * height as f32]);
        // LWP_PULL="<layer> <cell x> <cell y> <hide at> <show at> [<w> <h>]"
        // renders the frame with that request in force, as a running
        // wallpaper would
        if let Some(v) = std::env::var("LWP_PULL").ok().and_then(|spec| Pull::parse(&spec)) {
            uniforms.pull_layer = v[0];
            uniforms.pull_cell = [v[1], v[2]];
            uniforms.pull_hide = v[3];
            uniforms.pull_show = v[4];
            uniforms.pull_size = [v[5], v[6]];
        }
        // LWP_SPECTRUM="<32 bands>" renders the frame with that music playing
        if let Ok(spec) = std::env::var("LWP_SPECTRUM") {
            for (k, v) in spec.split_whitespace().filter_map(|w| w.parse::<f32>().ok()).take(32).enumerate() {
                uniforms.spectrum[k] = v.clamp(0.0, 1.0);
            }
        }
        let still = still_texture(&gpu, [width as f64, height as f64]);
        let cb = encode_frame(&gpu, &texture, &uniforms, still.as_deref(), true)?;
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
    /// Raised over the windows for another program (`Cover`): the picture
    /// holds still until it comes down, so the GPU is free for whatever is
    /// animating over it — kshell sliding windows through a workspace switch.
    held: Arc<AtomicBool>,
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
        held: Arc::new(AtomicBool::new(false)),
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

/// What a render thread needs to know about its display.
struct Display {
    /// Its `CGDirectDisplayID`, for its refreshes.
    id: u32,
    /// Its place among the displays, for naming its pace log.
    index: usize,
}

fn spawn_renderer(gpu: Arc<Gpu>, layer: LayerRef, size: [f64; 2], map: PointerMap, start: Instant,
                  start_host: f64, held: Arc<AtomicBool>, default_fps: f64, display: Display) {
    thread::spawn(move || {
        let layer = layer.get();
        let still = unsafe { still_texture(&gpu, size) };
        let mut still_at: Option<Instant> = None;
        let mut pull = Pull::new();
        let mut frame: u32 = 0;
        let res = [size[0] as f32, size[1] as f32];
        // A wallpaper needs no more than 30 frames a second; drawing at the
        // display's 120 just burns GPU time the windows on top of it want.
        let fps = std::env::var("LWP_SHADER_FPS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|v| v.clamp(5.0, 120.0))
            .unwrap_or(default_fps);
        let period = 1.0 / fps;
        // In step with the display (see vsync.rs), unless that can't be had
        // or LWP_PACING=sleep asks for the old timer.
        let mut vsync = match std::env::var("LWP_PACING").as_deref() {
            Ok("sleep") => None,
            _ => crate::vsync::Vsync::new(display.id),
        };
        let mode = if vsync.is_some() { "vsync" } else { "sleep" };
        let mut pace = crate::vsync::PaceLog::new(display.index);
        // frames in a row the window server never showed
        let unshown = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut last_probe: Option<Instant> = None;
        let mut last_out: Option<f64> = None;
        let mut next = Instant::now();
        // The pointer the shader sees eases after the real one, so a flick of
        // the mouse sweeps the colours instead of jumping them.
        let mut mouse = pointer().map(|at| map.locate(at)).unwrap_or([res[0] * 0.5, res[1] * 0.5]);

        while !SHOULD_QUIT.load(Ordering::SeqCst) {
            // When this frame will be on screen: the refresh it is presented
            // at, or (on the timer) as soon as it's drawn.
            let at = match vsync.as_mut() {
                Some(v) => {
                    let Some(tick) = v.wait(std::time::Duration::from_millis(250)) else { continue };
                    if !crate::vsync::due(last_out, tick.output, period, tick.refresh) {
                        continue;
                    }
                    // a refresh that has already gone by (the thread was
                    // late): wait for the next instead of drawing a frame
                    // that would land a refresh after its time
                    if tick.output < crate::vsync::host_now() + 0.002 {
                        continue;
                    }
                    if let Some(p) = pace.as_mut() {
                        p.set_refresh(tick.refresh);
                    }
                    last_out = Some(tick.output);
                    // Aimed two refreshes past the one the link announces: from
                    // here to the glass is ~40 ms (the GPU, then the window
                    // server's composite), more while the window server is
                    // busy. Aimed at the announced one a fifth of the frames
                    // missed it and showed a refresh late, the next one a
                    // refresh early — the stutter this is for; one past it
                    // still lost a few in a hundred under load. Two past, all
                    // land (LWP_PACE: 150 of 150 gaps exactly two refreshes at
                    // 30 fps on 60 Hz, run after run, against a third of them
                    // off on the old timer). A wallpaper can spare the 33 ms.
                    Some((tick.output + 2.0 * tick.refresh, tick.refresh))
                }
                None => {
                    let now = Instant::now();
                    if now < next {
                        thread::sleep(next - now);
                    }
                    next = (next + std::time::Duration::from_secs_f64(period)).max(Instant::now());
                    None
                }
            };
            if let Some(p) = pace.as_mut() {
                p.maybe_report(mode);
            }
            // raised for a moment over the windows: keep the last frame
            if held.load(Ordering::SeqCst) {
                continue;
            }
            // Nobody is seeing the frames — the screen locked, the display
            // asleep, something opaque over all of it: the window server has
            // let the last second's go by without showing one. Look in twice
            // a second instead of drawing all of them; the first one shown
            // brings the rest back. (The clock runs on regardless, so the
            // picture comes back where it would have been. AppKit's occlusion
            // state can't say this: for a window at the desktop's level it
            // never reads visible.)
            if unshown.load(Ordering::Relaxed) >= fps as u32 {
                if last_probe.is_some_and(|p: Instant| p.elapsed().as_secs_f64() < 0.5) {
                    continue;
                }
                last_probe = Some(Instant::now());
            }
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
                // The shader's clock reads the moment the frame is seen, so
                // its motion advances by exactly a frame each frame.
                // (A drawable presented at a refresh reaches the glass on
                // the one after: the window server composites it then.)
                let time = match at {
                    Some((at, refresh)) => (at + refresh - start_host) as f32,
                    None => start.elapsed().as_secs_f32(),
                };
                let mut uniforms = Uniforms::new(res, time, frame as f32, mouse);
                let [layer_no, cx, cy, hide, show, w, h] =
                    pull.for_display([map.frame.origin.x, map.frame.origin.y]);
                uniforms.pull_layer = layer_no;
                uniforms.pull_cell = [cx, cy];
                uniforms.pull_hide = hide;
                uniforms.pull_show = show;
                uniforms.pull_size = [w, h];
                uniforms.spectrum = read_spectrum();
                let redraw = still.is_some()
                    && still_at.is_none_or(|at| at.elapsed().as_secs_f64() >= STILL_PERIOD);
                if redraw {
                    still_at = Some(Instant::now());
                }
                {
                    let sink = pace.as_ref().map(|p| p.sink());
                    let unshown = unshown.clone();
                    let drawn = crate::vsync::host_now();
                    let aim = at.map(|a| a.0).unwrap_or(0.0);
                    let block = block2::RcBlock::new(move |d: std::ptr::NonNull<ProtocolObject<dyn MTLDrawable>>| {
                        let t: f64 = msg_send![d.as_ref(), presentedTime];
                        if t > 0.0 {
                            unshown.store(0, Ordering::Relaxed);
                        } else {
                            unshown.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(sink) = &sink {
                            if let Ok(mut v) = sink.lock() {
                                v.push([drawn, aim, t]);
                            }
                        }
                    });
                    let _: () = msg_send![&*drawable, addPresentedHandler: &*block];
                }
                match encode_frame(&gpu, &texture, &uniforms, still.as_deref(), redraw) {
                    Ok(cb) => {
                        match at {
                            Some((at, _)) => {
                                let _: () = msg_send![&*cb, presentDrawable: &*drawable, atTime: at];
                            }
                            None => {
                                let _: () = msg_send![&*cb, presentDrawable: &*drawable];
                            }
                        }
                        cb.commit();
                    }
                    Err(_) => break,
                }
            }
            frame = frame.wrapping_add(1);
        }
    });
}

/// A screen's `CGDirectDisplayID`.
unsafe fn display_id(screen: &NSScreen) -> u32 {
    let desc: Retained<objc2::runtime::AnyObject> = msg_send![screen, deviceDescription];
    let key = NSString::from_str("NSScreenNumber");
    let number: Option<Retained<objc2::runtime::AnyObject>> = msg_send![&*desc, objectForKey: &*key];
    match number {
        Some(n) => msg_send![&*n, unsignedIntValue],
        None => 0,
    }
}

pub fn run(source: &str, name: &str, _hide_icons: bool) -> Result<(), String> {
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = sigterm_handler as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut());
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

    // One clock for every display, published so others can follow it.
    let start = Instant::now();
    let epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let _ = std::fs::create_dir_all("/tmp/lwp");
    let _ = std::fs::remove_file(PULL_FILE);
    let _ = std::fs::remove_file(COVER_FILE);
    // `cover`: this wallpaper answers cover requests; `fps=N`: how often it
    // draws (a program covering the desktop with a still of it for a moment
    // can tell whether anyone would see it stop).
    let fps = std::env::var("LWP_SHADER_FPS").ok().and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| builtin_fps(name).unwrap_or(30.0));
    let _ = std::fs::write(CLOCK_FILE, format!("{epoch:.4} {name} {} cover fps={fps:.0}\n", std::process::id()));

    // The first screen is the main display, whose top edge Core Graphics
    // measures from.
    let main_height = screens.iter().next().map(|s| s.frame().size.height).unwrap_or(0.0);
    let start_host = crate::vsync::host_now();
    let ids: Vec<u32> = screens.iter().map(|s| unsafe { display_id(&s) }).collect();
    for (index, w) in windows.iter().enumerate() {
        let map = PointerMap {
            frame: w.frame,
            main_height,
            scale: [w.size[0] / w.frame.size.width, w.size[1] / w.frame.size.height],
        };
        spawn_renderer(gpu.clone(), LayerRef(w.layer.0.clone()), w.size, map, start, start_host, w.held.clone(),
                       builtin_fps(name).unwrap_or(30.0), Display { id: ids.get(index).copied().unwrap_or(0), index });
    }

    let mut cover = Cover::new(windows.len());
    let displays: Vec<_> = screens.iter().map(|s| s.frame()).collect();
    let mut displays_checked = Instant::now();
    let run_loop = NSRunLoop::currentRunLoop();
    // A cover request is waited on (kshell holds a workspace switch until
    // it's carried out), so it must be seen at once — but looking for one
    // every 4 ms kept the process waking 250 times a second for something
    // that comes a few times a minute. The kernel says when the folder the
    // requests are renamed into changes instead, and the run loop wakes for
    // that; otherwise it turns over ten times a second for the rest.
    let watch = unsafe { watch_folder("/tmp/lwp") };
    let turn = if watch.is_some() { 0.1 } else { 0.004 };
    let mode = unsafe { objc2_foundation::NSDefaultRunLoopMode };
    while !SHOULD_QUIT.load(Ordering::SeqCst) {
        let limit = NSDate::dateWithTimeIntervalSinceNow(turn);
        // returns once something has been handled (the folder changing
        // among them), or at the limit
        let started = Instant::now();
        let ran = run_loop.runMode_beforeDate(mode, &limit);
        if !ran && started.elapsed().as_secs_f64() < turn * 0.5 {
            // nothing to wait on at all: don't spin
            thread::sleep(std::time::Duration::from_secs_f64(turn));
        }
        unsafe { cover.poll(mtm, &windows) };
        if displays_checked.elapsed() >= std::time::Duration::from_secs(1) {
            displays_checked = Instant::now();
            let now: Vec<_> = NSScreen::screens(mtm).iter().map(|s| s.frame()).collect();
            if now != displays {
                restart_for_new_displays();
            }
        }
    }
    record_stop();

    for w in windows.drain(..) {
        unsafe {
            w.window.setReleasedWhenClosed(false);
            w.window.orderOut(None);
            w.window.close();
        }
    }
    Ok(())
}

#[link(name = "System")]
extern "C" {
    static _dispatch_source_type_vnode: c_void;
    static _dispatch_main_q: c_void;
    fn dispatch_source_create(kind: *const c_void, handle: usize, mask: usize, queue: *const c_void) -> *mut c_void;
    fn dispatch_source_set_event_handler(source: *mut c_void, handler: *const c_void);
    fn dispatch_resume(object: *mut c_void);
}

/// A folder watched for entries coming and going, waking the main run loop
/// each time. Kept for as long as the wallpaper runs.
struct FolderWatch {
    _source: *mut c_void,
    _handler: block2::RcBlock<dyn Fn()>,
}

/// Wake the main run loop whenever an entry in `folder` is added, removed or
/// renamed over — how kshell puts a cover request in place.
unsafe fn watch_folder(folder: &str) -> Option<FolderWatch> {
    let path = std::ffi::CString::new(folder).ok()?;
    let fd = libc::open(path.as_ptr(), libc::O_EVTONLY);
    if fd < 0 {
        return None;
    }
    const DISPATCH_VNODE_WRITE: usize = 0x2;
    let source = dispatch_source_create(
        &_dispatch_source_type_vnode as *const c_void,
        fd as usize,
        DISPATCH_VNODE_WRITE,
        &_dispatch_main_q as *const c_void,
    );
    if source.is_null() {
        libc::close(fd);
        return None;
    }
    // the handler only has to run: its running is what wakes the loop
    let handler = block2::RcBlock::new(|| {});
    dispatch_source_set_event_handler(source, &*handler as *const block2::DynBlock<dyn Fn()> as *const c_void);
    dispatch_resume(source);
    Some(FolderWatch { _source: source, _handler: handler })
}

/// The displays changed — one plugged in or out, or rearranged: start again
/// in place (same process, same arguments), with a window per display as they
/// are now. macOS moves the window of a display that has gone onto another
/// one, where it stayed: a second wallpaper on that display, answering cover
/// requests by the old display's position — so kshell's workspace switches
/// lifted the wallpaper over the windows and couldn't put it back.
fn restart_for_new_displays() -> ! {
    use std::os::unix::process::CommandExt;
    let exe = std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from("lwp"));
    let err = std::process::Command::new(exe).args(std::env::args().skip(1)).exec();
    eprintln!("lwp: restarting for the new displays failed: {err}");
    std::process::exit(1);
}

extern "C" fn sigterm_handler(_: i32, info: *mut libc::siginfo_t, _: *mut c_void) {
    let sender = if info.is_null() { 0 } else { unsafe { (*info).si_pid } };
    STOPPED_BY.store(sender, Ordering::SeqCst);
    SHOULD_QUIT.store(true, Ordering::SeqCst);
}

/// Who sent the SIGTERM that is stopping the wallpaper.
static STOPPED_BY: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Where each stop is recorded, with what sent it: a wallpaper that keeps
/// disappearing can be traced to whatever is stopping it.
pub const EXITS_FILE: &str = "/tmp/lwp/exits.log";

fn record_stop() {
    let sender = STOPPED_BY.load(Ordering::SeqCst);
    let who = std::process::Command::new("ps")
        .args(["-o", "command=", "-p", &sender.to_string()])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let parent = std::process::Command::new("ps")
        .args(["-o", "ppid=", "-p", &sender.to_string()])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!("{now} pid {} stopped by {sender} ({who}) parent {parent}\n", std::process::id());
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(EXITS_FILE) {
        let _ = f.write_all(line.as_bytes());
    }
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

#[cfg(test)]
mod cover_tests {
    use super::*;

    #[test]
    fn spectrum_fades_once_it_is_old() {
        let mut bytes = 100.0f64.to_le_bytes().to_vec();
        for k in 0..32 { bytes.extend_from_slice(&(k as f32 / 31.0).to_le_bytes()); }
        assert_eq!(spectrum_now(&bytes, 100.1)[31], 1.0);
        assert!(spectrum_now(&bytes, 100.5)[31] < 1.0);
        assert_eq!(spectrum_now(&bytes, 101.0)[31], 0.0);
        assert_eq!(spectrum_now(&bytes[..20], 100.0), [0.0; 32]);
    }

    #[test]
    fn pull_requests_with_and_without_a_size_and_a_display() {
        // Eclipse's: five numbers, every display
        assert_eq!(Pull::parse("1 3 -2 10 20"), Some([1.0, 3.0, -2.0, 10.0, 20.0, 0.0, 0.0]));
        assert_eq!(Pull::display("1 3 -2 10 20"), None);
        // a summoning: a size, and the display it's for
        let text = "9 -0.5 0.25 10 1e+09 0.4 0.3 1920 0";
        assert_eq!(Pull::parse(text), Some([9.0, -0.5, 0.25, 10.0, 1e9, 0.4, 0.3]));
        assert_eq!(Pull::display(text), Some([1920.0, 0.0]));
        assert_eq!(Pull::parse("garbage"), None);
    }

    #[test]
    fn parses_cover_requests() {
        let r = CoverRequest::parse("7 14 2 1000.5 0 0\n").unwrap();
        assert_eq!(r, CoverRequest { seq: 7, level: 14, matte: 2, until: 1000.5, origin: [0.0, 0.0] });
        assert!(CoverRequest::parse("7 14 2").is_none());
        assert!(CoverRequest::parse("").is_none());
    }

    #[test]
    fn covers_only_its_display_and_only_until_it_expires() {
        let r = CoverRequest::parse("1 14 1 100 0 0");
        assert_eq!(CoverRequest::for_display(r, [0.0, 0.0], 50.0), (14, 1));
        assert_eq!(CoverRequest::for_display(r, [1470.0, 0.0], 50.0), (WINDOW_LEVEL, 0));
        assert_eq!(CoverRequest::for_display(r, [0.0, 0.0], 150.0), (WINDOW_LEVEL, 0));
        let off = CoverRequest::parse("2 0 0 100 0 0");
        assert_eq!(CoverRequest::for_display(off, [0.0, 0.0], 50.0), (WINDOW_LEVEL, 0));
    }

    #[test]
    fn variants_recolour_every_palette_line() {
        for (family, palette, variants) in VARIANT_FAMILIES {
            let base = builtin_source(family).unwrap();
            for line in palette {
                assert_eq!(base.matches(line).count(), 1, "{family} no longer has `{line}`");
            }
            for (name, lines) in variants {
                assert_eq!(lines.len(), palette.len(), "{name}");
                let src = builtin_source(name).unwrap();
                assert!(builtin_names().contains(name));
                for line in palette { assert!(!src.contains(line), "{name} kept `{line}`"); }
                for line in lines.iter() { assert!(src.contains(line)); }
            }
        }
    }
}
