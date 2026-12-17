//! Display-synced frame timing for the shader wallpapers.
//!
//! A `CVDisplayLink` per display calls back once per refresh with the host
//! time at which the frame being prepared will reach the glass. The render
//! thread waits on it, draws on every `n`th refresh, stamps the shader's clock
//! with that very time, and presents the drawable *at* it — so a 30 fps
//! wallpaper on a 60 Hz panel shows every frame for exactly two refreshes,
//! instead of the one-two-three a sleeping thread lands on as its timer drifts
//! against the display's.
//!
//! (CVDisplayLink is deprecated in favour of `NSScreen.displayLink`, which
//! needs a run loop and an Objective-C target; this one needs neither, works
//! back to macOS 11, and is what the newer API is built on.)

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[repr(C)]
struct CVSMPTETime {
    subframes: i16,
    subframe_divisor: i16,
    counter: u32,
    kind: u32,
    flags: u32,
    hours: i16,
    minutes: i16,
    seconds: i16,
    frames: i16,
}

#[repr(C)]
struct CVTimeStamp {
    version: u32,
    video_time_scale: i32,
    video_time: i64,
    host_time: u64,
    rate_scalar: f64,
    video_refresh_period: i64,
    smpte_time: CVSMPTETime,
    flags: u64,
    reserved: u64,
}

type OutputCallback = extern "C" fn(
    link: *mut c_void,
    now: *const CVTimeStamp,
    output: *const CVTimeStamp,
    flags_in: u64,
    flags_out: *mut u64,
    context: *mut c_void,
) -> i32;

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    fn CVDisplayLinkCreateWithCGDisplay(display: u32, out: *mut *mut c_void) -> i32;
    fn CVDisplayLinkSetOutputCallback(link: *mut c_void, callback: OutputCallback, context: *mut c_void) -> i32;
    fn CVDisplayLinkStart(link: *mut c_void) -> i32;
    fn CVDisplayLinkStop(link: *mut c_void) -> i32;
    fn CVDisplayLinkRelease(link: *mut c_void);
}

#[repr(C)]
struct MachTimebase {
    numer: u32,
    denom: u32,
}

extern "C" {
    fn mach_timebase_info(info: *mut MachTimebase) -> i32;
    fn mach_absolute_time() -> u64;
}

/// Host ticks to seconds, on the same clock as `CACurrentMediaTime`.
pub fn host_seconds(ticks: u64) -> f64 {
    static SCALE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let scale = *SCALE.get_or_init(|| {
        let mut info = MachTimebase { numer: 0, denom: 0 };
        unsafe { mach_timebase_info(&mut info) };
        if info.denom == 0 { 1e-9 } else { info.numer as f64 / info.denom as f64 * 1e-9 }
    });
    ticks as f64 * scale
}

/// Now, on the host clock.
pub fn host_now() -> f64 {
    host_seconds(unsafe { mach_absolute_time() })
}

/// One refresh: when it reaches the glass, and how long a refresh lasts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tick {
    pub seq: u64,
    pub output: f64,
    pub refresh: f64,
}

struct Shared {
    tick: Mutex<Tick>,
    ready: Condvar,
}

extern "C" fn on_refresh(
    _link: *mut c_void,
    _now: *const CVTimeStamp,
    output: *const CVTimeStamp,
    _flags_in: u64,
    _flags_out: *mut u64,
    context: *mut c_void,
) -> i32 {
    // SAFETY: `context` is the `Shared` the `Vsync` keeps alive until it has
    // stopped the link, and `output` is valid for the call.
    let shared = unsafe { &*(context as *const Shared) };
    let out = unsafe { &*output };
    let refresh = if out.video_time_scale > 0 && out.video_refresh_period > 0 {
        out.video_refresh_period as f64 / out.video_time_scale as f64
    } else {
        1.0 / 60.0
    };
    if let Ok(mut tick) = shared.tick.lock() {
        tick.seq = tick.seq.wrapping_add(1);
        tick.output = host_seconds(out.host_time);
        tick.refresh = refresh;
    }
    shared.ready.notify_all();
    0
}

/// The refreshes of one display.
pub struct Vsync {
    link: *mut c_void,
    shared: Arc<Shared>,
    seen: u64,
}

// The link is only started, stopped and released by its owner; the callback
// thread only touches `Shared`, which is Sync.
unsafe impl Send for Vsync {}

impl Vsync {
    /// The refreshes of display `display` (a `CGDirectDisplayID`), or `None`
    /// when Core Video can't follow it.
    pub fn new(display: u32) -> Option<Vsync> {
        let shared = Arc::new(Shared {
            tick: Mutex::new(Tick { seq: 0, output: 0.0, refresh: 1.0 / 60.0 }),
            ready: Condvar::new(),
        });
        unsafe {
            let mut link: *mut c_void = std::ptr::null_mut();
            if CVDisplayLinkCreateWithCGDisplay(display, &mut link) != 0 || link.is_null() {
                return None;
            }
            let context = Arc::as_ptr(&shared) as *mut c_void;
            if CVDisplayLinkSetOutputCallback(link, on_refresh, context) != 0 || CVDisplayLinkStart(link) != 0 {
                CVDisplayLinkRelease(link);
                return None;
            }
            Some(Vsync { link, shared, seen: 0 })
        }
    }

    /// The next refresh after the last one handed out, or `None` if none came
    /// within `timeout` (a display asleep). Refreshes missed in between are
    /// skipped, not queued.
    pub fn wait(&mut self, timeout: Duration) -> Option<Tick> {
        let guard = self.shared.tick.lock().ok()?;
        let seen = self.seen;
        let (guard, _) = self.shared.ready.wait_timeout_while(guard, timeout, |t| t.seq == seen).ok()?;
        if guard.seq == seen {
            return None;
        }
        self.seen = guard.seq;
        Some(*guard)
    }
}

impl Drop for Vsync {
    fn drop(&mut self) {
        unsafe {
            // Stop returns once no callback is running, so `shared` outlives
            // every call into it.
            CVDisplayLinkStop(self.link);
            CVDisplayLinkRelease(self.link);
        }
    }
}

/// Whether the refresh at `output` gets a new frame, for a wallpaper drawn
/// every `period` seconds whose last frame went out at `last`. Lands on whole
/// refreshes: at 30 fps on 60 Hz every second one, on 120 Hz every fourth.
pub fn due(last: Option<f64>, output: f64, period: f64, refresh: f64) -> bool {
    match last {
        None => true,
        Some(last) => output - last >= period - refresh * 0.5,
    }
}

/// Frame-pacing statistics, for `LWP_PACE=1`: when frames actually reached
/// the screen, summarised to `/tmp/lwp/pace-<display>` every few seconds.
pub struct PaceLog {
    path: String,
    presented: Arc<Mutex<Vec<[f64; 3]>>>,
    since: std::time::Instant,
    refresh: f64,
}

impl PaceLog {
    pub fn new(index: usize) -> Option<PaceLog> {
        std::env::var_os("LWP_PACE")?;
        Some(PaceLog {
            path: format!("/tmp/lwp/pace-{index}"),
            presented: Arc::new(Mutex::new(Vec::new())),
            since: std::time::Instant::now(),
            refresh: 1.0 / 60.0,
        })
    }

    /// Each frame pushes `[when it was drawn, the refresh aimed at (0: none), when it was seen]`.
    pub fn sink(&self) -> Arc<Mutex<Vec<[f64; 3]>>> {
        self.presented.clone()
    }

    pub fn set_refresh(&mut self, refresh: f64) {
        self.refresh = refresh;
    }

    /// Every five seconds, write what the last five seconds looked like.
    pub fn maybe_report(&mut self, mode: &str) {
        if self.since.elapsed() < Duration::from_secs(5) {
            return;
        }
        self.since = std::time::Instant::now();
        let frames: Vec<[f64; 3]> = std::mem::take(&mut *self.presented.lock().unwrap());
        let times: Vec<f64> = frames.iter().map(|f| f[2]).collect();
        let _ = std::fs::write(&self.path, summarise(&times, self.refresh, mode));
        if std::env::var("LWP_PACE").as_deref() == Ok("raw") {
            let raw: String = frames.iter().map(|f| format!("{:.5} {:.5} {:.5}\n", f[0], f[1], f[2])).collect();
            let _ = std::fs::write(format!("{}.raw", self.path), raw);
        }
    }
}

/// `times` are presented times (0 for a frame that never showed).
pub fn summarise(times: &[f64], refresh: f64, mode: &str) -> String {
    let skipped = times.iter().filter(|t| **t <= 0.0).count();
    let mut shown: Vec<f64> = times.iter().copied().filter(|t| *t > 0.0).collect();
    shown.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let gaps: Vec<f64> = shown.windows(2).map(|w| w[1] - w[0]).collect();
    let mut hist = std::collections::BTreeMap::new();
    for g in &gaps {
        *hist.entry(((g / refresh).round() as i64).max(0)).or_insert(0usize) += 1;
    }
    let mean = gaps.iter().sum::<f64>() / gaps.len().max(1) as f64;
    let var = gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / gaps.len().max(1) as f64;
    let hist: Vec<String> = hist.iter().map(|(k, v)| format!("{k}:{v}")).collect();
    format!(
        "mode={mode} frames={} skipped={skipped} mean_ms={:.2} sd_ms={:.2} refresh_ms={:.2} gaps_in_refreshes={}\n",
        shown.len(),
        mean * 1000.0,
        var.sqrt() * 1000.0,
        refresh * 1000.0,
        hist.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirty_on_sixty_takes_every_other_refresh() {
        let refresh = 1.0 / 60.0;
        let period = 1.0 / 30.0;
        let mut last = None;
        let mut drawn = 0;
        for k in 0..120 {
            let output = 100.0 + k as f64 * refresh;
            if due(last, output, period, refresh) {
                last = Some(output);
                drawn += 1;
            }
        }
        assert_eq!(drawn, 60);
    }

    #[test]
    fn thirty_on_120_takes_every_fourth_and_twenty_on_60_every_third() {
        let count = |fps: f64, hz: f64| {
            let mut last = None;
            (0..(hz as usize * 2))
                .filter(|k| {
                    let output = *k as f64 / hz;
                    let go = due(last, output, 1.0 / fps, 1.0 / hz);
                    if go {
                        last = Some(output);
                    }
                    go
                })
                .count()
        };
        assert_eq!(count(30.0, 120.0), 60);
        assert_eq!(count(20.0, 60.0), 40);
        assert_eq!(count(15.0, 60.0), 30);
    }

    #[test]
    fn a_jittery_refresh_clock_does_not_drop_frames() {
        // the reported output times wobble by a little each refresh
        let refresh = 1.0 / 60.0;
        let mut last = None;
        let mut drawn = 0;
        for k in 0..600 {
            let wobble = if k % 2 == 0 { 0.0004 } else { -0.0004 };
            let output = k as f64 * refresh + wobble;
            if due(last, output, 1.0 / 30.0, refresh) {
                last = Some(output);
                drawn += 1;
            }
        }
        assert_eq!(drawn, 300);
    }

    #[test]
    fn summary_counts_gaps_in_refreshes() {
        let r = 1.0 / 60.0;
        let times = [0.0, 1.0, 1.0 + 2.0 * r, 1.0 + 4.0 * r, 1.0 + 7.0 * r];
        let s = summarise(&times, r, "x");
        assert!(s.contains("frames=4 skipped=1"), "{s}");
        assert!(s.contains("gaps_in_refreshes=2:2,3:1"), "{s}");
    }
}
