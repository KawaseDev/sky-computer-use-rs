//! Native macOS floating click-through `NSWindow` liquid-glass virtual cursor overlay.
//!
//! Renders the Codex Sky 240 Hz Velocity Verlet frosted-glass second cursor directly
//! above all spaces and fullscreen windows (`NSWindowSharingNone` so it never pollutes
//! screenshots, `ignoresMouseEvents = YES` so it never intercepts clicks).

use std::env;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::time::Duration;

use tiny_skia::{
    Color, FillRule, LineJoin, Paint, Path, PathBuilder, Pixmap, Stroke, Transform,
};

/// Base logical sprite dimension in 1x points.
pub const BASE_SPRITE_SIZE: f32 = 160.0;

/// Fixed physics simulation timestep (240 Hz).
pub const PHYSICS_DT: f32 = 1.0 / 240.0;

/// Exact 1x hotspot/pivot coordinate of the Sky cursor path.
pub const CURSOR_PIVOT_X: f32 = 0.10782;
pub const CURSOR_PIVOT_Y: f32 = 2.85552;

const FRAME_INTERVAL: Duration = Duration::from_micros(16_667); // ~60 Hz
const WAIT_TIMEOUT: Duration = Duration::from_millis(1200);
const FADE_DURATION_SECS: f32 = 0.36;
const IDLE_HIDE_DELAY_SECS: f32 = 3.5;
const LONG_MOVE_THRESHOLD: f32 = 196.0;
const CLICK_PULSE_DURATION_SECS: f32 = 0.12;

// Exact Sky cursor spring constants
const MOVE_SPRING_K: f32 = 685.3892;
const MOVE_SPRING_C: f32 = 43.9823;
const HEADING_IDLE_K: f32 = 4873.8787;
const HEADING_IDLE_C: f32 = 120.0787;
const HEADING_VEL_K: f32 = 8056.8199;
const HEADING_VEL_C: f32 = 147.2061;
const SQUASH_Y_K: f32 = 4374.3399;
const SQUASH_Y_C: f32 = 95.2399;
const PRESS_SPRING_K: f32 = 1800.0;
const PRESS_SPRING_C: f32 = 68.0;

/// Virtual cursor operating mode controlled by `SKY_MAC_WINDOW_CURSOR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacCursorMode {
    Animated,
    Instant,
    Disabled,
}

pub fn parse_cursor_mode(raw: Option<&str>) -> MacCursorMode {
    match raw {
        None => MacCursorMode::Animated,
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "animated" | "1" | "true" => MacCursorMode::Animated,
            "instant" => MacCursorMode::Instant,
            _ => MacCursorMode::Disabled,
        },
    }
}

pub fn mac_cursor_mode() -> MacCursorMode {
    match env::var("SKY_MAC_WINDOW_CURSOR") {
        Err(env::VarError::NotPresent) => MacCursorMode::Animated,
        Err(env::VarError::NotUnicode(_)) => MacCursorMode::Disabled,
        Ok(v) => parse_cursor_mode(Some(&v)),
    }
}

/// Commands sent from `NativeMacBackend` to the main-thread AppKit cursor overlay.
#[derive(Debug)]
pub enum CursorCmd {
    MoveTo {
        x: f32,
        y: f32,
        waiter: Option<SyncSender<()>>,
    },
    ClickPulse {
        x: f32,
        y: f32,
    },
    SetPressed(bool),
    Hide,
    Shutdown,
}

/// Cloneable thread-safe handle for driving the macOS virtual cursor overlay.
#[derive(Debug, Clone)]
pub struct MacCursorHandle {
    tx: Sender<CursorCmd>,
    mode: MacCursorMode,
}

impl MacCursorHandle {
    pub fn channel(mode: MacCursorMode) -> (Self, Receiver<CursorCmd>) {
        let (tx, rx) = mpsc::channel();
        (Self { tx, mode }, rx)
    }

    pub fn mode(&self) -> MacCursorMode {
        self.mode
    }

    pub fn move_to(&self, x: f32, y: f32) {
        if self.mode == MacCursorMode::Disabled || !x.is_finite() || !y.is_finite() {
            return;
        }
        let _ = self.tx.send(CursorCmd::MoveTo {
            x,
            y,
            waiter: None,
        });
    }

    pub fn move_to_and_wait(&self, x: f32, y: f32) {
        if self.mode == MacCursorMode::Disabled || !x.is_finite() || !y.is_finite() {
            return;
        }
        let (wait_tx, wait_rx) = mpsc::sync_channel(1);
        if self
            .tx
            .send(CursorCmd::MoveTo {
                x,
                y,
                waiter: Some(wait_tx),
            })
            .is_ok()
        {
            let _ = wait_rx.recv_timeout(WAIT_TIMEOUT);
        }
    }

    pub fn click_pulse(&self, x: f32, y: f32) {
        if self.mode == MacCursorMode::Disabled || !x.is_finite() || !y.is_finite() {
            return;
        }
        let _ = self.tx.send(CursorCmd::ClickPulse { x, y });
    }

    pub fn set_pressed(&self, pressed: bool) {
        if self.mode == MacCursorMode::Disabled {
            return;
        }
        let _ = self.tx.send(CursorCmd::SetPressed(pressed));
    }

    pub fn hide(&self) {
        let _ = self.tx.send(CursorCmd::Hide);
    }

    pub fn shutdown(&self) {
        let _ = self.tx.send(CursorCmd::Shutdown);
    }
}

// ---------------------------------------------------------------------------
// 240 Hz Velocity Verlet Physics + Frosted Liquid-Glass Renderer
// ---------------------------------------------------------------------------

fn css_ease_in_out(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    const X1: f32 = 0.42;
    const X2: f32 = 0.58;
    let sample_x = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * X1 + 3.0 * inv * u * u * X2 + u * u * u
    };
    let sample_dx = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * X1 + 6.0 * inv * u * (X2 - X1) + 3.0 * u * u * (1.0 - X2)
    };
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    let mut u = x;
    for _ in 0..8 {
        let err = sample_x(u) - x;
        if err.abs() < 1e-6 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let d = sample_dx(u);
        let next = if d.abs() > 1e-6 {
            u - err / d
        } else {
            0.5 * (lo + hi)
        };
        u = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    (u * u * (3.0 - 2.0 * u)).clamp(0.0, 1.0)
}

fn kovesi_box_blur_rgba(buf: &mut [u8], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.05 || w == 0 || h == 0 || buf.len() < w * h * 4 {
        return;
    }
    const PASSES: usize = 3;
    let w_ideal = ((12.0 * sigma * sigma / PASSES as f32) + 1.0).sqrt();
    let mut wl = (w_ideal.floor() as usize).max(1);
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1).max(1);
    }
    let wu = wl + 2;
    let wl_f = wl as f32;
    let m_ideal = (12.0 * sigma * sigma
        - (PASSES as f32) * wl_f * wl_f
        - 4.0 * (PASSES as f32) * wl_f
        - 3.0 * (PASSES as f32))
        / (-4.0 * wl_f - 4.0);
    let m = (m_ideal.round() as isize).clamp(0, PASSES as isize) as usize;

    let mut tmp = vec![0u8; w * h * 4];
    for pass in 0..PASSES {
        let box_w = if pass < m { wl } else { wu };
        let r = (box_w.saturating_sub(1)) / 2;
        if r == 0 {
            continue;
        }
        box_blur_h_rgba(&buf[..w * h * 4], &mut tmp, w, h, r);
        box_blur_v_rgba(&tmp, &mut buf[..w * h * 4], w, h, r);
    }
}

fn box_blur_h_rgba(src: &[u8], dst: &mut [u8], w: usize, h: usize, r: usize) {
    let diam = (2 * r + 1) as u32;
    let half = diam / 2;
    let max_x = w - 1;
    for y in 0..h {
        let row = y * w * 4;
        let mut acc = [0u32; 4];
        let left_count = (r + 1) as u32;
        for c in 0..4 {
            acc[c] = u32::from(src[row + c]) * left_count;
        }
        for k in 1..=r {
            let idx = row + k.min(max_x) * 4;
            for c in 0..4 {
                acc[c] += u32::from(src[idx + c]);
            }
        }
        for x in 0..w {
            let out = row + x * 4;
            for c in 0..4 {
                dst[out + c] = ((acc[c] + half) / diam).min(255) as u8;
            }
            let rem_idx = row + x.saturating_sub(r) * 4;
            let add_idx = row + (x + 1 + r).min(max_x) * 4;
            for c in 0..4 {
                acc[c] = acc[c] + u32::from(src[add_idx + c]) - u32::from(src[rem_idx + c]);
            }
        }
    }
}

fn box_blur_v_rgba(src: &[u8], dst: &mut [u8], w: usize, h: usize, r: usize) {
    let diam = (2 * r + 1) as u32;
    let half = diam / 2;
    let max_y = h - 1;
    let row_bytes = w * 4;
    let mut col_acc = vec![0u32; row_bytes];
    let top_count = (r + 1) as u32;
    for i in 0..row_bytes {
        col_acc[i] = u32::from(src[i]) * top_count;
    }
    for k in 1..=r {
        let sy = k.min(max_y) * row_bytes;
        for i in 0..row_bytes {
            col_acc[i] += u32::from(src[sy + i]);
        }
    }
    for y in 0..h {
        let out_row = y * row_bytes;
        for i in 0..row_bytes {
            dst[out_row + i] = ((col_acc[i] + half) / diam).min(255) as u8;
        }
        let rem_row = y.saturating_sub(r) * row_bytes;
        let add_row = (y + 1 + r).min(max_y) * row_bytes;
        for i in 0..row_bytes {
            col_acc[i] = col_acc[i] + u32::from(src[add_row + i]) - u32::from(src[rem_row + i]);
        }
    }
}

fn rec709_contrast_dimming(r: f32, g: f32, b: f32) -> f32 {
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let t = ((y / 255.0 / 0.026172) * 5.0 - 2.0).clamp(0.0, 1.0);
    (1.0 - 0.1073 * t) * (1.0 - 0.2183 * t)
}

pub fn sprite_size_for_scale(scale: f32) -> u32 {
    let s = scale.clamp(0.5, 4.0);
    (((BASE_SPRITE_SIZE * s).ceil() as u32) + 1) & !1
}

fn build_sky_cursor_path() -> Path {
    let mut pb = PathBuilder::new();
    pb.move_to(0.10782, 2.85552);
    pb.cubic_to(-0.42552, 1.16208, 1.11042, -0.44532, 2.72844, 0.11286);
    pb.line_to(15.77412, 4.61736);
    pb.cubic_to(17.56692, 5.23728, 17.70120, 7.83846, 15.98292, 8.65710);
    pb.line_to(10.68174, 11.17944);
    pb.line_to(8.27190, 16.72650);
    pb.cubic_to(7.48998, 18.52650, 5.00418, 18.38628, 4.41180, 16.50906);
    pb.line_to(0.10782, 2.85552);
    pb.close();
    pb.finish().expect("valid static Sky cursor path")
}

#[derive(Debug, Clone, Copy)]
struct Spring1 {
    x: f32,
    v: f32,
    target: f32,
    k: f32,
    c: f32,
}

impl Spring1 {
    fn new(initial: f32, k: f32, c: f32) -> Self {
        Self {
            x: initial,
            v: 0.0,
            target: initial,
            k,
            c,
        }
    }

    fn snap(&mut self, value: f32) {
        self.x = value;
        self.target = value;
        self.v = 0.0;
    }

    fn step_with_kc(&mut self, dt: f32, k: f32, c: f32) {
        let a0 = -k * (self.x - self.target) - c * self.v;
        let x_next = self.x + self.v * dt + 0.5 * a0 * dt * dt;
        let v_half = self.v + 0.5 * a0 * dt;
        let v_next = (v_half - 0.5 * k * (x_next - self.target) * dt) / (1.0 + 0.5 * c * dt);
        self.x = x_next;
        self.v = v_next;
    }

    fn step(&mut self, dt: f32) {
        self.step_with_kc(dt, self.k, self.c);
    }

    fn is_settled(&self, pos_eps: f32, vel_eps: f32) -> bool {
        (self.x - self.target).abs() <= pos_eps && self.v.abs() <= vel_eps
    }
}

#[derive(Debug, Clone, Copy)]
struct Spring2 {
    x: Spring1,
    y: Spring1,
}

impl Spring2 {
    fn new(x: f32, y: f32, k: f32, c: f32) -> Self {
        Self {
            x: Spring1::new(x, k, c),
            y: Spring1::new(y, k, c),
        }
    }

    fn snap(&mut self, x: f32, y: f32) {
        self.x.snap(x);
        self.y.snap(y);
    }

    fn set_target(&mut self, x: f32, y: f32) {
        self.x.target = x;
        self.y.target = y;
    }

    fn step(&mut self, dt: f32) {
        self.x.step(dt);
        self.y.step(dt);
    }

    fn dist_to_target(&self) -> f32 {
        (self.x.x - self.x.target).hypot(self.y.x - self.y.target)
    }

    fn speed(&self) -> f32 {
        self.x.v.hypot(self.y.v)
    }
}

#[derive(Debug, Clone)]
struct CurvedArcPath {
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    arc_lengths: [f32; 65],
    total_length: f32,
    progress: Spring1,
}

impl CurvedArcPath {
    fn select_path(start: (f32, f32), end: (f32, f32), vel: (f32, f32)) -> Self {
        let dx = end.0 - start.0;
        let dy = end.1 - start.1;
        let dist = dx.hypot(dy).max(1.0);
        let dir_x = dx / dist;
        let dir_y = dy / dist;
        let perp_x = -dir_y;
        let perp_y = dir_x;
        let lateral_vel = vel.0 * perp_x + vel.1 * perp_y;
        let sign = if lateral_vel.abs() > 40.0 {
            lateral_vel.signum()
        } else if perp_y <= 0.0 {
            1.0
        } else {
            -1.0
        };
        let bow = (dist * 0.11).clamp(18.0, 92.0) * sign;
        let speed = vel.0.hypot(vel.1);
        let vel_scale = if speed > 10.0 {
            (0.05 * speed).min(dist * 0.22) / speed
        } else {
            0.0
        };

        let p0 = start;
        let p1 = (
            start.0 + dx * 0.33 + perp_x * bow + vel.0 * vel_scale,
            start.1 + dy * 0.33 + perp_y * bow + vel.1 * vel_scale,
        );
        let p2 = (
            start.0 + dx * 0.67 + perp_x * bow * 0.85,
            start.1 + dy * 0.67 + perp_y * bow * 0.85,
        );
        let p3 = end;

        let mut arc_lengths = [0.0f32; 65];
        let mut prev = p0;
        let mut accum = 0.0f32;
        for i in 1..=64 {
            let u = i as f32 / 64.0;
            let pt = eval_cubic(p0, p1, p2, p3, u);
            accum += (pt.0 - prev.0).hypot(pt.1 - prev.1);
            arc_lengths[i] = accum;
            prev = pt;
        }
        let total_length = accum.max(1.0);

        let tangent0 = (p1.0 - p0.0, p1.1 - p0.1);
        let t0_len = tangent0.0.hypot(tangent0.1).max(1.0);
        let forward_v = (vel.0 * tangent0.0 + vel.1 * tangent0.1) / t0_len;
        let init_progress_v = (forward_v / total_length).clamp(0.0, 3.0);

        let mut progress = Spring1::new(0.0, MOVE_SPRING_K, MOVE_SPRING_C);
        progress.target = 1.0;
        progress.v = init_progress_v;

        Self {
            p0,
            p1,
            p2,
            p3,
            arc_lengths,
            total_length,
            progress,
        }
    }

    fn sample_arc_fraction(&self, frac: f32) -> (f32, f32) {
        let f = frac.clamp(0.0, 1.0);
        if f <= 0.0 {
            return self.p0;
        }
        if f >= 1.0 {
            return self.p3;
        }
        let target_len = f * self.total_length;
        let mut lo = 0usize;
        let mut hi = 64usize;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.arc_lengths[mid] <= target_len {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let seg_start = self.arc_lengths[lo];
        let seg_end = self.arc_lengths[hi];
        let seg_t = if (seg_end - seg_start) > 1e-5 {
            ((target_len - seg_start) / (seg_end - seg_start)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = (lo as f32 + seg_t) / 64.0;
        eval_cubic(self.p0, self.p1, self.p2, self.p3, u)
    }
}

fn eval_cubic(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    u: f32,
) -> (f32, f32) {
    let inv = 1.0 - u;
    let b0 = inv * inv * inv;
    let b1 = 3.0 * inv * inv * u;
    let b2 = 3.0 * inv * u * u;
    let b3 = u * u * u;
    (
        b0 * p0.0 + b1 * p1.0 + b2 * p2.0 + b3 * p3.0,
        b0 * p0.1 + b1 * p1.1 + b2 * p2.1 + b3 * p3.1,
    )
}

#[derive(Debug, Clone, Copy)]
pub struct CursorVisualState {
    pub x: f32,
    pub y: f32,
    pub tilt_rad: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub press_scale: f32,
    pub opacity: f32,
}

#[derive(Debug, Clone)]
pub struct MacCursorPhysics {
    mode: MacCursorMode,
    initialized: bool,
    pos_spring: Spring2,
    active_path: Option<CurvedArcPath>,
    vel_x: f32,
    vel_y: f32,
    tilt: Spring1,
    scale_x: f32,
    scale_y: Spring1,
    press_scale: Spring1,
    pressed: bool,
    pulse_remaining: f32,
    fade_target: bool,
    fade_progress: f32,
    idle_elapsed: f32,
    accumulator: f32,
}

impl MacCursorPhysics {
    pub fn new(mode: MacCursorMode) -> Self {
        Self {
            mode,
            initialized: false,
            pos_spring: Spring2::new(0.0, 0.0, MOVE_SPRING_K, MOVE_SPRING_C),
            active_path: None,
            vel_x: 0.0,
            vel_y: 0.0,
            tilt: Spring1::new(0.0, HEADING_IDLE_K, HEADING_IDLE_C),
            scale_x: 1.0,
            scale_y: Spring1::new(1.0, SQUASH_Y_K, SQUASH_Y_C),
            press_scale: Spring1::new(1.0, PRESS_SPRING_K, PRESS_SPRING_C),
            pressed: false,
            pulse_remaining: 0.0,
            fade_target: false,
            fade_progress: 0.0,
            idle_elapsed: 0.0,
            accumulator: 0.0,
        }
    }

    pub fn visual_state(&self) -> CursorVisualState {
        CursorVisualState {
            x: self.pos_spring.x.x,
            y: self.pos_spring.y.x,
            tilt_rad: self.tilt.x,
            scale_x: self.scale_x,
            scale_y: self.scale_y.x.clamp(0.65, 1.35),
            press_scale: self.press_scale.x.clamp(0.55, 1.2),
            opacity: css_ease_in_out(self.fade_progress),
        }
    }

    pub fn move_to(&mut self, x: f32, y: f32) {
        self.idle_elapsed = 0.0;
        self.fade_target = true;
        if !self.initialized || self.mode == MacCursorMode::Instant {
            self.initialized = true;
            self.active_path = None;
            self.pos_spring.snap(x, y);
            self.vel_x = 0.0;
            self.vel_y = 0.0;
            self.tilt.snap(0.0);
            self.scale_x = 1.0;
            self.scale_y.snap(1.0);
            if self.mode == MacCursorMode::Instant {
                self.fade_progress = 1.0;
            }
            return;
        }
        let cur = (self.pos_spring.x.x, self.pos_spring.y.x);
        let dist = (x - cur.0).hypot(y - cur.1);
        self.pos_spring.set_target(x, y);
        if dist >= LONG_MOVE_THRESHOLD {
            self.active_path = Some(CurvedArcPath::select_path(
                cur,
                (x, y),
                (self.vel_x, self.vel_y),
            ));
        } else {
            self.active_path = None;
        }
    }

    pub fn set_pressed(&mut self, pressed: bool) {
        self.pressed = pressed;
        if pressed {
            self.idle_elapsed = 0.0;
            if self.initialized {
                self.fade_target = true;
            }
        }
        if self.mode == MacCursorMode::Instant {
            self.press_scale.snap(if pressed { 0.7 } else { 1.0 });
        }
    }

    pub fn click_pulse(&mut self, x: f32, y: f32) {
        self.move_to(x, y);
        self.pulse_remaining = CLICK_PULSE_DURATION_SECS;
        if self.mode == MacCursorMode::Instant {
            self.press_scale.snap(0.7);
        }
    }

    pub fn hide_immediately(&mut self) {
        self.active_path = None;
        self.pressed = false;
        self.pulse_remaining = 0.0;
        self.fade_target = false;
        self.fade_progress = 0.0;
        self.vel_x = 0.0;
        self.vel_y = 0.0;
        self.tilt.snap(0.0);
        self.scale_x = 1.0;
        self.scale_y.snap(1.0);
        self.press_scale.snap(1.0);
    }

    pub fn is_position_settled(&self) -> bool {
        if self.active_path.is_some() {
            return false;
        }
        self.pos_spring.dist_to_target() < 0.75 && self.pos_spring.speed() < 12.0
    }

    pub fn is_animating(&self) -> bool {
        if !self.is_position_settled() {
            return true;
        }
        if self.pulse_remaining > 0.0 {
            return true;
        }
        let target_fade = if self.fade_target { 1.0 } else { 0.0 };
        if (self.fade_progress - target_fade).abs() > 1e-3 {
            return true;
        }
        if !self.tilt.is_settled(0.002, 0.02)
            || !self.scale_y.is_settled(0.002, 0.02)
            || (self.scale_x - 1.0).abs() > 0.002
            || !self.press_scale.is_settled(0.002, 0.02)
        {
            return true;
        }
        false
    }

    pub fn is_visible(&self) -> bool {
        self.initialized && (self.fade_target || self.fade_progress > 0.002)
    }

    pub fn advance(&mut self, dt_secs: f32) {
        let clamped_dt = dt_secs.clamp(0.0, 0.25);
        self.accumulator += clamped_dt;
        while self.accumulator >= PHYSICS_DT {
            self.step_fixed(PHYSICS_DT);
            self.accumulator -= PHYSICS_DT;
        }
    }

    fn step_fixed(&mut self, dt: f32) {
        if !self.initialized {
            return;
        }
        let prev_x = self.pos_spring.x.x;
        let prev_y = self.pos_spring.y.x;

        if let Some(mut path) = self.active_path.take() {
            path.progress.step(dt);
            let frac = path.progress.x.clamp(0.0, 1.0);
            let (nx, ny) = path.sample_arc_fraction(frac);
            let vx = (nx - prev_x) / dt;
            let vy = (ny - prev_y) / dt;
            self.pos_spring.x.x = nx;
            self.pos_spring.y.x = ny;
            self.pos_spring.x.v = vx;
            self.pos_spring.y.v = vy;
            self.vel_x = vx;
            self.vel_y = vy;

            let dist_rem = (nx - path.p3.0).hypot(ny - path.p3.1);
            let finished = (path.progress.x >= 0.985 && dist_rem < 8.0)
                || (path.progress.x >= 1.0 && path.progress.v.abs() < 0.05);
            if !finished {
                self.active_path = Some(path);
            }
        } else {
            self.pos_spring.step(dt);
            self.vel_x = self.pos_spring.x.v;
            self.vel_y = self.pos_spring.y.v;
        }

        let speed = self.vel_x.hypot(self.vel_y);
        if speed > 15.0 {
            let tilt_target = (self.vel_x / 1800.0).clamp(-1.0, 1.0) * 0.30
                + (self.vel_y / 3600.0).clamp(-1.0, 1.0) * 0.06;
            self.tilt.target = tilt_target.clamp(-0.34, 0.34);
            self.tilt.step_with_kc(dt, HEADING_VEL_K, HEADING_VEL_C);
        } else {
            self.tilt.target = 0.0;
            self.tilt.step_with_kc(dt, HEADING_IDLE_K, HEADING_IDLE_C);
        }

        let s = (speed / 2400.0).clamp(0.0, 1.0);
        self.scale_x = 1.0 + 0.38 * s;
        self.scale_y.target = 1.0 - 0.18 * s;
        self.scale_y.step(dt);

        if self.pulse_remaining > 0.0 {
            self.pulse_remaining = (self.pulse_remaining - dt).max(0.0);
        }
        let effective_pressed = self.pressed || self.pulse_remaining > 0.0;
        self.press_scale.target = if effective_pressed { 0.7 } else { 1.0 };
        self.press_scale.step(dt);

        if self.fade_target && !effective_pressed && self.is_position_settled() {
            self.idle_elapsed += dt;
            if self.idle_elapsed >= IDLE_HIDE_DELAY_SECS {
                self.fade_target = false;
            }
        } else if effective_pressed || !self.is_position_settled() {
            self.idle_elapsed = 0.0;
        }

        let fade_rate = 1.0 / FADE_DURATION_SECS;
        if self.fade_target {
            self.fade_progress = (self.fade_progress + dt * fade_rate).min(1.0);
        } else {
            self.fade_progress = (self.fade_progress - dt * fade_rate).max(0.0);
        }
    }
}

pub struct MacCursorRenderer {
    scale: f32,
    sprite_size: u32,
    fog_size: u32,
    frosted_aura_rgba: Vec<u8>,
    cursor_path: Path,
}

impl MacCursorRenderer {
    pub fn new(scale: f32) -> Self {
        let scale = scale.clamp(0.5, 4.0);
        let sprite_size = sprite_size_for_scale(scale);
        let fog_size = (114.0 * scale).ceil().max(4.0) as u32;
        let cursor_path = build_sky_cursor_path();
        let fog_mask = build_fog_mask(fog_size, scale);
        let frosted_aura_rgba = build_frosted_aura(fog_size, scale, &fog_mask);
        Self {
            scale,
            sprite_size,
            fog_size,
            frosted_aura_rgba,
            cursor_path,
        }
    }

    pub fn sprite_size(&self) -> u32 {
        self.sprite_size
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Render premultiplied RGBA bytes (`sprite_size * sprite_size * 4`) with cursor pivot centered.
    pub fn render_rgba(&self, state: &CursorVisualState) -> Vec<u8> {
        let size = self.sprite_size;
        let pixel_count = (size * size) as usize;
        let opacity = state.opacity.clamp(0.0, 1.0);
        if opacity <= 0.001 {
            return vec![0u8; pixel_count * 4];
        }

        let mut pixmap = Pixmap::new(size, size).expect("valid cursor pixmap dimensions");
        let s = self.scale;
        let half = (size / 2) as f32;
        let press = state.press_scale.clamp(0.55, 1.2);
        let sx = state.scale_x.clamp(0.75, 1.6);
        let sy = state.scale_y.clamp(0.65, 1.35);

        let cos_t = state.tilt_rad.cos();
        let sin_t = state.tilt_rad.sin();
        let local_cx = (7.2 - CURSOR_PIVOT_X) * s * press;
        let local_cy = (8.0 - CURSOR_PIVOT_Y) * s * press;
        let halo_cx = half + (local_cx * cos_t - local_cy * sin_t);
        let halo_cy = half + (local_cx * sin_t + local_cy * cos_t);

        blit_aura_premul(
            pixmap.data_mut(),
            size as usize,
            size as usize,
            &self.frosted_aura_rgba,
            self.fog_size as usize,
            self.fog_size as usize,
            halo_cx,
            halo_cy,
            press,
        );

        let arrow_transform = Transform::from_translate(-CURSOR_PIVOT_X, -CURSOR_PIVOT_Y)
            .post_scale(s * press * sx, s * press * sy)
            .post_rotate(state.tilt_rad.to_degrees())
            .post_translate(half, half);

        let mut shadow_paint = Paint::default();
        shadow_paint.set_color(Color::from_rgba8(8, 16, 28, 64));
        shadow_paint.anti_alias = true;
        let shadow_stroke = Stroke {
            width: 3.0 * s,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            ..Stroke::default()
        };
        pixmap.stroke_path(
            &self.cursor_path,
            &shadow_paint,
            &shadow_stroke,
            arrow_transform.post_translate(0.0, 1.25 * s),
            None,
        );

        let mut fill_paint = Paint::default();
        fill_paint.set_color(Color::from_rgba8(0, 0, 0, 41));
        fill_paint.anti_alias = true;
        pixmap.fill_path(
            &self.cursor_path,
            &fill_paint,
            FillRule::Winding,
            arrow_transform,
            None,
        );

        let mut stroke_paint = Paint::default();
        stroke_paint.set_color(Color::from_rgba8(255, 255, 255, 204));
        stroke_paint.anti_alias = true;
        let rim_stroke = Stroke {
            width: 2.0 * s,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            ..Stroke::default()
        };
        pixmap.stroke_path(
            &self.cursor_path,
            &stroke_paint,
            &rim_stroke,
            arrow_transform,
            None,
        );

        let mut out = pixmap.take();
        if opacity < 0.999 {
            let fade_sigma = (1.0 - opacity) * 7.0 * s;
            if fade_sigma > 0.05 {
                kovesi_box_blur_rgba(&mut out, size as usize, size as usize, fade_sigma);
            }
            for px in out.chunks_exact_mut(4) {
                px[0] = ((f32::from(px[0]) * opacity).round() as u32).min(255) as u8;
                px[1] = ((f32::from(px[1]) * opacity).round() as u32).min(255) as u8;
                px[2] = ((f32::from(px[2]) * opacity).round() as u32).min(255) as u8;
                px[3] = ((f32::from(px[3]) * opacity).round() as u32).min(255) as u8;
            }
        }
        out
    }
}

fn build_fog_mask(fog_size: u32, scale: f32) -> Vec<f32> {
    let mut pm = Pixmap::new(fog_size, fog_size).expect("valid fog pixmap dimensions");
    let center = fog_size as f32 * 0.5;
    let radius = 21.0 * scale;
    if let Some(circle) = PathBuilder::from_circle(center, center, radius) {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(255, 255, 255, 255));
        paint.anti_alias = true;
        pm.fill_path(&circle, &paint, FillRule::Winding, Transform::identity(), None);
    }
    let mut rgba = pm.take();
    kovesi_box_blur_rgba(&mut rgba, fog_size as usize, fog_size as usize, 12.0 * scale);
    rgba.chunks_exact(4)
        .map(|px| f32::from(px[3]) / 255.0)
        .collect()
}

fn build_frosted_aura(fog_size: u32, scale: f32, fog_mask: &[f32]) -> Vec<u8> {
    let w = fog_size as usize;
    let h = fog_size as usize;
    let (wr, wg, wb) = (255.0, 255.0, 255.0);
    let (wall_r, wall_g, wall_b) = (0x66 as f32, 0x99 as f32, 0xCC as f32);
    let blend_r = 0.61 * wr + 0.39 * wall_r;
    let blend_g = 0.61 * wg + 0.39 * wall_g;
    let blend_b = 0.61 * wb + 0.39 * wall_b;
    let factor = rec709_contrast_dimming(blend_r, blend_g, blend_b);
    let tint_r = (blend_r * factor).clamp(0.0, 255.0);
    let tint_g = (blend_g * factor).clamp(0.0, 255.0);
    let tint_b = (blend_b * factor).clamp(0.0, 255.0);

    let mut aura = vec![0u8; w * h * 4];
    for (i, &m) in fog_mask.iter().enumerate() {
        let a = (m * 0.72).clamp(0.0, 1.0);
        aura[i * 4] = (tint_r * a).round().clamp(0.0, 255.0) as u8;
        aura[i * 4 + 1] = (tint_g * a).round().clamp(0.0, 255.0) as u8;
        aura[i * 4 + 2] = (tint_b * a).round().clamp(0.0, 255.0) as u8;
        aura[i * 4 + 3] = (255.0 * a).round().clamp(0.0, 255.0) as u8;
    }
    kovesi_box_blur_rgba(&mut aura, w, h, 17.0 * scale);

    for (i, &m) in fog_mask.iter().enumerate() {
        let base_a = f32::from(aura[i * 4 + 3]) / 255.0;
        let inner_a = (m * 0.42).clamp(0.0, 1.0);
        let out_a = (base_a + inner_a * (1.0 - base_a)).clamp(0.0, 0.78);
        let out_r = (f32::from(aura[i * 4]) + tint_r * inner_a * (1.0 - base_a)).clamp(0.0, 255.0);
        let out_g =
            (f32::from(aura[i * 4 + 1]) + tint_g * inner_a * (1.0 - base_a)).clamp(0.0, 255.0);
        let out_b =
            (f32::from(aura[i * 4 + 2]) + tint_b * inner_a * (1.0 - base_a)).clamp(0.0, 255.0);
        let max_c = out_a * 255.0;
        aura[i * 4] = out_r.min(max_c).round() as u8;
        aura[i * 4 + 1] = out_g.min(max_c).round() as u8;
        aura[i * 4 + 2] = out_b.min(max_c).round() as u8;
        aura[i * 4 + 3] = max_c.round() as u8;
    }
    aura
}

#[allow(clippy::too_many_arguments)]
fn blit_aura_premul(
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    center_x: f32,
    center_y: f32,
    scale_factor: f32,
) {
    let inv_scale = 1.0 / scale_factor.clamp(0.55, 1.25);
    let half_sw = src_w as f32 * 0.5;
    let half_sh = src_h as f32 * 0.5;
    let draw_half_w = half_sw * scale_factor;
    let draw_half_h = half_sh * scale_factor;

    let x0 = ((center_x - draw_half_w).floor() as isize).clamp(0, dst_w as isize) as usize;
    let x1 = ((center_x + draw_half_w).ceil() as isize).clamp(0, dst_w as isize) as usize;
    let y0 = ((center_y - draw_half_h).floor() as isize).clamp(0, dst_h as isize) as usize;
    let y1 = ((center_y + draw_half_h).ceil() as isize).clamp(0, dst_h as isize) as usize;

    for y in y0..y1 {
        let sy_f = (y as f32 - center_y) * inv_scale + half_sh;
        if sy_f < 0.0 || sy_f >= (src_h - 1) as f32 {
            continue;
        }
        let sy = sy_f as usize;
        let fy = sy_f - sy as f32;
        let row0 = sy * src_w * 4;
        let row1 = (sy + 1) * src_w * 4;
        let dst_row = y * dst_w * 4;
        for x in x0..x1 {
            let sx_f = (x as f32 - center_x) * inv_scale + half_sw;
            if sx_f < 0.0 || sx_f >= (src_w - 1) as f32 {
                continue;
            }
            let sx = sx_f as usize;
            let fx = sx_f - sx as f32;
            let i00 = row0 + sx * 4;
            let i10 = i00 + 4;
            let i01 = row1 + sx * 4;
            let i11 = i01 + 4;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let out = dst_row + x * 4;
            for c in 0..4 {
                let val = f32::from(src[i00 + c]) * w00
                    + f32::from(src[i10 + c]) * w10
                    + f32::from(src[i01 + c]) * w01
                    + f32::from(src[i11 + c]) * w11;
                dst[out + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native macOS AppKit / CoreGraphics Floating Overlay Window (Main Thread)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod macos_window {
    use std::ffi::{CStr, c_char, c_void};
    use std::mem::transmute;
    use std::ptr;
    use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
    use std::time::{Duration, Instant};

    use super::{
        BASE_SPRITE_SIZE, CursorCmd, CursorVisualState, FRAME_INTERVAL, MacCursorMode,
        MacCursorPhysics, MacCursorRenderer,
    };

    type Id = *mut c_void;
    type Sel = *const c_void;
    type Class = *const c_void;
    type CFTypeRef = *const c_void;
    type CGImageRef = *const c_void;
    type CGColorSpaceRef = *const c_void;
    type CGDataProviderRef = *const c_void;
    type CGDisplayModeRef = *const c_void;

    const NS_APPLICATION_ACTIVATION_POLICY_ACCESSORY: isize = 1;
    const NS_WINDOW_STYLE_MASK_BORDERLESS: usize = 0;
    const NS_BACKING_STORE_BUFFERED: usize = 2;
    const NS_WINDOW_SHARING_NONE: usize = 0;
    // Above fullscreen apps, menus, and Dock (NSScreenSaverWindowLevel = 1000)
    const OVERLAY_WINDOW_LEVEL: isize = 1000;
    // CanJoinAllSpaces (1<<0) | Stationary (1<<4) | IgnoresCycle (1<<6) | FullScreenAuxiliary (1<<8)
    const OVERLAY_COLLECTION_BEHAVIOR: usize = (1 << 0) | (1 << 4) | (1 << 6) | (1 << 8);
    // kCGImageAlphaPremultipliedLast (1) | kCGBitmapByteOrderDefault (0)
    const K_CG_BITMAP_RGBA_PREMUL: u32 = 1;

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> Class;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "QuartzCore", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFAllocatorDefault: CFTypeRef;
        static kCFRunLoopDefaultMode: CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
        fn CFDataCreate(alloc: CFTypeRef, bytes: *const u8, length: isize) -> CFTypeRef;
        fn CFRunLoopRunInMode(
            mode: CFTypeRef,
            seconds: f64,
            return_after_source_handled: bool,
        ) -> i32;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGMainDisplayID() -> u32;
        fn CGDisplayBounds(display: u32) -> CGRect;
        fn CGDisplayCopyDisplayMode(display: u32) -> CGDisplayModeRef;
        fn CGDisplayModeGetWidth(mode: CGDisplayModeRef) -> usize;
        fn CGDisplayModeGetPixelWidth(mode: CGDisplayModeRef) -> usize;
        fn CGDisplayModeRelease(mode: CGDisplayModeRef);
        fn CGColorSpaceCreateDeviceRGB() -> CGColorSpaceRef;
        fn CGColorSpaceRelease(space: CGColorSpaceRef);
        fn CGDataProviderCreateWithCFData(data: CFTypeRef) -> CGDataProviderRef;
        fn CGDataProviderRelease(provider: CGDataProviderRef);
        fn CGImageCreate(
            width: usize,
            height: usize,
            bits_per_component: usize,
            bits_per_pixel: usize,
            bytes_per_row: usize,
            space: CGColorSpaceRef,
            bitmap_info: u32,
            provider: CGDataProviderRef,
            decode: *const f64,
            should_interpolate: bool,
            intent: i32,
        ) -> CGImageRef;
        fn CGImageRelease(image: CGImageRef);
    }

    unsafe fn cls(name: &'static CStr) -> Id {
        unsafe { objc_getClass(name.as_ptr()) as Id }
    }

    unsafe fn sel(name: &'static CStr) -> Sel {
        unsafe { sel_registerName(name.as_ptr()) }
    }

    unsafe fn msg0_id(obj: Id, s: Sel) -> Id {
        unsafe {
            let f: extern "C" fn(Id, Sel) -> Id = transmute(objc_msgSend as *const ());
            f(obj, s)
        }
    }

    unsafe fn msg0_void(obj: Id, s: Sel) {
        unsafe {
            let f: extern "C" fn(Id, Sel) = transmute(objc_msgSend as *const ());
            f(obj, s);
        }
    }

    unsafe fn msg1_bool(obj: Id, s: Sel, v: bool) {
        unsafe {
            let f: extern "C" fn(Id, Sel, bool) = transmute(objc_msgSend as *const ());
            f(obj, s, v);
        }
    }

    unsafe fn msg1_isize(obj: Id, s: Sel, v: isize) {
        unsafe {
            let f: extern "C" fn(Id, Sel, isize) = transmute(objc_msgSend as *const ());
            f(obj, s, v);
        }
    }

    unsafe fn msg1_isize_bool(obj: Id, s: Sel, v: isize) -> bool {
        unsafe {
            let f: extern "C" fn(Id, Sel, isize) -> bool = transmute(objc_msgSend as *const ());
            f(obj, s, v)
        }
    }

    unsafe fn msg1_usize(obj: Id, s: Sel, v: usize) {
        unsafe {
            let f: extern "C" fn(Id, Sel, usize) = transmute(objc_msgSend as *const ());
            f(obj, s, v);
        }
    }

    unsafe fn msg1_f64(obj: Id, s: Sel, v: f64) {
        unsafe {
            let f: extern "C" fn(Id, Sel, f64) = transmute(objc_msgSend as *const ());
            f(obj, s, v);
        }
    }

    unsafe fn msg1_id(obj: Id, s: Sel, arg: Id) {
        unsafe {
            let f: extern "C" fn(Id, Sel, Id) = transmute(objc_msgSend as *const ());
            f(obj, s, arg);
        }
    }

    unsafe fn msg1_point(obj: Id, s: Sel, pt: CGPoint) {
        unsafe {
            let f: extern "C" fn(Id, Sel, CGPoint) = transmute(objc_msgSend as *const ());
            f(obj, s, pt);
        }
    }

    unsafe fn init_window(
        win: Id,
        rect: CGRect,
        style: usize,
        backing: usize,
        defer: bool,
    ) -> Id {
        unsafe {
            let f: extern "C" fn(Id, Sel, CGRect, usize, usize, bool) -> Id =
                transmute(objc_msgSend as *const ());
            f(
                win,
                sel(c"initWithContentRect:styleMask:backing:defer:"),
                rect,
                style,
                backing,
                defer,
            )
        }
    }

    fn primary_display_metrics() -> (f64, f32) {
        unsafe {
            let main_id = CGMainDisplayID();
            let bounds = CGDisplayBounds(main_id);
            let height = if bounds.size.height.is_finite() && bounds.size.height > 100.0 {
                bounds.size.height
            } else {
                900.0
            };
            let mode = CGDisplayCopyDisplayMode(main_id);
            let scale = if !mode.is_null() {
                let pt_w = CGDisplayModeGetWidth(mode);
                let px_w = CGDisplayModeGetPixelWidth(mode);
                CGDisplayModeRelease(mode);
                if pt_w > 0 && px_w > 0 {
                    (px_w as f32 / pt_w as f32).clamp(1.0, 4.0)
                } else {
                    2.0
                }
            } else {
                2.0
            };
            (height, scale)
        }
    }

    struct OverlayWindow {
        window: Id,
        layer: Id,
        color_space: CGColorSpaceRef,
        logical_size: f64,
        shown: bool,
    }

    impl OverlayWindow {
        unsafe fn create(scale: f32) -> Option<Self> {
            unsafe {
                let ns_app_cls = cls(c"NSApplication");
                if ns_app_cls.is_null() {
                    return None;
                }
                let app = msg0_id(ns_app_cls, sel(c"sharedApplication"));
                if app.is_null() {
                    return None;
                }
                let _ = msg1_isize_bool(
                    app,
                    sel(c"setActivationPolicy:"),
                    NS_APPLICATION_ACTIVATION_POLICY_ACCESSORY,
                );
                msg0_void(app, sel(c"finishLaunching"));

                let ns_window_cls = cls(c"NSWindow");
                let win_alloc = msg0_id(ns_window_cls, sel(c"alloc"));
                if win_alloc.is_null() {
                    return None;
                }
                let logical_size = f64::from(BASE_SPRITE_SIZE);
                let rect = CGRect {
                    origin: CGPoint { x: -500.0, y: -500.0 },
                    size: CGSize {
                        width: logical_size,
                        height: logical_size,
                    },
                };
                let window = init_window(
                    win_alloc,
                    rect,
                    NS_WINDOW_STYLE_MASK_BORDERLESS,
                    NS_BACKING_STORE_BUFFERED,
                    false,
                );
                if window.is_null() {
                    return None;
                }

                let clear_color = msg0_id(cls(c"NSColor"), sel(c"clearColor"));
                msg1_bool(window, sel(c"setOpaque:"), false);
                msg1_id(window, sel(c"setBackgroundColor:"), clear_color);
                msg1_bool(window, sel(c"setHasShadow:"), false);
                msg1_bool(window, sel(c"setIgnoresMouseEvents:"), true);
                msg1_isize(window, sel(c"setLevel:"), OVERLAY_WINDOW_LEVEL);
                msg1_usize(
                    window,
                    sel(c"setCollectionBehavior:"),
                    OVERLAY_COLLECTION_BEHAVIOR,
                );
                msg1_usize(window, sel(c"setSharingType:"), NS_WINDOW_SHARING_NONE);
                msg1_bool(window, sel(c"setReleasedWhenClosed:"), false);

                let content_view = msg0_id(window, sel(c"contentView"));
                if content_view.is_null() {
                    return None;
                }
                msg1_bool(content_view, sel(c"setWantsLayer:"), true);
                let layer = msg0_id(content_view, sel(c"layer"));
                if layer.is_null() {
                    return None;
                }
                msg1_f64(layer, sel(c"setContentsScale:"), f64::from(scale));

                let color_space = CGColorSpaceCreateDeviceRGB();
                if color_space.is_null() {
                    return None;
                }

                Some(Self {
                    window,
                    layer,
                    color_space,
                    logical_size,
                    shown: false,
                })
            }
        }

        unsafe fn hide(&mut self) {
            if self.shown {
                unsafe {
                    msg1_id(self.window, sel(c"orderOut:"), ptr::null_mut());
                }
                self.shown = false;
            }
        }

        unsafe fn present(
            &mut self,
            renderer: &MacCursorRenderer,
            state: &CursorVisualState,
            primary_height: f64,
        ) {
            if state.opacity <= 0.002 {
                unsafe { self.hide() };
                return;
            }
            let rgba = renderer.render_rgba(state);
            let size = renderer.sprite_size() as usize;

            unsafe {
                let cf_data = CFDataCreate(kCFAllocatorDefault, rgba.as_ptr(), rgba.len() as isize);
                if cf_data.is_null() {
                    return;
                }
                let provider = CGDataProviderCreateWithCFData(cf_data);
                CFRelease(cf_data);
                if provider.is_null() {
                    return;
                }
                let cg_image = CGImageCreate(
                    size,
                    size,
                    8,
                    32,
                    size * 4,
                    self.color_space,
                    K_CG_BITMAP_RGBA_PREMUL,
                    provider,
                    ptr::null(),
                    true,
                    0,
                );
                CGDataProviderRelease(provider);
                if cg_image.is_null() {
                    return;
                }

                let ca_tx = cls(c"CATransaction");
                msg0_void(ca_tx, sel(c"begin"));
                msg1_bool(ca_tx, sel(c"setDisableActions:"), true);

                let half = self.logical_size * 0.5;
                let origin = CGPoint {
                    x: f64::from(state.x) - half,
                    y: primary_height - f64::from(state.y) - half,
                };
                msg1_point(self.window, sel(c"setFrameOrigin:"), origin);
                msg1_id(self.layer, sel(c"setContents:"), cg_image as Id);
                if !self.shown {
                    msg0_void(self.window, sel(c"orderFrontRegardless"));
                    self.shown = true;
                }
                msg0_void(ca_tx, sel(c"commit"));
                CGImageRelease(cg_image);
            }
        }
    }

    impl Drop for OverlayWindow {
        fn drop(&mut self) {
            unsafe {
                self.hide();
                if !self.color_space.is_null() {
                    CGColorSpaceRelease(self.color_space);
                }
            }
        }
    }

    /// Run the main-thread AppKit floating liquid-glass cursor overlay loop until `CursorCmd::Shutdown`.
    pub fn run_macos_cursor_loop(rx: Receiver<CursorCmd>, mode: MacCursorMode) {
        if mode == MacCursorMode::Disabled {
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    CursorCmd::MoveTo {
                        waiter: Some(w), ..
                    } => {
                        let _ = w.try_send(());
                    }
                    CursorCmd::Shutdown => break,
                    _ => {}
                }
            }
            return;
        }

        let init_pool = unsafe { objc_autoreleasePoolPush() };
        let (mut primary_height, scale) = primary_display_metrics();
        let mut overlay = unsafe { OverlayWindow::create(scale) };
        if overlay.is_none() {
            tracing::warn!("Failed creating macOS virtual cursor NSWindow; continuing headless");
        } else {
            tracing::info!(
                scale,
                primary_height,
                "macOS liquid-glass virtual cursor overlay initialized"
            );
        }
        let renderer = MacCursorRenderer::new(scale);
        let mut physics = MacCursorPhysics::new(mode);
        let mut waiters: Vec<SyncSender<()>> = Vec::new();
        let mut last_tick = Instant::now();
        let mut last_metrics_check = Instant::now();
        unsafe { objc_autoreleasePoolPop(init_pool) };

        loop {
            let pool = unsafe { objc_autoreleasePoolPush() };

            // Block longer when hidden/idle to keep CPU usage near 0%,
            // or pace at ~60 Hz while visible/animating.
            let timeout = if physics.is_visible() || physics.is_animating() {
                FRAME_INTERVAL
            } else {
                Duration::from_millis(50)
            };

            let mut shutdown = false;
            match rx.recv_timeout(timeout) {
                Ok(cmd) => {
                    if apply_cmd(cmd, &mut physics, &mut waiters) {
                        shutdown = true;
                    }
                    while let Ok(next) = rx.try_recv() {
                        if apply_cmd(next, &mut physics, &mut waiters) {
                            shutdown = true;
                            break;
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    shutdown = true;
                }
            }

            if shutdown {
                for w in waiters.drain(..) {
                    let _ = w.try_send(());
                }
                if let Some(ov) = overlay.as_mut() {
                    unsafe { ov.hide() };
                }
                unsafe { objc_autoreleasePoolPop(pool) };
                break;
            }

            let now = Instant::now();
            let dt = now.saturating_duration_since(last_tick).as_secs_f32();
            last_tick = now;

            if now.saturating_duration_since(last_metrics_check) > Duration::from_secs(2) {
                let (h, _) = primary_display_metrics();
                primary_height = h;
                last_metrics_check = now;
            }

            physics.advance(dt);

            if !waiters.is_empty() && physics.is_position_settled() {
                for w in waiters.drain(..) {
                    let _ = w.try_send(());
                }
            }

            if let Some(ov) = overlay.as_mut() {
                let vis = physics.visual_state();
                if physics.is_visible() {
                    unsafe { ov.present(&renderer, &vis, primary_height) };
                } else {
                    unsafe { ov.hide() };
                }
            }

            // Pump AppKit/CoreFoundation runloop briefly so WindowServer commits our layer immediately.
            unsafe {
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.001, false);
                objc_autoreleasePoolPop(pool);
            }
        }
    }

    fn apply_cmd(
        cmd: CursorCmd,
        physics: &mut MacCursorPhysics,
        waiters: &mut Vec<SyncSender<()>>,
    ) -> bool {
        match cmd {
            CursorCmd::MoveTo { x, y, waiter } => {
                physics.move_to(x, y);
                if let Some(w) = waiter {
                    if physics.is_position_settled() {
                        let _ = w.try_send(());
                    } else {
                        waiters.push(w);
                    }
                }
                false
            }
            CursorCmd::ClickPulse { x, y } => {
                physics.click_pulse(x, y);
                false
            }
            CursorCmd::SetPressed(pressed) => {
                physics.set_pressed(pressed);
                false
            }
            CursorCmd::Hide => {
                physics.hide_immediately();
                for w in waiters.drain(..) {
                    let _ = w.try_send(());
                }
                false
            }
            CursorCmd::Shutdown => true,
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_window::run_macos_cursor_loop;

#[cfg(not(target_os = "macos"))]
pub fn run_macos_cursor_loop(rx: Receiver<CursorCmd>, _mode: MacCursorMode) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            CursorCmd::MoveTo {
                waiter: Some(w), ..
            } => {
                let _ = w.try_send(());
            }
            CursorCmd::Shutdown => break,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_non_empty_liquid_glass_cursor_rgba() {
        let mut physics = MacCursorPhysics::new(MacCursorMode::Animated);
        physics.move_to(200.0, 200.0);
        physics.move_to(650.0, 420.0);
        for _ in 0..30 {
            physics.advance(0.016);
        }
        let renderer = MacCursorRenderer::new(2.0);
        let vis = physics.visual_state();
        assert!(vis.opacity > 0.5);
        let rgba = renderer.render_rgba(&vis);
        assert_eq!(
            rgba.len(),
            (renderer.sprite_size() * renderer.sprite_size() * 4) as usize
        );
        assert!(rgba.chunks_exact(4).any(|px| px[3] > 180));
    }

    #[test]
    fn parses_cursor_mode_env_values() {
        assert_eq!(parse_cursor_mode(None), MacCursorMode::Animated);
        assert_eq!(parse_cursor_mode(Some("animated")), MacCursorMode::Animated);
        assert_eq!(parse_cursor_mode(Some("instant")), MacCursorMode::Instant);
        assert_eq!(parse_cursor_mode(Some("disabled")), MacCursorMode::Disabled);
        assert_eq!(parse_cursor_mode(Some("off")), MacCursorMode::Disabled);
    }
}
