//! Deterministic HUD state machine, cursor choreography, speech lifecycle, and drag/resize.

use std::collections::VecDeque;

use crate::assets::MascotPose;
use crate::config::{clamp_layout, HudLayoutConfig, MAX_RING_DIAMETER, MIN_RING_DIAMETER};
use crate::protocol::{
    parse_scroll_direction, resolve_pointer_target, AgentVisualState, LlmChannel,
    PointerActionKind, ServerMessage,
};

pub const WAKE_MS: u64 = 180;
pub const TAKEOVER_MS: u64 = 1_200;
pub const ABORT_MS: u64 = 2_400;
pub const POSE_MIN_HOLD_MS: u64 = 900;
pub const POSE_CROSSFADE_MS: u64 = 260;
pub const GLIDE_MS: u64 = 150;
pub const RETURN_DELAY_MS: u64 = 1_600;
pub const RETURN_GLIDE_MS: u64 = 420;
pub const TRAIL_TTL_MS: u64 = 180;
pub const RIPPLE_TTL_MS: u64 = 280;
pub const SCROLL_TTL_MS: u64 = 260;
pub const CLICK_PULSE_MS: u64 = 120;
pub const TYPE_HINT_TTL_MS: u64 = 650;
pub const DRAG_HINT_TTL_MS: u64 = 450;
pub const SPEECH_UNFOLD_MS: u64 = 180;
pub const SPEECH_COLLAPSE_MS: u64 = 200;
pub const SCREEN_MARGIN: f32 = 20.0;
pub const WHEEL_STEP_PX: f32 = 8.0;
pub const SPEECH_OFFSET_X: f32 = 24.0;
pub const SPEECH_OFFSET_Y: f32 = 18.0;
pub const STAGE_OFFSET_X: f32 = 240.0;
pub const STAGE_OFFSET_Y: f32 = 120.0;
pub const MAX_SPEECH_WIDTH: f32 = 460.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }

    pub fn intersects(&self, other: &Rect) -> bool {
        self.x < other.x + other.w
            && self.x + self.w > other.x
            && self.y < other.y + other.h
            && self.y + self.h > other.y
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MascotVisualState {
    Disconnected,
    Idle,
    Listening,
    Thinking,
    Acting,
    Takeover,
    Abort,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointerInputEvent {
    Enter,
    Leave,
    Motion(f32, f32),
    ButtonLeftDown,
    ButtonLeftUp,
    WheelDelta(f32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrailSample {
    pub x: f32,
    pub y: f32,
    pub freshness: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClickRipple {
    pub x: f32,
    pub y: f32,
    pub progress: f32,
    pub right_btn: bool,
    pub double: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollHint {
    pub x: f32,
    pub y: f32,
    pub dir: i8,
    pub freshness: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CursorMode {
    Idle,
    Transit { target: (f32, f32) },
    TargetLock,
    ClickPulse(f32),
    Typing(f32),
    Dragging,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpeechPhase {
    Hidden,
    Unfolding(f32),
    Streaming,
    Holding,
    Collapsing(f32),
}

struct GlideAnim {
    from: (f32, f32),
    to: (f32, f32),
    start_ms: u64,
    dur_ms: u64,
    returning_home: bool,
}

struct RawTrail {
    x: f32,
    y: f32,
    at_ms: u64,
}

struct RawRipple {
    x: f32,
    y: f32,
    at_ms: u64,
    right_btn: bool,
    double: bool,
}

struct RawScroll {
    x: f32,
    y: f32,
    dir: i8,
    at_ms: u64,
}

pub struct HudState {
    pub mon_w: f32,
    pub mon_h: f32,
    pub mascot_cx: f32,
    pub mascot_cy: f32,
    pub ring_diameter: f32,
    pub mascot_opacity: f32,
    pub mascot_hovered: bool,
    pub mascot_state: MascotVisualState,
    pub ring_angle: f32,
    pub ring_target_angle: f32,
    pub pose_blend: f32,
    pub voice_level: f32,
    pub voice_active: bool,
    pub tts_speaking: bool,
    pub show_reasoning: bool,
    pub reasoning_text: String,
    pub output_text: String,
    pub speech_phase: SpeechPhase,
    pub caret_blink_phase: f32,
    pub cursor_visible: bool,
    pub cursor_pos: (f32, f32),
    pub cursor_mode: CursorMode,
    pub trail: Vec<TrailSample>,
    pub ripples: Vec<ClickRipple>,
    pub scroll_hint: Option<ScrollHint>,
    displayed_pose: MascotPose,
    prev_pose: Option<MascotPose>,
    pose_changed_ms: u64,
    revealed_chars: usize,
    reveal_accum: f32,
    pending_hold_after_reveal: bool,
    click_pulse_until_ms: Option<u64>,
    type_hint_until_ms: Option<u64>,
    drag_hint_until_ms: Option<u64>,
    target_opacity: f32,
    last_tick_ms: Option<u64>,
    state_until_ms: Option<u64>,
    glide: Option<GlideAnim>,
    pending_glide: Option<(f32, f32)>,
    mouse_button_held: bool,
    last_cursor_action_ms: Option<u64>,
    cursor_launched_this_task: bool,
    speech_phase_start_ms: u64,
    speech_hold_ms: u64,
    speech_box_pos: Option<(f32, f32)>,
    speech_on_right: Option<bool>,
    speech_below: Option<bool>,
    speech_anchor_cursor: Option<(f32, f32)>,
    speech_locked_w: f32,
    raw_trail: VecDeque<RawTrail>,
    raw_ripples: Vec<RawRipple>,
    raw_scroll: Option<RawScroll>,
    dragging: bool,
    drag_offset: (f32, f32),
    last_pointer_pos: Option<(f32, f32)>,
    layout_dirty: Option<HudLayoutConfig>,
}

fn ease_out_cubic(t: f32) -> f32 {
    let inv = 1.0 - t.clamp(0.0, 1.0);
    1.0 - inv * inv * inv
}

fn ease_in_cubic(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * c
}

pub fn speech_hold_duration_ms(text_len: usize) -> u64 {
    let extra = (text_len as u64).saturating_mul(35);
    4_500u64.saturating_add(extra).clamp(5_000, 14_000)
}

impl HudState {
    pub fn new(mon_w: f32, mon_h: f32, layout: HudLayoutConfig) -> Self {
        let clamped = clamp_layout(layout, mon_w, mon_h);
        Self {
            mon_w: mon_w.max(1.0),
            mon_h: mon_h.max(1.0),
            mascot_cx: clamped.cx,
            mascot_cy: clamped.cy,
            ring_diameter: clamped.ring_diameter,
            mascot_opacity: 0.30,
            mascot_hovered: false,
            mascot_state: MascotVisualState::Disconnected,
            ring_angle: 0.0,
            ring_target_angle: 0.0,
            pose_blend: 1.0,
            voice_level: 0.0,
            voice_active: false,
            tts_speaking: false,
            show_reasoning: false,
            reasoning_text: String::new(),
            output_text: String::new(),
            speech_phase: SpeechPhase::Hidden,
            caret_blink_phase: 0.0,
            cursor_visible: false,
            cursor_pos: (clamped.cx, clamped.cy),
            cursor_mode: CursorMode::Idle,
            trail: Vec::new(),
            ripples: Vec::new(),
            scroll_hint: None,
            displayed_pose: MascotPose::Idle,
            prev_pose: None,
            pose_changed_ms: 0,
            revealed_chars: 0,
            reveal_accum: 0.0,
            pending_hold_after_reveal: false,
            click_pulse_until_ms: None,
            type_hint_until_ms: None,
            drag_hint_until_ms: None,
            target_opacity: 0.30,
            last_tick_ms: None,
            state_until_ms: None,
            glide: None,
            pending_glide: None,
            mouse_button_held: false,
            last_cursor_action_ms: None,
            cursor_launched_this_task: false,
            speech_phase_start_ms: 0,
            speech_hold_ms: 5_000,
            speech_box_pos: None,
            speech_on_right: None,
            speech_below: None,
            speech_anchor_cursor: None,
            speech_locked_w: 0.0,
            raw_trail: VecDeque::new(),
            raw_ripples: Vec::new(),
            raw_scroll: None,
            dragging: false,
            drag_offset: (0.0, 0.0),
            last_pointer_pos: None,
            layout_dirty: None,
        }
    }

    pub fn resize_monitor(&mut self, mon_w: f32, mon_h: f32) {
        self.mon_w = mon_w.max(1.0);
        self.mon_h = mon_h.max(1.0);
        let c = clamp_layout(
            HudLayoutConfig { cx: self.mascot_cx, cy: self.mascot_cy, ring_diameter: self.ring_diameter },
            self.mon_w,
            self.mon_h,
        );
        self.mascot_cx = c.cx;
        self.mascot_cy = c.cy;
        self.ring_diameter = c.ring_diameter;
    }

    fn desired_pose(&self) -> MascotPose {
        if matches!(self.speech_phase, SpeechPhase::Unfolding(_) | SpeechPhase::Streaming)
            && self.mascot_state == MascotVisualState::Thinking
        {
            return self.displayed_pose;
        }
        match self.mascot_state {
            MascotVisualState::Disconnected
            | MascotVisualState::Idle
            | MascotVisualState::Listening
            | MascotVisualState::Done => MascotPose::Idle,
            MascotVisualState::Thinking => MascotPose::Thinking,
            MascotVisualState::Acting => MascotPose::Working,
            MascotVisualState::Takeover => MascotPose::Takeover,
            MascotVisualState::Abort => MascotPose::Abort,
        }
    }

    pub fn mascot_pose(&self) -> MascotPose {
        self.displayed_pose
    }

    pub fn prev_mascot_pose(&self) -> Option<MascotPose> {
        if self.pose_blend < 0.999 {
            self.prev_pose
        } else {
            None
        }
    }

    pub fn visible_output_text(&self) -> &str {
        if self.revealed_chars == 0 {
            return "";
        }
        match self.output_text.char_indices().nth(self.revealed_chars) {
            Some((idx, _)) => &self.output_text[..idx],
            None => self.output_text.as_str(),
        }
    }

    pub fn is_revealing_text(&self) -> bool {
        self.revealed_chars < self.output_text.chars().count()
    }

    pub fn mascot_hit_rect(&self) -> Rect {
        let r = self.ring_diameter * 0.5;
        Rect { x: self.mascot_cx - r, y: self.mascot_cy - r, w: self.ring_diameter, h: self.ring_diameter }
    }

    pub fn mascot_interactive_rect(&self) -> Rect {
        if self.mascot_state == MascotVisualState::Acting && !self.dragging {
            Rect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 }
        } else {
            self.mascot_hit_rect()
        }
    }

    pub fn is_dragging(&self) -> bool {
        self.dragging
    }

    pub fn take_layout_dirty(&mut self) -> Option<HudLayoutConfig> {
        self.layout_dirty.take()
    }

    pub fn apply_disconnected(&mut self, _now_ms: u64) {
        self.mascot_state = MascotVisualState::Disconnected;
        self.target_opacity = 0.30;
        self.voice_active = false;
        self.voice_level = 0.0;
        self.tts_speaking = false;
        self.state_until_ms = None;
        self.clear_speech_and_cursor();
    }

    fn clear_speech_and_cursor(&mut self) {
        self.reasoning_text.clear();
        self.output_text.clear();
        self.revealed_chars = 0;
        self.reveal_accum = 0.0;
        self.pending_hold_after_reveal = false;
        self.speech_phase = SpeechPhase::Hidden;
        self.tts_speaking = false;
        self.speech_box_pos = None;
        self.speech_on_right = None;
        self.speech_below = None;
        self.speech_anchor_cursor = None;
        self.speech_locked_w = 0.0;
        self.cursor_visible = false;
        self.cursor_mode = CursorMode::Idle;
        self.cursor_launched_this_task = false;
        self.glide = None;
        self.pending_glide = None;
        self.mouse_button_held = false;
        self.raw_trail.clear();
        self.trail.clear();
        self.raw_ripples.clear();
        self.ripples.clear();
        self.raw_scroll = None;
        self.scroll_hint = None;
        self.click_pulse_until_ms = None;
        self.type_hint_until_ms = None;
        self.drag_hint_until_ms = None;
        self.last_cursor_action_ms = None;
    }

    fn start_glide(&mut self, to: (f32, f32), now_ms: u64, dur_ms: u64, returning_home: bool) {
        let from = if self.cursor_visible {
            self.cursor_pos
        } else {
            (self.mascot_cx, self.mascot_cy)
        };
        self.cursor_visible = true;
        self.cursor_pos = from;
        self.glide = Some(GlideAnim { from, to, start_ms: now_ms, dur_ms, returning_home });
        if !returning_home {
            self.cursor_launched_this_task = true;
            self.last_cursor_action_ms = Some(now_ms);
        }
    }

    pub fn staging_point(&self) -> (f32, f32) {
        let ix = if self.mascot_cx > self.mon_w * 0.5 { -STAGE_OFFSET_X } else { STAGE_OFFSET_X };
        let iy = if self.mascot_cy > self.mon_h * 0.5 { -STAGE_OFFSET_Y } else { STAGE_OFFSET_Y };
        (
            (self.mascot_cx + ix).clamp(SCREEN_MARGIN, (self.mon_w - SCREEN_MARGIN).max(SCREEN_MARGIN)),
            (self.mascot_cy + iy).clamp(SCREEN_MARGIN, (self.mon_h - SCREEN_MARGIN).max(SCREEN_MARGIN)),
        )
    }

    fn set_visual_state(&mut self, st: AgentVisualState, detail: &str, now_ms: u64) {
        self.state_until_ms = None;
        match st {
            AgentVisualState::Disconnected => self.apply_disconnected(now_ms),
            AgentVisualState::Idle => {
                if detail == "Остановлено" || detail.eq_ignore_ascii_case("Stopped") {
                    self.mascot_state = MascotVisualState::Takeover;
                    self.target_opacity = 1.0;
                    self.state_until_ms = Some(now_ms + TAKEOVER_MS);
                    if !matches!(self.speech_phase, SpeechPhase::Hidden | SpeechPhase::Collapsing(_)) {
                        self.speech_phase = SpeechPhase::Collapsing(0.0);
                        self.speech_phase_start_ms = now_ms;
                    }
                } else {
                    if matches!(self.speech_phase, SpeechPhase::Unfolding(_) | SpeechPhase::Streaming) {
                        self.speech_phase = SpeechPhase::Collapsing(0.0);
                        self.speech_phase_start_ms = now_ms;
                    }
                    if self.voice_active {
                        self.mascot_state = MascotVisualState::Listening;
                        self.target_opacity = 1.0;
                    } else {
                        self.mascot_state = MascotVisualState::Idle;
                        self.target_opacity = 0.60;
                    }
                }
            }
            AgentVisualState::Listening => {
                self.mascot_state = MascotVisualState::Listening;
                self.target_opacity = 1.0;
            }
            AgentVisualState::Thinking => {
                self.mascot_state = MascotVisualState::Thinking;
                self.target_opacity = 1.0;
            }
            AgentVisualState::Acting => {
                self.mascot_state = MascotVisualState::Acting;
                self.target_opacity = 1.0;
            }
            AgentVisualState::Done => {
                self.mascot_state = MascotVisualState::Done;
                self.target_opacity = 1.0;
            }
            AgentVisualState::Error => {
                self.mascot_state = MascotVisualState::Abort;
                self.target_opacity = 1.0;
                self.state_until_ms = Some(now_ms + ABORT_MS);
            }
        }
    }

    fn ensure_cursor_for_speech(&mut self, now_ms: u64) {
        let returning = self.glide.as_ref().is_some_and(|g| g.returning_home);
        if !self.cursor_launched_this_task || !self.cursor_visible || returning {
            let pt = self.staging_point();
            self.start_glide(pt, now_ms, GLIDE_MS, false);
        }
    }

    fn begin_or_stream_speech(&mut self, now_ms: u64) {
        self.ensure_cursor_for_speech(now_ms);
        match self.speech_phase {
            SpeechPhase::Hidden | SpeechPhase::Collapsing(_) => {
                self.speech_phase = SpeechPhase::Unfolding(0.0);
                self.speech_phase_start_ms = now_ms;
            }
            SpeechPhase::Holding => {
                self.speech_phase = SpeechPhase::Streaming;
            }
            SpeechPhase::Unfolding(_) | SpeechPhase::Streaming => {}
        }
    }

    pub fn apply_message(&mut self, msg: ServerMessage, now_ms: u64) {
        match msg {
            ServerMessage::Snapshot {
                state,
                show_reasoning,
                voice_active,
                voice_level,
                tts_speaking,
                reasoning,
                output_text,
                detail,
                cursor_x,
                cursor_y,
                cursor_visible,
                ..
            } => {
                self.clear_speech_and_cursor();
                self.show_reasoning = show_reasoning;
                self.voice_active = voice_active;
                self.voice_level = voice_level.clamp(0.0, 1.0);
                self.tts_speaking = tts_speaking;
                self.reasoning_text = if show_reasoning { reasoning } else { String::new() };
                self.output_text = output_text;
                self.set_visual_state(state, &detail, now_ms);
                if cursor_visible {
                    if let (Some(cx), Some(cy)) = (cursor_x, cursor_y) {
                        if cx.is_finite() && cy.is_finite() {
                            self.cursor_pos = (
                                (cx.clamp(0.0, 1000.0) / 1000.0 * self.mon_w).clamp(0.0, self.mon_w),
                                (cy.clamp(0.0, 1000.0) / 1000.0 * self.mon_h).clamp(0.0, self.mon_h),
                            );
                            self.cursor_visible = true;
                            self.cursor_launched_this_task = true;
                            self.last_cursor_action_ms = Some(now_ms);
                        }
                    }
                }
                let has_speech = !self.output_text.is_empty() || !self.reasoning_text.is_empty();
                if has_speech {
                    self.revealed_chars = self.output_text.chars().count();
                    self.reveal_accum = 0.0;
                    self.pending_hold_after_reveal = false;
                    self.begin_or_stream_speech(now_ms);
                    if state == AgentVisualState::Done || state == AgentVisualState::Error {
                        self.speech_phase = SpeechPhase::Holding;
                        self.speech_phase_start_ms = now_ms;
                        self.speech_hold_ms = speech_hold_duration_ms(self.output_text.chars().count());
                    }
                }
            }
            ServerMessage::State { state, detail, turn, task, voice_active } => {
                if let Some(va) = voice_active {
                    self.voice_active = va;
                }
                let is_new_task = state == AgentVisualState::Thinking
                    && ((turn == 0 && !task.is_empty())
                        || matches!(self.speech_phase, SpeechPhase::Holding | SpeechPhase::Collapsing(_)));
                if is_new_task {
                    self.clear_speech_and_cursor();
                }
                self.set_visual_state(state, &detail, now_ms);
            }
            ServerMessage::VoiceLevel { rms, .. } => {
                self.voice_level = rms.clamp(0.0, 1.0);
            }
            ServerMessage::Step {
                action_kind,
                label,
                raw,
                cursor_x,
                cursor_y,
                from_x,
                from_y,
                scroll_dir,
                ..
            } => {
                if action_kind == "type" {
                    self.type_hint_until_ms = Some(now_ms + TYPE_HINT_TTL_MS);
                    if self.cursor_visible {
                        self.last_cursor_action_ms = Some(now_ms);
                    }
                } else if action_kind == "drag" {
                    self.drag_hint_until_ms = Some(now_ms + DRAG_HINT_TTL_MS);
                }
                if let Some(target) = resolve_pointer_target(
                    &action_kind,
                    &label,
                    &raw,
                    cursor_x,
                    cursor_y,
                    from_x,
                    from_y,
                ) {
                    let tx = (target.x_norm / 1000.0 * self.mon_w).clamp(0.0, self.mon_w);
                    let ty = (target.y_norm / 1000.0 * self.mon_h).clamp(0.0, self.mon_h);
                    self.pending_glide = None;
                    if target.kind == PointerActionKind::Drag {
                        if let Some((fx_n, fy_n)) = target.from_norm {
                            let fx = (fx_n / 1000.0 * self.mon_w).clamp(0.0, self.mon_w);
                            let fy = (fy_n / 1000.0 * self.mon_h).clamp(0.0, self.mon_h);
                            self.start_glide((fx, fy), now_ms, (GLIDE_MS / 2).max(1), false);
                            self.pending_glide = Some((tx, ty));
                        } else {
                            self.start_glide((tx, ty), now_ms, GLIDE_MS, false);
                        }
                    } else {
                        self.start_glide((tx, ty), now_ms, GLIDE_MS, false);
                    }
                    match target.kind {
                        PointerActionKind::Click
                        | PointerActionKind::Double
                        | PointerActionKind::Triple
                        | PointerActionKind::Right
                        | PointerActionKind::Middle => {
                            self.click_pulse_until_ms = Some(now_ms + CLICK_PULSE_MS);
                            self.raw_ripples.push(RawRipple {
                                x: tx,
                                y: ty,
                                at_ms: now_ms,
                                right_btn: target.kind == PointerActionKind::Right,
                                double: matches!(target.kind, PointerActionKind::Double | PointerActionKind::Triple),
                            });
                        }
                        PointerActionKind::Scroll => {
                            let dir = scroll_dir
                                .filter(|&d| d == -1 || d == 1)
                                .or_else(|| parse_scroll_direction(&label, &raw));
                            if let Some(d) = dir {
                                self.raw_scroll = Some(RawScroll { x: tx, y: ty, dir: d, at_ms: now_ms });
                            }
                        }
                        PointerActionKind::Drag => {
                            self.drag_hint_until_ms = Some(now_ms + DRAG_HINT_TTL_MS);
                        }
                        PointerActionKind::MouseDown => {
                            self.mouse_button_held = true;
                        }
                        PointerActionKind::MouseUp => {
                            self.mouse_button_held = false;
                        }
                        _ => {}
                    }
                }
            }
            ServerMessage::LlmDelta { channel, delta, reset } => match channel {
                LlmChannel::Reasoning => {
                    if self.show_reasoning {
                        if reset {
                            self.reasoning_text = delta;
                        } else {
                            self.reasoning_text.push_str(&delta);
                        }
                        if !self.reasoning_text.is_empty() {
                            self.begin_or_stream_speech(now_ms);
                        }
                    }
                }
                LlmChannel::Answer => {
                    if reset {
                        self.output_text = delta;
                        self.revealed_chars = 0;
                        self.reveal_accum = 0.0;
                        self.pending_hold_after_reveal = false;
                    } else {
                        self.output_text.push_str(&delta);
                    }
                    if !self.output_text.is_empty() {
                        self.begin_or_stream_speech(now_ms);
                    }
                }
            },
            ServerMessage::TaskResult { status, text, .. } => {
                if status == "interrupted" {
                    let lower = text.to_lowercase();
                    if lower.contains("superseded") || lower.contains("voice correction:") {
                        return;
                    }
                    let soft_voice =
                        lower.starts_with("voice confirmed:") || lower.starts_with("voice pause:");
                    let detail = if soft_voice { "" } else { "Stopped" };
                    self.set_visual_state(AgentVisualState::Idle, detail, now_ms);
                    if !matches!(self.speech_phase, SpeechPhase::Hidden) {
                        self.speech_phase = SpeechPhase::Collapsing(0.0);
                        self.speech_phase_start_ms = now_ms;
                    }
                    return;
                }
                if !text.is_empty() && text != self.output_text {
                    self.output_text = text;
                    let total = self.output_text.chars().count();
                    self.revealed_chars = self.revealed_chars.min(total);
                }
                let is_ok = status == "done" || status == "answer";
                self.set_visual_state(
                    if is_ok { AgentVisualState::Done } else { AgentVisualState::Error },
                    "",
                    now_ms,
                );
                let total = self.output_text.chars().count();
                if total > 0 {
                    if self.revealed_chars < total {
                        self.begin_or_stream_speech(now_ms);
                        self.pending_hold_after_reveal = true;
                    } else {
                        self.ensure_cursor_for_speech(now_ms);
                        self.pending_hold_after_reveal = false;
                        self.speech_phase = SpeechPhase::Holding;
                        self.speech_phase_start_ms = now_ms;
                        self.speech_hold_ms = speech_hold_duration_ms(total);
                    }
                }
            }
            ServerMessage::SessionReset => {
                self.clear_speech_and_cursor();
                self.set_visual_state(AgentVisualState::Idle, "", now_ms);
            }
            ServerMessage::TtsState { speaking } => {
                self.tts_speaking = speaking;
                if !speaking && matches!(self.speech_phase, SpeechPhase::Holding) {
                    self.speech_phase_start_ms = now_ms;
                    self.speech_hold_ms = self.speech_hold_ms.min(2_500);
                }
            }
        }
    }

    pub fn apply_pointer(&mut self, ev: PointerInputEvent, _now_ms: u64) -> bool {
        match ev {
            PointerInputEvent::Enter => {
                let changed = !self.mascot_hovered;
                self.mascot_hovered = true;
                changed
            }
            PointerInputEvent::Leave => {
                if !self.dragging {
                    let changed = self.mascot_hovered;
                    self.mascot_hovered = false;
                    changed
                } else {
                    false
                }
            }
            PointerInputEvent::Motion(px, py) => {
                self.last_pointer_pos = Some((px, py));
                if self.dragging {
                    let c = clamp_layout(
                        HudLayoutConfig {
                            cx: px + self.drag_offset.0,
                            cy: py + self.drag_offset.1,
                            ring_diameter: self.ring_diameter,
                        },
                        self.mon_w,
                        self.mon_h,
                    );
                    self.mascot_cx = c.cx;
                    self.mascot_cy = c.cy;
                    true
                } else {
                    let next_hover = self.mascot_hit_rect().contains(px, py);
                    let changed = next_hover != self.mascot_hovered;
                    self.mascot_hovered = next_hover;
                    changed
                }
            }
            PointerInputEvent::ButtonLeftDown => {
                if self.mascot_hovered {
                    self.dragging = true;
                    self.drag_offset = self
                        .last_pointer_pos
                        .map(|(px, py)| (self.mascot_cx - px, self.mascot_cy - py))
                        .unwrap_or((0.0, 0.0));
                    true
                } else {
                    false
                }
            }
            PointerInputEvent::ButtonLeftUp => {
                if self.dragging {
                    self.dragging = false;
                    self.mascot_hovered = self
                        .last_pointer_pos
                        .is_some_and(|(px, py)| self.mascot_hit_rect().contains(px, py));
                    self.layout_dirty = Some(HudLayoutConfig {
                        cx: self.mascot_cx,
                        cy: self.mascot_cy,
                        ring_diameter: self.ring_diameter,
                    });
                    true
                } else {
                    false
                }
            }
            PointerInputEvent::WheelDelta(delta) => {
                if !self.mascot_hovered || delta == 0.0 {
                    return false;
                }
                let step = if delta > 0.0 { WHEEL_STEP_PX } else { -WHEEL_STEP_PX };
                let next_d = (self.ring_diameter + step).clamp(MIN_RING_DIAMETER, MAX_RING_DIAMETER);
                if (next_d - self.ring_diameter).abs() < f32::EPSILON {
                    return false;
                }
                let c = clamp_layout(
                    HudLayoutConfig { cx: self.mascot_cx, cy: self.mascot_cy, ring_diameter: next_d },
                    self.mon_w,
                    self.mon_h,
                );
                self.mascot_cx = c.cx;
                self.mascot_cy = c.cy;
                self.ring_diameter = c.ring_diameter;
                self.layout_dirty = Some(c);
                true
            }
        }
    }

    pub fn tick(&mut self, now_ms: u64) {
        let dt_ms = self.last_tick_ms.map(|prev| now_ms.saturating_sub(prev)).unwrap_or(16);
        self.last_tick_ms = Some(now_ms);
        let dt_s = (dt_ms as f32) / 1000.0;

        // Opacity ramp (wake ~180 ms)
        let alpha_step = dt_ms as f32 / WAKE_MS as f32;
        if self.mascot_opacity < self.target_opacity {
            self.mascot_opacity = (self.mascot_opacity + alpha_step).min(self.target_opacity);
        } else if self.mascot_opacity > self.target_opacity {
            self.mascot_opacity = (self.mascot_opacity - alpha_step * 0.7).max(self.target_opacity);
        }

        // Timed takeover / abort auto-return to idle
        if let Some(until) = self.state_until_ms {
            if now_ms >= until {
                self.state_until_ms = None;
                self.mascot_state = if self.voice_active {
                    MascotVisualState::Listening
                } else {
                    MascotVisualState::Idle
                };
                self.target_opacity = if self.voice_active { 1.0 } else { 0.60 };
            }
        }

        // Smooth mascot pose hysteresis + cross-fade (prevents twitchy pose switching)
        let want_pose = self.desired_pose();
        if want_pose != self.displayed_pose {
            let urgent = matches!(want_pose, MascotPose::Takeover | MascotPose::Abort)
                || self.mascot_state == MascotVisualState::Disconnected;
            if urgent || now_ms.saturating_sub(self.pose_changed_ms) >= POSE_MIN_HOLD_MS {
                self.prev_pose = Some(self.displayed_pose);
                self.displayed_pose = want_pose;
                self.pose_blend = 0.0;
                self.pose_changed_ms = now_ms;
            }
        }
        if self.pose_blend < 1.0 {
            self.pose_blend = (self.pose_blend + dt_ms as f32 / POSE_CROSSFADE_MS as f32).min(1.0);
            if self.pose_blend >= 1.0 {
                self.prev_pose = None;
            }
        }

        // Ring angle (smoothly damped toward cursor direction when acting)
        if self.mascot_state == MascotVisualState::Thinking {
            self.ring_angle = (self.ring_angle + dt_s * 18.0_f32.to_radians()) % std::f32::consts::TAU;
            self.ring_target_angle = self.ring_angle;
        } else if self.mascot_state == MascotVisualState::Acting && self.cursor_visible {
            let desired = (self.cursor_pos.1 - self.mascot_cy).atan2(self.cursor_pos.0 - self.mascot_cx);
            self.ring_target_angle = desired;
            let mut diff = desired - self.ring_angle;
            while diff > std::f32::consts::PI {
                diff -= std::f32::consts::TAU;
            }
            while diff < -std::f32::consts::PI {
                diff += std::f32::consts::TAU;
            }
            self.ring_angle += diff * (dt_s * 10.0).min(1.0);
        }

        // Cursor glide & trail
        if let Some(g) = &self.glide {
            let t = ((now_ms.saturating_sub(g.start_ms)) as f32 / g.dur_ms.max(1) as f32).clamp(0.0, 1.0);
            let e = ease_out_cubic(t);
            let dx = g.to.0 - g.from.0;
            let dy = g.to.1 - g.from.1;
            let dist = (dx * dx + dy * dy).sqrt().max(1.0);
            let bow = (std::f32::consts::PI * t).sin() * (dist * 0.04).min(18.0);
            let nx = -dy / dist;
            let ny = dx / dist;
            let px = g.from.0 + dx * e + nx * bow;
            let py = g.from.1 + dy * e + ny * bow;
            self.cursor_pos = (px, py);
            self.raw_trail.push_back(RawTrail { x: px, y: py, at_ms: now_ms });
            while self.raw_trail.len() > 24 {
                self.raw_trail.pop_front();
            }
            if t >= 1.0 {
                let done_return = g.returning_home;
                self.cursor_pos = g.to;
                self.glide = None;
                if done_return {
                    self.cursor_visible = false;
                    self.cursor_launched_this_task = false;
                    if self.mascot_state == MascotVisualState::Done {
                        self.mascot_state = MascotVisualState::Idle;
                        self.target_opacity = 0.60;
                    }
                } else if let Some(next_pt) = self.pending_glide.take() {
                    self.start_glide(next_pt, now_ms, GLIDE_MS, false);
                }
            }
        }

        // Update trail / ripples / scroll
        self.raw_trail.retain(|s| now_ms.saturating_sub(s.at_ms) < TRAIL_TTL_MS);
        self.trail = self
            .raw_trail
            .iter()
            .map(|s| TrailSample {
                x: s.x,
                y: s.y,
                freshness: 1.0 - (now_ms.saturating_sub(s.at_ms) as f32 / TRAIL_TTL_MS as f32),
            })
            .collect();
        self.raw_ripples.retain(|r| now_ms.saturating_sub(r.at_ms) < RIPPLE_TTL_MS);
        self.ripples = self
            .raw_ripples
            .iter()
            .map(|r| ClickRipple {
                x: r.x,
                y: r.y,
                progress: (now_ms.saturating_sub(r.at_ms) as f32 / RIPPLE_TTL_MS as f32).clamp(0.0, 1.0),
                right_btn: r.right_btn,
                double: r.double,
            })
            .collect();
        if let Some(sc) = &self.raw_scroll {
            let age = now_ms.saturating_sub(sc.at_ms);
            if age >= SCROLL_TTL_MS {
                self.raw_scroll = None;
                self.scroll_hint = None;
            } else {
                self.scroll_hint = Some(ScrollHint {
                    x: sc.x,
                    y: sc.y,
                    dir: sc.dir,
                    freshness: 1.0 - age as f32 / SCROLL_TTL_MS as f32,
                });
            }
        }

        // Expire transient cursor operational hints & compute CursorMode
        if self.click_pulse_until_ms.is_some_and(|u| now_ms >= u) {
            self.click_pulse_until_ms = None;
        }
        if self.type_hint_until_ms.is_some_and(|u| now_ms >= u) {
            self.type_hint_until_ms = None;
        }
        if self.drag_hint_until_ms.is_some_and(|u| now_ms >= u) {
            self.drag_hint_until_ms = None;
        }
        self.cursor_mode = if let Some(until) = self.click_pulse_until_ms {
            let frac = (until.saturating_sub(now_ms) as f32 / CLICK_PULSE_MS as f32).clamp(0.0, 1.0);
            CursorMode::ClickPulse(frac)
        } else if let Some(g) = &self.glide {
            if !g.returning_home {
                CursorMode::Transit { target: g.to }
            } else {
                CursorMode::Idle
            }
        } else if let Some(until) = self.type_hint_until_ms {
            let frac = (until.saturating_sub(now_ms) as f32 / TYPE_HINT_TTL_MS as f32).clamp(0.0, 1.0);
            CursorMode::Typing(frac)
        } else if self.mouse_button_held || self.drag_hint_until_ms.is_some() {
            CursorMode::Dragging
        } else if self.mascot_state == MascotVisualState::Acting {
            CursorMode::TargetLock
        } else {
            CursorMode::Idle
        };

        // Speech lifecycle + human-paced typewriter streaming
        let elapsed = now_ms.saturating_sub(self.speech_phase_start_ms);
        if matches!(self.speech_phase, SpeechPhase::Unfolding(_) | SpeechPhase::Streaming) {
            let total = self.output_text.chars().count();
            if self.revealed_chars < total {
                let backlog = total - self.revealed_chars;
                let cps = if backlog > 100 {
                    105.0
                } else if backlog > 45 {
                    72.0
                } else {
                    48.0
                };
                self.reveal_accum += dt_s * cps;
                let step = self.reveal_accum.floor() as usize;
                self.reveal_accum -= step as f32;
                let advance = step.max(if dt_ms >= 24 { 1 } else { 0 });
                self.revealed_chars = (self.revealed_chars + advance).min(total);
            }
            self.caret_blink_phase = (self.caret_blink_phase + dt_s * 2.2) % 1.0;
        }
        match self.speech_phase {
            SpeechPhase::Unfolding(_) => {
                let t = (elapsed as f32 / SPEECH_UNFOLD_MS as f32).clamp(0.0, 1.0);
                self.speech_phase = if t >= 1.0 {
                    SpeechPhase::Streaming
                } else {
                    SpeechPhase::Unfolding(ease_out_cubic(t))
                };
            }
            SpeechPhase::Streaming => {
                let total = self.output_text.chars().count();
                if self.pending_hold_after_reveal && self.revealed_chars >= total {
                    self.pending_hold_after_reveal = false;
                    self.speech_phase = SpeechPhase::Holding;
                    self.speech_phase_start_ms = now_ms;
                    self.speech_hold_ms = speech_hold_duration_ms(total);
                }
            }
            SpeechPhase::Holding => {
                if !self.tts_speaking && elapsed >= self.speech_hold_ms {
                    self.speech_phase = SpeechPhase::Collapsing(0.0);
                    self.speech_phase_start_ms = now_ms;
                }
            }
            SpeechPhase::Collapsing(_) => {
                let t = (elapsed as f32 / SPEECH_COLLAPSE_MS as f32).clamp(0.0, 1.0);
                if t >= 1.0 {
                    self.speech_phase = SpeechPhase::Hidden;
                    self.output_text.clear();
                    self.reasoning_text.clear();
                    self.revealed_chars = 0;
                    self.reveal_accum = 0.0;
                    self.pending_hold_after_reveal = false;
                    self.speech_box_pos = None;
                    self.speech_on_right = None;
                    self.speech_below = None;
                    self.speech_anchor_cursor = None;
                    self.speech_locked_w = 0.0;
                    if self.cursor_visible {
                        self.start_glide((self.mascot_cx, self.mascot_cy), now_ms, RETURN_GLIDE_MS, true);
                    }
                } else {
                    self.speech_phase = SpeechPhase::Collapsing(ease_in_cubic(t));
                }
            }
            SpeechPhase::Hidden => {}
        }

        // Auto-return cursor after idle delay when no speech is visible
        if self.cursor_visible
            && self.glide.is_none()
            && self.speech_phase == SpeechPhase::Hidden
            && self.mascot_state != MascotVisualState::Acting
        {
            if let Some(last) = self.last_cursor_action_ms {
                if now_ms.saturating_sub(last) >= RETURN_DELAY_MS {
                    self.start_glide((self.mascot_cx, self.mascot_cy), now_ms, RETURN_GLIDE_MS, true);
                }
            }
        }
    }

    pub fn needs_frame(&self) -> bool {
        self.dragging
            || self.glide.is_some()
            || !self.trail.is_empty()
            || !self.ripples.is_empty()
            || self.scroll_hint.is_some()
            || self.state_until_ms.is_some()
            || self.click_pulse_until_ms.is_some()
            || self.type_hint_until_ms.is_some()
            || self.drag_hint_until_ms.is_some()
            || self.pose_blend < 0.999
            || self.displayed_pose != self.desired_pose()
            || self.is_revealing_text()
            || (self.mascot_opacity - self.target_opacity).abs() > 0.005
            || matches!(
                self.mascot_state,
                MascotVisualState::Listening | MascotVisualState::Thinking | MascotVisualState::Acting
            )
            || matches!(
                self.speech_phase,
                SpeechPhase::Unfolding(_) | SpeechPhase::Streaming | SpeechPhase::Collapsing(_)
            )
    }

    pub fn next_timer_wait_ms(&self, now_ms: u64) -> Option<u64> {
        let mut min_wait: Option<u64> = None;
        let mut consider = |until: u64| {
            let rem = until.saturating_sub(now_ms).max(1);
            min_wait = Some(min_wait.map_or(rem, |m| m.min(rem)));
        };
        if let Some(u) = self.state_until_ms {
            consider(u);
        }
        if self.speech_phase == SpeechPhase::Holding {
            consider(self.speech_phase_start_ms.saturating_add(self.speech_hold_ms));
        }
        if self.cursor_visible
            && self.glide.is_none()
            && self.speech_phase == SpeechPhase::Hidden
            && self.mascot_state != MascotVisualState::Acting
        {
            if let Some(last) = self.last_cursor_action_ms {
                consider(last.saturating_add(RETURN_DELAY_MS));
            }
        }
        min_wait
    }

    pub fn speech_is_on_right(&self) -> bool {
        self.speech_on_right.unwrap_or(true)
    }

    pub fn speech_box_rect(&mut self, text_w: f32, text_h: f32) -> Rect {
        let (cx, cy) = self.cursor_pos;
        let w = text_w.max(self.speech_locked_w).min(MAX_SPEECH_WIDTH);
        self.speech_locked_w = w;

        let cursor_moved = self.speech_anchor_cursor.is_none_or(|(ax, ay)| {
            (cx - ax).hypot(cy - ay) > 8.0
        });
        if cursor_moved || self.speech_on_right.is_none() || self.speech_below.is_none() {
            // Lock placement side against MAX_SPEECH_WIDTH so a growing bubble never flips sides or jumps right.
            let on_right = cx + SPEECH_OFFSET_X + MAX_SPEECH_WIDTH + SCREEN_MARGIN <= self.mon_w;
            let below = cy + SPEECH_OFFSET_Y + 200.0 + SCREEN_MARGIN <= self.mon_h;
            self.speech_on_right = Some(on_right);
            self.speech_below = Some(below);
            self.speech_anchor_cursor = Some((cx, cy));
        }

        let on_right = self.speech_on_right.unwrap_or(true);
        let below = self.speech_below.unwrap_or(true);
        let mut x = if on_right { cx + SPEECH_OFFSET_X } else { cx - SPEECH_OFFSET_X - w };
        let mut y = if below { cy + SPEECH_OFFSET_Y } else { cy - SPEECH_OFFSET_Y - text_h };
        x = x.clamp(SCREEN_MARGIN, (self.mon_w - SCREEN_MARGIN - w).max(SCREEN_MARGIN));
        y = y.clamp(SCREEN_MARGIN, (self.mon_h - SCREEN_MARGIN - text_h).max(SCREEN_MARGIN));

        let m = self.mascot_hit_rect();
        let pad = 12.0;
        let m_pad = Rect { x: m.x - pad, y: m.y - pad, w: m.w + pad * 2.0, h: m.h + pad * 2.0 };
        let avoid_mascot = |bx: &mut f32, by: &mut f32| {
            let cand = Rect { x: *bx, y: *by, w, h: text_h };
            if cand.intersects(&m_pad) {
                if m_pad.x - w >= SCREEN_MARGIN {
                    *bx = m_pad.x - w;
                } else if m_pad.y - text_h >= SCREEN_MARGIN {
                    *by = m_pad.y - text_h;
                } else {
                    *bx = (m_pad.x + m_pad.w).min((self.mon_w - SCREEN_MARGIN - w).max(SCREEN_MARGIN));
                }
            }
        };
        avoid_mascot(&mut x, &mut y);

        if cursor_moved {
            if let Some((px, py)) = self.speech_box_pos {
                x = px + (x - px) * 0.45;
                y = py + (y - py) * 0.45;
                x = x.clamp(SCREEN_MARGIN, (self.mon_w - SCREEN_MARGIN - w).max(SCREEN_MARGIN));
                y = y.clamp(SCREEN_MARGIN, (self.mon_h - SCREEN_MARGIN - text_h).max(SCREEN_MARGIN));
                avoid_mascot(&mut x, &mut y);
            }
        }
        self.speech_box_pos = Some((x, y));
        Rect { x, y, w, h: text_h }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{default_layout, Anchor, DEFAULT_RING_DIAMETER};

    fn make_state() -> HudState {
        let layout = default_layout(1280.0, 720.0, Anchor::BottomRight, DEFAULT_RING_DIAMETER);
        HudState::new(1280.0, 720.0, layout)
    }

    #[test]
    fn all_eight_visual_states_and_timers() {
        let mut s = make_state();
        assert_eq!(s.mascot_state, MascotVisualState::Disconnected);
        assert_eq!(s.mascot_pose(), MascotPose::Idle);

        s.tick(0);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: String::new(), turn: 0, task: String::new(), voice_active: Some(false) }, 0);
        s.tick(250);
        assert_eq!(s.mascot_state, MascotVisualState::Idle);
        assert!((s.mascot_opacity - 0.60).abs() < 0.02);

        s.apply_message(ServerMessage::State { state: AgentVisualState::Listening, detail: String::new(), turn: 0, task: String::new(), voice_active: Some(true) }, 300);
        assert_eq!(s.mascot_state, MascotVisualState::Listening);

        s.apply_message(ServerMessage::State { state: AgentVisualState::Thinking, detail: String::new(), turn: 1, task: "hi".into(), voice_active: Some(false) }, 1_000);
        s.tick(1_000 + POSE_CROSSFADE_MS);
        assert_eq!(s.mascot_state, MascotVisualState::Thinking);
        assert_eq!(s.mascot_pose(), MascotPose::Thinking);

        s.apply_message(ServerMessage::State { state: AgentVisualState::Acting, detail: String::new(), turn: 1, task: String::new(), voice_active: None }, 2_000);
        s.tick(2_000 + POSE_CROSSFADE_MS);
        assert_eq!(s.mascot_state, MascotVisualState::Acting);
        assert_eq!(s.mascot_pose(), MascotPose::Working);

        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: "Остановлено".into(), turn: 1, task: String::new(), voice_active: None }, 2_400);
        s.tick(2_400);
        assert_eq!(s.mascot_state, MascotVisualState::Takeover);
        assert_eq!(s.mascot_pose(), MascotPose::Takeover);
        s.tick(2_400 + TAKEOVER_MS);
        assert_eq!(s.mascot_state, MascotVisualState::Idle);

        s.apply_message(ServerMessage::State { state: AgentVisualState::Error, detail: String::new(), turn: 1, task: String::new(), voice_active: None }, 4_000);
        s.tick(4_000);
        assert_eq!(s.mascot_state, MascotVisualState::Abort);
        assert_eq!(s.mascot_pose(), MascotPose::Abort);
        s.tick(4_000 + ABORT_MS);
        assert_eq!(s.mascot_state, MascotVisualState::Idle);

        s.apply_message(ServerMessage::State { state: AgentVisualState::Done, detail: String::new(), turn: 1, task: String::new(), voice_active: None }, 7_000);
        assert_eq!(s.mascot_state, MascotVisualState::Done);
    }

    #[test]
    fn cursor_launches_from_mascot_and_returns_home() {
        let mut s = make_state();
        s.apply_message(ServerMessage::State { state: AgentVisualState::Acting, detail: String::new(), turn: 1, task: "click".into(), voice_active: None }, 0);
        s.apply_message(ServerMessage::Step { turn: 1, action_kind: "click".into(), label: "Кликаю (500, 500)".into(), raw: "«click!500,500»".into(), cursor_x: None, cursor_y: None, from_x: None, from_y: None, scroll_dir: None }, 10);
        assert!(s.cursor_visible);
        s.tick(10 + GLIDE_MS);
        assert!((s.cursor_pos.0 - 640.0).abs() < 1.0);
        assert!((s.cursor_pos.1 - 360.0).abs() < 1.0);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: String::new(), turn: 1, task: String::new(), voice_active: None }, 200);
        s.tick(200 + RETURN_DELAY_MS + 10);
        assert!(s.cursor_visible);
        s.tick(200 + RETURN_DELAY_MS + RETURN_GLIDE_MS + 20);
        assert!(!s.cursor_visible);
    }

    #[test]
    fn pure_qa_stages_inward_from_any_quadrant() {
        for anchor in [Anchor::BottomRight, Anchor::BottomLeft, Anchor::TopRight, Anchor::TopLeft] {
            let layout = default_layout(1280.0, 720.0, anchor, DEFAULT_RING_DIAMETER);
            let mut s = HudState::new(1280.0, 720.0, layout);
            s.apply_message(ServerMessage::LlmDelta { channel: LlmChannel::Answer, delta: "Привет".into(), reset: true }, 0);
            s.tick(GLIDE_MS + 10);
            assert!(s.cursor_visible);
            assert!(s.cursor_pos.0 >= SCREEN_MARGIN && s.cursor_pos.0 <= 1280.0 - SCREEN_MARGIN);
            assert!(s.cursor_pos.1 >= SCREEN_MARGIN && s.cursor_pos.1 <= 720.0 - SCREEN_MARGIN);
            let dist = ((s.cursor_pos.0 - 640.0).powi(2) + (s.cursor_pos.1 - 360.0).powi(2)).sqrt();
            let mascot_dist = ((s.mascot_cx - 640.0).powi(2) + (s.mascot_cy - 360.0).powi(2)).sqrt();
            assert!(dist < mascot_dist, "staging point must move inward toward center for {anchor:?}");
        }
    }

    #[test]
    fn edge_flip_avoids_screen_edges_and_mascot() {
        let mut s = make_state();
        s.cursor_visible = true;
        s.cursor_pos = (1260.0, 700.0);
        let r = s.speech_box_rect(320.0, 140.0);
        assert!(r.x >= SCREEN_MARGIN && r.x + r.w <= 1280.0 - SCREEN_MARGIN);
        assert!(r.y >= SCREEN_MARGIN && r.y + r.h <= 720.0 - SCREEN_MARGIN);
        assert!(!r.intersects(&s.mascot_hit_rect()));
    }

    #[test]
    fn drag_stays_active_and_clamps_within_monitor_bounds() {
        let mut s = make_state();
        let orig_cx = s.mascot_cx;
        let orig_cy = s.mascot_cy;
        // Hover toggle triggers immediate redraw
        assert!(s.apply_pointer(PointerInputEvent::Enter, 0));
        assert!(!s.apply_pointer(PointerInputEvent::Enter, 1));
        // Off-center grab preserves grab offset with zero jump
        let grab_x = orig_cx + 15.0;
        let grab_y = orig_cy - 10.0;
        s.apply_pointer(PointerInputEvent::Motion(grab_x, grab_y), 5);
        assert!(s.apply_pointer(PointerInputEvent::ButtonLeftDown, 10));
        assert!(s.is_dragging());
        s.apply_pointer(PointerInputEvent::Motion(grab_x - 20.0, grab_y + 12.0), 15);
        assert!((s.mascot_cx - (orig_cx - 20.0)).abs() < 0.01);
        assert!((s.mascot_cy - (orig_cy + 12.0)).abs() < 0.01);
        s.apply_pointer(PointerInputEvent::Leave, 20);
        assert!(s.is_dragging());
        s.apply_pointer(PointerInputEvent::Motion(-500.0, 9000.0), 30);
        assert_eq!(s.mascot_cx, s.ring_diameter * 0.5);
        assert_eq!(s.mascot_cy, 720.0 - s.ring_diameter * 0.5);
        s.apply_pointer(PointerInputEvent::ButtonLeftUp, 40);
        assert!(!s.is_dragging());
        assert!(s.take_layout_dirty().is_some());
    }

    #[test]
    fn wheel_resizes_mascot_within_bounds_when_hovered() {
        let mut s = make_state();
        assert!(!s.apply_pointer(PointerInputEvent::WheelDelta(1.0), 0));
        assert_eq!(s.ring_diameter, DEFAULT_RING_DIAMETER);
        s.apply_pointer(PointerInputEvent::Enter, 10);
        for _ in 0..30 {
            s.apply_pointer(PointerInputEvent::WheelDelta(1.0), 20);
        }
        assert_eq!(s.ring_diameter, MAX_RING_DIAMETER);
        for _ in 0..40 {
            s.apply_pointer(PointerInputEvent::WheelDelta(-1.0), 30);
        }
        assert_eq!(s.ring_diameter, MIN_RING_DIAMETER);
        assert!(s.take_layout_dirty().is_some());
    }

    #[test]
    fn disconnect_mid_stream_clears_speech_and_hides_cursor() {
        let mut s = make_state();
        s.apply_message(ServerMessage::LlmDelta { channel: LlmChannel::Answer, delta: "текст".into(), reset: true }, 0);
        assert!(s.cursor_visible);
        s.apply_disconnected(50);
        assert_eq!(s.mascot_state, MascotVisualState::Disconnected);
        assert_eq!(s.speech_phase, SpeechPhase::Hidden);
        assert!(!s.cursor_visible);
        assert!(s.output_text.is_empty());
    }

    #[test]
    fn new_task_preempts_holding_speech_cleanly() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::TaskResult { status: "done".into(), text: "Старый ответ".into(), turns: 1, cache_hit_pct: None }, 0);
        for step in 1..=30 {
            s.tick(step * 20);
        }
        assert_eq!(s.speech_phase, SpeechPhase::Holding);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Thinking, detail: "Думаю…".into(), turn: 0, task: "Новая задача".into(), voice_active: None }, 700);
        assert_eq!(s.speech_phase, SpeechPhase::Hidden);
        assert!(!s.cursor_visible);
        assert!(s.output_text.is_empty());
        assert_eq!(s.mascot_state, MascotVisualState::Thinking);
    }

    #[test]
    fn idle_needs_frame_is_false() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: String::new(), turn: 0, task: String::new(), voice_active: Some(false) }, 0);
        s.tick(500);
        assert!(!s.needs_frame());
    }

    #[test]
    fn interrupt_idle_stopped_collapses_streaming_speech_and_hides_cursor() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::LlmDelta { channel: LlmChannel::Answer, delta: "Частичный ответ".into(), reset: true }, 0);
        s.tick(SPEECH_UNFOLD_MS + 10);
        assert_eq!(s.speech_phase, SpeechPhase::Streaming);
        assert!(s.cursor_visible);

        // Real backend emits State(Idle, "Stopped") or "Остановлено" on Double-Esc / barge-in / mouse_override
        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: "Stopped".into(), turn: 1, task: String::new(), voice_active: Some(false) }, 200);
        assert_eq!(s.mascot_state, MascotVisualState::Takeover);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: "Остановлено".into(), turn: 1, task: String::new(), voice_active: Some(false) }, 200);
        assert_eq!(s.mascot_state, MascotVisualState::Takeover);
        assert!(matches!(s.speech_phase, SpeechPhase::Collapsing(_)));

        s.tick(200 + SPEECH_COLLAPSE_MS + 10);
        assert_eq!(s.speech_phase, SpeechPhase::Hidden);
        s.tick(200 + SPEECH_COLLAPSE_MS + RETURN_GLIDE_MS + 50);
        assert!(!s.cursor_visible);
    }

    #[test]
    fn speech_arriving_mid_return_cancels_return_glide() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::Step { turn: 1, action_kind: "click".into(), label: "Кликаю (500, 500)".into(), raw: "«click!500,500»".into(), cursor_x: None, cursor_y: None, from_x: None, from_y: None, scroll_dir: None }, 0);
        s.tick(GLIDE_MS + 10);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: String::new(), turn: 1, task: String::new(), voice_active: None }, 200);
        // Trigger return glide
        s.tick(200 + RETURN_DELAY_MS + 20);
        assert!(s.cursor_visible);
        // Speech arrives while cursor is still returning home
        s.apply_message(ServerMessage::LlmDelta { channel: LlmChannel::Answer, delta: "Новый ответ".into(), reset: true }, 200 + RETURN_DELAY_MS + 40);
        // Advance past original return completion
        s.tick(200 + RETURN_DELAY_MS + RETURN_GLIDE_MS + 100);
        assert!(s.cursor_visible, "cursor must not vanish while speech is active");
        assert!(!matches!(s.speech_phase, SpeechPhase::Hidden));
    }

    #[test]
    fn speech_box_stays_clamped_while_growing_near_corner() {
        let mut s = make_state();
        s.cursor_visible = true;
        s.cursor_pos = (1260.0, 700.0);
        let _ = s.speech_box_rect(90.0, 40.0);
        let r = s.speech_box_rect(380.0, 240.0);
        assert!(r.x >= SCREEN_MARGIN && r.x + r.w <= 1280.0 - SCREEN_MARGIN);
        assert!(r.y >= SCREEN_MARGIN && r.y + r.h <= 720.0 - SCREEN_MARGIN);
        assert!(!r.intersects(&s.mascot_hit_rect()));
    }

    #[test]
    fn snapshot_resets_prior_state_and_shows_reasoning_only_speech() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::Step { turn: 1, action_kind: "click".into(), label: "Кликаю (200, 200)".into(), raw: "«click!200,200»".into(), cursor_x: None, cursor_y: None, from_x: None, from_y: None, scroll_dir: None }, 0);
        s.apply_message(ServerMessage::Snapshot {
            state: AgentVisualState::Thinking,
            monitor: "DP-1".into(),
            show_reasoning: true,
            task: "t".into(),
            step_label: String::new(),
            turn: 1,
            voice_active: false,
            voice_level: 0.0,
            tts_speaking: false,
            reasoning: "Думаю над задачей".into(),
            output_text: String::new(),
            detail: String::new(),
            result_status: None,
            cache_hit_pct: None,
            cursor_x: None,
            cursor_y: None,
            cursor_visible: false,
        }, 50);
        assert!(!matches!(s.speech_phase, SpeechPhase::Hidden));
        assert!(s.cursor_visible);
    }

    #[test]
    fn thinking_preempts_holding_speech_even_without_turn_zero() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::TaskResult { status: "done".into(), text: "Старый ответ".into(), turns: 1, cache_hit_pct: None }, 0);
        for step in 1..=30 {
            s.tick(step * 20);
        }
        assert_eq!(s.speech_phase, SpeechPhase::Holding);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Thinking, detail: String::new(), turn: 2, task: String::new(), voice_active: None }, 700);
        assert_eq!(s.speech_phase, SpeechPhase::Hidden);
        assert!(s.output_text.is_empty());
    }

    #[test]
    fn mascot_pose_hysteresis_suppresses_rapid_twitch_and_crossfades() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::State { state: AgentVisualState::Thinking, detail: String::new(), turn: 1, task: "t".into(), voice_active: Some(false) }, 1_000);
        s.tick(1_000);
        assert_eq!(s.mascot_pose(), MascotPose::Thinking);
        // After jumping from t=0 to t=1000 in a single tick, cross-fade completed cleanly.
        // Test mid-blend with realistic 16ms frame step on the next pose transition.
        s.apply_message(ServerMessage::State { state: AgentVisualState::Acting, detail: String::new(), turn: 1, task: String::new(), voice_active: None }, 1_400);
        s.tick(1_400);
        assert_eq!(s.mascot_pose(), MascotPose::Thinking);
        // After POSE_MIN_HOLD_MS it smoothly cross-fades to Working
        s.tick(1_000 + POSE_MIN_HOLD_MS - 16);
        s.tick(1_000 + POSE_MIN_HOLD_MS);
        assert_eq!(s.mascot_pose(), MascotPose::Working);
        assert_eq!(s.prev_mascot_pose(), Some(MascotPose::Thinking));
        s.tick(1_000 + POSE_MIN_HOLD_MS + POSE_CROSSFADE_MS);
        assert!((s.pose_blend - 1.0).abs() < 0.001);
        assert!(s.prev_mascot_pose().is_none());

        // Urgent Takeover bypasses dwell immediately
        s.apply_message(ServerMessage::State { state: AgentVisualState::Idle, detail: "Остановлено".into(), turn: 1, task: String::new(), voice_active: None }, 2_250);
        s.tick(2_250);
        assert_eq!(s.mascot_pose(), MascotPose::Takeover);
    }

    #[test]
    fn human_paced_streaming_reveals_gradually_before_holding() {
        let mut s = make_state();
        s.tick(0);
        let msg = "Рад, что было полезно! Если нужно — помогу с выбором сборки.";
        let total = msg.chars().count();
        s.apply_message(ServerMessage::TaskResult { status: "done".into(), text: msg.into(), turns: 1, cache_hit_pct: None }, 0);
        s.tick(100);
        assert!(s.visible_output_text().chars().count() < total);
        assert!(s.is_revealing_text());
        assert!(!matches!(s.speech_phase, SpeechPhase::Holding));

        for step in 1..=90 {
            s.tick(100 + step * 20);
        }
        assert_eq!(s.visible_output_text(), msg);
        assert!(!s.is_revealing_text());
        assert_eq!(s.speech_phase, SpeechPhase::Holding);
    }

    #[test]
    fn cursor_operational_modes_for_transit_click_type_and_drag() {
        let mut s = make_state();
        s.tick(0);
        s.apply_message(ServerMessage::Step { turn: 1, action_kind: "move".into(), label: "Навожу".into(), raw: "«move!500,500»".into(), cursor_x: None, cursor_y: None, from_x: None, from_y: None, scroll_dir: None }, 10);
        s.tick(30);
        assert!(matches!(s.cursor_mode, CursorMode::Transit { .. }));
        s.tick(10 + GLIDE_MS + 10);

        s.apply_message(ServerMessage::Step { turn: 1, action_kind: "click".into(), label: "Кликаю (500, 500)".into(), raw: "«click!500,500»".into(), cursor_x: None, cursor_y: None, from_x: None, from_y: None, scroll_dir: None }, 200);
        s.tick(210);
        assert!(matches!(s.cursor_mode, CursorMode::ClickPulse(_)));
        s.tick(200 + CLICK_PULSE_MS + 10);

        s.apply_message(ServerMessage::Step { turn: 1, action_kind: "type".into(), label: "Печатаю".into(), raw: "«type!\"hi\"»".into(), cursor_x: None, cursor_y: None, from_x: None, from_y: None, scroll_dir: None }, 400);
        s.tick(420);
        assert!(matches!(s.cursor_mode, CursorMode::Typing(_)));

        s.apply_message(ServerMessage::Step { turn: 1, action_kind: "drag".into(), label: "Перетаскиваю".into(), raw: "«drag!100,100,300,300»".into(), cursor_x: None, cursor_y: None, from_x: None, from_y: None, scroll_dir: None }, 1_100);
        let half = (GLIDE_MS / 2).max(1);
        s.tick(1_100 + half);
        s.tick(1_100 + half + GLIDE_MS + 20);
        assert!(matches!(s.cursor_mode, CursorMode::Dragging));
    }

    #[test]
    fn speech_box_never_jitters_or_flips_side_while_streaming_near_right_edge() {
        let layout = default_layout(2560.0, 1440.0, Anchor::BottomRight, 108.0);
        let mut s = HudState::new(2560.0, 1440.0, layout);
        s.cursor_visible = true;
        s.cursor_pos = (2240.0, 1240.0);
        let mut prev_w = 0.0f32;
        let mut prev_right: Option<f32> = None;
        for (tw, th) in [(80.0, 52.0), (160.0, 52.0), (280.0, 80.0), (440.0, 120.0), (430.0, 120.0)] {
            let r = s.speech_box_rect(tw, th);
            assert!(!s.speech_is_on_right());
            assert!(r.w >= prev_w, "width must be monotonic non-decreasing");
            if let Some(pr) = prev_right {
                assert!((r.x + r.w - pr).abs() < 0.01, "right edge must stay locked with zero jump");
            }
            assert!(r.x >= SCREEN_MARGIN && r.x + r.w <= 2560.0 - SCREEN_MARGIN);
            assert!(r.y >= SCREEN_MARGIN && r.y + r.h <= 1440.0 - SCREEN_MARGIN);
            assert!(!r.intersects(&s.mascot_hit_rect()));
            prev_w = r.w;
            prev_right = Some(r.x + r.w);
        }
    }

    #[test]
    fn button_up_recomputes_hover_from_last_pointer_pos() {
        let mut s = make_state();
        s.apply_pointer(PointerInputEvent::Enter, 0);
        s.apply_pointer(PointerInputEvent::Motion(s.mascot_cx, s.mascot_cy), 5);
        s.apply_pointer(PointerInputEvent::ButtonLeftDown, 10);
        // Simulate pointer ending outside clamped mascot position on release
        s.apply_pointer(PointerInputEvent::Motion(0.0, 0.0), 20);
        s.apply_pointer(PointerInputEvent::Motion(-500.0, -500.0), 25);
        s.apply_pointer(PointerInputEvent::ButtonLeftUp, 30);
        assert!(!s.mascot_hovered);
    }

    #[test]
    fn structured_cursor_two_stage_drag_mousedown_snapshot_and_acting_clickthrough() {
        let mut s = make_state();
        s.tick(0);

        // Structured coords override raw for zoomed right-click
        s.apply_message(
            ServerMessage::Step {
                turn: 1,
                action_kind: "right".into(),
                label: "Правый клик".into(),
                raw: "«right!100,100»".into(),
                cursor_x: Some(500.0),
                cursor_y: Some(250.0),
                from_x: None,
                from_y: None,
                scroll_dir: None,
            },
            10,
        );
        s.tick(10 + GLIDE_MS);
        assert!((s.cursor_pos.0 - 640.0).abs() < 1.0);
        assert!((s.cursor_pos.1 - 180.0).abs() < 1.0);

        // 2-stage drag moves from -> to
        let half = (GLIDE_MS / 2).max(1);
        s.apply_message(
            ServerMessage::Step {
                turn: 2,
                action_kind: "drag".into(),
                label: "Перетаскиваю".into(),
                raw: "«drag!100,200,800,600»".into(),
                cursor_x: Some(800.0),
                cursor_y: Some(600.0),
                from_x: Some(100.0),
                from_y: Some(200.0),
                scroll_dir: None,
            },
            200,
        );
        s.tick(200 + half);
        assert!((s.cursor_pos.0 - 128.0).abs() < 1.0);
        assert!((s.cursor_pos.1 - 144.0).abs() < 1.0);
        s.tick(200 + half + GLIDE_MS);
        assert!((s.cursor_pos.0 - 1024.0).abs() < 1.0);
        assert!((s.cursor_pos.1 - 432.0).abs() < 1.0);

        // mousedown holds Dragging mode until mouseup
        s.apply_message(
            ServerMessage::Step {
                turn: 3,
                action_kind: "mousedown".into(),
                label: "Зажимаю мышь".into(),
                raw: "«mousedown!250,500»".into(),
                cursor_x: Some(250.0),
                cursor_y: Some(500.0),
                from_x: None,
                from_y: None,
                scroll_dir: None,
            },
            500,
        );
        s.tick(500 + GLIDE_MS + DRAG_HINT_TTL_MS + 50);
        assert!(matches!(s.cursor_mode, CursorMode::Dragging));
        s.apply_message(
            ServerMessage::Step {
                turn: 3,
                action_kind: "mouseup".into(),
                label: "Отпускаю мышь".into(),
                raw: "«mouseup!250,500»".into(),
                cursor_x: Some(250.0),
                cursor_y: Some(500.0),
                from_x: None,
                from_y: None,
                scroll_dir: None,
            },
            1_200,
        );
        s.tick(1_200 + GLIDE_MS + 10);
        assert!(!matches!(s.cursor_mode, CursorMode::Dragging));

        // Snapshot restores virtual cursor on reconnect
        s.apply_message(
            ServerMessage::Snapshot {
                state: AgentVisualState::Acting,
                monitor: "DP-1".into(),
                show_reasoning: false,
                task: "t".into(),
                step_label: "Кликаю".into(),
                turn: 4,
                voice_active: false,
                voice_level: 0.0,
                tts_speaking: false,
                reasoning: String::new(),
                output_text: String::new(),
                detail: String::new(),
                result_status: None,
                cache_hit_pct: None,
                cursor_x: Some(250.0),
                cursor_y: Some(500.0),
                cursor_visible: true,
            },
            1_500,
        );
        assert!(s.cursor_visible);
        assert!((s.cursor_pos.0 - 320.0).abs() < 1.0);
        assert!((s.cursor_pos.1 - 360.0).abs() < 1.0);

        // Mascot is 100% click-through while Acting (unless already dragging)
        assert_eq!(s.mascot_interactive_rect(), Rect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 });
        s.apply_message(
            ServerMessage::State {
                state: AgentVisualState::Idle,
                detail: String::new(),
                turn: 4,
                task: String::new(),
                voice_active: Some(false),
            },
            1_600,
        );
        assert_eq!(s.mascot_interactive_rect(), s.mascot_hit_rect());
    }

    #[test]
    fn soft_voice_confirm_skips_takeover_and_scroll_dir_overrides_label() {
        let mut s = make_state();
        s.apply_message(ServerMessage::State { state: AgentVisualState::Acting, detail: String::new(), turn: 1, task: "t".into(), voice_active: None }, 0);
        s.apply_message(ServerMessage::TaskResult { status: "interrupted".into(), text: "voice confirmed: ок".into(), turns: 0, cache_hit_pct: None }, 10);
        assert_eq!(s.mascot_state, MascotVisualState::Idle);
        s.apply_message(ServerMessage::TaskResult { status: "interrupted".into(), text: "voice pause: подожди".into(), turns: 0, cache_hit_pct: None }, 20);
        assert_eq!(s.mascot_state, MascotVisualState::Idle);
        s.apply_message(ServerMessage::Step {
            turn: 2,
            action_kind: "scroll".into(),
            label: "Scrolling".into(),
            raw: "".into(),
            cursor_x: Some(500.0),
            cursor_y: Some(500.0),
            from_x: None,
            from_y: None,
            scroll_dir: Some(-1),
        }, 30);
        s.tick(40);
        assert_eq!(s.scroll_hint.map(|h| h.dir), Some(-1));
    }

    #[test]
    fn tts_speaking_holds_speech_bubble_until_done() {
        let mut s = make_state();
        s.apply_message(ServerMessage::TtsState { speaking: true }, 0);
        s.apply_message(ServerMessage::TaskResult {
            status: "answer".into(),
            text: "Короткий ответ.".into(),
            turns: 1,
            cache_hit_pct: None,
        }, 10);
        s.tick(200);
        for t in (250..=1_500).step_by(50) {
            s.tick(t);
        }
        s.tick(20_000);
        assert!(matches!(s.speech_phase, SpeechPhase::Holding));
        s.apply_message(ServerMessage::TtsState { speaking: false }, 20_100);
        s.tick(21_000);
        assert!(matches!(s.speech_phase, SpeechPhase::Holding));
        s.tick(23_000);
        assert!(matches!(s.speech_phase, SpeechPhase::Collapsing(_) | SpeechPhase::Hidden));
    }
}
