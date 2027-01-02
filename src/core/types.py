"""Immutable domain types and configuration for the comp-use harness."""

from __future__ import annotations

from dataclasses import dataclass

QWEN4_VIT_FACTOR = 32
DEFAULT_CANVAS_W = 1536
DEFAULT_CANVAS_H = 864
DEFAULT_IMAGE_TOKENS = (DEFAULT_CANVAS_W // QWEN4_VIT_FACTOR) * (
    DEFAULT_CANVAS_H // QWEN4_VIT_FACTOR
)


@dataclass(frozen=True, slots=True)
class DesktopProfile:
    """OS-specific desktop defaults injected into the prompt without OS checks in Layer 0/2."""

    os_id: str
    default_machine: str
    default_keybinds: str = ""


@dataclass(frozen=True, slots=True)
class MonitorGeometry:
    """Physical and logical geometry of a desktop monitor."""

    name: str
    physical_w: int
    physical_h: int
    scale: float = 1.0
    x: int = 0
    y: int = 0
    focused: bool = True
    dpi_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.physical_w <= 0 or self.physical_h <= 0:
            raise ValueError(f"invalid monitor resolution: {self.physical_w}x{self.physical_h}")
        if self.scale <= 0:
            raise ValueError(f"invalid monitor scale: {self.scale}")

    @property
    def logical_w(self) -> int:
        return round(self.physical_w / self.scale)

    @property
    def logical_h(self) -> int:
        return round(self.physical_h / self.scale)


@dataclass(frozen=True, slots=True)
class LetterboxSpec:
    """Aspect-preserving fit of a monitor into a 16-aligned canvas (zero bars for 16:9)."""

    canvas_w: int
    canvas_h: int
    content_w: int
    content_h: int
    pad_x: int
    pad_y: int
    scale: float

    def __post_init__(self) -> None:
        if self.canvas_w % 16 != 0 or self.canvas_h % 16 != 0:
            raise ValueError(f"canvas must be multiple of 16: {self.canvas_w}x{self.canvas_h}")
        if not (0 < self.content_w <= self.canvas_w and 0 < self.content_h <= self.canvas_h):
            raise ValueError(
                f"content {self.content_w}x{self.content_h} outside "
                f"canvas {self.canvas_w}x{self.canvas_h}"
            )
        if self.pad_x < 0 or self.pad_y < 0:
            raise ValueError(f"padding must be non-negative: ({self.pad_x}, {self.pad_y})")
        if self.scale <= 0:
            raise ValueError(f"scale must be positive: {self.scale}")


@dataclass(frozen=True, slots=True)
class LogicalPoint:
    """Global desktop logical coordinate."""

    x: int
    y: int


@dataclass(frozen=True, slots=True)
class RilEvent:
    """One parsed RIL command event."""

    name: str
    args: tuple[str, ...] = ()
    held: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RilText:
    """One incremental chunk of typed text from `type!\"...\"`."""

    text: str


@dataclass(frozen=True, slots=True)
class RilBad:
    """Malformed RIL fragment rejected by the streaming reader."""

    raw: str


type RilStep = RilEvent | RilText | RilBad


@dataclass(frozen=True, slots=True)
class HarnessConfig:
    """Runtime configuration for the local Basalt desktop harness."""

    basalt_url: str = "http://127.0.0.1:8080"
    basalt_model: str = "qwen4"
    canvas_w: int = DEFAULT_CANVAS_W
    canvas_h: int = DEFAULT_CANVAS_H
    active_w: int | None = None
    active_h: int | None = None
    use_grammar: bool = True
    effort: str = "low"
    temperature: float = 0.1
    thinking_temperature: float | None = 0.6
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    penalty_last_n: int = 64
    reasoning_budget_tokens: int = 128
    dynamic_thinking: bool = True
    thinking_mode: str = "sniper"
    language: str = "en"
    min_press_gap_ms: int = 90
    repeat_cooldown_ms: int = 450
    settle_ms: int = 25
    click_settle_ms: int = 160
    move_settle_ms: int = 120
    scroll_settle_ms: int = 260
    nav_settle_ms: int = 260
    noop_wait_ms: int = 350
    double_esc_ms: int = 450
    mouse_override: bool = False
    single_event: bool = False
    max_chain_steps: int = 4
    chain_step_gap_ms: int = 25
    chain_opener_gate_ms: int = 320
    chain_focus_gate_ms: int = 180
    idle_compaction: bool = True
    idle_debounce_s: float = 4.0
    task_tail_warmup_s: float = 3.0
    rebake_idle_s: float = 60.0
    thumb_w: int = 512
    thumb_h: int = 288
    voice_prime: bool = True
    voice_prime_grace_s: float = 2.5
    voice_prime_grace_diff: float = 0.35
    voice_prime_stale_diff: float = 0.05
    min_frame_diff_pct: float = 0.03
    focus_radius: int = 32
    cursor_park: str = "direct"
    windows_click_mode: str = "mouse"
    tts_spoken_style: bool = False
    preencode: bool = True
    capture_format: str = "cshm"

    @property
    def effective_max_chain_steps(self) -> int:
        """Return active chain step cap (`1` when `single_event` is forced)."""
        return 1 if self.single_event else max(1, self.max_chain_steps)
