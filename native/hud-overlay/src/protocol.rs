//! WS v1 event models and `0..1000` coordinate parser (zero edits to Python backend).

use serde::Deserialize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentVisualState {
    #[default]
    Disconnected,
    Idle,
    Listening,
    Thinking,
    Acting,
    Done,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmChannel {
    Reasoning,
    Answer,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    Snapshot {
        #[serde(default)]
        state: AgentVisualState,
        #[serde(default)]
        monitor: String,
        #[serde(default)]
        show_reasoning: bool,
        #[serde(default)]
        task: String,
        #[serde(default)]
        step_label: String,
        #[serde(default)]
        turn: u32,
        #[serde(default)]
        voice_active: bool,
        #[serde(default)]
        voice_level: f32,
        #[serde(default)]
        tts_speaking: bool,
        #[serde(default)]
        reasoning: String,
        #[serde(default)]
        output_text: String,
        #[serde(default)]
        detail: String,
        #[serde(default)]
        result_status: Option<String>,
        #[serde(default)]
        cache_hit_pct: Option<f32>,
        #[serde(default)]
        cursor_x: Option<f32>,
        #[serde(default)]
        cursor_y: Option<f32>,
        #[serde(default)]
        cursor_visible: bool,
    },
    State {
        state: AgentVisualState,
        #[serde(default)]
        detail: String,
        #[serde(default)]
        turn: u32,
        #[serde(default)]
        task: String,
        #[serde(default)]
        voice_active: Option<bool>,
    },
    VoiceLevel {
        #[serde(default)]
        rms: f32,
        #[serde(default)]
        vad: f32,
    },
    Step {
        #[serde(default)]
        turn: u32,
        #[serde(default)]
        action_kind: String,
        #[serde(default)]
        label: String,
        #[serde(default)]
        raw: String,
        #[serde(default)]
        cursor_x: Option<f32>,
        #[serde(default)]
        cursor_y: Option<f32>,
        #[serde(default)]
        from_x: Option<f32>,
        #[serde(default)]
        from_y: Option<f32>,
        #[serde(default)]
        scroll_dir: Option<i8>,
    },
    LlmDelta {
        channel: LlmChannel,
        #[serde(default)]
        delta: String,
        #[serde(default)]
        reset: bool,
    },
    TaskResult {
        #[serde(default)]
        status: String,
        #[serde(default)]
        text: String,
        #[serde(default)]
        turns: u32,
        #[serde(default)]
        cache_hit_pct: Option<f32>,
    },
    SessionReset,
    TtsState {
        #[serde(default)]
        speaking: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerActionKind {
    Click,
    Double,
    Triple,
    Right,
    Middle,
    Move,
    MouseDown,
    MouseUp,
    Drag,
    Scroll,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerTarget {
    pub x_norm: f32,
    pub y_norm: f32,
    pub from_norm: Option<(f32, f32)>,
    pub kind: PointerActionKind,
}

fn action_kind_from_str(s: &str) -> Option<PointerActionKind> {
    match s {
        "click" => Some(PointerActionKind::Click),
        "double" => Some(PointerActionKind::Double),
        "triple" => Some(PointerActionKind::Triple),
        "right" => Some(PointerActionKind::Right),
        "middle" => Some(PointerActionKind::Middle),
        "move" => Some(PointerActionKind::Move),
        "mousedown" => Some(PointerActionKind::MouseDown),
        "mouseup" => Some(PointerActionKind::MouseUp),
        "drag" => Some(PointerActionKind::Drag),
        "scroll" => Some(PointerActionKind::Scroll),
        _ => None,
    }
}

fn clamp_norm(v: f32) -> Option<f32> {
    v.is_finite().then(|| v.clamp(0.0, 1000.0))
}

fn parse_label_coords(label: &str) -> Option<(f32, f32)> {
    let open = label.rfind('(')?;
    let close = label[open..].find(')')? + open;
    let inner = &label[open + 1..close];
    let mut parts = inner.split(',').map(|p| p.trim().parse::<f32>().ok());
    let x = clamp_norm(parts.next()??)?;
    let y = clamp_norm(parts.next()??)?;
    Some((x, y))
}

fn find_raw_event_args<'a>(raw: &'a str, action_kind: &str) -> Option<&'a str> {
    let needle = format!("{action_kind}!");
    let start = raw.rfind(&needle)? + needle.len();
    let rest = &raw[start..];
    let end = rest
        .find(|c: char| matches!(c, '»' | '>' | ' ' | '\n' | '\r' | '\t'))
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

fn parse_raw_nums(args: &str) -> Vec<f32> {
    args.split(',')
        .take_while(|p| !p.trim().starts_with('('))
        .filter_map(|p| p.trim().parse::<f32>().ok())
        .collect()
}

pub fn parse_pointer_target(action_kind: &str, label: &str, raw: &str) -> Option<PointerTarget> {
    let kind = action_kind_from_str(action_kind)?;
    if matches!(kind, PointerActionKind::Click | PointerActionKind::Double) {
        if let Some((x_norm, y_norm)) = parse_label_coords(label) {
            return Some(PointerTarget { x_norm, y_norm, from_norm: None, kind });
        }
    }
    let args = find_raw_event_args(raw, action_kind)?;
    let nums = parse_raw_nums(args);
    let (x, y, from_norm) = match kind {
        PointerActionKind::Drag if nums.len() >= 4 => {
            (nums[2], nums[3], Some((clamp_norm(nums[0])?, clamp_norm(nums[1])?)))
        }
        PointerActionKind::Scroll if nums.len() >= 3 => (nums[1], nums[2], None),
        _ if nums.len() >= 2 => (nums[0], nums[1], None),
        _ => return None,
    };
    Some(PointerTarget { x_norm: clamp_norm(x)?, y_norm: clamp_norm(y)?, from_norm, kind })
}

pub fn resolve_pointer_target(
    action_kind: &str,
    label: &str,
    raw: &str,
    cursor_x: Option<f32>,
    cursor_y: Option<f32>,
    from_x: Option<f32>,
    from_y: Option<f32>,
) -> Option<PointerTarget> {
    if let Some(kind) = action_kind_from_str(action_kind) {
        if let (Some(x), Some(y)) = (cursor_x.and_then(clamp_norm), cursor_y.and_then(clamp_norm)) {
            let from_norm = from_x.and_then(clamp_norm).zip(from_y.and_then(clamp_norm));
            return Some(PointerTarget { x_norm: x, y_norm: y, from_norm, kind });
        }
    }
    parse_pointer_target(action_kind, label, raw)
}

pub fn parse_scroll_direction(label: &str, raw: &str) -> Option<i8> {
    let lower = label.to_lowercase();
    if lower.contains("вниз") || lower.contains("down") {
        return Some(-1);
    }
    if lower.contains("вверх") || lower.contains("up") {
        return Some(1);
    }
    let args = find_raw_event_args(raw, "scroll")?;
    let first = parse_raw_nums(args).into_iter().next()?;
    if first < 0.0 {
        Some(-1)
    } else if first > 0.0 {
        Some(1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_all_ws_v1_messages() {
        let samples = [
            r#"{"v":1,"type":"snapshot","state":"idle","monitor":"DP-1","show_reasoning":false,"task":"","step_label":"","turn":0,"voice_active":false,"voice_level":0.0,"reasoning":"","output_text":"","detail":"","result_status":null,"cache_hit_pct":null}"#,
            r#"{"v":1,"type":"state","state":"thinking","detail":"Думаю…","turn":1,"task":"test"}"#,
            r#"{"v":1,"type":"voice_level","rms":0.42,"vad":0.9}"#,
            r#"{"v":1,"type":"step","turn":2,"action_kind":"click","label":"Кликаю (500, 300)","raw":"«click!500,300»"}"#,
            r#"{"v":1,"type":"llm_delta","channel":"answer","delta":"Привет","reset":true}"#,
            r#"{"v":1,"type":"task_result","status":"done","text":"Готово","turns":2,"cache_hit_pct":88.5}"#,
            r#"{"v":1,"type":"session_reset"}"#,
        ];
        for json in samples {
            let parsed: ServerMessage = serde_json::from_str(json).expect("valid WS v1 json");
            let _ = format!("{parsed:?}");
        }
    }

    #[test]
    fn click_label_overrides_raw_for_zoom_remap() {
        let t = parse_pointer_target("click", "Кликаю (740, 210)", "«click!500,500»").unwrap();
        assert_eq!((t.x_norm, t.y_norm, t.kind), (740.0, 210.0, PointerActionKind::Click));
        let d = parse_pointer_target("double", "Двойной клик (120, 880)", "«double!900,100»").unwrap();
        assert_eq!((d.x_norm, d.y_norm, d.kind), (120.0, 880.0, PointerActionKind::Double));
    }

    #[test]
    fn parses_non_click_raw_and_multi_event_chunks() {
        let drag = parse_pointer_target("drag", "Перетаскиваю", "«drag!100,200,820,440»").unwrap();
        assert_eq!((drag.x_norm, drag.y_norm, drag.kind), (820.0, 440.0, PointerActionKind::Drag));
        let scr = parse_pointer_target("scroll", "Прокручиваю вниз", "«scroll!-3,500,600»").unwrap();
        assert_eq!((scr.x_norm, scr.y_norm, scr.kind), (500.0, 600.0, PointerActionKind::Scroll));
        assert_eq!(parse_scroll_direction("Прокручиваю вниз", "«scroll!-3,500,600»"), Some(-1));
        assert_eq!(parse_scroll_direction("Прокручиваю вверх", "«scroll!4,500,600»"), Some(1));
        assert_eq!(parse_scroll_direction("Scrolling down", "«scroll!-3,500,600»"), Some(-1));
        assert_eq!(parse_scroll_direction("Scrolling up", "«scroll!4,500,600»"), Some(1));
    }

    #[test]
    fn clamps_out_of_range_coords() {
        let t = parse_pointer_target("click", "Кликаю (-5, 1450)", "«click!-5,1450»").unwrap();
        assert_eq!((t.x_norm, t.y_norm), (0.0, 1000.0));
    }

    #[test]
    fn resolve_pointer_target_prefers_structured_coords_and_snapshot_fields() {
        let right = resolve_pointer_target(
            "right",
            "Правый клик",
            "«right!500,500»",
            Some(740.0),
            Some(210.0),
            None,
            None,
        )
        .unwrap();
        assert_eq!((right.x_norm, right.y_norm, right.from_norm), (740.0, 210.0, None));

        let drag = resolve_pointer_target(
            "drag",
            "Перетаскиваю",
            "«drag!10,20,30,40»",
            Some(800.0),
            Some(600.0),
            Some(120.0),
            Some(240.0),
        )
        .unwrap();
        assert_eq!(
            (drag.x_norm, drag.y_norm, drag.from_norm),
            (800.0, 600.0, Some((120.0, 240.0)))
        );

        let bare = resolve_pointer_target(
            "click",
            "Кликаю",
            "«click!»",
            Some(333.0),
            Some(444.0),
            None,
            None,
        )
        .unwrap();
        assert_eq!((bare.x_norm, bare.y_norm), (333.0, 444.0));

        let snap: ServerMessage = serde_json::from_str(
            r#"{"v":1,"type":"snapshot","state":"acting","monitor":"DP-1","cursor_x":512.5,"cursor_y":300.0,"cursor_visible":true}"#,
        )
        .unwrap();
        assert!(matches!(
            snap,
            ServerMessage::Snapshot {
                cursor_x: Some(512.5),
                cursor_y: Some(300.0),
                cursor_visible: true,
                ..
            }
        ));
    }
}
