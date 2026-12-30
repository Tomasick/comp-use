//! Persistent mascot position and size config (`~/.config/comp-use/hud.json`).

use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

pub const MIN_RING_DIAMETER: f32 = 48.0;
pub const MAX_RING_DIAMETER: f32 = 180.0;
pub const DEFAULT_RING_DIAMETER: f32 = 92.0;
pub const EDGE_MARGIN: f32 = 28.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Anchor {
    #[default]
    BottomRight,
    TopRight,
    BottomLeft,
    TopLeft,
}

impl FromStr for Anchor {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bottom-right" | "br" => Ok(Self::BottomRight),
            "top-right" | "tr" => Ok(Self::TopRight),
            "bottom-left" | "bl" => Ok(Self::BottomLeft),
            "top-left" | "tl" => Ok(Self::TopLeft),
            other => Err(format!("unknown anchor: {other}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HudLayoutConfig {
    pub cx: f32,
    pub cy: f32,
    pub ring_diameter: f32,
}

pub fn default_layout_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("comp-use").join("hud.json");
            }
        }
        let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
        return PathBuf::from(home).join(".config").join("comp-use").join("hud.json");
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("comp-use/hud.json");
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".config/comp-use/hud.json")
    }
}

pub fn default_layout(mon_w: f32, mon_h: f32, anchor: Anchor, ring_diameter: f32) -> HudLayoutConfig {
    let d = ring_diameter.clamp(MIN_RING_DIAMETER, MAX_RING_DIAMETER);
    let r = d * 0.5;
    let cx = match anchor {
        Anchor::BottomRight | Anchor::TopRight => (mon_w - EDGE_MARGIN - r).max(r),
        Anchor::BottomLeft | Anchor::TopLeft => (EDGE_MARGIN + r).min((mon_w - r).max(r)),
    };
    let cy = match anchor {
        Anchor::BottomRight | Anchor::BottomLeft => (mon_h - EDGE_MARGIN - r).max(r),
        Anchor::TopRight | Anchor::TopLeft => (EDGE_MARGIN + r).min((mon_h - r).max(r)),
    };
    clamp_layout(HudLayoutConfig { cx, cy, ring_diameter: d }, mon_w, mon_h)
}

pub fn clamp_layout(cfg: HudLayoutConfig, mon_w: f32, mon_h: f32) -> HudLayoutConfig {
    let safe_w = mon_w.max(MIN_RING_DIAMETER);
    let safe_h = mon_h.max(MIN_RING_DIAMETER);
    let raw_d = if cfg.ring_diameter.is_finite() { cfg.ring_diameter } else { DEFAULT_RING_DIAMETER };
    let d = raw_d.clamp(MIN_RING_DIAMETER, MAX_RING_DIAMETER).min(safe_w).min(safe_h);
    let r = d * 0.5;
    let raw_cx = if cfg.cx.is_finite() { cfg.cx } else { safe_w - EDGE_MARGIN - r };
    let raw_cy = if cfg.cy.is_finite() { cfg.cy } else { safe_h - EDGE_MARGIN - r };
    HudLayoutConfig {
        cx: raw_cx.clamp(r, (safe_w - r).max(r)),
        cy: raw_cy.clamp(r, (safe_h - r).max(r)),
        ring_diameter: d,
    }
}

pub fn load_layout(
    path: &Path,
    mon_w: f32,
    mon_h: f32,
    anchor: Anchor,
    size_override: Option<f32>,
) -> HudLayoutConfig {
    let mut cfg = std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<HudLayoutConfig>(&raw).ok())
        .unwrap_or_else(|| default_layout(mon_w, mon_h, anchor, DEFAULT_RING_DIAMETER));
    if let Some(sz) = size_override {
        cfg.ring_diameter = sz;
    }
    clamp_layout(cfg, mon_w, mon_h)
}

pub fn save_layout(path: &Path, cfg: &HudLayoutConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create config dir {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("serialize layout config: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| format!("write tmp config {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("rename tmp config to {}: {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("comp-use-hud-cfg-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("hud.json")
    }

    #[test]
    fn round_trips_layout_atomically() {
        let path = temp_path("roundtrip");
        let cfg = HudLayoutConfig { cx: 320.5, cy: 240.0, ring_diameter: 120.0 };
        save_layout(&path, &cfg).expect("save layout");
        let loaded = load_layout(&path, 1920.0, 1080.0, Anchor::BottomRight, None);
        assert_eq!(loaded, cfg);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn corrupt_and_out_of_bounds_config_clamps_safely() {
        let path = temp_path("clamping");
        fs::write(&path, "{bad json").unwrap();
        let def = load_layout(&path, 1920.0, 1080.0, Anchor::BottomRight, None);
        assert_eq!(def.ring_diameter, DEFAULT_RING_DIAMETER);

        fs::write(&path, r#"{"cx":9999.0,"cy":-50.0,"ring_diameter":400.0}"#).unwrap();
        let high = load_layout(&path, 1920.0, 1080.0, Anchor::BottomRight, None);
        assert_eq!(high.ring_diameter, MAX_RING_DIAMETER);
        assert_eq!(high.cx, 1920.0 - 90.0);
        assert_eq!(high.cy, 90.0);

        fs::write(&path, r#"{"cx":100.0,"cy":100.0,"ring_diameter":12.0}"#).unwrap();
        let low = load_layout(&path, 1920.0, 1080.0, Anchor::BottomRight, None);
        assert_eq!(low.ring_diameter, MIN_RING_DIAMETER);

        let ov = load_layout(&path, 1920.0, 1080.0, Anchor::BottomRight, Some(120.0));
        assert_eq!(ov.ring_diameter, 120.0);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
