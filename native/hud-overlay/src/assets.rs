//! Embedded alpha-cutout Lain mascot sprites decoded into premultiplied `tiny_skia::Pixmap`.

use std::io::Cursor;

use tiny_skia::{IntSize, Pixmap};

const LAIN_IDLE_PNG: &[u8] = include_bytes!("../assets/lain-idle.png");
const LAIN_THINKING_PNG: &[u8] = include_bytes!("../assets/lain-thinking.png");
const LAIN_WORKING_PNG: &[u8] = include_bytes!("../assets/lain-working.png");
const LAIN_TAKEOVER_PNG: &[u8] = include_bytes!("../assets/lain-takeover.png");
const LAIN_ABORT_PNG: &[u8] = include_bytes!("../assets/lain-abort.png");

fn decode_premultiplied(name: &str, bytes: &[u8]) -> Result<Pixmap, String> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("{name}: png header error: {e}"))?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| format!("{name}: png output buffer size unknown"))?;
    let mut raw = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|e| format!("{name}: png decode error: {e}"))?;
    if info.color_type != png::ColorType::Rgba {
        return Err(format!("{name}: expected RGBA png, got {:?}", info.color_type));
    }
    let size = IntSize::from_wh(info.width, info.height)
        .ok_or_else(|| format!("{name}: invalid png dimensions {}x{}", info.width, info.height))?;
    let expected = (info.width as usize) * (info.height as usize) * 4;
    raw.truncate(expected);
    for px in raw.chunks_exact_mut(4) {
        let a = px[3] as u16;
        px[0] = ((px[0] as u16 * a + 127) / 255) as u8;
        px[1] = ((px[1] as u16 * a + 127) / 255) as u8;
        px[2] = ((px[2] as u16 * a + 127) / 255) as u8;
    }
    Pixmap::from_vec(raw, size).ok_or_else(|| format!("{name}: failed to build pixmap"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MascotPose {
    Idle,
    Thinking,
    Working,
    Takeover,
    Abort,
}

pub struct MascotAssets {
    pub idle: Pixmap,
    pub thinking: Pixmap,
    pub working: Pixmap,
    pub takeover: Pixmap,
    pub abort: Pixmap,
}

impl MascotAssets {
    pub fn load() -> Result<Self, String> {
        Ok(Self {
            idle: decode_premultiplied("lain-idle.png", LAIN_IDLE_PNG)?,
            thinking: decode_premultiplied("lain-thinking.png", LAIN_THINKING_PNG)?,
            working: decode_premultiplied("lain-working.png", LAIN_WORKING_PNG)?,
            takeover: decode_premultiplied("lain-takeover.png", LAIN_TAKEOVER_PNG)?,
            abort: decode_premultiplied("lain-abort.png", LAIN_ABORT_PNG)?,
        })
    }

    pub fn for_pose(&self, pose: MascotPose) -> &Pixmap {
        match pose {
            MascotPose::Idle => &self.idle,
            MascotPose::Thinking => &self.thinking,
            MascotPose::Working => &self.working,
            MascotPose::Takeover => &self.takeover,
            MascotPose::Abort => &self.abort,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_poses_decode_with_transparent_corners_and_red_hairpin() {
        let assets = MascotAssets::load().expect("decode embedded Lain sprites");
        for pose in [
            MascotPose::Idle,
            MascotPose::Thinking,
            MascotPose::Working,
            MascotPose::Takeover,
            MascotPose::Abort,
        ] {
            let pm = assets.for_pose(pose);
            assert_eq!(pm.width(), 256);
            assert_eq!(pm.height(), 256);
            assert_eq!(pm.pixel(0, 0).unwrap().alpha(), 0);
            assert_eq!(pm.pixel(255, 0).unwrap().alpha(), 0);
            let has_red = pm
                .pixels()
                .iter()
                .any(|p| p.alpha() > 160 && p.red() > 150 && p.green() < 70 && p.blue() < 70);
            assert!(has_red, "pose {pose:?} missing preserved red X hairpin");
        }
    }
}
