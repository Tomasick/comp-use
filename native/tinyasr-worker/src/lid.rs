//! Model discovery and `tinylid` spoken language selection helpers.

use std::fs;
use std::path::{Path, PathBuf};

use tinyasr::lid;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPaths {
    pub tzf: PathBuf,
    pub vad: PathBuf,
    pub lid: Option<PathBuf>,
}

pub fn find_model_files(
    model_dir: &Path,
    explicit_lid: Option<&Path>,
) -> Result<ModelPaths, String> {
    let entries = fs::read_dir(model_dir)
        .map_err(|e| format!("failed to read model dir {}: {e}", model_dir.display()))?;
    let mut tzf_files: Vec<PathBuf> = Vec::new();
    let mut vad_file: Option<PathBuf> = None;
    let mut lid_file: Option<PathBuf> = None;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name == "silero_vad.onnx" {
            vad_file = Some(path);
        } else if name == "tinylid.bin" {
            lid_file = Some(path);
        } else if name.ends_with(".tzf") {
            tzf_files.push(path);
        }
    }
    tzf_files.sort();
    let tzf = tzf_files
        .into_iter()
        .next()
        .ok_or_else(|| format!("no *.tzf model found in {}", model_dir.display()))?;
    let vad = vad_file
        .ok_or_else(|| format!("silero_vad.onnx not found in {}", model_dir.display()))?;
    let lid = match explicit_lid {
        Some(p) => {
            if !p.is_file() {
                return Err(format!("tinylid model not found: {}", p.display()));
            }
            Some(p.to_path_buf())
        }
        None => lid_file,
    };
    Ok(ModelPaths { tzf, vad, lid })
}

pub fn load_lid_model(path: &Path, vad_bytes: &[u8], threads: usize) -> Result<lid::Model, String> {
    let mut model = lid::Model::from_file(path).map_err(|e| format!("load tinylid: {e}"))?;
    model.set_threads(threads.max(1));
    model
        .set_vad(vad_bytes)
        .map_err(|e| format!("tinylid set_vad: {e}"))?;
    Ok(model)
}

pub fn resolve_candidates(requested: &[String], model_langs: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for req in requested {
        if let Some(&matched) = model_langs
            .iter()
            .find(|c| c.eq_ignore_ascii_case(req.trim()))
        {
            if !out.iter().any(|x: &String| x.eq_ignore_ascii_case(matched)) {
                out.push(matched.to_string());
            }
        }
    }
    if out.is_empty() {
        model_langs.iter().map(|s| (*s).to_string()).collect()
    } else {
        out
    }
}

pub fn select_language(
    lid_model: Option<&lid::Model>,
    audio: &[f32],
    candidates: &[String],
    min_prob: f32,
) -> (String, Option<f32>) {
    if candidates.is_empty() {
        return ("ru".to_string(), None);
    }
    let fallback = candidates[0].clone();
    if let Some(model) = lid_model
        && candidates.len() > 1
        && !audio.is_empty()
    {
        let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
        if let Some((lang, prob)) = model.detect(audio, &refs) {
            let chosen = if prob >= min_prob { lang } else { fallback };
            return (chosen, Some(prob));
        }
    }
    (fallback, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn find_model_files_discovers_optional_tinylid() {
        let tmp = env::temp_dir().join(format!("tinyasr-lid-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        fs::write(tmp.join("en-ru-uk.tzf"), b"x").expect("write tzf");
        fs::write(tmp.join("silero_vad.onnx"), b"y").expect("write vad");

        let without = find_model_files(&tmp, None).expect("find without lid");
        assert!(without.lid.is_none());
        assert_eq!(
            without.tzf.file_name().and_then(|n| n.to_str()),
            Some("en-ru-uk.tzf")
        );

        fs::write(tmp.join("tinylid.bin"), b"z").expect("write lid");
        let with = find_model_files(&tmp, None).expect("find with lid");
        assert_eq!(
            with.lid.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()),
            Some("tinylid.bin")
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolve_candidates_filters_and_falls_back() {
        let model_langs = ["en", "ru", "uk"];
        let req = vec!["RU".to_string(), "de".to_string(), "en".to_string()];
        assert_eq!(resolve_candidates(&req, &model_langs), vec!["ru", "en"]);
        let none = vec!["fr".to_string()];
        assert_eq!(resolve_candidates(&none, &model_langs), vec!["en", "ru", "uk"]);
    }

    #[test]
    fn select_language_without_model_returns_first_candidate() {
        let cands = vec!["ru".to_string(), "en".to_string()];
        assert_eq!(select_language(None, &[0.1; 160], &cands, 0.55), ("ru".to_string(), None));
    }
}
