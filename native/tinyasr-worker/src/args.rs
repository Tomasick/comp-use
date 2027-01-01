//! CLI argument parsing for `tinyasr-worker`.

use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub struct Args {
    pub model_dir: PathBuf,
    pub lang: String,
    pub langs: Vec<String>,
    pub lid_model: Option<PathBuf>,
    pub lid_window_ms: u32,
    pub lid_min_prob: f32,
    pub threads: usize,
    pub beam: usize,
    pub low_cpu: bool,
    pub eou: bool,
    pub eou_max_silence_ms: u32,
    pub vad_threshold: f32,
    pub onset_ms: u32,
    pub silence_ms: u32,
    pub preroll_ms: u32,
    pub chunk_ms: u32,
    pub hotwords: Vec<String>,
    pub context_score: f32,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("stt/models/tinyasr"),
            lang: "auto".to_string(),
            langs: vec!["ru".to_string(), "en".to_string()],
            lid_model: None,
            lid_window_ms: 480,
            lid_min_prob: 0.55,
            threads: 4,
            beam: 4,
            low_cpu: false,
            eou: true,
            eou_max_silence_ms: 850,
            vad_threshold: 0.5,
            onset_ms: 64,
            silence_ms: 320,
            preroll_ms: 192,
            chunk_ms: 64,
            hotwords: Vec::new(),
            context_score: 0.0,
        }
    }
}

fn parse_csv_langs(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub fn parse_args<I>(iter: I) -> Result<Args, String>
where
    I: IntoIterator<Item = String>,
{
    let mut args = Args::default();
    let mut it = iter.into_iter();
    while let Some(flag) = it.next() {
        let next_val = |it: &mut I::IntoIter, name: &str| {
            it.next()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag.as_str() {
            "--model-dir" => args.model_dir = PathBuf::from(next_val(&mut it, "--model-dir")?),
            "--lang" => args.lang = next_val(&mut it, "--lang")?,
            "--langs" => args.langs = parse_csv_langs(&next_val(&mut it, "--langs")?),
            "--lid-model" => args.lid_model = Some(PathBuf::from(next_val(&mut it, "--lid-model")?)),
            "--lid-window-ms" => {
                let v = next_val(&mut it, "--lid-window-ms")?;
                args.lid_window_ms = v
                    .parse()
                    .map_err(|_| format!("invalid --lid-window-ms: {v}"))?;
            }
            "--lid-min-prob" => {
                let v = next_val(&mut it, "--lid-min-prob")?;
                args.lid_min_prob = v
                    .parse()
                    .map_err(|_| format!("invalid --lid-min-prob: {v}"))?;
            }
            "--threads" => {
                let v = next_val(&mut it, "--threads")?;
                args.threads = v.parse().map_err(|_| format!("invalid --threads: {v}"))?;
            }
            "--beam" => {
                let v = next_val(&mut it, "--beam")?;
                args.beam = v.parse().map_err(|_| format!("invalid --beam: {v}"))?;
            }
            "--low-cpu" => args.low_cpu = true,
            "--eou" => args.eou = true,
            "--no-eou" => args.eou = false,
            "--eou-max-silence-ms" => {
                let v = next_val(&mut it, "--eou-max-silence-ms")?;
                args.eou_max_silence_ms = v
                    .parse()
                    .map_err(|_| format!("invalid --eou-max-silence-ms: {v}"))?;
            }
            "--vad-threshold" => {
                let v = next_val(&mut it, "--vad-threshold")?;
                args.vad_threshold = v
                    .parse()
                    .map_err(|_| format!("invalid --vad-threshold: {v}"))?;
            }
            "--onset-ms" => {
                let v = next_val(&mut it, "--onset-ms")?;
                args.onset_ms = v.parse().map_err(|_| format!("invalid --onset-ms: {v}"))?;
            }
            "--silence-ms" => {
                let v = next_val(&mut it, "--silence-ms")?;
                args.silence_ms = v.parse().map_err(|_| format!("invalid --silence-ms: {v}"))?;
            }
            "--preroll-ms" => {
                let v = next_val(&mut it, "--preroll-ms")?;
                args.preroll_ms = v.parse().map_err(|_| format!("invalid --preroll-ms: {v}"))?;
            }
            "--chunk-ms" => {
                let v = next_val(&mut it, "--chunk-ms")?;
                args.chunk_ms = v.parse().map_err(|_| format!("invalid --chunk-ms: {v}"))?;
            }
            "--hotword" => {
                let hw = next_val(&mut it, "--hotword")?;
                let trimmed = hw.trim();
                if !trimmed.is_empty() {
                    args.hotwords.push(trimmed.to_string());
                }
            }
            "--context-score" => {
                let v = next_val(&mut it, "--context-score")?;
                args.context_score = v
                    .parse()
                    .map_err(|_| format!("invalid --context-score: {v}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_enable_auto_lid_and_eou() {
        let d = Args::default();
        assert_eq!(d.lang, "auto");
        assert_eq!(d.langs, vec!["ru", "en"]);
        assert!(d.eou);
        assert!(!d.low_cpu);
        assert_eq!(d.lid_window_ms, 480);
        assert_eq!(d.eou_max_silence_ms, 850);
        assert_eq!(d.onset_ms, 64);
        assert_eq!(d.silence_ms, 320);
        assert_eq!(d.chunk_ms, 64);
    }

    #[test]
    fn parse_args_reads_all_flags() {
        let parsed = parse_args(
            [
                "--model-dir",
                "models/t",
                "--lang",
                "auto",
                "--langs",
                "ru, en, uk",
                "--lid-model",
                "models/tinylid.bin",
                "--lid-window-ms",
                "480",
                "--lid-min-prob",
                "0.6",
                "--threads",
                "2",
                "--beam",
                "1",
                "--low-cpu",
                "--no-eou",
                "--eou-max-silence-ms",
                "1200",
                "--vad-threshold",
                "0.6",
                "--onset-ms",
                "64",
                "--silence-ms",
                "320",
                "--preroll-ms",
                "128",
                "--chunk-ms",
                "64",
                "--hotword",
                "Reddit",
                "--hotword",
                "Gemini",
                "--context-score",
                "1.5",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("parse args");
        assert_eq!(parsed.model_dir, PathBuf::from("models/t"));
        assert_eq!(parsed.lang, "auto");
        assert_eq!(parsed.langs, vec!["ru", "en", "uk"]);
        assert_eq!(parsed.lid_model, Some(PathBuf::from("models/tinylid.bin")));
        assert_eq!(parsed.lid_window_ms, 480);
        assert!((parsed.lid_min_prob - 0.6).abs() < 1e-6);
        assert_eq!(parsed.threads, 2);
        assert_eq!(parsed.beam, 1);
        assert!(parsed.low_cpu);
        assert!(!parsed.eou);
        assert_eq!(parsed.eou_max_silence_ms, 1200);
        assert!((parsed.vad_threshold - 0.6).abs() < 1e-6);
        assert_eq!(parsed.onset_ms, 64);
        assert_eq!(parsed.silence_ms, 320);
        assert_eq!(parsed.preroll_ms, 128);
        assert_eq!(parsed.chunk_ms, 64);
        assert_eq!(parsed.hotwords, vec!["Reddit", "Gemini"]);
        assert!((parsed.context_score - 1.5).abs() < 1e-6);
    }
}
