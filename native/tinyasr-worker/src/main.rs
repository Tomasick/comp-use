//! CPU-only streaming STT worker: Silero VAD reverse-gate + TinyASR.
//!
//! Reads raw 16 kHz mono signed 16-bit LE PCM from stdin and emits NDJSON lines on stdout:
//!   {"type":"ready"}
//!   {"type":"level","rms":0.12,"vad":0.95}
//!   {"type":"voice_start","ts":0.32,"mono_ns":123456789}
//!   {"type":"partial","raw":"...","e2e":"...","ts":1.23,"mono_ns":...,"infer_ms":12.3}
//!   {"type":"voice_end","raw":"...","e2e":"...","ts":1.71,"mono_ns":...,"infer_ms":14.2}

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use tinyasr::{Event, Models, Options, Session, Vad, VadState, Word};

const SAMPLE_RATE: u32 = 16_000;
const FRAME_SAMPLES: usize = 512; // 32 ms at 16 kHz (required by Silero VAD)
const FRAME_BYTES: usize = FRAME_SAMPLES * 2;

#[derive(Debug, Clone, PartialEq)]
struct Args {
    model_dir: PathBuf,
    lang: String,
    threads: usize,
    beam: usize,
    vad_threshold: f32,
    onset_ms: u32,
    silence_ms: u32,
    preroll_ms: u32,
    chunk_ms: u32,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("stt/models/tinyasr"),
            lang: "ru".to_string(),
            threads: 4,
            beam: 4,
            vad_threshold: 0.5,
            onset_ms: 96,
            silence_ms: 480,
            preroll_ms: 192,
            chunk_ms: 96,
        }
    }
}

fn parse_args<I>(iter: I) -> Result<Args, String>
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
            "--threads" => {
                let v = next_val(&mut it, "--threads")?;
                args.threads = v.parse().map_err(|_| format!("invalid --threads: {v}"))?;
            }
            "--beam" => {
                let v = next_val(&mut it, "--beam")?;
                args.beam = v.parse().map_err(|_| format!("invalid --beam: {v}"))?;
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
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

fn find_model_files(model_dir: &Path) -> Result<(PathBuf, PathBuf), String> {
    let entries = fs::read_dir(model_dir)
        .map_err(|e| format!("failed to read model dir {}: {e}", model_dir.display()))?;
    let mut tzf_files: Vec<PathBuf> = Vec::new();
    let mut vad_file: Option<PathBuf> = None;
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
    Ok((tzf, vad))
}

fn frame_level(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = frame.iter().map(|s| s * s).sum();
    let rms = (sum_sq / frame.len() as f32).sqrt();
    let scaled = (rms * 4.5).min(1.0);
    (scaled * 1000.0).round() / 1000.0
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

fn round2_f64(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3_f64(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(target_os = "linux")]
fn mono_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid mutable pointer to initialized timespec struct.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc == 0 {
        (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
    } else {
        0
    }
}

#[cfg(not(target_os = "linux"))]
fn mono_ns() -> u64 {
    use std::sync::OnceLock;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn ms_to_frames(ms: u32) -> usize {
    ((ms as f64 / 32.0).round() as usize).max(1)
}

#[derive(Default)]
struct UtteranceText {
    committed: Vec<Word>,
    partial_open: Vec<Word>,
    partial_tail: Vec<Word>,
}

impl UtteranceText {
    fn clear(&mut self) {
        self.committed.clear();
        self.partial_open.clear();
        self.partial_tail.clear();
    }

    fn apply_events(&mut self, events: Vec<Event>) {
        for ev in events {
            match ev {
                Event::Commit(words) => {
                    self.committed.extend(words);
                    self.partial_open.clear();
                    self.partial_tail.clear();
                }
                Event::Replace(words) => {
                    self.committed = words;
                    self.partial_open.clear();
                    self.partial_tail.clear();
                }
                Event::Partial { open, tail } => {
                    self.partial_open = open;
                    self.partial_tail = tail;
                }
                Event::Eou { .. } => {}
            }
        }
    }

    fn format(&self) -> String {
        format_words(
            self.committed
                .iter()
                .chain(self.partial_open.iter())
                .chain(self.partial_tail.iter()),
        )
    }
}

fn format_words<'a>(words: impl Iterator<Item = &'a Word>) -> String {
    let mut out = String::new();
    for w in words {
        if w.text.is_empty() {
            continue;
        }
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out.trim().to_string()
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum OutEvent<'a> {
    #[serde(rename = "ready")]
    Ready,
    #[serde(rename = "level")]
    Level { rms: f32, vad: f32 },
    #[serde(rename = "voice_start")]
    VoiceStart { ts: f64, mono_ns: u64 },
    #[serde(rename = "partial")]
    Partial {
        raw: &'a str,
        e2e: &'a str,
        ts: f64,
        mono_ns: u64,
        infer_ms: f64,
    },
    #[serde(rename = "voice_end")]
    VoiceEnd {
        raw: &'a str,
        e2e: &'a str,
        ts: f64,
        mono_ns: u64,
        infer_ms: f64,
    },
}

fn emit(ev: &OutEvent<'_>) {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    if serde_json::to_writer(&mut handle, ev).is_err() {
        std::process::exit(0);
    }
    if handle.write_all(b"\n").is_err() || handle.flush().is_err() {
        std::process::exit(0);
    }
}

struct Pipeline {
    args: Args,
    models: Models,
    vad: Vad,
    vad_state: VadState,
    onset_frames: usize,
    silence_frames: usize,
    preroll_frames: usize,
    chunk_frames: usize,
    preroll: VecDeque<[f32; FRAME_SAMPLES]>,
    pending: Vec<f32>,
    active: bool,
    session: Option<Session<'static>>,
    text: UtteranceText,
    last_emitted: String,
    speech_streak: usize,
    silence_streak: usize,
    total_samples: u64,
    level_tick: u64,
    level_nonzero: bool,
}

/// Runs the reverse Silero VAD gate feeding a leaked `&'static Models` so `Session<'static>`
/// can live cleanly inside `Pipeline` without self-referential lifetimes.
fn run_pipeline(args: Args) -> Result<(), String> {
    let (tzf_path, vad_path) = find_model_files(&args.model_dir)?;
    let vad_bytes = fs::read(&vad_path)
        .map_err(|e| format!("failed to read {}: {e}", vad_path.display()))?;
    let mut models =
        Models::load_file(&tzf_path, &vad_path).map_err(|e| format!("load models: {e}"))?;
    models.set_threads(args.threads.max(1));
    let vad = Vad::from_onnx(&vad_bytes).map_err(|e| format!("load vad: {e}"))?;

    let mut pipe = Pipeline::new(args, models, vad);
    emit(&OutEvent::Ready);

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut buf = [0u8; FRAME_BYTES];
    let mut filled = 0usize;
    let mut read_buf = [0u8; FRAME_BYTES];

    loop {
        let n = reader
            .read(&mut read_buf)
            .map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            break;
        }
        let mut offset = 0usize;
        while offset < n {
            let take = (FRAME_BYTES - filled).min(n - offset);
            buf[filled..filled + take].copy_from_slice(&read_buf[offset..offset + take]);
            filled += take;
            offset += take;
            if filled == FRAME_BYTES {
                let frame = pcm_s16le_to_f32(&buf);
                pipe.process_frame(frame)?;
                filled = 0;
            }
        }
    }
    pipe.close();
    Ok(())
}

fn pcm_s16le_to_f32(raw: &[u8; FRAME_BYTES]) -> [f32; FRAME_SAMPLES] {
    let mut out = [0.0f32; FRAME_SAMPLES];
    for (i, sample) in out.iter_mut().enumerate() {
        let v = i16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        *sample = v as f32 / 32768.0;
    }
    out
}

impl Pipeline {
    fn new(args: Args, models: Models, vad: Vad) -> Self {
        let onset_frames = ms_to_frames(args.onset_ms);
        let silence_frames = ms_to_frames(args.silence_ms);
        let preroll_frames = ms_to_frames(args.preroll_ms);
        let chunk_frames = ms_to_frames(args.chunk_ms);
        Self {
            args,
            models,
            vad,
            vad_state: VadState::new(),
            onset_frames,
            silence_frames,
            preroll_frames,
            chunk_frames,
            preroll: VecDeque::with_capacity(preroll_frames),
            pending: Vec::with_capacity(chunk_frames * FRAME_SAMPLES),
            active: false,
            session: None,
            text: UtteranceText::default(),
            last_emitted: String::new(),
            speech_streak: 0,
            silence_streak: 0,
            total_samples: 0,
            level_tick: 0,
            level_nonzero: false,
        }
    }

    fn ts(&self) -> f64 {
        round3_f64(self.total_samples as f64 / SAMPLE_RATE as f64)
    }

    fn emit_level(&mut self, frame: &[f32; FRAME_SAMPLES], prob: f32) {
        self.level_tick += 1;
        if self.level_tick % 2 != 0 {
            return;
        }
        let level = frame_level(frame);
        if self.active || level > 0.01 {
            self.level_nonzero = true;
            emit(&OutEvent::Level {
                rms: level,
                vad: round3(prob),
            });
        } else if self.level_nonzero {
            self.level_nonzero = false;
            emit(&OutEvent::Level { rms: 0.0, vad: 0.0 });
        }
    }

    fn new_session(&self) -> Result<Session<'static>, String> {
        let models_ref: &Models = &self.models;
        // SAFETY: `self.models` lives in `Pipeline` for the entire process lifetime and
        // `self.session` is always dropped before `Pipeline` finishes.
        let static_ref: &'static Models = unsafe { &*(models_ref as *const Models) };
        let opts = Options {
            beam: self.args.beam.max(1),
            ..Options::default()
        };
        Session::new(static_ref, &self.args.lang, opts)
    }

    fn reset_utterance(&mut self) {
        self.session = None;
        self.pending.clear();
        self.preroll.clear();
        self.text.clear();
        self.last_emitted.clear();
        self.active = false;
        self.speech_streak = 0;
        self.silence_streak = 0;
        self.vad_state = VadState::new();
    }

    fn feed_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let Some(session) = self.session.as_mut() else {
            self.pending.clear();
            return;
        };
        let t0 = Instant::now();
        let events = session.push(&self.pending);
        let infer_ms = round2_f64(t0.elapsed().as_secs_f64() * 1000.0);
        self.pending.clear();
        self.text.apply_events(events);
        let formatted = self.text.format();
        if !formatted.is_empty() && formatted != self.last_emitted {
            self.last_emitted = formatted.clone();
            emit(&OutEvent::Partial {
                raw: &formatted,
                e2e: &formatted,
                ts: self.ts(),
                mono_ns: mono_ns(),
                infer_ms,
            });
        }
    }

    fn finish_utterance(&mut self) {
        if !self.active {
            return;
        }
        self.feed_pending();
        let mut infer_ms = 0.0;
        if let Some(mut session) = self.session.take() {
            let t0 = Instant::now();
            let events = session.finish();
            infer_ms = round2_f64(t0.elapsed().as_secs_f64() * 1000.0);
            self.text.apply_events(events);
        }
        let formatted = self.text.format();
        emit(&OutEvent::VoiceEnd {
            raw: &formatted,
            e2e: &formatted,
            ts: self.ts(),
            mono_ns: mono_ns(),
            infer_ms,
        });
        self.reset_utterance();
    }

    fn process_frame(&mut self, frame: [f32; FRAME_SAMPLES]) -> Result<(), String> {
        self.total_samples += FRAME_SAMPLES as u64;
        let prob = self.vad.chunk(&mut self.vad_state, &frame);
        let is_speech = prob >= self.args.vad_threshold;
        self.emit_level(&frame, prob);

        if !self.active {
            if self.preroll.len() == self.preroll_frames {
                self.preroll.pop_front();
            }
            self.preroll.push_back(frame);
            self.speech_streak = if is_speech { self.speech_streak + 1 } else { 0 };
            if self.speech_streak >= self.onset_frames {
                self.session = Some(self.new_session()?);
                self.active = true;
                self.silence_streak = 0;
                emit(&OutEvent::VoiceStart {
                    ts: self.ts(),
                    mono_ns: mono_ns(),
                });
                while let Some(pf) = self.preroll.pop_front() {
                    self.pending.extend_from_slice(&pf);
                }
                self.feed_pending();
            }
            return Ok(());
        }

        self.pending.extend_from_slice(&frame);
        if is_speech {
            self.silence_streak = 0;
        } else {
            self.silence_streak += 1;
        }

        if self.pending.len() >= self.chunk_frames * FRAME_SAMPLES {
            self.feed_pending();
        }
        if self.silence_streak >= self.silence_frames {
            self.finish_utterance();
        }
        Ok(())
    }

    fn close(&mut self) {
        self.finish_utterance();
    }
}

fn main() {
    let args = match parse_args(env::args().skip(1)) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("tinyasr-worker: {err}");
            std::process::exit(2);
        }
    };
    if let Err(err) = run_pipeline(args) {
        eprintln!("tinyasr-worker: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, join: bool) -> Word {
        Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.1,
            join,
        }
    }

    #[test]
    fn format_words_respects_join_flag() {
        let words = [word("Привет,", false), word("мир", false), word("!", true)];
        assert_eq!(format_words(words.iter()), "Привет, мир!");
    }

    #[test]
    fn frame_level_scales_and_clamps() {
        assert_eq!(frame_level(&[0.0; 16]), 0.0);
        assert_eq!(frame_level(&[0.5; 16]), 1.0);
        let lvl = frame_level(&[0.1; 16]);
        assert!((lvl - 0.45).abs() < 0.002, "got {lvl}");
    }

    #[test]
    fn parse_args_reads_all_flags() {
        let parsed = parse_args([
            "--model-dir",
            "models/t",
            "--lang",
            "en",
            "--threads",
            "2",
            "--beam",
            "1",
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
        ]
        .into_iter()
        .map(String::from))
        .expect("parse args");
        assert_eq!(parsed.model_dir, PathBuf::from("models/t"));
        assert_eq!(parsed.lang, "en");
        assert_eq!(parsed.threads, 2);
        assert_eq!(parsed.beam, 1);
        assert!((parsed.vad_threshold - 0.6).abs() < 1e-6);
        assert_eq!(parsed.onset_ms, 64);
        assert_eq!(parsed.silence_ms, 320);
        assert_eq!(parsed.preroll_ms, 128);
        assert_eq!(parsed.chunk_ms, 64);
    }

    #[test]
    fn find_model_files_discovers_tzf_and_vad() {
        let tmp = env::temp_dir().join(format!("tinyasr-worker-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        fs::write(tmp.join("en-ru-uk.tzf"), b"x").expect("write tzf");
        fs::write(tmp.join("silero_vad.onnx"), b"y").expect("write vad");
        let (tzf, vad) = find_model_files(&tmp).expect("find");
        assert_eq!(tzf.file_name().and_then(|n| n.to_str()), Some("en-ru-uk.tzf"));
        assert_eq!(
            vad.file_name().and_then(|n| n.to_str()),
            Some("silero_vad.onnx")
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
