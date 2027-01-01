//! Streaming Silero VAD + `tinylid` auto-LID + `tinyasr::Session` (EOU + hotwords) pipeline.

use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read, Write};
use std::time::Instant;

use serde::Serialize;
use tinyasr::{Event, Models, Options, Session, Vad, VadState, Word, lid as tinylid};

use crate::args::Args;
use crate::lid::{find_model_files, load_lid_model, resolve_candidates, select_language};

pub const SAMPLE_RATE: u32 = 16_000;
pub const FRAME_SAMPLES: usize = 512; // 32 ms at 16 kHz (required by Silero VAD)
pub const FRAME_BYTES: usize = FRAME_SAMPLES * 2;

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

fn pcm_s16le_to_f32(raw: &[u8; FRAME_BYTES]) -> [f32; FRAME_SAMPLES] {
    let mut out = [0.0f32; FRAME_SAMPLES];
    for (i, sample) in out.iter_mut().enumerate() {
        let v = i16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        *sample = v as f32 / 32768.0;
    }
    out
}

#[derive(Default, Debug, Clone, Copy, PartialEq)]
struct EventSummary {
    saw_commit: bool,
    last_eou_p: Option<f32>,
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

    fn apply_events(&mut self, events: Vec<Event>) -> EventSummary {
        let mut summary = EventSummary::default();
        for ev in events {
            match ev {
                Event::Commit(words) => {
                    if !words.is_empty() {
                        summary.saw_commit = true;
                        self.committed.extend(words);
                    }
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
                Event::Eou { p, .. } => {
                    summary.last_eou_p = Some(p);
                }
            }
        }
        summary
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
        #[serde(skip_serializing_if = "Option::is_none")]
        lang: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        lid_prob: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        eou_p: Option<f32>,
    },
    #[serde(rename = "voice_end")]
    VoiceEnd {
        raw: &'a str,
        e2e: &'a str,
        ts: f64,
        mono_ns: u64,
        infer_ms: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        lang: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        lid_prob: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        eou_p: Option<f32>,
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
    lid: Option<tinylid::Model>,
    candidates: Vec<String>,
    vad_state: VadState,
    onset_frames: usize,
    silence_frames: usize,
    eou_max_silence_frames: usize,
    preroll_frames: usize,
    chunk_frames: usize,
    lid_window_samples: usize,
    preroll: VecDeque<[f32; FRAME_SAMPLES]>,
    lid_buf: Vec<f32>,
    pending: Vec<f32>,
    active: bool,
    session: Option<Session<'static>>,
    active_lang: Option<String>,
    active_lid_prob: Option<f32>,
    last_eou_p: Option<f32>,
    text: UtteranceText,
    last_emitted: String,
    speech_streak: usize,
    silence_streak: usize,
    total_samples: u64,
    level_tick: u64,
    level_nonzero: bool,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // Ensure `Session<'static>` referencing `self.models` drops before `self.models`.
        self.session = None;
    }
}

pub fn run_pipeline(args: Args) -> Result<(), String> {
    let paths = find_model_files(&args.model_dir, args.lid_model.as_deref())?;
    let vad_bytes = fs::read(&paths.vad)
        .map_err(|e| format!("failed to read {}: {e}", paths.vad.display()))?;
    let mut models =
        Models::load_file(&paths.tzf, &paths.vad).map_err(|e| format!("load models: {e}"))?;
    models.set_threads(args.threads.max(1));
    let vad = Vad::from_onnx(&vad_bytes).map_err(|e| format!("load vad: {e}"))?;
    let candidates = resolve_candidates(&args.langs, &models.langs());
    let is_auto = args.lang.eq_ignore_ascii_case("auto");
    let lid = if is_auto {
        match paths.lid.as_deref() {
            Some(p) => Some(load_lid_model(p, &vad_bytes, args.threads)?),
            None => {
                eprintln!(
                    "tinyasr-worker: tinylid.bin not found in {}, falling back to '{}'",
                    args.model_dir.display(),
                    candidates.first().map_or("ru", String::as_str)
                );
                None
            }
        }
    } else {
        None
    };

    let mut pipe = Pipeline::new(args, models, vad, lid, candidates);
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
                pipe.process_frame(pcm_s16le_to_f32(&buf))?;
                filled = 0;
            }
        }
    }
    pipe.finish_utterance();
    Ok(())
}

impl Pipeline {
    fn new(
        args: Args,
        models: Models,
        vad: Vad,
        lid: Option<tinylid::Model>,
        candidates: Vec<String>,
    ) -> Self {
        let onset_frames = ms_to_frames(args.onset_ms);
        let silence_frames = ms_to_frames(args.silence_ms);
        let eou_max_silence_frames = ms_to_frames(args.eou_max_silence_ms).max(silence_frames);
        let preroll_frames = ms_to_frames(args.preroll_ms);
        let chunk_frames = ms_to_frames(args.chunk_ms);
        let lid_window_samples =
            ((args.lid_window_ms as f64 / 1000.0) * SAMPLE_RATE as f64).round() as usize;
        Self {
            args,
            models,
            vad,
            lid,
            candidates,
            vad_state: VadState::new(),
            onset_frames,
            silence_frames,
            eou_max_silence_frames,
            preroll_frames,
            chunk_frames,
            lid_window_samples: lid_window_samples.max(FRAME_SAMPLES),
            preroll: VecDeque::with_capacity(preroll_frames),
            lid_buf: Vec::with_capacity(lid_window_samples.max(FRAME_SAMPLES)),
            pending: Vec::with_capacity(chunk_frames * FRAME_SAMPLES),
            active: false,
            session: None,
            active_lang: None,
            active_lid_prob: None,
            last_eou_p: None,
            text: UtteranceText::default(),
            last_emitted: String::new(),
            speech_streak: 0,
            silence_streak: 0,
            total_samples: 0,
            level_tick: 0,
            level_nonzero: false,
        }
    }

    fn use_auto_lid(&self) -> bool {
        self.args.lang.eq_ignore_ascii_case("auto")
            && self.lid.is_some()
            && self.candidates.len() > 1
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

    fn open_session(&mut self, lang: &str) -> Result<(), String> {
        let models_ref: &Models = &self.models;
        // SAFETY: `self.models` outlives `self.session` (enforced by `Drop for Pipeline`).
        let static_ref: &'static Models = unsafe { &*(models_ref as *const Models) };
        let opts = Options {
            beam: self.args.beam.max(1),
            low_cpu: self.args.low_cpu,
            ..Options::default()
        };
        let mut session = Session::new(static_ref, lang, opts)?;
        if !self.args.hotwords.is_empty() {
            let refs: Vec<&str> = self.args.hotwords.iter().map(String::as_str).collect();
            session.set_context_phrases(&refs, self.args.context_score);
        }
        self.active_lang = Some(session.lang().to_string());
        self.session = Some(session);
        Ok(())
    }

    fn fixed_lang(&self) -> String {
        if self.args.lang.eq_ignore_ascii_case("auto") {
            self.candidates
                .first()
                .cloned()
                .unwrap_or_else(|| "ru".to_string())
        } else {
            self.args.lang.clone()
        }
    }

    fn reset_utterance(&mut self) {
        self.session = None;
        self.active_lang = None;
        self.active_lid_prob = None;
        self.last_eou_p = None;
        self.lid_buf.clear();
        self.pending.clear();
        self.preroll.clear();
        self.text.clear();
        self.last_emitted.clear();
        self.active = false;
        self.speech_streak = 0;
        self.silence_streak = 0;
        self.vad_state = VadState::new();
    }

    fn resolve_lid_and_start(&mut self) -> Result<(), String> {
        let (lang, prob) = select_language(
            self.lid.as_ref(),
            &self.lid_buf,
            &self.candidates,
            self.args.lid_min_prob,
        );
        self.active_lid_prob = prob.map(round3);
        self.open_session(&lang)?;
        self.pending.append(&mut self.lid_buf);
        let _ = self.feed_pending();
        Ok(())
    }

    fn feed_pending(&mut self) -> EventSummary {
        if self.pending.is_empty() {
            return EventSummary::default();
        }
        let Some(session) = self.session.as_mut() else {
            self.pending.clear();
            return EventSummary::default();
        };
        let t0 = Instant::now();
        let events = session.push(&self.pending);
        let infer_ms = round2_f64(t0.elapsed().as_secs_f64() * 1000.0);
        self.pending.clear();
        let summary = self.text.apply_events(events);
        if summary.last_eou_p.is_some() {
            self.last_eou_p = summary.last_eou_p;
        }
        let formatted = self.text.format();
        if !formatted.is_empty() && formatted != self.last_emitted {
            self.last_emitted = formatted.clone();
            emit(&OutEvent::Partial {
                raw: &formatted,
                e2e: &formatted,
                ts: self.ts(),
                mono_ns: mono_ns(),
                infer_ms,
                lang: self.active_lang.as_deref(),
                lid_prob: self.active_lid_prob,
                eou_p: self.last_eou_p.map(round3),
            });
        }
        summary
    }

    fn finish_utterance(&mut self) {
        if !self.active {
            return;
        }
        if self.session.is_none() && !self.lid_buf.is_empty() {
            let _ = self.resolve_lid_and_start();
        }
        let _ = self.feed_pending();
        let mut infer_ms = 0.0;
        if let Some(mut session) = self.session.take() {
            let t0 = Instant::now();
            let events = session.finish();
            infer_ms = round2_f64(t0.elapsed().as_secs_f64() * 1000.0);
            let summary = self.text.apply_events(events);
            if summary.last_eou_p.is_some() {
                self.last_eou_p = summary.last_eou_p;
            }
        }
        let formatted = self.text.format();
        emit(&OutEvent::VoiceEnd {
            raw: &formatted,
            e2e: &formatted,
            ts: self.ts(),
            mono_ns: mono_ns(),
            infer_ms,
            lang: self.active_lang.as_deref(),
            lid_prob: self.active_lid_prob,
            eou_p: self.last_eou_p.map(round3),
        });
        self.reset_utterance();
    }

    fn silence_cutoff(&self) -> usize {
        if !self.args.eou {
            return self.silence_frames;
        }
        if self.last_eou_p.is_some_and(|p| p < 0.5) {
            self.eou_max_silence_frames
        } else {
            self.silence_frames.max(ms_to_frames(560))
        }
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
                self.active = true;
                self.silence_streak = 0;
                emit(&OutEvent::VoiceStart {
                    ts: self.ts(),
                    mono_ns: mono_ns(),
                });
                if self.use_auto_lid() {
                    while let Some(pf) = self.preroll.pop_front() {
                        self.lid_buf.extend_from_slice(&pf);
                    }
                    if self.lid_buf.len() >= self.lid_window_samples {
                        self.resolve_lid_and_start()?;
                    }
                } else {
                    let lang = self.fixed_lang();
                    self.open_session(&lang)?;
                    while let Some(pf) = self.preroll.pop_front() {
                        self.pending.extend_from_slice(&pf);
                    }
                    let _ = self.feed_pending();
                }
            }
            return Ok(());
        }

        if is_speech {
            self.silence_streak = 0;
        } else {
            self.silence_streak += 1;
        }

        if self.session.is_none() {
            self.lid_buf.extend_from_slice(&frame);
            if self.lid_buf.len() >= self.lid_window_samples
                || self.silence_streak >= self.silence_frames
            {
                self.resolve_lid_and_start()?;
            }
            if self.silence_streak >= self.silence_cutoff() {
                self.finish_utterance();
            }
            return Ok(());
        }

        self.pending.extend_from_slice(&frame);
        let mut summary = EventSummary::default();
        if self.pending.len() >= self.chunk_frames * FRAME_SAMPLES {
            summary = self.feed_pending();
        }
        if self.args.eou
            && summary.saw_commit
            && self.silence_streak > 0
            && self.last_eou_p.is_some_and(|p| p >= 0.5)
        {
            self.finish_utterance();
            return Ok(());
        }
        if self.silence_streak >= self.silence_cutoff() {
            self.finish_utterance();
        }
        Ok(())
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
    fn utterance_text_tracks_commit_partial_and_eou() {
        let mut ut = UtteranceText::default();
        let s1 = ut.apply_events(vec![
            Event::Partial {
                open: vec![word("Открой", false)],
                tail: vec![word("Reddit", false)],
            },
            Event::Eou { at: 1.2, p: 0.2 },
        ]);
        assert!(!s1.saw_commit);
        assert_eq!(s1.last_eou_p, Some(0.2));
        assert_eq!(ut.format(), "Открой Reddit");

        let s2 = ut.apply_events(vec![
            Event::Commit(vec![word("Открой", false), word("Reddit.", false)]),
            Event::Eou { at: 1.6, p: 0.91 },
        ]);
        assert!(s2.saw_commit);
        assert_eq!(s2.last_eou_p, Some(0.91));
        assert_eq!(ut.format(), "Открой Reddit.");
    }
}
