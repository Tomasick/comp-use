//! 2-thread async Silero VAD + speculative `tinylid` auto-LID + `tinyasr::Session` pipeline.

use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use serde::Serialize;
use tinyasr::{Event, Models, Options, Session, Vad, VadState, Word, lid as tinylid};

use crate::args::Args;
use crate::lid::{find_model_files, load_lid_model, resolve_candidates, select_language};

pub const SAMPLE_RATE: u32 = 16_000;
pub const FRAME_SAMPLES: usize = 512; // 32 ms at 16 kHz (required by Silero VAD)
pub const FRAME_BYTES: usize = FRAME_SAMPLES * 2;
const FINISH_SILENCE_PAD_SAMPLES: usize = SAMPLE_RATE as usize;
const RETRY_LEAD_SILENCE_SAMPLES: usize = (SAMPLE_RATE as usize * 320) / 1000;
const PROBE_TRAIL_SILENCE_SAMPLES: usize = (SAMPLE_RATE as usize * 320) / 1000;
const MAX_SHORT_RETRY_SAMPLES: usize = SAMPLE_RATE as usize * 3;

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

    fn format_stable(&self) -> String {
        format_words(self.committed.iter())
    }

    fn format_open(&self) -> String {
        format_words(self.committed.iter().chain(self.partial_open.iter()))
    }

    fn format_tail(&self) -> String {
        format_words(self.partial_tail.iter())
    }
}

fn should_probe_short_silence(
    text_empty: bool,
    already_probed: bool,
    silence_streak: usize,
    short_samples: usize,
) -> bool {
    text_empty
        && !already_probed
        && silence_streak >= ms_to_frames(128)
        && short_samples >= ms_to_frames(160) * FRAME_SAMPLES
}

fn apply_events_tracking_last(
    text: &mut UtteranceText,
    events: Vec<Event>,
) -> (EventSummary, String) {
    let mut summary = EventSummary::default();
    let mut last_nonempty = String::new();
    for ev in events {
        let ev_summary = text.apply_events(vec![ev]);
        if ev_summary.saw_commit {
            summary.saw_commit = true;
        }
        if ev_summary.last_eou_p.is_some() {
            summary.last_eou_p = ev_summary.last_eou_p;
        }
        let cur = text.format();
        if !cur.is_empty() {
            last_nonempty = cur;
        }
    }
    (summary, last_nonempty)
}

fn select_final_text(current: String, fallback: String) -> String {
    if !current.is_empty() {
        current
    } else {
        fallback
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
        #[serde(skip_serializing_if = "Option::is_none")]
        stable: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        open: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tail: Option<&'a str>,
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

enum WorkerMsg {
    Start {
        id: u64,
        preroll: Vec<f32>,
        ts: f64,
    },
    Audio {
        id: u64,
        frame: [f32; FRAME_SAMPLES],
        silence_streak: usize,
        ts: f64,
    },
    End {
        id: u64,
        ts: f64,
    },
}

struct InferenceEngine {
    args: Args,
    models: Models,
    lid: Option<tinylid::Model>,
    candidates: Vec<String>,
    silence_frames: usize,
    eou_max_silence_frames: usize,
    chunk_samples: usize,
    lid_window_samples: usize,
    pending: Vec<f32>,
    lid_buf: Vec<f32>,
    lid_pending: bool,
    active_id: Option<u64>,
    session: Option<Session<'static>>,
    active_lang: Option<String>,
    active_lid_prob: Option<f32>,
    last_eou_p: Option<f32>,
    last_ts: f64,
    last_silence_streak: usize,
    text: UtteranceText,
    last_emitted: String,
    short_audio: Vec<f32>,
    short_probed: bool,
    finished_id: Arc<AtomicU64>,
}

impl Drop for InferenceEngine {
    fn drop(&mut self) {
        // Ensure `Session<'static>` referencing `self.models` drops before `self.models`.
        self.session = None;
    }
}

impl InferenceEngine {
    fn load(args: Args, finished_id: Arc<AtomicU64>) -> Result<Self, String> {
        let paths = find_model_files(&args.model_dir, args.lid_model.as_deref())?;
        let vad_bytes = fs::read(&paths.vad)
            .map_err(|e| format!("failed to read {}: {e}", paths.vad.display()))?;
        let mut models =
            Models::load_file(&paths.tzf, &paths.vad).map_err(|e| format!("load models: {e}"))?;
        models.set_threads(args.threads.max(1));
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
        let silence_frames = ms_to_frames(args.silence_ms);
        let eou_max_silence_frames = ms_to_frames(args.eou_max_silence_ms).max(silence_frames);
        let chunk_samples = ms_to_frames(args.chunk_ms) * FRAME_SAMPLES;
        let lid_window_samples =
            ((args.lid_window_ms as f64 / 1000.0) * SAMPLE_RATE as f64).round() as usize;
        let lid_window_samples = lid_window_samples.max(FRAME_SAMPLES);
        Ok(Self {
            args,
            models,
            lid,
            candidates,
            silence_frames,
            eou_max_silence_frames,
            chunk_samples,
            lid_window_samples,
            pending: Vec::with_capacity(chunk_samples),
            lid_buf: Vec::with_capacity(lid_window_samples),
            lid_pending: false,
            active_id: None,
            session: None,
            active_lang: None,
            active_lid_prob: None,
            last_eou_p: None,
            last_ts: 0.0,
            last_silence_streak: 0,
            text: UtteranceText::default(),
            last_emitted: String::new(),
            short_audio: Vec::new(),
            short_probed: false,
            finished_id,
        })
    }

    fn use_auto_lid(&self) -> bool {
        self.args.lang.eq_ignore_ascii_case("auto")
            && self.lid.is_some()
            && self.candidates.len() > 1
    }

    fn default_lang(&self) -> String {
        if self.args.lang.eq_ignore_ascii_case("auto") {
            self.candidates
                .first()
                .cloned()
                .unwrap_or_else(|| "ru".to_string())
        } else {
            self.args.lang.clone()
        }
    }

    fn open_session(&mut self, lang: &str) -> Result<(), String> {
        let models_ref: &Models = &self.models;
        // SAFETY: `self.models` outlives `self.session` (enforced by `Drop for InferenceEngine`).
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

    fn reset_utterance(&mut self) {
        self.session = None;
        self.active_id = None;
        self.active_lang = None;
        self.active_lid_prob = None;
        self.last_eou_p = None;
        self.lid_pending = false;
        self.lid_buf.clear();
        self.pending.clear();
        self.text.clear();
        self.last_emitted.clear();
        self.short_audio.clear();
        self.short_probed = false;
        self.last_silence_streak = 0;
    }

    fn check_lid(&mut self) -> Result<(), String> {
        if !self.lid_pending || self.lid_buf.len() < self.lid_window_samples {
            return Ok(());
        }
        self.lid_pending = false;
        let (lang, prob) = select_language(
            self.lid.as_ref(),
            &self.lid_buf,
            &self.candidates,
            self.args.lid_min_prob,
        );
        self.active_lid_prob = prob.map(round3);
        let same_lang = self
            .active_lang
            .as_deref()
            .is_some_and(|cur| cur.eq_ignore_ascii_case(&lang));
        if same_lang {
            self.lid_buf.clear();
            return Ok(());
        }
        // Detected a different language (e.g. "en"): restart session and replay initial window.
        self.session = None;
        self.text.clear();
        self.last_emitted.clear();
        self.pending.clear();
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
        if !formatted.is_empty() {
            self.short_audio.clear();
        }
        if !formatted.is_empty() && formatted != self.last_emitted {
            self.last_emitted = formatted.clone();
            let stable = self.text.format_stable();
            let open = self.text.format_open();
            let tail = self.text.format_tail();
            emit(&OutEvent::Partial {
                raw: &formatted,
                e2e: &formatted,
                stable: (!stable.is_empty()).then_some(stable.as_str()),
                open: (!open.is_empty()).then_some(open.as_str()),
                tail: (!tail.is_empty()).then_some(tail.as_str()),
                ts: self.last_ts,
                mono_ns: mono_ns(),
                infer_ms,
                lang: self.active_lang.as_deref(),
                lid_prob: self.active_lid_prob,
                eou_p: self.last_eou_p.map(round3),
            });
        }
        summary
    }

    fn silence_cutoff(&self) -> usize {
        if !self.args.eou || self.text.format().is_empty() {
            return self.silence_frames;
        }
        if self.last_eou_p.is_some_and(|p| p < 0.5) {
            self.eou_max_silence_frames
        } else {
            self.silence_frames.max(ms_to_frames(480))
        }
    }

    fn decode_short_audio(&self, lang: &str, trail_pad_samples: usize) -> (String, f64) {
        let t0 = Instant::now();
        let opts = Options {
            beam: 1,
            low_cpu: false,
            ..Options::default()
        };
        let Ok(mut session) = Session::new(&self.models, lang, opts) else {
            return (String::new(), 0.0);
        };
        if !self.args.hotwords.is_empty() {
            let refs: Vec<&str> = self.args.hotwords.iter().map(String::as_str).collect();
            session.set_context_phrases(&refs, self.args.context_score);
        }
        let mut padded = Vec::with_capacity(
            RETRY_LEAD_SILENCE_SAMPLES + self.short_audio.len() + trail_pad_samples,
        );
        padded.resize(RETRY_LEAD_SILENCE_SAMPLES, 0.0);
        padded.extend_from_slice(&self.short_audio);
        padded.resize(padded.len() + trail_pad_samples, 0.0);

        let mut text = UtteranceText::default();
        let mut last_nonempty = String::new();
        for chunk in padded.chunks(self.chunk_samples.max(FRAME_SAMPLES)) {
            let (_, seen) = apply_events_tracking_last(&mut text, session.push(chunk));
            if !seen.is_empty() {
                last_nonempty = seen;
            }
        }
        let (_, seen) = apply_events_tracking_last(&mut text, session.finish());
        if !seen.is_empty() {
            last_nonempty = seen;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (select_final_text(text.format(), last_nonempty), elapsed_ms)
    }

    fn retry_short_utterance(&self, lang: &str) -> (String, f64) {
        self.decode_short_audio(lang, FINISH_SILENCE_PAD_SAMPLES)
    }

    fn probe_short_utterance(&mut self) {
        self.short_probed = true;
        let lang = self
            .active_lang
            .clone()
            .unwrap_or_else(|| self.default_lang());
        let (probed, infer_ms) = self.decode_short_audio(&lang, PROBE_TRAIL_SILENCE_SAMPLES);
        if !probed.is_empty() && probed != self.last_emitted {
            self.last_emitted = probed.clone();
            emit(&OutEvent::Partial {
                raw: &probed,
                e2e: &probed,
                stable: None,
                open: None,
                tail: Some(&probed),
                ts: self.last_ts,
                mono_ns: mono_ns(),
                infer_ms: round2_f64(infer_ms),
                lang: self.active_lang.as_deref(),
                lid_prob: self.active_lid_prob,
                eou_p: self.last_eou_p.map(round3),
            });
        }
    }

    fn finish_utterance(&mut self) {
        let Some(id) = self.active_id else {
            return;
        };
        let _ = self.feed_pending();
        let mut fallback_text = self.text.format();
        let mut infer_ms = 0.0;
        if let Some(mut session) = self.session.take() {
            let t0 = Instant::now();
            if self.text.format().is_empty() {
                let zeros = vec![0.0f32; FINISH_SILENCE_PAD_SAMPLES];
                let (pad_summary, seen) =
                    apply_events_tracking_last(&mut self.text, session.push(&zeros));
                if pad_summary.last_eou_p.is_some() {
                    self.last_eou_p = pad_summary.last_eou_p;
                }
                if !seen.is_empty() {
                    fallback_text = seen;
                }
                let cur = self.text.format();
                if !cur.is_empty() {
                    fallback_text = cur;
                }
            }
            let (summary, _) = apply_events_tracking_last(&mut self.text, session.finish());
            infer_ms = round2_f64(t0.elapsed().as_secs_f64() * 1000.0);
            if summary.last_eou_p.is_some() {
                self.last_eou_p = summary.last_eou_p;
            }
        }
        let mut formatted = select_final_text(self.text.format(), fallback_text);
        if formatted.is_empty() && !self.short_audio.is_empty() {
            let lang = self
                .active_lang
                .clone()
                .unwrap_or_else(|| self.default_lang());
            let (retried, retry_ms) = self.retry_short_utterance(&lang);
            infer_ms = round2_f64(infer_ms + retry_ms);
            formatted = retried;
        }
        emit(&OutEvent::VoiceEnd {
            raw: &formatted,
            e2e: &formatted,
            ts: self.last_ts,
            mono_ns: mono_ns(),
            infer_ms,
            lang: self.active_lang.as_deref(),
            lid_prob: self.active_lid_prob,
            eou_p: self.last_eou_p.map(round3),
        });
        self.finished_id.store(id, Ordering::Release);
        self.reset_utterance();
    }

    fn handle_start(&mut self, id: u64, preroll: Vec<f32>, ts: f64) -> Result<(), String> {
        if self.active_id.is_some() {
            self.finish_utterance();
        }
        self.active_id = Some(id);
        self.last_ts = ts;
        self.last_silence_streak = 0;
        let spec_lang = self.default_lang();
        self.open_session(&spec_lang)?;
        self.lid_pending = self.use_auto_lid();
        if self.lid_pending {
            self.lid_buf.extend_from_slice(&preroll);
        }
        self.append_short_audio(&preroll);
        self.pending.extend_from_slice(&preroll);
        let _ = self.feed_pending();
        self.check_lid()?;
        Ok(())
    }

    fn append_short_audio(&mut self, samples: &[f32]) {
        if !self.text.format().is_empty() || self.short_audio.len() >= MAX_SHORT_RETRY_SAMPLES {
            return;
        }
        let room = MAX_SHORT_RETRY_SAMPLES - self.short_audio.len();
        let take = samples.len().min(room);
        self.short_audio.extend_from_slice(&samples[..take]);
    }

    fn push_audio_frame(&mut self, frame: [f32; FRAME_SAMPLES], silence_streak: usize, ts: f64) {
        self.last_ts = ts;
        self.last_silence_streak = silence_streak;
        if self.lid_pending {
            self.lid_buf.extend_from_slice(&frame);
        }
        self.append_short_audio(&frame);
        self.pending.extend_from_slice(&frame);
    }

    fn process_pending(&mut self) -> Result<(), String> {
        if self.lid_pending && self.lid_buf.len() >= self.lid_window_samples {
            self.check_lid()?;
        }
        let mut summary = EventSummary::default();
        if self.pending.len() >= self.chunk_samples {
            summary = self.feed_pending();
        }
        if should_probe_short_silence(
            self.text.format().is_empty(),
            self.short_probed,
            self.last_silence_streak,
            self.short_audio.len(),
        ) {
            self.probe_short_utterance();
        }
        let fast_eou = self.args.eou
            && self.last_silence_streak > 0
            && (self.last_eou_p.is_some_and(|p| p >= 0.75)
                || (summary.saw_commit && self.last_eou_p.is_some_and(|p| p >= 0.5)));
        if fast_eou || self.last_silence_streak >= self.silence_cutoff() {
            self.finish_utterance();
        }
        Ok(())
    }

    fn run_loop(mut self, rx: mpsc::Receiver<WorkerMsg>) -> Result<(), String> {
        while let Ok(msg) = rx.recv() {
            match msg {
                WorkerMsg::Start { id, preroll, ts } => {
                    self.handle_start(id, preroll, ts)?;
                }
                WorkerMsg::Audio {
                    id,
                    frame,
                    silence_streak,
                    ts,
                } => {
                    if self.active_id != Some(id) {
                        continue;
                    }
                    self.push_audio_frame(frame, silence_streak, ts);
                    let mut deferred: Option<WorkerMsg> = None;
                    while let Ok(next) = rx.try_recv() {
                        match next {
                            WorkerMsg::Audio {
                                id: nid,
                                frame: nf,
                                silence_streak: ns,
                                ts: nts,
                            } if nid == id => {
                                self.push_audio_frame(nf, ns, nts);
                            }
                            other => {
                                deferred = Some(other);
                                break;
                            }
                        }
                    }
                    self.process_pending()?;
                    if let Some(d) = deferred {
                        self.handle_deferred(d)?;
                    }
                }
                WorkerMsg::End { id, ts } => {
                    if self.active_id == Some(id) {
                        self.last_ts = ts;
                        self.finish_utterance();
                    }
                }
            }
        }
        self.finish_utterance();
        Ok(())
    }

    fn handle_deferred(&mut self, msg: WorkerMsg) -> Result<(), String> {
        match msg {
            WorkerMsg::Start { id, preroll, ts } => self.handle_start(id, preroll, ts),
            WorkerMsg::End { id, ts } => {
                if self.active_id == Some(id) {
                    self.last_ts = ts;
                    self.finish_utterance();
                }
                Ok(())
            }
            WorkerMsg::Audio { .. } => Ok(()),
        }
    }
}

struct AudioVadLoop {
    vad: Vad,
    vad_state: VadState,
    vad_threshold: f32,
    onset_frames: usize,
    preroll_frames: usize,
    preroll: VecDeque<[f32; FRAME_SAMPLES]>,
    active: bool,
    current_id: u64,
    next_id: u64,
    speech_streak: usize,
    silence_streak: usize,
    total_samples: u64,
    level_tick: u64,
    level_nonzero: bool,
    finished_id: Arc<AtomicU64>,
    tx: mpsc::Sender<WorkerMsg>,
}

impl AudioVadLoop {
    fn new(
        args: &Args,
        vad: Vad,
        finished_id: Arc<AtomicU64>,
        tx: mpsc::Sender<WorkerMsg>,
    ) -> Self {
        let preroll_frames = ms_to_frames(args.preroll_ms);
        Self {
            vad,
            vad_state: VadState::new(),
            vad_threshold: args.vad_threshold,
            onset_frames: ms_to_frames(args.onset_ms),
            preroll_frames,
            preroll: VecDeque::with_capacity(preroll_frames),
            active: false,
            current_id: 0,
            next_id: 1,
            speech_streak: 0,
            silence_streak: 0,
            total_samples: 0,
            level_tick: 0,
            level_nonzero: false,
            finished_id,
            tx,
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

    fn process_frame(&mut self, frame: [f32; FRAME_SAMPLES]) -> Result<(), String> {
        self.total_samples += FRAME_SAMPLES as u64;
        if self.active && self.finished_id.load(Ordering::Acquire) == self.current_id {
            self.active = false;
            self.speech_streak = 0;
            self.silence_streak = 0;
            self.preroll.clear();
            self.vad_state = VadState::new();
        }
        let prob = self.vad.chunk(&mut self.vad_state, &frame);
        let is_speech = prob >= self.vad_threshold;
        self.emit_level(&frame, prob);

        if !self.active {
            if self.preroll.len() == self.preroll_frames {
                self.preroll.pop_front();
            }
            self.preroll.push_back(frame);
            self.speech_streak = if is_speech { self.speech_streak + 1 } else { 0 };
            if self.speech_streak >= self.onset_frames {
                let id = self.next_id;
                self.next_id += 1;
                self.current_id = id;
                self.active = true;
                self.silence_streak = 0;
                emit(&OutEvent::VoiceStart {
                    ts: self.ts(),
                    mono_ns: mono_ns(),
                });
                let mut preroll = Vec::with_capacity(self.preroll.len() * FRAME_SAMPLES);
                while let Some(pf) = self.preroll.pop_front() {
                    preroll.extend_from_slice(&pf);
                }
                let _ = self.tx.send(WorkerMsg::Start {
                    id,
                    preroll,
                    ts: self.ts(),
                });
            }
            return Ok(());
        }

        self.silence_streak = if is_speech { 0 } else { self.silence_streak + 1 };
        let _ = self.tx.send(WorkerMsg::Audio {
            id: self.current_id,
            frame,
            silence_streak: self.silence_streak,
            ts: self.ts(),
        });
        Ok(())
    }

    fn finish(self) {
        if self.active {
            let _ = self.tx.send(WorkerMsg::End {
                id: self.current_id,
                ts: self.ts(),
            });
        }
    }
}

pub fn run_pipeline(args: Args) -> Result<(), String> {
    let paths = find_model_files(&args.model_dir, args.lid_model.as_deref())?;
    let vad_bytes = fs::read(&paths.vad)
        .map_err(|e| format!("failed to read {}: {e}", paths.vad.display()))?;
    let vad = Vad::from_onnx(&vad_bytes).map_err(|e| format!("load vad: {e}"))?;

    let (tx, rx) = mpsc::channel::<WorkerMsg>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let finished_id = Arc::new(AtomicU64::new(0));
    let worker_finished = Arc::clone(&finished_id);
    let worker_args = args.clone();

    let infer_handle = thread::spawn(move || {
        let engine = match InferenceEngine::load(worker_args, worker_finished) {
            Ok(e) => {
                let _ = ready_tx.send(Ok(()));
                e
            }
            Err(err) => {
                let _ = ready_tx.send(Err(err.clone()));
                return Err(err);
            }
        };
        engine.run_loop(rx)
    });

    match ready_rx.recv() {
        Ok(Ok(())) => emit(&OutEvent::Ready),
        Ok(Err(err)) => return Err(err),
        Err(_) => return Err("inference thread exited during startup".to_string()),
    }

    let mut audio = AudioVadLoop::new(&args, vad, finished_id, tx);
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
                audio.process_frame(pcm_s16le_to_f32(&buf))?;
                filled = 0;
            }
        }
    }
    audio.finish();
    match infer_handle.join() {
        Ok(res) => res,
        Err(_) => Err("inference thread panicked".to_string()),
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
    fn utterance_text_tracks_commit_partial_stable_and_eou() {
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
        assert_eq!(ut.format_stable(), "");

        let s2 = ut.apply_events(vec![
            Event::Commit(vec![word("Открой", false), word("Reddit.", false)]),
            Event::Eou { at: 1.6, p: 0.91 },
        ]);
        assert!(s2.saw_commit);
        assert_eq!(s2.last_eou_p, Some(0.91));
        assert_eq!(ut.format(), "Открой Reddit.");
        assert_eq!(ut.format_stable(), "Открой Reddit.");
    }

    #[test]
    fn apply_events_tracking_last_preserves_flushed_partial_before_clear() {
        let mut ut = UtteranceText::default();
        let (summary, last_nonempty) = apply_events_tracking_last(
            &mut ut,
            vec![
                Event::Partial {
                    open: vec![],
                    tail: vec![word("Привет", false)],
                },
                Event::Partial {
                    open: vec![],
                    tail: vec![],
                },
                Event::Eou { at: 0.5, p: 0.65 },
            ],
        );
        assert!(!summary.saw_commit);
        assert_eq!(summary.last_eou_p, Some(0.65));
        assert_eq!(ut.format(), "");
        assert_eq!(last_nonempty, "Привет");

        let (s2, last2) = apply_events_tracking_last(
            &mut ut,
            vec![
                Event::Commit(vec![word("Хай.", false)]),
                Event::Partial {
                    open: vec![],
                    tail: vec![],
                },
            ],
        );
        assert!(s2.saw_commit);
        assert_eq!(ut.format(), "Хай.");
        assert_eq!(last2, "Хай.");
    }

    #[test]
    fn select_final_text_prefers_current_then_fallback() {
        assert_eq!(select_final_text("Хай.".into(), "Привет".into()), "Хай.");
        assert_eq!(select_final_text(String::new(), "Привет".into()), "Привет");
        assert_eq!(select_final_text(String::new(), String::new()), "");
    }

    #[test]
    fn utterance_text_formats_open_and_tail_separately() {
        let mut ut = UtteranceText::default();
        ut.apply_events(vec![Event::Partial {
            open: vec![word("Зайди", false), word("на", false)],
            tail: vec![word("YouTube", false)],
        }]);
        assert_eq!(ut.format_open(), "Зайди на");
        assert_eq!(ut.format_tail(), "YouTube");

        ut.apply_events(vec![
            Event::Commit(vec![word("Зайди", false), word("на", false)]),
            Event::Partial {
                open: vec![word("YouTube", false)],
                tail: vec![word("открой", false)],
            },
        ]);
        assert_eq!(ut.format_open(), "Зайди на YouTube");
        assert_eq!(ut.format_tail(), "открой");

        ut.apply_events(vec![Event::Replace(vec![
            word("Открой", false),
            word("подписки.", false),
        ])]);
        assert_eq!(ut.format_open(), "Открой подписки.");
        assert_eq!(ut.format_tail(), "");
    }

    #[test]
    fn should_probe_short_silence_respects_boundaries() {
        let min_sil = ms_to_frames(128);
        let min_samples = ms_to_frames(160) * FRAME_SAMPLES;
        assert!(should_probe_short_silence(true, false, min_sil, min_samples));
        assert!(!should_probe_short_silence(false, false, min_sil, min_samples));
        assert!(!should_probe_short_silence(true, true, min_sil, min_samples));
        assert!(!should_probe_short_silence(true, false, min_sil - 1, min_samples));
        assert!(!should_probe_short_silence(true, false, min_sil, min_samples - 1));
    }
}
