//! CPU-only streaming STT worker: Silero VAD + `tinylid` auto-LID + TinyASR (EOU + hotwords).
//!
//! Reads raw 16 kHz mono signed 16-bit LE PCM from stdin and emits NDJSON lines on stdout:
//!   {"type":"ready"}
//!   {"type":"level","rms":0.12,"vad":0.95}
//!   {"type":"voice_start","ts":0.32,"mono_ns":123456789}
//!   {"type":"partial","raw":"...","e2e":"...","ts":1.23,"mono_ns":...,"infer_ms":12.3,"lang":"ru"}
//!   {"type":"voice_end","raw":"...","e2e":"...","ts":1.71,"mono_ns":...,"infer_ms":14.2,"lang":"ru"}

mod args;
mod lid;
mod pipeline;

use std::env;

fn main() {
    let args = match args::parse_args(env::args().skip(1)) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("tinyasr-worker: {err}");
            std::process::exit(2);
        }
    };
    if let Err(err) = pipeline::run_pipeline(args) {
        eprintln!("tinyasr-worker: {err}");
        std::process::exit(1);
    }
}
