# Reverba

[![CI](https://github.com/fabricedge/reverba-rust/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/fabricedge/reverba-rust/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Latest release](https://img.shields.io/github/v/release/fabricedge/reverba-rust)](https://github.com/fabricedge/reverba-rust/releases)

Reverba is an experimental Rust library for analyzing reversed audio recordings. Version 0.1.0 provides common-format decoding, waveform reversal, peak normalization, WAV export, configurable signal features, speech activity segmentation, and an optional multilingual language-identification backend.

Language candidates for reversed speech are exploratory model outputs. They do not establish that a recording contains a word or phrase.

## Project status

The audio, signal-feature, segmentation, and language-identification foundations are implemented. Phoneme extraction and lexical matching are planned; see the [roadmap](ROADMAP.md) and [changelog](CHANGELOG.md).

## Supported audio

The decoder uses Symphonia 0.6.1 with WAV, PCM, MP3, FLAC, Ogg, and Vorbis support enabled. Decoded audio is stored as planar `f32` samples. The sample rate, channel count, frame count, source container, codec, source bit depth, and textual source tags are retained when the decoder exposes them.

WAV export uses Hound 3.5.1 and writes PCM16. It preserves the sample rate and channel count; container-specific tags and the original codec/bit depth are not copied. Decoding retains the source sample rate. `AudioBuffer::resampled` uses Rubato's band-limited FFT resampler when a model or caller needs another rate.

## Use the library

```rust,no_run
use reverba::decode_file;

let audio = decode_file("recording.wav")?;
let reversed = audio.reversed();
reversed.write_wav("recording-reversed.wav")?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Channels are stored separately. Reversal reverses sample order within each channel and does not swap channels or reverse groups of frames.

Peak normalization returns a new buffer and scales all channels by the same factor:

```rust,no_run
use reverba::decode_file;

let normalized = decode_file("recording.wav")?.normalized_peak(0.95)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Signal features

The signal module provides a one-sided magnitude spectrum, a per-channel STFT spectrogram, MFCCs, frame energy, zero-crossing rate, and an energy-threshold voice activity detector. Analysis settings are passed as config structs.

```rust,no_run
use reverba::{decode_file, detect_voice_activity, VadConfig};
use reverba::signal::{mfcc::{extract_mfcc, MfccConfig}, spectrogram::{spectrogram, StftConfig}};

let audio = decode_file("recording.wav")?;
let spectrum = spectrogram(&audio, StftConfig::default())?;
let cepstra = extract_mfcc(&audio, MfccConfig::default())?;
let active_regions = detect_voice_activity(&audio, VadConfig::default())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

The default frame settings are 400 samples with a 160-sample hop, which correspond to 25 ms and 10 ms at 16 kHz. Set `FrameConfig` explicitly when analyzing other sample rates or when a different time/frequency resolution is needed. STFT and MFCC apply a Hann window by default and zero-pad the final partial frame. MFCC uses triangular mel filters, log filter energies, and an orthonormally scaled DCT-II; it does not predict phonemes.

The default VAD marks frames whose RMS exceeds both an absolute floor and a fraction of the recording's peak frame RMS. It merges short gaps and filters short regions. This is a simple activity heuristic: music, noise, or other loud sounds can be marked as active, and quiet speech may be missed.

`segment_audio` returns VAD regions with frame ranges, timestamps, and copied audio samples. `analyze_languages` sends the requested original waveform, its full reversal, and active segments of the reversed waveform to any `LanguageIdentifier` implementation. The default settings analyze all three. Segment timestamps refer to time in the reversed waveform.

### Whisper backend

The optional `whisper` feature integrates whisper.cpp through `whisper-rs` 0.16.0. It requires a C++ toolchain and CMake at build time, loads a model from a path supplied by the caller, and uses CPU inference. Model files are not bundled or downloaded automatically. Use a multilingual model from the [whisper.cpp model collection](https://github.com/ggml-org/whisper.cpp); English-only models are rejected. `whisper-rs` is Unlicense-licensed; that license does not automatically apply to model files, so check the terms for the selected weights before redistributing them.

```sh
cargo run --features whisper --example language_id -- recording.wav path/to/multilingual-model.ggml
```

The backend converts input to mono 16 kHz and returns the model's language probabilities as ranked candidates. These values are model scores, not calibrated correctness guarantees. Whisper is trained primarily on forward speech, so its results for reversed audio and reversed segments are experimental hypotheses. Model weights may have separate terms from the Rust crate.

## Build and run

Requires Rust 1.87 or newer. The default build uses Rust dependencies only.

```sh
cargo test --locked
cargo run --example reverse_wav -- input.mp3 reversed.wav
```

The example decodes any supported input and writes a reversed PCM16 WAV file. The library is CPU-only and does not download models or access external services.

## Dependencies

- `symphonia` 0.6.1: pure Rust decoding for the selected container and codec formats.
- `hound` 3.5.1: WAV PCM export.
- `rustfft` 6.4.1: CPU Fourier transforms for spectra, spectrograms, and MFCCs.
- `rubato` 5.1.0: band-limited sample-rate conversion for model inputs.
- `thiserror` 2.x: typed library errors.
- `tempfile` 3.x: isolated files for integration tests only.
- `whisper-rs` 0.16.0: optional whisper.cpp bindings, enabled with the `whisper` feature.

The selected versions support the project's Rust 2024 edition and avoid native FFmpeg dependencies. Codec/container support is limited to the explicitly enabled Symphonia features.

## Current scope

For contribution and release steps, see [CONTRIBUTING.md](CONTRIBUTING.md). The project is licensed under either the [MIT license](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option.
