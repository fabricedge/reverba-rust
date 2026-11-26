//! Audio primitives for experimental reverse-audio analysis.
//!
//! Reverba provides decoding, sample-rate conversion, waveform reversal,
//! configurable acoustic features, speech activity segmentation, and a
//! pluggable language-identification API. Whisper inference is optional.

pub mod audio;
pub mod language;
pub mod signal;
pub mod speech;

pub use audio::{AudioBuffer, AudioError, AudioMetadata, AudioTag, decode_file};
pub use language::identification::{
    LanguageAnalysis, LanguageAnalysisConfig, LanguageCandidate, LanguageError,
    LanguageIdentification, LanguageIdentifier, SegmentLanguageResult, analyze_languages,
};
#[cfg(feature = "whisper")]
pub use language::whisper::WhisperLanguageIdentifier;
pub use signal::{SignalError, VadConfig, VadSegment, detect_voice_activity};
pub use speech::segmentation::{SpeechSegment, SpeechSegmentationError, segment_audio};
