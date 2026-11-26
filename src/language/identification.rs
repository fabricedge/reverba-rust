//! Language identification contracts and analysis orchestration.

use thiserror::Error;

use crate::{
    AudioBuffer, AudioError, VadConfig,
    speech::segmentation::{SpeechSegmentationError, segment_audio},
};

/// A language hypothesis and the score supplied by an inference backend.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageCandidate {
    pub language_code: String,
    pub language_name: String,
    /// Backend probability for this language. This is not a calibrated measure
    /// of correctness, especially when the input is reversed speech.
    pub probability: f32,
}

/// Top language candidates for one audio input and orientation.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageIdentification {
    pub model: String,
    pub candidates: Vec<LanguageCandidate>,
}

/// Language candidates produced for one segment of the fully reversed audio.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentLanguageResult {
    pub segment_index: usize,
    /// Times are measured from the start of the fully reversed waveform.
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub identification: LanguageIdentification,
}

/// Language outputs for forward and reversed audio.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LanguageAnalysis {
    pub original: Option<LanguageIdentification>,
    pub reversed: Option<LanguageIdentification>,
    pub reversed_segments: Vec<SegmentLanguageResult>,
}

/// Selects which audio orientations are sent to the configured backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanguageAnalysisConfig {
    pub analyze_original: bool,
    pub analyze_reversed: bool,
    pub analyze_reversed_segments: bool,
    pub max_candidates: usize,
    pub vad: VadConfig,
}

impl Default for LanguageAnalysisConfig {
    fn default() -> Self {
        Self {
            analyze_original: true,
            analyze_reversed: true,
            analyze_reversed_segments: true,
            max_candidates: 3,
            vad: VadConfig::default(),
        }
    }
}

/// Inference backends must return their actual language scores. The pipeline
/// sorts and limits candidates but does not invent or normalize scores.
pub trait LanguageIdentifier {
    fn model_name(&self) -> &str;

    fn identify(
        &mut self,
        audio: &AudioBuffer,
        max_candidates: usize,
    ) -> Result<Vec<LanguageCandidate>, LanguageError>;
}

#[derive(Debug, Error)]
pub enum LanguageError {
    #[error("invalid language analysis configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("audio operation failed: {0}")]
    Audio(#[from] AudioError),
    #[error("speech segmentation failed: {0}")]
    Segmentation(#[from] SpeechSegmentationError),
    #[error("language inference failed: {0}")]
    Inference(String),
    #[error("the configured model does not support multilingual detection")]
    ModelNotMultilingual,
    #[error("language backend returned an invalid candidate score")]
    InvalidCandidate,
}

/// Runs language detection on the original waveform, its full reversal, and
/// each active segment of the reversed waveform, according to `config`.
///
/// Whisper models are primarily trained on forward speech, so reversed-audio
/// candidates are experimental hypotheses and should not be treated as
/// validated language or word identifications.
pub fn analyze_languages<B: LanguageIdentifier + ?Sized>(
    audio: &AudioBuffer,
    backend: &mut B,
    config: LanguageAnalysisConfig,
) -> Result<LanguageAnalysis, LanguageError> {
    if config.max_candidates == 0 {
        return Err(LanguageError::InvalidConfig(
            "max_candidates must be nonzero",
        ));
    }
    let mut analysis = LanguageAnalysis::default();
    if config.analyze_original {
        analysis.original = Some(identify_one(audio, backend, config.max_candidates)?);
    }
    if config.analyze_reversed || config.analyze_reversed_segments {
        let reversed = audio.reversed();
        if config.analyze_reversed {
            analysis.reversed = Some(identify_one(&reversed, backend, config.max_candidates)?);
        }
        if config.analyze_reversed_segments {
            for segment in segment_audio(&reversed, config.vad)? {
                let identification = identify_one(&segment.audio, backend, config.max_candidates)?;
                analysis.reversed_segments.push(SegmentLanguageResult {
                    segment_index: segment.index,
                    start_seconds: segment.start_seconds,
                    end_seconds: segment.end_seconds,
                    identification,
                });
            }
        }
    }
    Ok(analysis)
}

fn identify_one<B: LanguageIdentifier + ?Sized>(
    audio: &AudioBuffer,
    backend: &mut B,
    max_candidates: usize,
) -> Result<LanguageIdentification, LanguageError> {
    let mut candidates = backend.identify(audio, max_candidates)?;
    if candidates.iter().any(|candidate| {
        !candidate.probability.is_finite()
            || !(0.0..=1.0).contains(&candidate.probability)
            || candidate.language_code.is_empty()
    }) {
        return Err(LanguageError::InvalidCandidate);
    }
    candidates.sort_by(|left, right| right.probability.total_cmp(&left.probability));
    candidates.truncate(max_candidates);
    Ok(LanguageIdentification {
        model: backend.model_name().to_owned(),
        candidates,
    })
}
