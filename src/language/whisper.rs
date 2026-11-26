//! Optional CPU language detection using a multilingual whisper.cpp model.

use std::path::Path;

use whisper_rs::{WhisperContext, WhisperContextParameters};

use crate::{AudioBuffer, LanguageCandidate, LanguageError, LanguageIdentifier};

const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Whisper language-probability backend.
///
/// The feature requires a separately downloaded multilingual GGML model. The
/// model is loaded once when this backend is constructed; each call creates an
/// inference state and returns the model's language probabilities.
pub struct WhisperLanguageIdentifier {
    context: WhisperContext,
    threads: usize,
}

impl WhisperLanguageIdentifier {
    /// Loads a model from `model_path` and configures CPU inference.
    pub fn new(model_path: impl AsRef<Path>, threads: usize) -> Result<Self, LanguageError> {
        if threads == 0 {
            return Err(LanguageError::InvalidConfig(
                "Whisper thread count must be nonzero",
            ));
        }
        let mut parameters = WhisperContextParameters::default();
        parameters.use_gpu(false);
        let context = WhisperContext::new_with_params(model_path, parameters)
            .map_err(|error| LanguageError::Inference(error.to_string()))?;
        if !context.is_multilingual() {
            return Err(LanguageError::ModelNotMultilingual);
        }
        Ok(Self { context, threads })
    }
}

impl LanguageIdentifier for WhisperLanguageIdentifier {
    fn model_name(&self) -> &str {
        "whisper.cpp"
    }

    fn identify(
        &mut self,
        audio: &AudioBuffer,
        max_candidates: usize,
    ) -> Result<Vec<LanguageCandidate>, LanguageError> {
        if max_candidates == 0 {
            return Err(LanguageError::InvalidConfig(
                "max_candidates must be nonzero",
            ));
        }
        if audio.frame_count() == 0 {
            return Err(LanguageError::Inference(
                "language detection requires at least one audio sample".to_owned(),
            ));
        }

        let audio = audio.resampled(WHISPER_SAMPLE_RATE)?;
        let channels = audio.channel_count() as f32;
        let mono: Vec<f32> = (0..audio.frame_count())
            .map(|frame| {
                audio
                    .channels()
                    .iter()
                    .map(|channel| channel[frame])
                    .sum::<f32>()
                    / channels
            })
            .collect();
        let mut state = self
            .context
            .create_state()
            .map_err(|error| LanguageError::Inference(error.to_string()))?;
        state
            .pcm_to_mel(&mono, self.threads)
            .map_err(|error| LanguageError::Inference(error.to_string()))?;
        let (_, probabilities) = state
            .lang_detect(0, self.threads)
            .map_err(|error| LanguageError::Inference(error.to_string()))?;

        let mut candidates: Vec<LanguageCandidate> = probabilities
            .into_iter()
            .enumerate()
            .filter_map(|(language_id, probability)| {
                if probability <= 0.0 || !probability.is_finite() {
                    return None;
                }
                Some(LanguageCandidate {
                    language_code: whisper_rs::get_lang_str(language_id as i32)?.to_owned(),
                    language_name: whisper_rs::get_lang_str_full(language_id as i32)?.to_owned(),
                    probability,
                })
            })
            .collect();
        candidates.sort_by(|left, right| right.probability.total_cmp(&left.probability));
        candidates.truncate(max_candidates);
        Ok(candidates)
    }
}
