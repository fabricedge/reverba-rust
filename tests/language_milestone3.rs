use reverba::signal::FrameConfig;
use reverba::speech::segmentation::segment_audio;
use reverba::{
    AudioBuffer, LanguageAnalysisConfig, LanguageCandidate, LanguageError, LanguageIdentifier,
    VadConfig, analyze_languages,
};

#[derive(Default)]
struct MockIdentifier {
    inputs: Vec<(u32, Vec<f32>)>,
    invalid_score: bool,
}

impl LanguageIdentifier for MockIdentifier {
    fn model_name(&self) -> &str {
        "test-backend"
    }

    fn identify(
        &mut self,
        audio: &AudioBuffer,
        _max_candidates: usize,
    ) -> Result<Vec<LanguageCandidate>, LanguageError> {
        self.inputs
            .push((audio.sample_rate(), audio.channels()[0].clone()));
        Ok(vec![
            LanguageCandidate {
                language_code: "en".to_owned(),
                language_name: "English".to_owned(),
                probability: if self.invalid_score { f32::NAN } else { 0.4 },
            },
            LanguageCandidate {
                language_code: "pt".to_owned(),
                language_name: "Portuguese".to_owned(),
                probability: 0.6,
            },
        ])
    }
}

fn sample_audio() -> AudioBuffer {
    let mut samples = vec![0.0; 1_000];
    samples[0] = 0.25;
    samples[300..600]
        .iter_mut()
        .enumerate()
        .for_each(|(index, sample)| *sample = if index % 2 == 0 { 0.5 } else { -0.5 });
    samples[999] = 0.75;
    AudioBuffer::new(1_000, vec![samples]).unwrap()
}

fn test_vad() -> VadConfig {
    VadConfig {
        frames: FrameConfig {
            frame_size: 100,
            hop_size: 50,
            pad_end: true,
        },
        relative_threshold: 0.15,
        absolute_threshold: 0.1,
        min_speech_duration: 0.1,
        max_silence_duration: 0.0,
    }
}

#[test]
fn segmentation_returns_sample_ranges_audio_and_original_metadata() {
    let audio = sample_audio();
    let segments = segment_audio(&audio, test_vad()).unwrap();

    assert_eq!(segments.len(), 1);
    assert!(segments[0].start_frame <= 300);
    assert!(segments[0].end_frame >= 600);
    assert_eq!(
        segments[0].audio.frame_count(),
        segments[0].end_frame - segments[0].start_frame
    );
    assert_eq!(segments[0].audio.sample_rate(), audio.sample_rate());
}

#[test]
fn language_pipeline_analyzes_forward_reverse_and_reversed_segments() {
    let audio = sample_audio();
    let mut backend = MockIdentifier::default();
    let config = LanguageAnalysisConfig {
        vad: test_vad(),
        ..LanguageAnalysisConfig::default()
    };

    let result = analyze_languages(&audio, &mut backend, config).unwrap();

    assert_eq!(backend.inputs.len(), 3);
    assert_eq!(backend.inputs[0].1[0], 0.25);
    assert_eq!(backend.inputs[1].1[0], 0.75);
    assert_eq!(backend.inputs[2].1[50], -0.5);
    assert_eq!(result.original.as_ref().unwrap().model, "test-backend");
    assert_eq!(
        result.original.as_ref().unwrap().candidates[0].language_code,
        "pt"
    );
    assert_eq!(result.reversed_segments.len(), 1);
    assert!(result.reversed_segments[0].start_seconds <= 0.4);
    assert!(result.reversed_segments[0].end_seconds >= 0.6);
}

#[test]
fn language_pipeline_rejects_non_finite_backend_scores() {
    let audio = sample_audio();
    let mut backend = MockIdentifier {
        invalid_score: true,
        ..MockIdentifier::default()
    };
    let config = LanguageAnalysisConfig {
        analyze_reversed: false,
        analyze_reversed_segments: false,
        ..LanguageAnalysisConfig::default()
    };

    assert!(matches!(
        analyze_languages(&audio, &mut backend, config),
        Err(LanguageError::InvalidCandidate)
    ));
}
