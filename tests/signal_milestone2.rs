use reverba::signal::features::{extract_features, zero_crossing_rate};
use reverba::signal::mfcc::{MfccConfig, extract_mfcc};
use reverba::signal::spectrogram::{StftConfig, spectrogram};
use reverba::signal::spectrum::magnitude_spectrum;
use reverba::signal::{FrameConfig, WindowFunction};
use reverba::{AudioBuffer, VadConfig, detect_voice_activity};

#[test]
fn magnitude_spectrum_finds_a_bin_centered_sine_wave() {
    let fft_size = 64;
    let samples: Vec<f32> = (0..fft_size)
        .map(|index| (std::f32::consts::TAU * 5.0 * index as f32 / fft_size as f32).sin())
        .collect();

    let result = magnitude_spectrum(&samples, fft_size, WindowFunction::Rectangular).unwrap();

    assert_eq!(result.magnitudes.len(), fft_size / 2 + 1);
    let peak_bin = result
        .magnitudes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(peak_bin, 5);
    assert!((result.magnitudes[peak_bin] - 0.5).abs() < 0.001);
}

#[test]
fn spectrogram_reports_channels_frequency_bins_and_frame_times() {
    let audio = AudioBuffer::new(8_000, vec![vec![0.0; 14], vec![0.25; 14]]).unwrap();
    let config = StftConfig {
        frames: FrameConfig {
            frame_size: 8,
            hop_size: 4,
            pad_end: true,
        },
        window: WindowFunction::Hann,
    };

    let result = spectrogram(&audio, config).unwrap();

    assert_eq!(result.channels.len(), 2);
    assert_eq!(result.channels[0].len(), 3);
    assert_eq!(result.channels[1][0].len(), 5);
    assert_eq!(result.frame_time_seconds(2), Some(0.001));
    assert_eq!(result.bin_frequency_hz(1), Some(1_000.0));
    assert_eq!(result.bin_frequency_hz(5), None);
}

#[test]
fn mfcc_returns_finite_coefficients_for_each_channel_and_frame() {
    let samples: Vec<f32> = (0..64)
        .map(|index| (std::f32::consts::TAU * 440.0 * index as f32 / 8_000.0).sin() * 0.5)
        .collect();
    let audio = AudioBuffer::new(8_000, vec![samples.clone(), samples]).unwrap();
    let config = MfccConfig {
        frames: FrameConfig {
            frame_size: 32,
            hop_size: 16,
            pad_end: true,
        },
        window: WindowFunction::Hann,
        num_filters: 8,
        num_coefficients: 4,
        min_frequency_hz: 100.0,
        max_frequency_hz: Some(3_500.0),
    };

    let result = extract_mfcc(&audio, config).unwrap();

    assert_eq!(result.channels.len(), 2);
    assert_eq!(result.channels[0].len(), 3);
    assert_eq!(result.channels[0][0].coefficients.len(), 4);
    assert!(
        result
            .channels
            .iter()
            .flatten()
            .flat_map(|frame| &frame.coefficients)
            .all(|value| value.is_finite())
    );
}

#[test]
fn energy_and_zero_crossing_features_match_known_samples() {
    let audio = AudioBuffer::new(8_000, vec![vec![1.0, -1.0, 1.0, -1.0]]).unwrap();
    let result = extract_features(
        &audio,
        FrameConfig {
            frame_size: 4,
            hop_size: 4,
            pad_end: false,
        },
    )
    .unwrap();

    assert_eq!(result.channels[0].len(), 1);
    assert_eq!(result.channels[0][0].short_time_energy, 4.0);
    assert_eq!(result.channels[0][0].rms_energy, 1.0);
    assert_eq!(result.channels[0][0].zero_crossing_rate, 1.0);
    assert_eq!(zero_crossing_rate(&[]), 0.0);
}

#[test]
fn padded_feature_frames_include_implicit_silence_in_rms() {
    let audio = AudioBuffer::new(8_000, vec![vec![1.0; 10]]).unwrap();
    let result = extract_features(
        &audio,
        FrameConfig {
            frame_size: 4,
            hop_size: 4,
            pad_end: true,
        },
    )
    .unwrap();

    assert_eq!(result.channels[0].len(), 3);
    assert_eq!(result.channels[0][2].short_time_energy, 2.0);
    assert!((result.channels[0][2].rms_energy - 0.5_f32.sqrt()).abs() < 1.0e-6);
}

#[test]
fn energy_vad_finds_active_region_and_ignores_silence() {
    let mut samples = vec![0.0; 1_000];
    for (index, sample) in samples[300..600].iter_mut().enumerate() {
        *sample = if index % 2 == 0 { 0.5 } else { -0.5 };
    }
    let audio = AudioBuffer::new(1_000, vec![samples]).unwrap();
    let config = VadConfig {
        frames: FrameConfig {
            frame_size: 100,
            hop_size: 50,
            pad_end: true,
        },
        relative_threshold: 0.15,
        absolute_threshold: 0.1,
        min_speech_duration: 0.1,
        max_silence_duration: 0.0,
    };

    let segments = detect_voice_activity(&audio, config).unwrap();

    assert_eq!(segments.len(), 1);
    assert!(segments[0].start_seconds <= 0.3);
    assert!(segments[0].end_seconds >= 0.6);
    assert!(segments[0].end_seconds <= 0.7);
}

#[test]
fn invalid_analysis_configuration_returns_errors() {
    let audio = AudioBuffer::new(8_000, vec![vec![0.0; 32]]).unwrap();
    assert!(magnitude_spectrum(&[0.0, 1.0], 1, WindowFunction::Hann).is_err());
    assert!(
        spectrogram(
            &audio,
            StftConfig {
                frames: FrameConfig {
                    frame_size: 32,
                    hop_size: 0,
                    pad_end: true,
                },
                window: WindowFunction::Hann,
            }
        )
        .is_err()
    );
    assert!(
        extract_mfcc(
            &audio,
            MfccConfig {
                num_filters: 4,
                num_coefficients: 5,
                ..MfccConfig::default()
            }
        )
        .is_err()
    );
}
