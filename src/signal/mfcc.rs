//! Mel-frequency cepstral coefficient extraction.

use rustfft::FftPlanner;

use crate::{
    AudioBuffer,
    signal::{FrameConfig, SignalError, WindowFunction, frame_count, frame_start, transform_frame},
};

/// Configuration for MFCC extraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MfccConfig {
    pub frames: FrameConfig,
    pub window: WindowFunction,
    pub num_filters: usize,
    pub num_coefficients: usize,
    pub min_frequency_hz: f32,
    /// `None` uses the Nyquist frequency.
    pub max_frequency_hz: Option<f32>,
}

impl Default for MfccConfig {
    fn default() -> Self {
        Self {
            frames: FrameConfig::default(),
            window: WindowFunction::Hann,
            num_filters: 26,
            num_coefficients: 13,
            min_frequency_hz: 20.0,
            max_frequency_hz: None,
        }
    }
}

/// Cepstral coefficients for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct MfccFrame {
    pub start_frame: usize,
    pub coefficients: Vec<f32>,
}

/// Per-channel MFCC output.
#[derive(Clone, Debug, PartialEq)]
pub struct MfccSet {
    pub sample_rate: u32,
    pub hop_size: usize,
    pub channels: Vec<Vec<MfccFrame>>,
}

/// Extracts orthonormally scaled DCT-II MFCCs for every channel.
pub fn extract_mfcc(audio: &AudioBuffer, config: MfccConfig) -> Result<MfccSet, SignalError> {
    config.frames.validate()?;
    if config.num_filters == 0 {
        return Err(SignalError::InvalidConfig(
            "MFCC filter count must be nonzero",
        ));
    }
    if config.num_coefficients == 0 || config.num_coefficients > config.num_filters {
        return Err(SignalError::InvalidConfig(
            "MFCC coefficient count must be in 1..=filter count",
        ));
    }
    let nyquist = audio.sample_rate() as f32 / 2.0;
    let max_frequency = config.max_frequency_hz.unwrap_or(nyquist);
    if !config.min_frequency_hz.is_finite()
        || !max_frequency.is_finite()
        || config.min_frequency_hz < 0.0
        || max_frequency <= config.min_frequency_hz
        || max_frequency > nyquist
    {
        return Err(SignalError::InvalidConfig(
            "MFCC frequency bounds must satisfy 0 <= min < max <= Nyquist",
        ));
    }
    let filters = mel_filterbank(
        audio.sample_rate(),
        config.frames.frame_size,
        config.num_filters,
        config.min_frequency_hz,
        max_frequency,
    );
    let count = frame_count(audio.frame_count(), config.frames);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(config.frames.frame_size);
    let channels = audio
        .channels()
        .iter()
        .map(|samples| {
            (0..count)
                .map(|index| {
                    let start = frame_start(index, config.frames);
                    let magnitudes = transform_frame(samples, start, config.window, fft.as_ref());
                    let log_energies: Vec<f32> = filters
                        .iter()
                        .map(|filter| {
                            let energy: f32 = filter
                                .iter()
                                .zip(&magnitudes)
                                .map(|(weight, magnitude)| weight * magnitude * magnitude)
                                .sum();
                            energy.max(1.0e-12).ln()
                        })
                        .collect();
                    let coefficients = (0..config.num_coefficients)
                        .map(|coefficient| {
                            let sum: f32 = log_energies
                                .iter()
                                .enumerate()
                                .map(|(filter, energy)| {
                                    energy
                                        * (std::f32::consts::PI
                                            * (filter as f32 + 0.5)
                                            * coefficient as f32
                                            / config.num_filters as f32)
                                            .cos()
                                })
                                .sum();
                            let scale = if coefficient == 0 {
                                (1.0 / config.num_filters as f32).sqrt()
                            } else {
                                (2.0 / config.num_filters as f32).sqrt()
                            };
                            sum * scale
                        })
                        .collect();
                    Ok(MfccFrame {
                        start_frame: start,
                        coefficients,
                    })
                })
                .collect::<Result<Vec<_>, SignalError>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(MfccSet {
        sample_rate: audio.sample_rate(),
        hop_size: config.frames.hop_size,
        channels,
    })
}

fn mel_filterbank(
    sample_rate: u32,
    fft_size: usize,
    filter_count: usize,
    min_frequency: f32,
    max_frequency: f32,
) -> Vec<Vec<f32>> {
    let min_mel = hz_to_mel(min_frequency);
    let max_mel = hz_to_mel(max_frequency);
    let edge_count = filter_count + 2;
    let edges: Vec<f32> = (0..edge_count)
        .map(|index| {
            mel_to_hz(min_mel + (max_mel - min_mel) * index as f32 / (edge_count - 1) as f32)
        })
        .collect();
    (0..filter_count)
        .map(|filter| {
            let left = edges[filter];
            let center = edges[filter + 1];
            let right = edges[filter + 2];
            (0..=fft_size / 2)
                .map(|bin| {
                    let frequency = bin as f32 * sample_rate as f32 / fft_size as f32;
                    if frequency < left || frequency > right {
                        0.0
                    } else if frequency <= center {
                        (frequency - left) / (center - left)
                    } else {
                        (right - frequency) / (right - center)
                    }
                    .max(0.0)
                })
                .collect()
        })
        .collect()
}

fn hz_to_mel(frequency: f32) -> f32 {
    2595.0 * (1.0 + frequency / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}
