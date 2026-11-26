//! Frame-level energy and zero-crossing features.

use crate::{
    AudioBuffer,
    signal::{FrameConfig, SignalError, frame_count, frame_start},
};

/// Energy and sign-change measurements for one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameFeatures {
    pub start_frame: usize,
    /// Sum of squared samples in the frame.
    pub short_time_energy: f32,
    /// Square root of mean squared amplitude.
    pub rms_energy: f32,
    /// Sign changes divided by the number of adjacent sample pairs.
    pub zero_crossing_rate: f32,
}

/// Per-channel feature frames for an audio buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureSet {
    pub sample_rate: u32,
    pub frame_size: usize,
    pub hop_size: usize,
    pub channels: Vec<Vec<FrameFeatures>>,
}

/// Computes frame-level energy and zero-crossing rate for each channel.
pub fn extract_features(
    audio: &AudioBuffer,
    frames: FrameConfig,
) -> Result<FeatureSet, SignalError> {
    frames.validate()?;
    let count = frame_count(audio.frame_count(), frames);
    let channels = audio
        .channels()
        .iter()
        .map(|samples| {
            (0..count)
                .map(|index| {
                    let start = frame_start(index, frames);
                    let end = (start + frames.frame_size).min(samples.len());
                    let frame = &samples[start..end];
                    let energy = frame_energy(frame);
                    let rms = (energy / frames.frame_size as f32).sqrt();
                    FrameFeatures {
                        start_frame: start,
                        short_time_energy: energy,
                        rms_energy: rms,
                        zero_crossing_rate: zero_crossing_rate(frame),
                    }
                })
                .collect()
        })
        .collect();
    Ok(FeatureSet {
        sample_rate: audio.sample_rate(),
        frame_size: frames.frame_size,
        hop_size: frames.hop_size,
        channels,
    })
}

/// Sum of squared sample amplitudes in a frame.
pub fn frame_energy(samples: &[f32]) -> f32 {
    samples.iter().map(|sample| sample * sample).sum()
}

/// Fraction of adjacent sample pairs that cross zero.
pub fn zero_crossing_rate(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let crossings = samples
        .windows(2)
        .filter(|pair| (pair[0] < 0.0 && pair[1] >= 0.0) || (pair[0] >= 0.0 && pair[1] < 0.0))
        .count();
    crossings as f32 / (samples.len() - 1) as f32
}
