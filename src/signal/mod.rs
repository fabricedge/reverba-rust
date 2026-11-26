//! Configurable time- and frequency-domain features for decoded audio.

pub mod features;
pub mod mfcc;
pub mod spectrogram;
pub mod spectrum;

use thiserror::Error;

use crate::AudioBuffer;

/// Invalid analysis settings or incompatible input for a signal operation.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum SignalError {
    #[error("invalid signal configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("input frame is longer than the configured FFT size")]
    FrameTooLong,
}

/// Controls how audio is divided into overlapping analysis frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameConfig {
    /// Number of samples in each analysis frame.
    pub frame_size: usize,
    /// Number of samples between successive frame starts.
    pub hop_size: usize,
    /// Include a final zero-padded frame when samples remain after the last full frame.
    pub pad_end: bool,
}

impl Default for FrameConfig {
    fn default() -> Self {
        Self {
            frame_size: 400,
            hop_size: 160,
            pad_end: true,
        }
    }
}

impl FrameConfig {
    pub(crate) fn validate(self) -> Result<(), SignalError> {
        if self.frame_size == 0 {
            return Err(SignalError::InvalidConfig("frame size must be nonzero"));
        }
        if self.hop_size == 0 {
            return Err(SignalError::InvalidConfig("hop size must be nonzero"));
        }
        Ok(())
    }
}

/// Shape of the taper applied before a Fourier transform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowFunction {
    Rectangular,
    #[default]
    Hann,
    Hamming,
}

pub(crate) fn frame_count(sample_count: usize, config: FrameConfig) -> usize {
    if sample_count == 0 {
        0
    } else if config.pad_end {
        if sample_count <= config.frame_size {
            1
        } else {
            1 + (sample_count - config.frame_size).div_ceil(config.hop_size)
        }
    } else if sample_count < config.frame_size {
        0
    } else {
        1 + (sample_count - config.frame_size) / config.hop_size
    }
}

pub(crate) fn frame_start(index: usize, config: FrameConfig) -> usize {
    index * config.hop_size
}

pub(crate) fn window_value(window: WindowFunction, index: usize, size: usize) -> f32 {
    if size <= 1 {
        return 1.0;
    }
    let phase = std::f32::consts::TAU * index as f32 / (size - 1) as f32;
    match window {
        WindowFunction::Rectangular => 1.0,
        WindowFunction::Hann => 0.5 * (1.0 - phase.cos()),
        WindowFunction::Hamming => 0.54 - 0.46 * phase.cos(),
    }
}

/// Energy-threshold voice activity detection with short-gap merging.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadConfig {
    pub frames: FrameConfig,
    /// Speech threshold as a fraction of the loudest frame RMS.
    pub relative_threshold: f32,
    /// Minimum absolute frame RMS to count as speech.
    pub absolute_threshold: f32,
    /// Discard detected regions shorter than this duration.
    pub min_speech_duration: f32,
    /// Merge active regions separated by at most this much silence.
    pub max_silence_duration: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frames: FrameConfig {
                frame_size: 480,
                hop_size: 160,
                pad_end: true,
            },
            relative_threshold: 0.15,
            absolute_threshold: 0.008,
            min_speech_duration: 0.08,
            max_silence_duration: 0.04,
        }
    }
}

/// A time range classified as active by the energy-based VAD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadSegment {
    pub start_frame: usize,
    pub end_frame: usize,
    pub start_seconds: f64,
    pub end_seconds: f64,
}

/// Finds likely active regions using frame RMS energy.
///
/// This is a simple configurable threshold detector, not a trained speech
/// recognizer. Music and other loud sounds may be marked active as well.
pub fn detect_voice_activity(
    audio: &AudioBuffer,
    config: VadConfig,
) -> Result<Vec<VadSegment>, SignalError> {
    config.frames.validate()?;
    if !config.relative_threshold.is_finite() || !(0.0..=1.0).contains(&config.relative_threshold) {
        return Err(SignalError::InvalidConfig(
            "relative VAD threshold must be finite and in [0, 1]",
        ));
    }
    if !config.absolute_threshold.is_finite() || !(0.0..=1.0).contains(&config.absolute_threshold) {
        return Err(SignalError::InvalidConfig(
            "absolute VAD threshold must be finite and in [0, 1]",
        ));
    }
    if !config.min_speech_duration.is_finite() || config.min_speech_duration < 0.0 {
        return Err(SignalError::InvalidConfig(
            "minimum speech duration must be finite and nonnegative",
        ));
    }
    if !config.max_silence_duration.is_finite() || config.max_silence_duration < 0.0 {
        return Err(SignalError::InvalidConfig(
            "maximum silence duration must be finite and nonnegative",
        ));
    }

    let frame_total = frame_count(audio.frame_count(), config.frames);
    if frame_total == 0 {
        return Ok(Vec::new());
    }
    let energies: Vec<f32> = (0..frame_total)
        .map(|frame| {
            let start = frame_start(frame, config.frames);
            let end = (start + config.frames.frame_size).min(audio.frame_count());
            let sample_count = end.saturating_sub(start);
            if sample_count == 0 {
                return 0.0;
            }
            let sum_squares: f64 = audio
                .channels()
                .iter()
                .flat_map(|channel| channel[start..end].iter())
                .map(|sample| f64::from(*sample) * f64::from(*sample))
                .sum();
            let divisor = config.frames.frame_size * audio.channel_count();
            (sum_squares / divisor as f64).sqrt() as f32
        })
        .collect();
    let peak = energies.iter().copied().fold(0.0_f32, f32::max);
    let threshold = config
        .absolute_threshold
        .max(config.relative_threshold * peak);
    let mut active: Vec<bool> = energies.iter().map(|energy| *energy > threshold).collect();

    let max_silence_frames = (f64::from(config.max_silence_duration)
        * f64::from(audio.sample_rate())
        / config.frames.hop_size as f64)
        .floor() as usize;
    if max_silence_frames > 0 {
        let mut index = 0;
        while index < active.len() {
            if active[index] {
                index += 1;
                continue;
            }
            let silence_start = index;
            while index < active.len() && !active[index] {
                index += 1;
            }
            if silence_start > 0
                && index < active.len()
                && index - silence_start <= max_silence_frames
            {
                active[silence_start..index].fill(true);
            }
        }
    }

    let min_speech_frames = (f64::from(config.min_speech_duration) * f64::from(audio.sample_rate())
        / config.frames.hop_size as f64)
        .ceil() as usize;
    let mut segments = Vec::new();
    let mut index = 0;
    while index < active.len() {
        if !active[index] {
            index += 1;
            continue;
        }
        let start = index;
        while index < active.len() && active[index] {
            index += 1;
        }
        if index - start < min_speech_frames {
            continue;
        }
        let start_sample = frame_start(start, config.frames);
        let end_sample = (frame_start(index - 1, config.frames) + config.frames.frame_size)
            .min(audio.frame_count());
        segments.push(VadSegment {
            start_frame: start_sample,
            end_frame: end_sample,
            start_seconds: start_sample as f64 / f64::from(audio.sample_rate()),
            end_seconds: end_sample as f64 / f64::from(audio.sample_rate()),
        });
    }
    Ok(segments)
}

/// Returns a power spectrum for one frame, with optional zero-padding to `fft_size`.
pub(crate) fn transform_frame(
    samples: &[f32],
    start: usize,
    window: WindowFunction,
    fft: &dyn rustfft::Fft<f32>,
) -> Vec<f32> {
    let fft_size = fft.len();
    let mut buffer = vec![rustfft::num_complex::Complex32::default(); fft_size];
    for (index, value) in buffer.iter_mut().enumerate() {
        if let Some(sample) = samples.get(start + index) {
            value.re = *sample * window_value(window, index, fft_size);
        }
    }
    fft.process(&mut buffer);
    let scale = 1.0 / fft_size as f32;
    buffer[..=fft_size / 2]
        .iter()
        .map(|bin| bin.norm() * scale)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_obeys_padding_setting() {
        let frames = FrameConfig {
            frame_size: 4,
            hop_size: 2,
            pad_end: false,
        };
        assert_eq!(frame_count(7, frames), 2);
        assert_eq!(frame_count(3, frames), 0);
        assert_eq!(
            frame_count(
                7,
                FrameConfig {
                    pad_end: true,
                    ..frames
                }
            ),
            3
        );
        assert_eq!(
            frame_count(
                3,
                FrameConfig {
                    pad_end: true,
                    ..frames
                }
            ),
            1
        );
    }

    #[test]
    fn silence_is_not_marked_as_active() {
        let audio = AudioBuffer::new(1_000, vec![vec![0.0; 1_000]]).unwrap();
        let config = VadConfig {
            frames: FrameConfig {
                frame_size: 100,
                hop_size: 50,
                pad_end: true,
            },
            relative_threshold: 0.1,
            absolute_threshold: 0.0,
            min_speech_duration: 0.0,
            max_silence_duration: 0.0,
        };
        assert!(detect_voice_activity(&audio, config).unwrap().is_empty());
    }
}
