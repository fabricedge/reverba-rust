//! Short-time Fourier transform and magnitude spectrogram generation.

use rustfft::FftPlanner;

use crate::{
    AudioBuffer,
    signal::{FrameConfig, SignalError, WindowFunction, frame_count, frame_start, transform_frame},
};

/// Settings for short-time Fourier transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StftConfig {
    pub frames: FrameConfig,
    pub window: WindowFunction,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            frames: FrameConfig::default(),
            window: WindowFunction::Hann,
        }
    }
}

/// A normalized one-sided magnitude spectrogram.
///
/// `channels[channel][frame][bin]` indexes the magnitude for a frequency bin.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrogram {
    pub sample_rate: u32,
    pub frame_size: usize,
    pub hop_size: usize,
    pub channels: Vec<Vec<Vec<f32>>>,
}

impl Spectrogram {
    pub fn bin_count(&self) -> usize {
        self.frame_size / 2 + 1
    }

    pub fn frame_time_seconds(&self, frame_index: usize) -> Option<f64> {
        self.channels.first()?.get(frame_index)?;
        Some(frame_index as f64 * self.hop_size as f64 / f64::from(self.sample_rate))
    }

    pub fn bin_frequency_hz(&self, bin_index: usize) -> Option<f64> {
        (bin_index < self.bin_count())
            .then(|| bin_index as f64 * f64::from(self.sample_rate) / self.frame_size as f64)
    }
}

/// Computes a short-time Fourier magnitude spectrum for every channel.
pub fn spectrogram(audio: &AudioBuffer, config: StftConfig) -> Result<Spectrogram, SignalError> {
    config.frames.validate()?;
    let count = frame_count(audio.frame_count(), config.frames);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(config.frames.frame_size);
    let channels = audio
        .channels()
        .iter()
        .map(|samples| {
            (0..count)
                .map(|index| {
                    Ok(transform_frame(
                        samples,
                        frame_start(index, config.frames),
                        config.window,
                        fft.as_ref(),
                    ))
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Spectrogram {
        sample_rate: audio.sample_rate(),
        frame_size: config.frames.frame_size,
        hop_size: config.frames.hop_size,
        channels,
    })
}
