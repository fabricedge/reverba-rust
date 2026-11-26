//! Single-frame Fourier spectrum helpers.

use rustfft::FftPlanner;

use crate::signal::{SignalError, WindowFunction, transform_frame};

/// Normalized, one-sided magnitude spectrum for a single audio frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum {
    pub fft_size: usize,
    /// Magnitudes for bins `0..=fft_size/2`.
    pub magnitudes: Vec<f32>,
}

/// Calculates a windowed one-sided magnitude spectrum.
pub fn magnitude_spectrum(
    samples: &[f32],
    fft_size: usize,
    window: WindowFunction,
) -> Result<Spectrum, SignalError> {
    if fft_size == 0 {
        return Err(SignalError::InvalidConfig("FFT size must be nonzero"));
    }
    if samples.len() > fft_size {
        return Err(SignalError::FrameTooLong);
    }
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let magnitudes = transform_frame(samples, 0, window, fft.as_ref());
    Ok(Spectrum {
        fft_size,
        magnitudes,
    })
}
