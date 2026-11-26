use super::{AudioError, AudioMetadata};

/// Decoded audio stored as one floating-point sample vector per channel.
///
/// Keeping channels separate makes full waveform reversal unambiguous: each
/// channel's sample order is reversed independently while channel positions
/// and sample alignment remain intact.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBuffer {
    sample_rate: u32,
    channels: Vec<Vec<f32>>,
    metadata: AudioMetadata,
}

impl AudioBuffer {
    /// Creates audio from planar channels. Every channel must have the same
    /// number of samples and the sample rate and channel count must be nonzero.
    pub fn new(sample_rate: u32, channels: Vec<Vec<f32>>) -> Result<Self, AudioError> {
        if sample_rate == 0 {
            return Err(AudioError::InvalidAudio("sample rate must be nonzero"));
        }
        if channels.is_empty() {
            return Err(AudioError::InvalidAudio(
                "audio must contain at least one channel",
            ));
        }
        let frames = channels[0].len();
        if channels.iter().any(|channel| channel.len() != frames) {
            return Err(AudioError::InvalidAudio(
                "all channels must contain the same number of frames",
            ));
        }

        let metadata = AudioMetadata {
            sample_rate,
            channel_count: channels.len() as u16,
            frame_count: frames as u64,
            ..AudioMetadata::default()
        };
        Ok(Self {
            sample_rate,
            channels,
            metadata,
        })
    }

    pub(crate) fn from_decoded(
        sample_rate: u32,
        channels: Vec<Vec<f32>>,
        mut metadata: AudioMetadata,
    ) -> Result<Self, AudioError> {
        let mut audio = Self::new(sample_rate, channels)?;
        metadata.sample_rate = audio.sample_rate;
        metadata.channel_count = audio.channel_count() as u16;
        metadata.frame_count = audio.frame_count() as u64;
        audio.metadata = metadata;
        Ok(audio)
    }

    /// Sample rate in hertz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of channels.
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Number of sample frames in each channel.
    pub fn frame_count(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Duration in seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.frame_count() as f64 / self.sample_rate as f64
    }

    /// Read-only planar samples, indexed by channel.
    pub fn channels(&self) -> &[Vec<f32>] {
        &self.channels
    }

    /// Source and stream properties recorded during decoding.
    pub fn metadata(&self) -> &AudioMetadata {
        &self.metadata
    }

    /// Returns a copy of the half-open frame range `[start_frame, end_frame)`.
    pub fn slice_frames(&self, start_frame: usize, end_frame: usize) -> Result<Self, AudioError> {
        if start_frame > end_frame || end_frame > self.frame_count() {
            return Err(AudioError::InvalidAudio(
                "frame slice range is outside the audio buffer",
            ));
        }
        let channels = self
            .channels
            .iter()
            .map(|channel| channel[start_frame..end_frame].to_vec())
            .collect();
        Self::from_decoded(self.sample_rate, channels, self.metadata.clone())
    }

    /// Returns a copy with the sample order reversed independently in every
    /// channel. This is full waveform reversal, not frame-block reversal.
    pub fn reversed(&self) -> Self {
        let mut reversed = self.clone();
        for channel in &mut reversed.channels {
            channel.reverse();
        }
        reversed
    }

    /// Scales all channels together so the largest absolute sample reaches
    /// `target_peak`. The relative balance between channels is preserved.
    /// Silence is returned unchanged. `target_peak` must be finite and in
    /// `(0, 1]`.
    pub fn normalized_peak(&self, target_peak: f32) -> Result<Self, AudioError> {
        if !target_peak.is_finite() || !(0.0..=1.0).contains(&target_peak) || target_peak == 0.0 {
            return Err(AudioError::InvalidAudio(
                "normalization target must be finite and in (0, 1]",
            ));
        }
        let peak = self
            .channels
            .iter()
            .flat_map(|channel| channel.iter())
            .fold(0.0_f32, |current, sample| current.max(sample.abs()));
        if peak == 0.0 {
            return Ok(self.clone());
        }
        let scale = target_peak / peak;
        let mut normalized = self.clone();
        for sample in normalized.channels.iter_mut().flatten() {
            *sample *= scale;
        }
        Ok(normalized)
    }

    /// Writes the audio as a 16-bit PCM WAV file.
    ///
    /// Sample rate and channel count are retained. WAV export converts the
    /// floating-point samples to PCM16, so source codec, bit depth, and
    /// container-specific tags are not retained.
    pub fn write_wav(&self, path: impl AsRef<std::path::Path>) -> Result<(), AudioError> {
        let spec = hound::WavSpec {
            channels: self.channel_count() as u16,
            sample_rate: self.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec)?;
        for frame in 0..self.frame_count() {
            for channel in &self.channels {
                let sample = channel[frame].clamp(-1.0, 1.0);
                let quantized = (sample * i16::MAX as f32).round() as i16;
                writer.write_sample(quantized)?;
            }
        }
        writer.finalize()?;
        Ok(())
    }
}
