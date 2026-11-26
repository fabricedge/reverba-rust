use rubato::{Fft, FixedSync, Resampler, audioadapter::Adapter};

use super::{AudioBuffer, AudioError};

impl AudioBuffer {
    /// Resamples all channels with Rubato's band-limited FFT resampler.
    /// Source metadata is retained, and the original sample rate is recorded
    /// separately from the returned buffer's sample rate.
    pub fn resampled(&self, target_sample_rate: u32) -> Result<Self, AudioError> {
        if target_sample_rate == 0 {
            return Err(AudioError::InvalidAudio(
                "target sample rate must be nonzero",
            ));
        }
        if target_sample_rate == self.sample_rate() {
            return Ok(self.clone());
        }
        let mut metadata = self.metadata().clone();
        metadata
            .source_sample_rate
            .get_or_insert(self.sample_rate());
        if self.frame_count() == 0 {
            return Self::from_decoded(
                target_sample_rate,
                vec![Vec::new(); self.channel_count()],
                metadata,
            );
        }

        let input = rubato::audioadapter_buffers::direct::SequentialSliceOfVecs::new(
            self.channels(),
            self.channel_count(),
            self.frame_count(),
        )
        .map_err(|error| AudioError::Resample(error.to_string()))?;
        let mut resampler = Fft::<f32>::new(
            self.sample_rate() as usize,
            target_sample_rate as usize,
            1024,
            self.channel_count(),
            FixedSync::Both,
        )
        .map_err(|error| AudioError::Resample(error.to_string()))?;
        let output = resampler
            .process_all(&input, self.frame_count(), None)
            .map_err(|error| AudioError::Resample(error.to_string()))?;
        let output_frames = output.frames();
        let interleaved = output.take_data();
        if interleaved.len() != output_frames * self.channel_count() {
            return Err(AudioError::Resample(
                "resampler returned an inconsistent output buffer".to_owned(),
            ));
        }
        let mut channels = vec![Vec::with_capacity(output_frames); self.channel_count()];
        for (index, sample) in interleaved.into_iter().enumerate() {
            channels[index % self.channel_count()].push(sample);
        }
        Self::from_decoded(target_sample_rate, channels, metadata)
    }
}
