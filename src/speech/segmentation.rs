//! Speech activity segmentation using the configurable energy VAD.

use thiserror::Error;

use crate::signal::SignalError;
use crate::{AudioBuffer, AudioError, VadConfig, VadSegment, detect_voice_activity};

/// A detected active region and a copy of its audio samples.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechSegment {
    pub index: usize,
    pub start_frame: usize,
    pub end_frame: usize,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub audio: AudioBuffer,
}

#[derive(Debug, Error)]
pub enum SpeechSegmentationError {
    #[error("speech segmentation failed: {0}")]
    Signal(#[from] SignalError),
    #[error("could not copy detected audio segment: {0}")]
    Audio(#[from] AudioError),
}

/// Detects active regions and returns their samples with timing metadata.
pub fn segment_audio(
    audio: &AudioBuffer,
    config: VadConfig,
) -> Result<Vec<SpeechSegment>, SpeechSegmentationError> {
    detect_voice_activity(audio, config)?
        .into_iter()
        .enumerate()
        .map(|(index, segment): (usize, VadSegment)| {
            Ok(SpeechSegment {
                index,
                start_frame: segment.start_frame,
                end_frame: segment.end_frame,
                start_seconds: segment.start_seconds,
                end_seconds: segment.end_seconds,
                audio: audio.slice_frames(segment.start_frame, segment.end_frame)?,
            })
        })
        .collect()
}
