use std::{
    fs::File,
    io,
    path::{Path, PathBuf},
};

use symphonia::core::{
    audio::GenericAudioBufferRef,
    codecs::{
        CodecParameters,
        audio::{AudioCodecParameters, AudioDecoderOptions, CODEC_ID_NULL_AUDIO},
    },
    errors::Error as SymphoniaError,
    formats::{FormatOptions, TrackType, probe::Hint},
    io::{MediaSourceStream, MediaSourceStreamOptions},
    meta::MetadataOptions,
};
use thiserror::Error;

use super::AudioBuffer;

/// Errors returned while validating, decoding, or exporting audio.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("invalid audio: {0}")]
    InvalidAudio(&'static str),
    #[error("failed to open audio file {path}: {source}")]
    OpenFile {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("audio decoding failed: {0}")]
    Decode(String),
    #[error("unsupported or missing audio codec")]
    UnsupportedCodec,
    #[error("audio file contains no decodable samples")]
    EmptyAudio,
    #[error("WAV operation failed: {0}")]
    Wav(#[from] hound::Error),
    #[error("audio resampling failed: {0}")]
    Resample(String),
}

/// Stream properties retained from the decoded source when available.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AudioMetadata {
    pub sample_rate: u32,
    pub channel_count: u16,
    pub frame_count: u64,
    pub source_sample_rate: Option<u32>,
    pub source_container: Option<String>,
    pub source_codec: Option<String>,
    pub source_bits_per_sample: Option<u32>,
    pub source_tags: Vec<AudioTag>,
}

/// A textual source metadata tag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioTag {
    pub key: String,
    pub value: String,
}

/// Decodes WAV, MP3, FLAC, and Ogg Vorbis audio into planar `f32` samples.
pub fn decode_file(path: impl AsRef<Path>) -> Result<AudioBuffer, AudioError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|source| AudioError::OpenFile {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|extension| extension.to_str()) {
        hint.with_extension(extension);
    }
    let stream = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|error| AudioError::Decode(error.to_string()))?;
    let container = format.format_info().short_name.to_owned();
    let source_tags = format
        .metadata()
        .current()
        .map(|revision| {
            revision
                .media
                .tags
                .iter()
                .map(|tag| AudioTag {
                    key: tag.raw.key.clone(),
                    value: tag.raw.value.to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    let track = format
        .default_track(TrackType::Audio)
        .ok_or(AudioError::UnsupportedCodec)?;
    let track_id = track.id;
    let params: AudioCodecParameters = match track.codec_params.as_ref() {
        Some(CodecParameters::Audio(params)) => params.clone(),
        _ => return Err(AudioError::UnsupportedCodec),
    };
    if params.codec == CODEC_ID_NULL_AUDIO {
        return Err(AudioError::UnsupportedCodec);
    }
    let initial_rate = params.sample_rate.unwrap_or(0);
    let source_bits_per_sample = params.bits_per_sample;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|error| AudioError::Decode(error.to_string()))?;
    let source_codec = decoder.codec_info().short_name.to_owned();
    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut sample_rate = initial_rate;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(error) => return Err(AudioError::Decode(error.to_string())),
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded: GenericAudioBufferRef<'_> = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) | Err(SymphoniaError::IoError(_)) => continue,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(error) => return Err(AudioError::Decode(error.to_string())),
        };
        let channel_count = decoded.num_planes();
        if channel_count == 0 {
            return Err(AudioError::InvalidAudio("decoded stream has no channels"));
        }
        let packet_rate = decoded.spec().rate();
        if channels.is_empty() {
            channels.resize_with(channel_count, Vec::new);
            sample_rate = packet_rate;
        } else if channels.len() != channel_count || sample_rate != packet_rate {
            return Err(AudioError::Decode(
                "channel count or sample rate changed within the stream".to_owned(),
            ));
        }

        let mut packet_channels = Vec::with_capacity(channel_count);
        decoded.copy_to_vecs_planar::<f32>(&mut packet_channels);
        for (channel, packet_samples) in channels.iter_mut().zip(packet_channels) {
            channel.extend(packet_samples);
        }
    }

    if channels.is_empty() || channels[0].is_empty() {
        return Err(AudioError::EmptyAudio);
    }
    let metadata = AudioMetadata {
        sample_rate,
        channel_count: channels.len() as u16,
        frame_count: channels[0].len() as u64,
        source_sample_rate: Some(sample_rate),
        source_container: Some(container),
        source_codec: Some(source_codec),
        source_bits_per_sample,
        source_tags,
    };
    AudioBuffer::from_decoded(sample_rate, channels, metadata)
}
