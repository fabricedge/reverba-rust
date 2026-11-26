use hound::{SampleFormat, WavSpec, WavWriter};
use reverba::{AudioBuffer, AudioError, decode_file};
use tempfile::tempdir;

#[test]
fn reversal_reverses_samples_within_each_channel() {
    let audio = AudioBuffer::new(48_000, vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();

    let reversed = audio.reversed();

    assert_eq!(
        reversed.channels(),
        &[vec![3.0, 2.0, 1.0], vec![6.0, 5.0, 4.0]]
    );
    assert_eq!(reversed.sample_rate(), 48_000);
    assert_eq!(reversed.channel_count(), 2);
    assert_eq!(reversed.frame_count(), 3);
}

#[test]
fn reversal_handles_mono_audio() {
    let audio = AudioBuffer::new(16_000, vec![vec![0.25, -0.5, 0.75]]).unwrap();

    assert_eq!(audio.reversed().channels(), &[vec![0.75, -0.5, 0.25]]);
}

#[test]
fn reversal_preserves_stream_metadata() {
    let audio = AudioBuffer::new(44_100, vec![vec![0.1, -0.2], vec![0.3, -0.4]]).unwrap();
    let reversed = audio.reversed();

    assert_eq!(reversed.metadata(), audio.metadata());
    assert_eq!(reversed.duration_seconds(), audio.duration_seconds());
}

#[test]
fn peak_normalization_scales_channels_together_and_keeps_silence() {
    let audio = AudioBuffer::new(48_000, vec![vec![0.5, -1.0], vec![0.25, 0.0]]).unwrap();
    let normalized = audio.normalized_peak(0.5).unwrap();

    assert_eq!(normalized.channels(), &[vec![0.25, -0.5], vec![0.125, 0.0]]);
    let silence = AudioBuffer::new(48_000, vec![vec![0.0, 0.0]])
        .unwrap()
        .normalized_peak(0.9)
        .unwrap();
    assert_eq!(silence.channels(), &[vec![0.0, 0.0]]);
    assert!(audio.normalized_peak(f32::NAN).is_err());
}

#[test]
fn decode_wav_preserves_rate_channels_and_frame_count() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("stereo.wav");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 22_050,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(&input, spec).unwrap();
    for sample in [1000_i16, -1000, 2000, -2000, 3000, -3000] {
        writer.write_sample(sample).unwrap();
    }
    writer.finalize().unwrap();

    let audio = decode_file(&input).unwrap();

    assert_eq!(audio.sample_rate(), 22_050);
    assert_eq!(audio.channel_count(), 2);
    assert_eq!(audio.frame_count(), 3);
    assert_eq!(audio.metadata().source_container.as_deref(), Some("wave"));
    assert!(audio.metadata().source_codec.is_some());
    assert_eq!(audio.metadata().source_bits_per_sample, Some(16));
    assert!((audio.channels()[0][0] - 1000.0 / 32768.0).abs() < 0.0001);
    assert!((audio.channels()[1][2] + 3000.0 / 32768.0).abs() < 0.0001);
}

#[test]
fn decodes_mp3_flac_and_ogg_vorbis_fixtures() {
    let fixtures = [
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tone.mp3"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tone.flac"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tone.ogg"),
    ];

    for path in fixtures {
        let audio = decode_file(path).unwrap();
        assert_eq!(audio.sample_rate(), 22_050, "{path}");
        assert_eq!(audio.channel_count(), 1, "{path}");
        assert!(audio.frame_count() > 0, "{path}");
        assert!(audio.channels()[0].iter().all(|sample| sample.is_finite()));
        assert!(audio.metadata().source_codec.is_some(), "{path}");
    }

    let mp3 = decode_file(fixtures[0]).unwrap();
    assert!(
        mp3.metadata()
            .source_tags
            .iter()
            .any(|tag| tag.value.contains("Reverba test tone"))
    );
}

#[test]
fn wav_export_retains_rate_channel_count_and_reversed_samples() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("input.wav");
    let output = dir.path().join("reversed.wav");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 32_000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(&input, spec).unwrap();
    for sample in [8192_i16, -8192, 16384, -16384] {
        writer.write_sample(sample).unwrap();
    }
    writer.finalize().unwrap();
    decode_file(&input)
        .unwrap()
        .reversed()
        .write_wav(&output)
        .unwrap();

    let exported = decode_file(&output).unwrap();
    assert_eq!(exported.sample_rate(), 32_000);
    assert_eq!(exported.channel_count(), 2);
    assert_eq!(exported.frame_count(), 2);
    assert!((exported.channels()[0][0] - 0.5).abs() < 0.0001);
    assert!((exported.channels()[1][0] + 0.5).abs() < 0.0001);
}

#[test]
fn invalid_audio_and_missing_files_return_errors() {
    assert!(AudioBuffer::new(0, vec![vec![1.0]]).is_err());
    assert!(AudioBuffer::new(44_100, vec![vec![1.0], vec![]]).is_err());
    assert!(matches!(
        decode_file("missing-audio.wav"),
        Err(AudioError::OpenFile { .. })
    ));
}
