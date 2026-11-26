use reverba::AudioBuffer;

#[test]
fn resampling_changes_rate_keeps_channels_and_records_source_rate() {
    let sample_count = 4_410;
    let left: Vec<f32> = (0..sample_count)
        .map(|index| (std::f32::consts::TAU * 440.0 * index as f32 / 44_100.0).sin() * 0.5)
        .collect();
    let right: Vec<f32> = left.iter().map(|sample| sample * 0.25).collect();
    let audio = AudioBuffer::new(44_100, vec![left, right]).unwrap();

    let converted = audio.resampled(16_000).unwrap();

    assert_eq!(converted.sample_rate(), 16_000);
    assert_eq!(converted.channel_count(), 2);
    assert!((converted.frame_count() as isize - 1_600).abs() <= 2);
    assert_eq!(converted.metadata().source_sample_rate, Some(44_100));
    assert_eq!(converted.metadata().sample_rate, 16_000);
    assert!(converted.channels()[0][100].abs() > converted.channels()[1][100].abs());
}

#[test]
fn resampling_is_identity_for_matching_rate_and_rejects_zero_rate() {
    let audio = AudioBuffer::new(16_000, vec![vec![0.1, -0.1]]).unwrap();
    assert_eq!(audio.resampled(16_000).unwrap(), audio);
    assert!(audio.resampled(0).is_err());
}

#[test]
fn empty_audio_can_be_resampled_without_creating_frames() {
    let audio = AudioBuffer::new(44_100, vec![Vec::new()]).unwrap();
    let converted = audio.resampled(16_000).unwrap();
    assert_eq!(converted.sample_rate(), 16_000);
    assert_eq!(converted.frame_count(), 0);
    assert_eq!(converted.channel_count(), 1);
}
