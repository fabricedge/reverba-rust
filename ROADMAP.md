# Roadmap

Reverba is an experimental toolkit for investigating reversed recordings. The
roadmap separates audio processing from any interpretation of what a recording
may contain.

## Complete in 0.1.0

- Decode common audio formats and retain source metadata.
- Reverse, normalize, resample, and export audio.
- Extract basic spectral and frame-level features.
- Segment speech activity with a configurable energy-based detector.
- Provide an optional multilingual Whisper language-identification backend.

## Planned

- Add phonetic feature extraction suitable for comparing speech segments.
- Explore lexical matching as a separate, opt-in analysis stage.
- Add reproducible evaluation datasets and controls before making claims about
  reversed-speech interpretations.
- Improve examples and document performance characteristics as the APIs settle.

The planned items do not have release dates. Contributions and focused proposals
are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
