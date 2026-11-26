# Contributing

Issues and pull requests are welcome. For larger changes, open an issue first
to agree on the scope.

## Development

- Install Rust 1.87 or newer with `rustfmt`.
- Run `cargo fmt --check` and `cargo test --locked` before opening a pull
  request.
- The optional `whisper` feature needs a C++ toolchain and CMake. Its tests and
  example compile without downloading a model; inference requires a compatible
  multilingual model supplied by the user.
- Keep test audio synthetic or appropriately licensed, and do not commit model
  weights or private recordings.

## Changes and releases

Use clear, scoped commit messages. Update `CHANGELOG.md` for user-visible
changes. Releases use Semantic Versioning: incompatible public API changes
increment the major version, compatible features increment the minor version,
and compatible fixes increment the patch version. A release is tagged as
`vX.Y.Z` and its changelog entry is published with the GitHub release.

By submitting a contribution, you agree that it may be distributed under the
project's MIT or Apache-2.0 license.
