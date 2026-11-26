//! Pluggable language identification backends.

pub mod identification;

#[cfg(feature = "whisper")]
pub mod whisper;
