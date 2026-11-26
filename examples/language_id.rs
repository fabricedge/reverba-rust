use reverba::language::whisper::WhisperLanguageIdentifier;
use reverba::{LanguageAnalysisConfig, analyze_languages, decode_file};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: cargo run --features whisper --example language_id -- INPUT MODEL.ggml";
    let input = args.next().ok_or(usage)?;
    let model = args.next().ok_or(usage)?;
    if args.next().is_some() {
        return Err(usage.into());
    }

    let audio = decode_file(input)?;
    let mut backend = WhisperLanguageIdentifier::new(model, 4)?;
    let result = analyze_languages(&audio, &mut backend, LanguageAnalysisConfig::default())?;
    println!("{result:#?}");
    Ok(())
}
