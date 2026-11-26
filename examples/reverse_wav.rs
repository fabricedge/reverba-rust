use reverba::decode_file;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args
        .next()
        .ok_or("usage: cargo run --example reverse_wav -- INPUT OUTPUT.wav")?;
    let output = args
        .next()
        .ok_or("usage: cargo run --example reverse_wav -- INPUT OUTPUT.wav")?;
    if args.next().is_some() {
        return Err("usage: cargo run --example reverse_wav -- INPUT OUTPUT.wav".into());
    }

    let audio = decode_file(input)?;
    audio.reversed().write_wav(output)?;
    Ok(())
}
