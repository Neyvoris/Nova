//! Binary helpers for chat snapshots: the whole sequence state (KV cache,
//! DeltaNet memories, convolution histories) written to a file and read back
//! exactly, so a chat can continue without prefilling it again.

use std::io::{self, Read, Write};

pub(super) const MAGIC: &[u8; 8] = b"NOVASNP1";
pub(super) const ROPE_TAG: &[u8; 8] = b"NOVAROPE";

pub(super) fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("snapshot: {what}"))
}

pub(super) fn put_u64(out: &mut dyn Write, value: u64) -> io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

pub(super) fn get_u64(input: &mut dyn Read) -> io::Result<u64> {
    let mut bytes = [0u8; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

pub(super) fn put_bytes(out: &mut dyn Write, bytes: &[u8]) -> io::Result<()> {
    put_u64(out, bytes.len() as u64)?;
    out.write_all(bytes)
}

pub(super) fn get_bytes(input: &mut dyn Read) -> io::Result<Vec<u8>> {
    let len = get_u64(input)? as usize;
    if len > 1 << 34 {
        return Err(bad("block too large"));
    }
    let mut bytes = vec![0u8; len];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

pub(super) fn put_f32s(out: &mut dyn Write, values: &[f32]) -> io::Result<()> {
    put_u64(out, values.len() as u64)?;
    // f32 has no padding or invalid bit patterns; the bytes are exact.
    let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
    out.write_all(bytes)
}

pub(super) fn get_f32s(input: &mut dyn Read) -> io::Result<Vec<f32>> {
    let len = get_u64(input)? as usize;
    if len > 1 << 32 {
        return Err(bad("array too large"));
    }
    let mut values = vec![0.0f32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), len * 4) };
    input.read_exact(bytes)?;
    Ok(values)
}
