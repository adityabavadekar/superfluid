//! Independent WebRTC video messages. Preserve JPEG bytes exactly and avoid
//! chaining frames, so a slow receiver never needs an earlier frame to decode
//! the next.
use anyhow::{Result, ensure};
use bytes::{Buf, Bytes};
use lz4_flex::block;

/// Wire header layout: `id: u64 | start_ns: u64 | sent_ns: u64 | raw_len: u16`.
/// `raw_len == 0` means the payload after byte 26 is a raw JPEG; otherwise it
/// is an LZ4 block that decompresses to exactly `raw_len` bytes.
pub const HEADER: usize = 26;

/// Minimum byte savings required before switching from raw JPEG to LZ4.
const MIN_LZ4_SAVINGS: usize = 1200;

/// Maximum data-channel message size (bytes).
pub const MAX_MESSAGE_BYTES: usize = 65535;

/// Reusable LZ4 scratch buffer so steady-state frame packing avoids allocating
/// a fresh temporary vector on every frame.
pub struct Packer {
    scratch: Vec<u8>,
}

impl Default for Packer {
    fn default() -> Self {
        Self::new()
    }
}

impl Packer {
    pub fn new() -> Self {
        Self {
            scratch: vec![0; HEADER + block::get_maximum_output_size(MAX_MESSAGE_BYTES)],
        }
    }

    /// Pack a buffer whose first [`HEADER`] bytes are reserved for metadata.
    ///
    /// On the raw fallback path, bytes `24..26` are zeroed in place with no
    /// payload shift or extra allocation.
    pub fn pack(&mut self, mut packet: Vec<u8>) -> Result<Vec<u8>> {
        ensure!(packet.len() >= HEADER, "packet missing header");
        let len = packet.len() - HEADER;
        if (2400..=MAX_MESSAGE_BYTES).contains(&len) {
            let max = HEADER + block::get_maximum_output_size(len);
            if self.scratch.len() < max {
                self.scratch.resize(max, 0);
            }
            let n = block::compress_into(&packet[HEADER..], &mut self.scratch[HEADER..])?;
            if n + MIN_LZ4_SAVINGS < len {
                packet[24..HEADER].copy_from_slice(&(len as u16).to_be_bytes());
                packet.truncate(HEADER);
                packet.extend_from_slice(&self.scratch[HEADER..HEADER + n]);
                return Ok(packet);
            }
        }
        packet[24..HEADER].copy_from_slice(&0u16.to_be_bytes());
        Ok(packet)
    }
}

/// Write `(id, start_ns, sent_ns)` into the reserved 24-byte header prefix.
pub fn stamp_header(packet: &mut [u8], id: u64, start_ns: u64, sent_ns: u64) {
    for (field, value) in packet[..24]
        .chunks_exact_mut(8)
        .zip([id, start_ns, sent_ns])
    {
        field.copy_from_slice(&value.to_be_bytes());
    }
}

/// Parse untrusted lengths before allocating. No message can expand past 64 KiB.
pub fn unpack(mut packet: Bytes) -> Result<(u64, u64, u64, Bytes)> {
    ensure!(packet.len() > HEADER, "short video packet");
    let header = (packet.get_u64(), packet.get_u64(), packet.get_u64());
    let len = packet.get_u16() as usize;
    if len != 0 {
        let mut decoded = vec![0; len];
        ensure!(
            block::decompress_into(&packet, &mut decoded)? == len,
            "invalid video length"
        );
        packet = decoded.into();
    }
    Ok((header.0, header.1, header.2, packet))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_and_packed_preserve_every_byte() -> Result<()> {
        let mut packer = Packer::new();
        for len in [1024, 55000] {
            let data = vec![42; len];
            let mut frame = vec![0; HEADER];
            frame.extend_from_slice(&data);
            let mut packet = packer.pack(frame)?;
            stamp_header(&mut packet, 7, 11, 13);
            assert_eq!(packet.len() < len, len == 55000);
            let (id, start, sent, body) = unpack(packet.into())?;
            assert_eq!((id, start, sent), (7, 11, 13));
            assert_eq!(&body[..], &data[..]);
        }
        assert!(unpack(Bytes::new()).is_err());
        Ok(())
    }
}
