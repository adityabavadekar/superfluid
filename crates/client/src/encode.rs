//! Reusable TurboJPEG 4:2:0 encoder with adaptive quality ladder and optional
//! 16x9 tile frame-diff gate integration.

use crate::diff::{FRAME_H as H, FRAME_W as W, FrameGate, GateReport};
use crate::ring::FrameRing;
use anyhow::{Result, bail, ensure};
use pinray::{FrameData, PixelFormat, VideoFrame};
use std::sync::{Arc, Mutex};
use superfluid_protocol::{now_ns, wire};
use turbojpeg::{Compressor, Image, Subsamp};

const QUALITIES: [i32; 5] = [72, 62, 50, 38, 28];
const FALLBACK_640_QUALITIES: [i32; 4] = [58, 42, 28, 18];
const QUALITY_UP_BYTES: usize = 52_000;
/// Crisp half-res (`2×2` box-filtered from `1920×1200`) JPEG dimensions sent over WebRTC.
/// Preserves readable browser tabs & button labels while fitting inside a single 64 KiB packet.
pub const ENCODE_W: usize = 960;
pub const ENCODE_H: usize = 600;

/// Output of [`Encoder::encode`]. Skipped frames never invoke TurboJPEG.
pub enum EncodeOutcome {
    Encoded {
        begin: u64,
        scaled: u64,
        diff_ns: u64,
        quality: i32,
        attempts: u8,
        packet: Vec<u8>,
        gate: Option<GateReport>,
    },
    Skipped {
        diff_ns: u64,
        gate: GateReport,
    },
}

/// Reusable encoder context, pixel scratch buffer, column LUT and optional gate.
pub struct Encoder {
    jpeg: Compressor,
    /// `640×360` working buffer for fast `<1 ms` tile-diff & 60 FPS target tracking.
    pixels: Vec<u8>,
    /// `960×600` crisp box-filtered buffer encoded only when `FrameGate` passes a frame.
    send_pixels: Vec<u8>,
    output: Vec<u8>,
    cols: [usize; W],
    last_src_w: usize,
    quality_idx: usize,
    gate: Option<FrameGate>,
}

impl Encoder {
    pub fn new(dedup: bool, track_cursor: bool) -> Result<Self> {
        let mut jpeg = Compressor::new()?;
        jpeg.set_subsamp(Subsamp::Sub2x2)?;
        let output = vec![0; jpeg.buf_len(ENCODE_W, ENCODE_H)?];
        Ok(Self {
            jpeg,
            pixels: vec![0; W * H * 4],
            send_pixels: vec![0; ENCODE_W * ENCODE_H * 4],
            output,
            cols: [0; W],
            last_src_w: 0,
            quality_idx: 0,
            gate: dedup.then(|| FrameGate::with_options(track_cursor)),
        })
    }

    /// Commit the most recently encoded frame into the dedup baseline AFTER
    /// WebRTC transmission succeeds (prevents dropped frames from staling server).
    pub fn commit_sent(&mut self) {
        if let Some(g) = &mut self.gate {
            g.commit_sent();
        }
    }

    /// Fast area-averaged (`2×2` tap) BGRX downscale to `ENCODE_W×ENCODE_H` so small
    /// text (browser tabs, buttons, URLs) stays crisp instead of nearest-neighbor jagged.
    fn downscale_box(&mut self, data: &[u8], width: usize, height: usize, stride: usize) {
        if width == ENCODE_W && height == ENCODE_H {
            for (y, row) in self.send_pixels.chunks_exact_mut(ENCODE_W * 4).enumerate() {
                row.copy_from_slice(&data[y * stride..y * stride + ENCODE_W * 4]);
            }
            return;
        }
        let max_x = width - 1;
        let max_y = height - 1;
        for (dy, dst_row) in self.send_pixels.chunks_exact_mut(ENCODE_W * 4).enumerate() {
            let sy0 = (dy * height) / ENCODE_H;
            let sy1 = (sy0 + 1).min(max_y);
            let r0 = &data[sy0 * stride..];
            let r1 = &data[sy1 * stride..];
            for (dx, px) in dst_row.chunks_exact_mut(4).enumerate() {
                let sx0 = (dx * width) / ENCODE_W;
                let sx1 = (sx0 + 1).min(max_x);
                let i0 = sx0 * 4;
                let i1 = sx1 * 4;
                px[0] = ((r0[i0] as u16 + r0[i1] as u16 + r1[i0] as u16 + r1[i1] as u16 + 2) >> 2)
                    as u8;
                px[1] = ((r0[i0 + 1] as u16
                    + r0[i1 + 1] as u16
                    + r1[i0 + 1] as u16
                    + r1[i1 + 1] as u16
                    + 2)
                    >> 2) as u8;
                px[2] = ((r0[i0 + 2] as u16
                    + r0[i1 + 2] as u16
                    + r1[i0 + 2] as u16
                    + r1[i1 + 2] as u16
                    + 2)
                    >> 2) as u8;
                px[3] = 255;
            }
        }
    }

    pub fn encode(
        &mut self,
        id: u64,
        captured_ns: u64,
        f: VideoFrame,
        ring: Option<&Arc<Mutex<FrameRing>>>,
    ) -> Result<EncodeOutcome> {
        let begin = now_ns();
        let FrameData::Host(data) = f.data else {
            bail!("expected host pixels")
        };
        let (width, height, stride) = (f.width as usize, f.height as usize, f.stride as usize);
        ensure!(
            f.pixel_format == PixelFormat::Bgra8888
                && width > 0
                && height > 0
                && stride >= width * 4
                && data.len() >= stride * height,
            "invalid desktop pixel layout"
        );
        if width == W && height == H {
            if stride == W * 4 {
                self.pixels.copy_from_slice(&data[..W * H * 4]);
            } else {
                for (y, row) in self.pixels.chunks_exact_mut(W * 4).enumerate() {
                    let src = &data[y * stride..y * stride + W * 4];
                    row.copy_from_slice(src);
                }
            }
        } else {
            if self.last_src_w != width {
                self.cols = std::array::from_fn(|x| 4 * (x * width / W));
                self.last_src_w = width;
            }
            for (y, row) in self.pixels.chunks_exact_mut(W * 4).enumerate() {
                let src = &data[(y * height / H) * stride..];
                for (pixel, &x) in row.chunks_exact_mut(4).zip(&self.cols) {
                    pixel.copy_from_slice(&src[x..x + 4]);
                }
            }
        }
        let scaled = now_ns();
        // Record every downscaled frame in the 2 s ring buffer before gating so
        // forward target tracking and deictic lookup have full motion history.
        if let Some(ring) = ring {
            ring.lock()
                .unwrap()
                .push_bgrx(id, captured_ns, &self.pixels);
        }

        let (diff_ns, gate_report) = if let Some(gate) = &mut self.gate {
            let report = gate.evaluate(&self.pixels, scaled);
            let elapsed = now_ns() - scaled;
            if !report.decision.should_send() {
                return Ok(EncodeOutcome::Skipped {
                    diff_ns: elapsed,
                    gate: report,
                });
            }
            (elapsed, Some(report))
        } else {
            (0, None)
        };

        // Only perform crisp `960×600` box-filtered downscale for frames that pass the gate.
        self.downscale_box(&data, width, height, stride);

        let mut len = 0;
        let mut chosen_idx = self.quality_idx;
        let mut chosen_quality = QUALITIES[chosen_idx];
        let mut attempts = 0u8;
        for (idx, &quality) in QUALITIES.iter().enumerate().skip(self.quality_idx) {
            attempts += 1;
            chosen_idx = idx;
            chosen_quality = quality;
            self.jpeg.set_quality(quality)?;
            len = self.jpeg.compress_to_slice(
                Image {
                    pixels: &self.send_pixels,
                    width: ENCODE_W,
                    height: ENCODE_H,
                    pitch: ENCODE_W * 4,
                    format: turbojpeg::PixelFormat::BGRX,
                },
                &mut self.output,
            )?;
            if len + wire::HEADER <= wire::MAX_MESSAGE_BYTES {
                break;
            }
        }
        // Fall back to 640x360 if high-entropy 960x600 exceeds the 64 KiB wire cap.
        if len + wire::HEADER > wire::MAX_MESSAGE_BYTES {
            for &quality in &FALLBACK_640_QUALITIES {
                attempts += 1;
                chosen_quality = quality;
                self.jpeg.set_quality(quality)?;
                len = self.jpeg.compress_to_slice(
                    Image {
                        pixels: &self.pixels,
                        width: W,
                        height: H,
                        pitch: W * 4,
                        format: turbojpeg::PixelFormat::BGRX,
                    },
                    &mut self.output,
                )?;
                if len + wire::HEADER <= wire::MAX_MESSAGE_BYTES {
                    break;
                }
            }
        }
        if chosen_idx > self.quality_idx {
            self.quality_idx = chosen_idx;
        } else if self.quality_idx > 0 && len <= QUALITY_UP_BYTES {
            self.quality_idx -= 1;
        }
        let mut packet = Vec::with_capacity(len + wire::HEADER);
        packet.resize(wire::HEADER, 0);
        packet.extend_from_slice(&self.output[..len]);
        Ok(EncodeOutcome::Encoded {
            begin,
            scaled,
            diff_ns,
            quality: chosen_quality,
            attempts,
            packet,
            gate: gate_report,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_desktop_color_order() -> Result<()> {
        let mut encoder = Encoder::new(false, true)?;
        for channel in [0, 2] {
            let mut data = vec![0; 24];
            for i in [0, 4, 12, 16] {
                data[i + channel] = 255;
            }
            let frame = VideoFrame {
                width: 2,
                height: 2,
                stride: 12,
                sequence: 0,
                stream_time_ns: 0,
                pixel_format: PixelFormat::Bgra8888,
                color_space: None,
                damage: None,
                data: FrameData::Host(data),
            };
            let EncodeOutcome::Encoded { packet, .. } = encoder.encode(0, 0, frame, None)? else {
                panic!("expected encoded frame");
            };
            let mut dec = turbojpeg::Decompressor::new()?;
            let header = dec.read_header(&packet[wire::HEADER..])?;
            assert_eq!((header.width, header.height), (ENCODE_W, ENCODE_H));
            let mut out = vec![0u8; header.width * header.height * 3];
            dec.decompress(
                &packet[wire::HEADER..],
                Image {
                    pixels: &mut out,
                    width: header.width,
                    height: header.height,
                    pitch: header.width * 3,
                    format: turbojpeg::PixelFormat::RGB,
                },
            )?;
            assert!(
                out.chunks_exact(3)
                    .all(|p| p[2 - channel] > 245 && p[channel] < 10)
            );
        }
        Ok(())
    }

    #[test]
    fn high_entropy_noise_frame_never_exceeds_wire_limit() -> Result<()> {
        let mut encoder = Encoder::new(false, true)?;
        let (w, h) = (ENCODE_W, ENCODE_H);
        let mut data = vec![0u8; w * h * 4];
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for px in data.chunks_exact_mut(4) {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            px[0] = (s >> 16) as u8;
            px[1] = (s >> 24) as u8;
            px[2] = (s >> 32) as u8;
            px[3] = 255;
        }
        let frame = VideoFrame {
            width: w as u32,
            height: h as u32,
            stride: (w * 4) as u32,
            sequence: 1,
            stream_time_ns: 0,
            pixel_format: PixelFormat::Bgra8888,
            color_space: None,
            damage: None,
            data: FrameData::Host(data),
        };
        let EncodeOutcome::Encoded { packet, .. } = encoder.encode(1, 0, frame, None)? else {
            panic!("expected encoded frame");
        };
        assert!(
            packet.len() <= wire::MAX_MESSAGE_BYTES,
            "packet len {} exceeded wire cap {}",
            packet.len(),
            wire::MAX_MESSAGE_BYTES
        );
        Ok(())
    }
}
