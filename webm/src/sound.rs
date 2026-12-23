//! 48 kHz stereo sound into Opus packets of 20 ms.

use crate::file::{AudioPacket, samples_ns};
use opus_pure::{Application, MAX_PACKET_BYTES, OpusEncoder, RateControl};
use std::io;

/// 20 ms, both channels.
const PACKET: usize = 960 * 2;
const PACKET_NS: u64 = 20_000_000;
/// The delay of the encoder, in samples of one channel.
pub const PRE_SKIP: u16 = 312;
/// Sounds as good as libopus set to 160 kbit/s, which then also spends about this much.
const BITRATE: i32 = 185_000;

/// Takes the packets as they are made.
type Out<'a> = dyn FnMut(AudioPacket) -> io::Result<()> + 'a;

pub struct Encoder {
    opus: OpusEncoder,
    /// The packet being made.
    room: Vec<u8>,
    /// Samples that wait for a whole packet.
    wait: Vec<i16>,
    /// Samples of one channel so far, and packets so far.
    given: u64,
    packets: u64,
}

fn failed(e: opus_pure::Error) -> io::Error {
    io::Error::other(format!("Opus: {e}"))
}

impl Encoder {
    pub fn new() -> io::Result<Self> {
        let mut opus = OpusEncoder::new(48_000, 2, Application::Audio).map_err(failed)?;
        opus.bitrate_bps = BITRATE;
        opus.complexity = 10;
        opus.rate_control = RateControl::Vbr;
        opus.lsb_depth = 16;
        assert_eq!(opus.lookahead() as u16, PRE_SKIP);
        Ok(Encoder {
            opus,
            room: vec![0; MAX_PACKET_BYTES],
            wait: Vec::new(),
            given: 0,
            packets: 0,
        })
    }

    /// How many samples of one channel were given, silence included.
    pub fn given(&self) -> u64 {
        self.given
    }

    /// Interleaved samples that play from sample `start`. A hole before them becomes silence; what
    /// overlaps the sound before is left out. `out` takes the packets.
    pub fn push(&mut self, start: u64, pcm: &[i16], out: &mut Out) -> io::Result<()> {
        while self.given < start {
            // In parts, so that a long hole needs little memory.
            let n = (start - self.given).min(48_000);
            self.wait.resize(self.wait.len() + n as usize * 2, 0);
            self.given += n;
            self.whole_packets(out)?;
        }
        let known = (self.given - start).min(pcm.len() as u64 / 2) as usize;
        let new = &pcm[known * 2..pcm.len() / 2 * 2];
        self.wait.extend_from_slice(new);
        self.given += new.len() as u64 / 2;
        self.whole_packets(out)
    }

    fn whole_packets(&mut self, out: &mut Out) -> io::Result<()> {
        let wait = std::mem::take(&mut self.wait);
        let (packets, rest) = wait.as_chunks::<PACKET>();
        for pcm in packets {
            let pcm = pcm.map(|s| s as f32 / 32768.0);
            let n = self
                .opus
                .encode(&pcm, PACKET / 2, &mut self.room)
                .map_err(failed)?;
            // The player takes the delay off this time and throws away as many samples.
            out(AudioPacket {
                data: self.room[..n].to_vec(),
                time_ns: self.packets * PACKET_NS,
                length_ns: PACKET_NS,
                discard_ns: 0,
            })?;
            self.packets += 1;
        }
        self.wait = rest.to_vec();
        Ok(())
    }

    /// Pushes the last sound out of the encoder with silence, and marks that silence to be cut.
    pub fn finish(&mut self, out: &mut Out) -> io::Result<()> {
        if self.given > 0 {
            let need = self.wait.len() + PRE_SKIP as usize * 2;
            let size = need.next_multiple_of(PACKET);
            self.wait.resize(size, 0);
            // The padding is shorter than a packet, so it is inside the last one.
            let last = self.packets + (size / PACKET) as u64 - 1;
            self.whole_packets(&mut |mut packet: AudioPacket| {
                if packet.time_ns == last * PACKET_NS {
                    packet.discard_ns = samples_ns((size - need) as u64 / 2);
                }
                out(packet)
            })?;
        }
        Ok(())
    }
}
