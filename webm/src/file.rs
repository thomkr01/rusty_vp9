//! The WebM file: header, Info, Tracks, Clusters and Cues (RFC 9559 and the WebM guidelines).
//!
//! Each cluster is built in memory and written once with its size. Only the segment size, the
//! length and the places of the parts are filled in at the end.

use crate::ebml::*;
use crate::sound::PRE_SKIP;
use std::collections::VecDeque;
use std::io::{self, Seek, SeekFrom, Write};

const APP: &str = "Sharecrab";
const VIDEO: u8 = 1;
const AUDIO: u8 = 2;
/// What the player takes off every sound time (CodecDelay).
const DELAY_NS: u64 = samples_ns(PRE_SKIP as u64);
/// Opus needs up to 80 ms of sound before it is right again after a jump (RFC 7845, 4.6).
const SEEK_PRE_ROLL_NS: u64 = 80_000_000;
/// A cluster ends at the next key picture, or when it is this long or this large.
const CLUSTER_NS: u64 = 5_000_000_000;
const CLUSTER_BYTES: usize = 5 << 20;

pub fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

/// The time step of the file: 1 ms, as the WebM guidelines ask for.
const TICK_NS: u64 = 1_000_000;

/// One coded Opus packet.
pub struct AudioPacket {
    pub data: Vec<u8>,
    pub time_ns: u64,
    pub length_ns: u64,
    /// How much of the end of this packet is not sound (the last packet only).
    pub discard_ns: u64,
}

struct Picture {
    data: Vec<u8>,
    time_ns: u64,
    key: bool,
}

struct Cue {
    tick: u64,
    cluster: u64,
    inside: u64,
}

struct Cluster {
    /// Where the bytes after the Timestamp element are gathered.
    body: Vec<u8>,
    tick: u64,
    start_ns: u64,
    /// Opened early for sound that is still playing when this key picture shows.
    awaits_key: bool,
}

pub struct Writer<W: Write + Seek> {
    out: W,
    has_audio: bool,
    /// File offset of the first byte inside the segment. All places in the file count from here.
    segment: u64,
    seek_head: u64,
    duration: u64,
    info: u64,
    tracks: u64,
    pos: u64,
    pictures: VecDeque<Picture>,
    /// Bytes of memory in `pictures`.
    waiting: usize,
    sounds: VecDeque<AudioPacket>,
    cluster: Option<Cluster>,
    cues: Vec<Cue>,
    last_video_tick: u64,
    end_ns: u64,
    /// The time of the picture given last.
    last_in: Option<u64>,
}

fn seek_head(info: u64, tracks: u64, cues: u64) -> Vec<u8> {
    let mut o = Vec::new();
    master(&mut o, 0x114D9B74, |o| {
        for (what, at) in [
            (0x1549A966u32, info),
            (0x1654AE6B, tracks),
            (0x1C53BB6B, cues),
        ] {
            master(o, 0x4DBB, |o| {
                bytes(o, 0x53AB, &what.to_be_bytes());
                bytes(o, 0x53AC, &at.to_be_bytes()); // always 8 bytes, so that it can be filled in later
            });
        }
    });
    o
}

/// An empty element with the size of `n` bytes in all (at least 2, at most 128).
fn void(n: usize) -> Vec<u8> {
    let mut o = Vec::new();
    bytes(&mut o, 0xEC, &vec![0; n - 2]);
    o
}

fn track(o: &mut Vec<u8>, number: u8, kind: u64, codec: &str) {
    uint(o, 0xD7, number as u64); // TrackNumber
    uint(o, 0x73C5, number as u64); // TrackUID
    uint(o, 0x83, kind); // TrackType
    uint(o, 0x9C, 0); // FlagLacing
    text(o, 0x22B59C, "und"); // Language
    text(o, 0x86, codec); // CodecID
}

impl<W: Write + Seek> Writer<W> {
    pub fn new(mut out: W, width: usize, height: usize, sound: bool) -> io::Result<Self> {
        let mut h = Vec::new();
        master(&mut h, 0x1A45DFA3, |o| {
            uint(o, 0x4286, 1); // EBMLVersion
            uint(o, 0x42F7, 1); // EBMLReadVersion
            uint(o, 0x42F2, 4); // EBMLMaxIDLength
            uint(o, 0x42F3, 8); // EBMLMaxSizeLength
            text(o, 0x4282, "webm"); // DocType
            uint(o, 0x4287, 4); // DocTypeVersion
            uint(o, 0x4285, 2); // DocTypeReadVersion
        });
        id(&mut h, 0x18538067); // Segment
        h.extend_from_slice(&UNKNOWN);
        let segment = h.len() as u64;
        let head_at = h.len() as u64;
        h.extend(void(seek_head(0, 0, 0).len()));
        let info = h.len() as u64 - segment;
        master(&mut h, 0x1549A966, |o| {
            uint(o, 0x2AD7B1, TICK_NS); // TimestampScale
            text(o, 0x4D80, APP); // MuxingApp
            text(o, 0x5741, APP); // WritingApp
            o.extend(void(11)); // Duration: 2 bytes of id, 1 of size and 8 of value, filled in at the end
        });
        let duration = h.len() as u64 - 11;
        let tracks = h.len() as u64 - segment;
        master(&mut h, 0x1654AE6B, |o| {
            master(o, 0xAE, |o| {
                track(o, VIDEO, 1, "V_VP9");
                master(o, 0xE0, |o| {
                    uint(o, 0xB0, width as u64);
                    uint(o, 0xBA, height as u64);
                    // BT.709 (1 in ITU-T H.273), 16 to 235.
                    master(o, 0x55B0, |o| {
                        for what in [0x55B1, 0x55B9, 0x55BA, 0x55BB] {
                            uint(o, what, 1); // MatrixCoefficients, Range, TransferCharacteristics, Primaries
                        }
                    });
                });
            });
            if sound {
                master(o, 0xAE, |o| {
                    track(o, AUDIO, 2, "A_OPUS");
                    uint(o, 0x56AA, DELAY_NS); // CodecDelay
                    uint(o, 0x56BB, SEEK_PRE_ROLL_NS); // SeekPreRoll
                    bytes(o, 0x63A2, &opus_head()); // CodecPrivate
                    master(o, 0xE1, |o| {
                        float(o, 0xB5, 48_000.0); // SamplingFrequency
                        uint(o, 0x9F, 2); // Channels
                    });
                });
            }
        });
        out.write_all(&h)?;
        Ok(Writer {
            out,
            has_audio: sound,
            segment,
            seek_head: head_at,
            duration,
            info,
            tracks,
            pos: h.len() as u64,
            pictures: VecDeque::new(),
            waiting: 0,
            sounds: VecDeque::new(),
            cluster: None,
            cues: Vec::new(),
            last_video_tick: 0,
            end_ns: 0,
            last_in: None,
        })
    }

    pub fn picture(&mut self, data: Vec<u8>, time_ns: u64, key: bool) -> io::Result<()> {
        // Two pictures in one step of the file's time confuse players: the second waits for the next.
        let time_ns = match self.last_in {
            None if !key => return Err(bad("the first picture must be a key picture")),
            Some(t) => time_ns.max((Self::tick(t) + 1) * TICK_NS - TICK_NS / 2),
            None => time_ns,
        };
        self.last_in = Some(time_ns);
        self.waiting += data.len() + size_of::<Picture>();
        self.pictures.push_back(Picture { data, time_ns, key });
        self.drain(false)
    }

    /// Bytes of memory in pictures that wait for the sound.
    pub fn waiting(&self) -> usize {
        self.waiting
    }

    /// Packets must come in time order.
    pub fn sound(&mut self, p: AudioPacket) -> io::Result<()> {
        if !self.has_audio {
            return Err(bad("this file has no sound track"));
        }
        self.sounds.push_back(p);
        self.drain(false)
    }

    /// Writes what can no longer be overtaken by the other track. The last picture stays here,
    /// because its length is known only at the end.
    fn drain(&mut self, all: bool) -> io::Result<()> {
        loop {
            let video_first = match (self.pictures.front(), self.sounds.front()) {
                (Some(v), Some(a)) => v.time_ns <= a.time_ns,
                (Some(_), None) if all || !self.has_audio => true,
                (None, Some(_)) if all => false,
                _ => return Ok(()),
            };
            if video_first {
                if self.pictures.len() == 1 {
                    if !all {
                        return Ok(());
                    }
                    let p = self.pictures.pop_front().unwrap();
                    let end = self.end_ns.max(p.time_ns);
                    self.put_picture(p, Some(end))?;
                } else {
                    let p = self.pictures.pop_front().unwrap();
                    self.put_picture(p, None)?;
                }
            } else {
                let a = self.sounds.pop_front().unwrap();
                self.put_sound(a)?;
            }
        }
    }

    fn tick(ns: u64) -> u64 {
        (ns + TICK_NS / 2) / TICK_NS
    }

    /// Whether the open cluster can take a block at this time.
    fn fits(&self, ns: u64) -> bool {
        self.cluster.as_ref().is_some_and(|c| {
            ns.saturating_sub(c.start_ns) < CLUSTER_NS
                && c.body.len() < CLUSTER_BYTES
                && Self::tick(ns).saturating_sub(c.tick) <= i16::MAX as u64
        })
    }

    fn open(&mut self, ns: u64, awaits_key: bool) -> io::Result<()> {
        self.close()?;
        self.cluster = Some(Cluster {
            body: Vec::new(),
            tick: Self::tick(ns),
            start_ns: ns,
            awaits_key,
        });
        Ok(())
    }

    fn close(&mut self) -> io::Result<()> {
        let Some(c) = self.cluster.take() else {
            return Ok(());
        };
        let mut h = Vec::new();
        let mut time = Vec::new();
        uint(&mut time, 0xE7, c.tick);
        id(&mut h, 0x1F43B675);
        size(&mut h, (time.len() + c.body.len()) as u64);
        h.extend(time);
        self.out.write_all(&h)?;
        self.out.write_all(&c.body)?;
        self.pos += (h.len() + c.body.len()) as u64;
        Ok(())
    }

    fn put_picture(&mut self, p: Picture, end: Option<u64>) -> io::Result<()> {
        self.waiting -= p.data.len() + size_of::<Picture>();
        let early = self.cluster.as_ref().is_some_and(|c| c.awaits_key);
        if (p.key && !early) || !self.fits(p.time_ns) {
            self.open(p.time_ns, false)?;
        }
        let tick = Self::tick(p.time_ns);
        let (cluster, c) = (self.pos - self.segment, self.cluster.as_mut().unwrap());
        if p.key {
            c.awaits_key = false;
            // The place inside the cluster counts from after the cluster's own id and size, so the
            // Timestamp element comes first.
            let mut time = Vec::new();
            uint(&mut time, 0xE7, c.tick);
            self.cues.push(Cue {
                tick,
                cluster,
                inside: (time.len() + c.body.len()) as u64,
            });
        }
        let rel = (tick - c.tick) as i16;
        match end {
            None => simple_block(&mut c.body, VIDEO, rel, p.key, &p.data),
            Some(end) => {
                let length = (end - p.time_ns + TICK_NS / 2) / TICK_NS;
                let back = self.last_video_tick as i64 - tick as i64;
                master(&mut c.body, 0xA0, |o| {
                    block(o, 0xA1, VIDEO, rel, 0, &p.data);
                    if length > 0 {
                        uint(o, 0x9B, length); // BlockDuration
                    }
                    if !p.key {
                        int(o, 0xFB, back); // ReferenceBlock: what marks this as not a key picture
                    }
                });
            }
        }
        self.last_video_tick = tick;
        self.end_ns = self.end_ns.max(p.time_ns);
        Ok(())
    }

    fn put_sound(&mut self, a: AudioPacket) -> io::Result<()> {
        // Sound that is still playing when the next key picture shows goes into the cluster of that
        // picture, so that a jump to it finds its sound without reading the cluster before.
        let end = a.time_ns + a.length_ns;
        let before_key = self
            .pictures
            .front()
            .is_some_and(|v| v.key && v.time_ns > a.time_ns && v.time_ns < end);
        if before_key && self.cluster.as_ref().is_some_and(|c| !c.awaits_key) {
            self.open(a.time_ns, true)?;
        } else if !self.fits(a.time_ns) {
            self.open(a.time_ns, before_key)?;
        }
        let tick = Self::tick(a.time_ns);
        let c = self.cluster.as_mut().unwrap();
        let rel = (tick - c.tick) as i16;
        if a.discard_ns == 0 {
            simple_block(&mut c.body, AUDIO, rel, true, &a.data);
        } else {
            master(&mut c.body, 0xA0, |o| {
                block(o, 0xA1, AUDIO, rel, 0, &a.data);
                int(o, 0x75A2, a.discard_ns as i64); // DiscardPadding, always in nanoseconds
            });
        }
        self.end_ns = self
            .end_ns
            .max((end - a.discard_ns).saturating_sub(DELAY_NS));
        Ok(())
    }

    /// `end_ns` is when the last picture ends. The length of the file is that, or the end of the
    /// sound when the sound is longer.
    pub fn finish(mut self, end_ns: u64) -> io::Result<W> {
        if self.last_in.is_none() {
            return Err(bad("no picture was given"));
        }
        let written = std::mem::replace(&mut self.end_ns, end_ns);
        self.drain(true)?;
        self.end_ns = self.end_ns.max(written);
        self.close()?;
        let cues = self.pos - self.segment;
        let mut o = Vec::new();
        master(&mut o, 0x1C53BB6B, |o| {
            for c in &self.cues {
                master(o, 0xBB, |o| {
                    uint(o, 0xB3, c.tick); // CueTime
                    master(o, 0xB7, |o| {
                        uint(o, 0xF7, VIDEO as u64); // CueTrack
                        uint(o, 0xF1, c.cluster); // CueClusterPosition
                        uint(o, 0xF0, c.inside); // CueRelativePosition
                    });
                });
            }
        });
        self.out.write_all(&o)?;
        self.pos += o.len() as u64;

        let mut length = Vec::new();
        float(&mut length, 0x4489, self.end_ns as f64 / TICK_NS as f64);
        let base = self.out.stream_position()? - self.pos;
        for (at, what) in [
            (self.segment - 8, size8(self.pos - self.segment).to_vec()),
            (self.seek_head, seek_head(self.info, self.tracks, cues)),
            (self.duration, length),
        ] {
            self.out.seek(SeekFrom::Start(base + at))?;
            self.out.write_all(&what)?;
        }
        self.out.seek(SeekFrom::Start(base + self.pos))?;
        self.out.flush()?;
        Ok(self.out)
    }
}

fn block(o: &mut Vec<u8>, i: u32, track: u8, rel: i16, flags: u8, data: &[u8]) {
    id(o, i);
    size(o, data.len() as u64 + 4);
    o.push(0x80 | track);
    o.extend_from_slice(&rel.to_be_bytes());
    o.push(flags);
    o.extend_from_slice(data);
}

fn simple_block(o: &mut Vec<u8>, track: u8, rel: i16, key: bool, data: &[u8]) {
    block(o, 0xA3, track, rel, if key { 0x80 } else { 0 }, data);
}

/// Samples at 48 kHz as nanoseconds, to the nearest one.
pub const fn samples_ns(n: u64) -> u64 {
    ((n as u128 * 1_000_000_000 + 24_000) / 48_000) as u64
}

/// The identification header of RFC 7845, 5.1, for 48 kHz stereo.
fn opus_head() -> Vec<u8> {
    let mut o = b"OpusHead\x01\x02".to_vec();
    o.extend_from_slice(&PRE_SKIP.to_le_bytes());
    o.extend_from_slice(&48_000u32.to_le_bytes());
    o.extend_from_slice(&[0, 0, 0]); // no gain, channel mapping family 0
    o
}
