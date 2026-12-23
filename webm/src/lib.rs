//! Makes a `.webm` file (VP9 and Opus) from pictures and sound. Rust only.

mod coded;
mod ebml;
mod file;
mod sound;
#[cfg(test)]
mod tests;

pub use coded::CodedMovie;
use coded::check_time;
use rusty_vp9::offline::{self, Packet};
use rusty_vp9::{ColourDescription, ColourInfo, Picture, PlaneIndex};
use std::collections::VecDeque;
use std::io::{self, Seek, Write};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Pictures from one key picture to the next, at most: how far a jump in the file must decode.
const KEY_INTERVAL: usize = 128;

/// A file in the making. Give pictures and sound roughly in step: what is far ahead waits in
/// memory, coded, until the other one catches up.
pub struct Movie<W: Write + Seek> {
    pictures: offline::Encoder,
    out: CodedMovie<W>,
    /// When the pictures play that are not coded yet, in nanoseconds.
    times: VecDeque<u64>,
    next: Picture,
}

fn failed(e: offline::Error) -> io::Error {
    let kind = if e == offline::Error::Stopped {
        io::ErrorKind::Interrupted
    } else {
        io::ErrorKind::InvalidInput
    };
    io::Error::new(kind, e)
}

impl<W: Write + Seek> Movie<W> {
    /// `quality` is the VP9 quantiser, 1 (best) to 255. Both sides must be even.
    pub fn new(out: W, width: usize, height: usize, quality: u8, sound: bool) -> io::Result<Self> {
        if width % 2 + height % 2 > 0 {
            return Err(file::bad("the picture's sides must be even"));
        }
        let pictures = offline::Encoder::new(offline::Settings {
            width,
            height,
            qindex: quality,
            key_interval: KEY_INTERVAL,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            colour: ColourInfo {
                description: Some(ColourDescription::BT709),
                full_range: false,
            },
        })
        .map_err(failed)?;
        Ok(Movie {
            out: CodedMovie::with(out, width, height, sound, pictures.stopper())?,
            pictures,
            times: VecDeque::new(),
            next: Picture::new(width, height, 0).map_err(io::Error::other)?,
        })
    }

    /// Set it from any thread to give up: the call that runs or the next one then fails,
    /// with [`io::ErrorKind::Interrupted`].
    pub fn stopper(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.out.stop)
    }

    /// The next picture (NV12, BT.709, 16 to 235, no padding) and when it plays.
    ///
    /// Pictures wait in memory for the sound. When they take more than 64 MB, sound that is more than
    /// a minute behind becomes silence up to there.
    pub fn picture(&mut self, nv12: &[u8], time_ns: u64) -> io::Result<()> {
        let (y, uv) = nv12
            .split_at_checked(self.next.width() * self.next.height())
            .ok_or(file::bad("the picture is too small"))?;
        if uv.len() != y.len() / 2 {
            return Err(file::bad("the picture has another size"));
        }
        check_time(self.times.back().copied().unwrap_or(0), time_ns)?;
        self.out.begin()?;
        self.add_picture(y, uv, time_ns)?;
        self.out.broken = false;
        Ok(())
    }

    fn add_picture(&mut self, y: &[u8], uv: &[u8], time_ns: u64) -> io::Result<()> {
        let mut plane = self.next.plane_mut(PlaneIndex::Y).view_mut();
        for (n, row) in y.chunks_exact(plane.width()).enumerate() {
            plane.row_mut(n).copy_from_slice(row);
        }
        for (at, index) in [PlaneIndex::U, PlaneIndex::V].into_iter().enumerate() {
            let mut plane = self.next.plane_mut(index).view_mut();
            for (n, row) in uv.chunks_exact(plane.width() * 2).enumerate() {
                for (to, pair) in plane.row_mut(n).iter_mut().zip(row.as_chunks::<2>().0) {
                    *to = pair[at];
                }
            }
        }
        self.times.push_back(time_ns);
        let coded = self.pictures.push(&self.next).map_err(failed)?;
        self.write(coded)?;
        self.out.catch_up(time_ns)
    }

    fn write(&mut self, coded: Vec<Packet>) -> io::Result<()> {
        for packet in coded {
            let time = self.times.pop_front().expect("one packet for each picture");
            self.out.file.picture(packet.data, time, packet.key)?;
        }
        Ok(())
    }

    /// Interleaved 48 kHz stereo samples that play from sample `start`; silence fills a hole.
    pub fn sound(&mut self, start: u64, pcm: &[i16]) -> io::Result<()> {
        self.out.sound(start, pcm)
    }

    /// Writes what is left, the index and the length. `end_ns` is when the last picture ends.
    pub fn finish(mut self, end_ns: u64) -> io::Result<W> {
        self.out.begin()?;
        let coded = self.pictures.finish().map_err(failed)?;
        self.write(coded)?;
        self.out.broken = false;
        self.out.finish(end_ns)
    }
}
