//! The file from pictures that are coded already: the common part of every movie.

use crate::{failed, file, sound};
use rusty_vp9::offline;
use std::io::{self, Seek, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Samples: a minute. Pictures this far ahead of the sound do not wait for it any longer when
/// they take more than [`MOST_WAITING`] bytes.
const SOUND_BEHIND: u64 = 60 * 48_000;
const MOST_WAITING: usize = if cfg!(test) { 20_000 } else { 64 << 20 };
/// Seconds: a day. A longer hole in the pictures or the sound is a mistake of the caller.
const LONGEST_HOLE: u64 = 86_400;
/// Nanoseconds: ten years. Later times are a mistake of the caller.
const LATEST: u64 = 10 * 366 * 86_400 * 1_000_000_000;

/// Whether a picture can play at this time after one at `last`.
pub fn check_time(last: u64, time_ns: u64) -> io::Result<()> {
    if time_ns < last {
        return Err(file::bad("the picture times go back"));
    }
    if time_ns > LATEST || time_ns - last > LONGEST_HOLE * 1_000_000_000 {
        return Err(file::bad("the picture is too late"));
    }
    Ok(())
}

/// A file in the making from VP9 pictures of another encoder, such as a live one. The sound is
/// coded here. As in [`crate::Movie`], what is far ahead waits in memory for the other one.
pub struct CodedMovie<W: Write + Seek> {
    pub(crate) sound: Option<sound::Encoder>,
    pub(crate) file: file::Writer<W>,
    pub(crate) stop: Arc<AtomicBool>,
    /// A call failed, so the file is not whole.
    pub(crate) broken: bool,
    /// When the last picture plays, in nanoseconds.
    last: u64,
}

impl<W: Write + Seek> CodedMovie<W> {
    /// The pictures are 8-bit 4:2:0 in BT.709, 16 to 235.
    pub fn new(out: W, width: usize, height: usize, sound: bool) -> io::Result<Self> {
        Self::with(out, width, height, sound, Arc::default())
    }

    pub(crate) fn with(
        out: W,
        width: usize,
        height: usize,
        sound: bool,
        stop: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        Ok(CodedMovie {
            sound: sound.then(sound::Encoder::new).transpose()?,
            file: file::Writer::new(out, width, height, sound)?,
            stop,
            broken: false,
            last: 0,
        })
    }

    /// Starts a step: until `broken` is reset, every other step fails.
    pub(crate) fn begin(&mut self) -> io::Result<()> {
        let before = std::mem::replace(&mut self.broken, true);
        if self.stop.load(Ordering::Relaxed) {
            return Err(failed(offline::Error::Stopped));
        }
        if before {
            return Err(io::Error::other("the file failed before"));
        }
        Ok(())
    }

    /// The next picture and when it plays. The first one must be a key picture.
    ///
    /// Pictures wait in memory for the sound. When they take more than 64 MB, sound that is more than
    /// a minute behind becomes silence up to there.
    pub fn picture(&mut self, data: Vec<u8>, time_ns: u64, key: bool) -> io::Result<()> {
        check_time(self.last, time_ns)?;
        self.begin()?;
        self.last = time_ns;
        self.file.picture(data, time_ns, key)?;
        self.catch_up(time_ns)?;
        self.broken = false;
        Ok(())
    }

    /// Silence for sound that is too far behind the picture at this time.
    pub(crate) fn catch_up(&mut self, time_ns: u64) -> io::Result<()> {
        let least = (time_ns / 1_000_000 * 48).saturating_sub(SOUND_BEHIND);
        let behind = self.sound.as_ref().is_some_and(|s| s.given() < least);
        if behind && self.file.waiting() > MOST_WAITING {
            self.add_sound(least, &[])?;
        }
        Ok(())
    }

    /// Interleaved 48 kHz stereo samples that play from sample `start`; silence fills a hole.
    pub fn sound(&mut self, start: u64, pcm: &[i16]) -> io::Result<()> {
        let given = self
            .sound
            .as_ref()
            .ok_or(file::bad("this file has no sound track"))?
            .given();
        if start.saturating_sub(given) > LONGEST_HOLE * 48_000 {
            return Err(file::bad("the sound starts too late"));
        }
        self.begin()?;
        self.add_sound(start, pcm)?;
        self.broken = false;
        Ok(())
    }

    fn add_sound(&mut self, start: u64, pcm: &[i16]) -> io::Result<()> {
        let sound = self.sound.as_mut().expect("the caller checked");
        sound.push(start, pcm, &mut |packet| {
            if self.stop.load(Ordering::Relaxed) {
                return Err(failed(offline::Error::Stopped));
            }
            self.file.sound(packet)
        })
    }

    /// Writes what is left, the index and the length. `end_ns` is when the last picture ends.
    pub fn finish(mut self, end_ns: u64) -> io::Result<W> {
        self.begin()?;
        if let Some(sound) = &mut self.sound {
            sound.finish(&mut |packet| self.file.sound(packet))?;
        }
        self.file.finish(end_ns.min(LATEST))
    }
}
