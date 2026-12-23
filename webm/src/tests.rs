//! Reads the written file back and checks what players rely on.

use crate::{CodedMovie, Movie};
use rusty_vp9::{Decoder, PlaneIndex};
use std::io::{Cursor, ErrorKind};
use std::sync::atomic::Ordering;

const MASTERS: [u32; 15] = [
    0x1A45DFA3, 0x18538067, 0x114D9B74, 0x4DBB, 0x1549A966, 0x1654AE6B, 0xAE, 0xE0, 0x55B0, 0xE1,
    0x1F43B675, 0xA0, 0x1C53BB6B, 0xBB, 0xB7,
];

/// An element: id, where it starts, where its value starts, and its value.
type Element<'a> = (u32, usize, usize, &'a [u8]);

fn walk<'a>(b: &'a [u8], base: usize, out: &mut Vec<Element<'a>>) {
    let mut at = 0;
    while at < b.len() {
        let start = at;
        let n = b[at].leading_zeros() as usize + 1;
        let id = num(&b[at..at + n]) as u32;
        at += n;
        let n = b[at].leading_zeros() as usize + 1;
        let len = num(&b[at..at + n]) as usize & ((1 << (7 * n)) - 1);
        at += n;
        let body = &b[at..at + len];
        out.push((id, base + start, base + at, body));
        if MASTERS.contains(&id) {
            walk(body, base + at, out);
        }
        at += len;
    }
}

fn num(b: &[u8]) -> u64 {
    b.iter().fold(0, |v, &x| v << 8 | x as u64)
}

fn new(sound: bool) -> Movie<Cursor<Vec<u8>>> {
    Movie::new(Cursor::new(Vec::new()), 48, 32, 120, sound).unwrap()
}

fn picture(i: u64) -> Vec<u8> {
    (0..48 * 48u64)
        .map(|p| (40 + (p * 7 + i * 5 + p / 48 * i) % 150) as u8)
        .collect()
}

/// 300 pictures at uneven times; the times, and the file.
fn made(pcm: &[i16], start: u64) -> (Vec<u64>, Vec<u8>) {
    let mut m = new(true);
    let mut times = vec![0];
    for i in 0..300 {
        let t = times[i as usize];
        m.picture(&picture(i), t).unwrap();
        times.push(t + 7_300_000 + (i * i % 5) * 11_000_000);
    }
    for (i, c) in pcm.chunks(998).enumerate() {
        m.sound(start + i as u64 * 499, c).unwrap();
    }
    let end = times.pop().unwrap();
    (times, m.finish(end).unwrap().into_inner())
}

fn tone(samples: usize) -> Vec<i16> {
    (0..samples)
        .flat_map(|i| [((i as f64 * 0.0576).sin() * 9000.0) as i16; 2])
        .collect()
}

#[test]
fn the_index_the_order_and_the_pictures_are_right() {
    let (times, f) = made(&tone(48_000 * 6), 0);
    let mut e = Vec::new();
    walk(&f, 0, &mut e);
    let segment = e.iter().find(|x| x.0 == 0x18538067).unwrap().2;
    // The SeekHead points at real elements.
    for w in e.windows(2).filter(|w| w[0].0 == 0x53AB) {
        let to = segment + num(w[1].3) as usize;
        assert!(e.iter().any(|x| x.1 == to && x.0 as u64 == num(w[0].3)));
    }
    // Each cue points at a cluster, and inside it at a key picture with that time.
    let mut cues = 0;
    for w in e.windows(5).filter(|w| w[0].0 == 0xB3) {
        let (time, to, inside) = (
            num(w[0].3),
            segment + num(w[3].3) as usize,
            num(w[4].3) as usize,
        );
        let c = e
            .iter()
            .position(|x| x.1 == to && x.0 == 0x1F43B675)
            .unwrap();
        let start = num(e[c + 1].3);
        let block = e.iter().find(|x| x.1 == e[c].2 + inside).unwrap();
        // (The last picture stands in a group, which names no other picture when it is a key.)
        let v = if block.0 == 0xA0 {
            e.iter().find(|x| x.1 == block.2).unwrap().3
        } else {
            block.3
        };
        assert!(
            v[0] == 0x81
                && if block.0 == 0xA0 {
                    !e.iter().any(|x| x.0 == 0xFB)
                } else {
                    v[3] == 0x80
                }
        );
        assert_eq!(
            start as i64 + i16::from_be_bytes([v[1], v[2]]) as i64,
            time as i64
        );
        cues += 1;
    }
    assert!(cues >= 3);
    // Times never go back over the whole file, and every picture is there at its own.
    let (mut start, mut last, mut shown) = (0, 0, Vec::new());
    let mut decoder = Decoder::new();
    for x in &e {
        match x.0 {
            0xE7 => start = num(x.3) as i64,
            0xA3 | 0xA1 => {
                let t = start + i16::from_be_bytes([x.3[1], x.3[2]]) as i64;
                assert!(t >= last);
                last = t;
                if x.3[0] == 0x81 {
                    assert!(decoder.decode_packet(&x.3[4..]).unwrap().is_some());
                    shown.push(t as u64);
                }
            }
            _ => {}
        }
    }
    let times: Vec<u64> = times.iter().map(|t| (t + 500_000) / 1_000_000).collect();
    assert_eq!(shown, times);
}

#[test]
fn the_sound_has_the_exact_length_and_place() {
    for (samples, start) in [
        (48_000 * 6 + 17, 0),
        (961, 0),
        (960 * 3 - 312, 0),
        (1, 0),
        (0, 0),
        (5000, 130_001),
    ] {
        let pcm = tone(samples);
        let (_, f) = made(&pcm, start);
        let mut e = Vec::new();
        walk(&f, 0, &mut e);
        let mut decoder = opus_pure::OpusDecoder::new(48_000, 2).unwrap();
        let mut part = vec![0.0; 5760 * 2];
        let mut got = Vec::new();
        for x in e
            .iter()
            .filter(|x| matches!(x.0, 0xA1 | 0xA3) && x.3[0] == 0x82)
        {
            let n = decoder.decode(&x.3[4..], 5760, &mut part).unwrap();
            got.extend(part[..n * 2].chunks(2).map(|s| s[0]));
        }
        let cut = e
            .iter()
            .find(|x| x.0 == 0x75A2)
            .map_or(0, |x| num(x.3) as usize);
        let end = got.len() - (cut * 48 + 500_000) / 1_000_000;
        if samples == 0 {
            assert_eq!(end, 0);
            continue;
        }
        let got = &got[312..end];
        assert_eq!(got.len(), start as usize + samples);
        if samples >= 5000 {
            let (before, after) = got.split_at(start as usize);
            assert!(
                before[..before.len().saturating_sub(500)]
                    .iter()
                    .all(|s| s.abs() < 0.001)
            );
            let error: f32 = after
                .iter()
                .zip(pcm.chunks(2))
                .map(|(a, b)| (a - b[0] as f32 / 32768.0).powi(2))
                .sum();
            assert!((error / samples as f32).sqrt() < 0.02, "{error}");
        }
    }
}

#[test]
fn it_stops_when_told() {
    let mut m = new(true);
    m.picture(&picture(0), 0).unwrap();
    m.stopper().store(true, Ordering::Relaxed);
    assert_eq!(
        m.picture(&picture(1), 1).unwrap_err().kind(),
        ErrorKind::Interrupted
    );
    assert_eq!(m.finish(2).unwrap_err().kind(), ErrorKind::Interrupted);
}

#[test]
fn wrong_input_is_refused() {
    let out = || Cursor::new(Vec::new());
    for (w, h) in [(0, 0), (47, 32), (48, 31), (16_386, 32)] {
        assert!(Movie::new(out(), w, h, 120, false).is_err());
    }
    assert!(new(false).finish(0).is_err());
    let mut m = new(false);
    assert!(m.picture(&picture(0)[1..], 0).is_err());
    assert!(m.picture(&[], 0).is_err());
    m.picture(&picture(0), 5).unwrap();
    assert!(m.picture(&picture(1), 4).is_err());
    assert!(m.sound(0, &[0, 0]).is_err());
    m.finish(5).unwrap();
}

#[test]
fn a_failed_file_stays_failed() {
    /// Fails once, at the third write.
    struct Flaky(Cursor<Vec<u8>>, usize);
    impl std::io::Write for Flaky {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.1 += 1;
            if self.1 == 3 {
                return Err(std::io::Error::other("full"));
            }
            self.0.write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl std::io::Seek for Flaky {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }
    let mut m = Movie::new(Flaky(Cursor::default(), 0), 48, 32, 120, false).unwrap();
    let results: Vec<bool> = (0..300)
        .map(|i| m.picture(&picture(i), i * 100_000_000).is_ok())
        .collect();
    let first = results.iter().position(|ok| !ok).expect("a write failed");
    assert!(results[first..].iter().all(|ok| !ok));
    assert!(m.finish(30_000_000_000).is_err());
}

#[test]
fn missing_sound_does_not_hold_the_pictures() {
    let mut m = new(true);
    m.sound(0, &tone(4800)).unwrap();
    let mut middle = 0;
    for i in 0..400 {
        m.picture(&picture(i), i * 1_000_000_000).unwrap();
        if i == 200 {
            middle = m.out.file.waiting();
        }
    }
    // It does not grow.
    assert!(m.out.file.waiting() < middle * 3 / 2);
    // The last pictures and their sound may still wait.
    let written = m.finish(400_000_000_000).unwrap().into_inner();
    let mut found = Vec::new();
    walk(&written, 0, &mut found);
    let sounds = found
        .iter()
        .filter(|e| matches!(e.0, 0xA3 | 0xA1) && e.3[0] == 0x82);
    assert!(sounds.count() > 330 * 50);
}

#[test]
fn pictures_at_one_time_take_the_next_steps() {
    let mut m = new(false);
    for i in 0..5 {
        m.picture(&picture(i), 40_000_000).unwrap();
    }
    m.picture(&picture(5), 43_000_000).unwrap();
    let file = m.finish(80_000_000).unwrap().into_inner();
    let mut found = Vec::new();
    walk(&file, 0, &mut found);
    let (mut cluster, mut times) = (0, Vec::new());
    for e in &found {
        match e.0 {
            0xE7 => cluster = num(e.3),
            0xA3 | 0xA1 => times.push(cluster + num(&e.3[1..3])),
            _ => {}
        }
    }
    assert_eq!(times, [40, 41, 42, 43, 44, 45]);
}

#[test]
fn a_stop_is_final() {
    let mut m = new(true);
    m.picture(&picture(0), 0).unwrap();
    let stop = m.stopper();
    stop.store(true, Ordering::Relaxed);
    assert!(m.sound(0, &tone(960)).is_err());
    stop.store(false, Ordering::Relaxed);
    assert!(m.picture(&picture(1), 40_000_000).is_err());
    assert!(m.finish(80_000_000).is_err());
}

#[test]
fn sound_that_comes_after_a_long_still_picture_is_kept() {
    let mut m = new(true);
    m.picture(&picture(0), 0).unwrap();
    m.picture(&picture(1), 90_000_000_000).unwrap();
    assert_eq!(m.out.sound.as_ref().unwrap().given(), 0);
    // A day more than the last one, and a bit: refused, but the file goes on.
    assert!(m.picture(&picture(2), 86_491_000_000_000).is_err());
    m.sound(0, &tone(90 * 48_000)).unwrap();
    m.finish(91_000_000_000).unwrap();
}

#[test]
fn pictures_that_are_coded_already_make_the_same_file() {
    let mut whole = new(true);
    let mut from_coded = CodedMovie::new(Cursor::new(Vec::new()), 48, 32, true).unwrap();
    let mut coder = new(false).pictures;
    let mut next = new(false).next;
    let mut packets = Vec::new();
    for i in 0..40 {
        whole.picture(&picture(i), i * 40_000_000).unwrap();
        let (y, uv) = (&picture(i)[..48 * 32], &picture(i)[48 * 32..]);
        for (index, step, first, from) in [
            (PlaneIndex::Y, 1, 0, y),
            (PlaneIndex::U, 2, 0, uv),
            (PlaneIndex::V, 2, 1, uv),
        ] {
            let mut plane = next.plane_mut(index).view_mut();
            let wide = plane.width();
            for (n, row) in from.chunks_exact(wide * step).enumerate() {
                for (to, v) in plane
                    .row_mut(n)
                    .iter_mut()
                    .zip(row[first..].iter().step_by(step))
                {
                    *to = *v;
                }
            }
        }
        packets.extend(coder.push(&next).unwrap());
    }
    packets.extend(coder.finish().unwrap());
    let pcm = tone(76_800);
    whole.sound(0, &pcm).unwrap();
    from_coded.sound(0, &pcm).unwrap();
    for (i, p) in packets.into_iter().enumerate() {
        from_coded
            .picture(p.data, i as u64 * 40_000_000, p.key)
            .unwrap();
    }
    let [a, b] = [
        whole.finish(1_600_000_000),
        from_coded.finish(1_600_000_000),
    ];
    assert!(a.unwrap().into_inner() == b.unwrap().into_inner());
}

#[test]
fn coded_pictures_begin_with_a_key_picture() {
    let mut m = CodedMovie::new(Cursor::new(Vec::new()), 48, 32, false).unwrap();
    assert!(m.picture(vec![1], 0, false).is_err());
}
