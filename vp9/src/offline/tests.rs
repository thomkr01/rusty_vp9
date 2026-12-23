//! The encoder's pictures must be the decoder's, to the bit.

use crate::common::{ColourInfo, Picture, PlaneIndex};

use super::{Encoder, Error, Packet, Settings};
use crate::Decoder;
use crate::dsp::{Dsp, Isa};

fn settings(width: usize, height: usize) -> Settings {
    Settings {
        width,
        height,
        qindex: 120,
        key_interval: 128,
        threads: 3,
        colour: ColourInfo::default(),
    }
}

/// Picture `index` of a made-up recording: a moving texture, still "text",
/// a page that scrolls, noise, and another scene from picture 13.
fn picture(width: usize, height: usize, index: usize) -> Picture {
    let mut picture = Picture::new(width.next_multiple_of(2), height.next_multiple_of(2), 0)
        .expect("a valid size");
    let hash = |a: usize, b: usize| {
        let value = (a * 7919 + b * 104_729 + 12_345).wrapping_mul(2_654_435_761);
        (value >> 13 & 255) as u8
    };
    let scene = index / 13 * 50;
    for plane in PlaneIndex::ALL {
        let mut view = picture.plane_mut(plane).view_mut();
        let (w, h) = (view.width(), view.height());
        for y in 0..h {
            for (x, sample) in view.row_mut(y).iter_mut().enumerate() {
                *sample = if plane != PlaneIndex::Y {
                    (100 + scene + (x + index) / 9 % 40) as u8
                } else if x * 3 < w {
                    let wave = ((x + 2 * index) as f32 / 7.0).sin() + (y as f32 / 5.0).cos();
                    (90.0 + scene as f32 + 25.0 * wave) as u8 + hash(x + index, y) % 5
                } else if x * 3 < 2 * w {
                    let y = y + index * 11 + scene;
                    if hash(x / 2, y / 2) > 190 { 20 } else { 235 }
                } else if hash(x / 3, y / 3 + scene) > 200 {
                    230
                } else {
                    30
                };
            }
        }
    }
    picture
}

fn encode(settings: Settings, count: usize) -> (Vec<Packet>, Encoder) {
    let Settings { width, height, .. } = settings;
    let mut encoder = Encoder::new(settings).expect("a valid size");
    let mut packets = Vec::new();
    for index in 0..count {
        let picture = picture(width, height, index);
        packets.extend(encoder.push(&picture).expect("it matches"));
    }
    packets.extend(encoder.finish().expect("not stopped"));
    (packets, encoder)
}

/// Encode, decode and compare; returns the packets.
fn check(settings: Settings, count: usize) -> Vec<Packet> {
    let Settings { width, height, .. } = settings;
    let (packets, encoder) = encode(settings, count);
    assert_eq!(packets.len(), count, "{width}x{height}");
    let mut decoder = Decoder::new();
    for (index, packet) in packets.iter().enumerate() {
        assert_eq!(packet.index, index as u64);
        let shown = decoder
            .decode_packet(&packet.data)
            .unwrap_or_else(|e| panic!("{width}x{height} picture {index}: {e}"))
            .expect("every packet shows a picture");
        assert_eq!((shown.width, shown.height), (width, height));
        let coded = encoder
            .coded
            .iter()
            .find(|(i, _)| *i == packet.index)
            .map(|(_, picture)| picture)
            .expect("every picture was coded");
        for plane in PlaneIndex::ALL {
            let shift = usize::from(plane != PlaneIndex::Y);
            let (w, h) = ((width + shift) >> shift, (height + shift) >> shift);
            let (a, b) = (shown.picture.plane(plane).view(), coded.plane(plane).view());
            for y in 0..h {
                assert!(
                    a.row(y)[..w] == b.row(y)[..w],
                    "{width}x{height} picture {index} {plane:?} row {y}"
                );
            }
        }
    }
    packets
}

#[test]
fn a_decoder_shows_what_was_coded() {
    let packets = check(settings(208, 144), 30);
    let keys: Vec<u64> = packets.iter().filter(|p| p.key).map(|p| p.index).collect();
    assert_eq!(keys[0], 0);
    // Hidden frames ride along.
    assert!(packets.iter().any(|p| p.data.len() == 1));
}

#[test]
fn every_size_works() {
    for (width, height) in [
        (1, 1),
        (2, 2),
        (7, 9),
        (16, 16),
        (33, 65),
        (64, 64),
        (65, 63),
        (129, 71),
        (200, 8),
        (8, 200),
    ] {
        check(settings(width, height), 11);
    }
}

#[test]
fn wide_pictures_take_tiles() {
    check(settings(4160, 72), 4);
    check(settings(8322, 34), 3);
}

#[test]
fn every_count_works() {
    for count in 1..=20 {
        check(settings(66, 40), count);
    }
    check(
        Settings {
            key_interval: 5,
            ..settings(66, 40)
        },
        23,
    );
    check(
        Settings {
            key_interval: 0,
            ..settings(66, 40)
        },
        3,
    );
}

#[test]
fn every_quality_works() {
    let mut sizes = Vec::new();
    for qindex in [0, 1, 30, 80, 160, 210, 255] {
        let settings = Settings {
            qindex,
            ..settings(130, 98)
        };
        let packets = check(settings, 10);
        sizes.push(packets.iter().map(|p| p.data.len()).sum::<usize>());
    }
    assert!(sizes.is_sorted_by(|a, b| a >= b), "{sizes:?}");
}

#[test]
fn threads_change_nothing() {
    let coded = |threads| {
        let settings = Settings {
            threads,
            ..settings(300, 260)
        };
        let (packets, _) = encode(settings, 10);
        packets.into_iter().map(|p| p.data).collect::<Vec<_>>()
    };
    let one = coded(1);
    assert!(one == coded(4));
    assert!(one == coded(0));
}

/// The portable kernels give the stream of the AVX2 ones.
#[test]
fn both_instruction_sets_give_one_stream() {
    let coded = |isa| {
        let mut stream = Vec::new();
        for (width, height, qindex) in [(130, 98, 40), (75, 64, 150)] {
            let settings = Settings {
                qindex,
                ..settings(width, height)
            };
            let mut encoder = Encoder::new(settings).expect("a valid size");
            encoder.dsp = Dsp::with_isa(isa);
            for index in 0..18 {
                let picture = picture(width, height, index);
                stream.extend(encoder.push(&picture).expect("it matches"));
            }
            stream.extend(encoder.finish().expect("not stopped"));
        }
        stream.into_iter().map(|p| p.data).collect::<Vec<_>>()
    };
    assert!(coded(Isa::best()) == coded(Isa::Scalar));
}

#[test]
fn it_goes_on_after_finish() {
    let settings = settings(66, 40);
    let mut encoder = Encoder::new(settings).expect("a valid size");
    assert!(encoder.finish().expect("not stopped").is_empty());
    let mut decoder = Decoder::new();
    let mut shown = 0;
    for part in 0..3 {
        let mut packets = Vec::new();
        for index in 0..4 {
            let picture = picture(66, 40, part * 4 + index);
            packets.extend(encoder.push(&picture).expect("it matches"));
        }
        packets.extend(encoder.finish().expect("not stopped"));
        for packet in packets {
            assert_eq!(packet.index, shown);
            assert!(
                decoder
                    .decode_packet(&packet.data)
                    .expect("valid")
                    .is_some()
            );
            shown += 1;
        }
    }
    assert_eq!(shown, 12);
}

#[test]
fn it_stops_when_told() {
    let mut encoder = Encoder::new(settings(66, 40)).expect("a valid size");
    let stop = encoder.stopper();
    for index in 0..12 {
        encoder.push(&picture(66, 40, index)).expect("it matches");
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(encoder.finish().err(), Some(Error::Stopped));
    let next = encoder.push(&picture(66, 40, 12));
    assert_eq!(next.err(), Some(Error::Stopped));
}

#[test]
fn wrong_input_is_refused() {
    for (width, height) in [(0, 10), (10, 0), (16_385, 10), (10, 16_385)] {
        assert_eq!(
            Encoder::new(settings(width, height)).err(),
            Some(Error::Size)
        );
    }
    let mut encoder = Encoder::new(settings(66, 40)).expect("a valid size");
    let other = encoder.push(&picture(64, 40, 0));
    assert_eq!(other.err(), Some(Error::Picture));
}

#[test]
fn the_powers_are_right() {
    for i in 1..2000 {
        let x = i as f32 * 0.037;
        assert!((super::log2(x) - x.log2()).abs() < 1e-6, "{x}");
        let small = x / 10.0 - 4.0;
        assert!(
            (super::exp2(small) / small.exp2() - 1.0).abs() < 1e-6,
            "{small}"
        );
    }
}

#[test]
fn a_stop_inside_a_frame_is_final() {
    let settings = settings(1000, 800);
    for wait in [0, 3, 10, 30] {
        let mut encoder = Encoder::new(settings).expect("a valid size");
        let stop = encoder.stopper();
        let told = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(wait));
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            stop
        });
        let mut end = Ok(());
        for index in 0..1000 {
            end = encoder.push(&picture(1000, 800, index)).map(|_| ());
            if end.is_err() {
                break;
            }
        }
        assert_eq!(end, Err(Error::Stopped));
        let stop = told.join().expect("it only sets the flag");
        stop.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(encoder.finish().map(|_| ()), Err(Error::Stopped));
    }
}
