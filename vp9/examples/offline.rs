//! Encode raw 4:2:0 frames with the offline encoder:
//! `offline IN.yuv WIDTH HEIGHT FPS QINDEX OUT.ivf [THREADS]`.
#![allow(missing_docs)]

use std::io::{Read, Write};

use rusty_vp9::offline::{Encoder, Packet, Settings};
use rusty_vp9::{ColourDescription, ColourInfo, Picture, PlaneIndex};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let number = |i: usize| args[i].parse::<usize>().expect("a number");
    let (width, height, fps) = (number(2), number(3), number(4));
    let threads = args.get(7).map_or_else(
        || std::thread::available_parallelism().map_or(1, usize::from),
        |t| t.parse().expect("a number"),
    );
    let settings = Settings {
        width,
        height,
        qindex: number(5) as u8,
        key_interval: 128,
        threads,
        colour: ColourInfo {
            description: Some(ColourDescription::BT709),
            full_range: false,
        },
    };
    let mut encoder = Encoder::new(settings).expect("a supported size");
    let mut input = std::io::BufReader::new(std::fs::File::open(&args[1]).expect("the input"));
    let mut packets: Vec<Packet> = Vec::new();
    let chroma = (width.div_ceil(2), height.div_ceil(2));
    let mut frame = vec![0; width * height + 2 * chroma.0 * chroma.1];
    while input.read_exact(&mut frame).is_ok() {
        let mut picture = Picture::new(chroma.0 * 2, chroma.1 * 2, 0).expect("a supported size");
        let mut rest = &frame[..];
        for index in PlaneIndex::ALL {
            let (w, h) = if index == PlaneIndex::Y {
                (width, height)
            } else {
                chroma
            };
            let mut view = picture.plane_mut(index).view_mut();
            for y in 0..h {
                let (row, later) = rest.split_at(w);
                view.row_mut(y)[..w].copy_from_slice(row);
                if let Some(edge) = view.row_mut(y).get_mut(w) {
                    *edge = row[w - 1];
                }
                rest = later;
            }
            if h < view.height() {
                let last = view.row_mut(h - 1).to_vec();
                view.row_mut(h).copy_from_slice(&last);
            }
        }
        packets.extend(encoder.push(&picture).expect("the size matches"));
    }
    packets.extend(encoder.finish().expect("not stopped"));
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[6]).expect("the output"));
    let mut head = Vec::from(*b"DKIF\0\0\x20\0VP90");
    head.extend((width as u16).to_le_bytes());
    head.extend((height as u16).to_le_bytes());
    head.extend((fps as u32).to_le_bytes());
    head.extend(1u32.to_le_bytes());
    head.extend((packets.len() as u32).to_le_bytes());
    head.extend(0u32.to_le_bytes());
    out.write_all(&head).expect("written");
    for packet in &packets {
        out.write_all(&(packet.data.len() as u32).to_le_bytes())
            .expect("written");
        out.write_all(&packet.index.to_le_bytes()).expect("written");
        out.write_all(&packet.data).expect("written");
    }
}
