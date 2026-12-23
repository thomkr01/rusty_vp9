//! movie IN.yuv WIDTH HEIGHT FPS QUALITY OUT.webm [SOUND.raw] [REPEAT]: raw I420 and s16le 48 kHz stereo.
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (w, h, fps) = (n(2), n(3), n(4) as u64);
    let pcm: Vec<i16> = a
        .get(7)
        .filter(|p| *p != "-")
        .map(|p| {
            std::fs::read(p)
                .unwrap()
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect()
        })
        .unwrap_or_default();
    let file = std::io::BufWriter::new(std::fs::File::create(&a[6]).unwrap());
    let mut m = rusty_webm::Movie::new(file, w, h, n(5) as u8, !pcm.is_empty()).unwrap();
    let mut b = vec![0; w * h * 3 / 2];
    let (mut i, mut given) = (0u64, 0);
    for _ in 0..a.get(8).map_or(1, |r| r.parse().unwrap()) {
        let mut f = std::io::BufReader::new(std::fs::File::open(&a[1]).unwrap());
        while f.read_exact(&mut b).is_ok() {
            let (y, uv) = b.split_at(w * h);
            let (u, v) = uv.split_at(w * h / 4);
            let mut nv12 = y.to_vec();
            nv12.extend(u.iter().zip(v).flat_map(|(u, v)| [*u, *v]));
            m.picture(&nv12, i * 1_000_000_000 / fps).unwrap();
            i += 1;
            let to = ((i * 48_000 / fps) as usize * 2).min(pcm.len());
            if to > given {
                m.sound(given as u64 / 2, &pcm[given..to]).unwrap();
                given = to;
            }
        }
    }
    m.finish(i * 1_000_000_000 / fps).unwrap();
}
