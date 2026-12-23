# rusty_vp9

A VP9 encoder for finished recordings, and a WebM file writer. Rust only.

- `vp9` (`rusty_vp9`): the encoder, profile 0 (8-bit 4:2:0). It looks ahead, codes groups of eight
  pictures with hidden references and compound prediction, and uses all processor cores. The stream
  does not depend on the number of threads or on the processor. The matching decoder is included, for
  the tests.
- `webm` (`rusty_webm`): `Movie` takes NV12 pictures with their times and 48 kHz stereo sound, and
  writes a `.webm` file with VP9 and Opus. The file has an index, so players can jump.

```rust
let mut movie = rusty_webm::Movie::new(file, 1920, 1080, 96, true)?;
movie.picture(&nv12, time_ns)?;
movie.sound(first_sample, &pcm)?;
movie.finish(end_ns)?;
```

The quality goes from 0 (best) to 255 (smallest). To stop from another thread, set the flag that
`Movie::stopper` returns.

The encoder is slower than real time on large pictures. It is not for live recording. `CodedMovie`
writes the same file from the VP9 pictures of another encoder, such as a live one.

## Limits

- Pictures up to 16384 pixels a side and 8192x8192 pixels in all. `rusty_webm` needs even sides.
- Memory: about 230 MB for 1920x1080 and 720 MB for 3840x2160.
- Pictures wait in memory for the sound. When they take more than 64 MB, sound that is more than a
  minute late becomes silence.

## Requirements

Rust 1.90 or later and an x86-64 processor. AVX2 is used when the processor has it. Without AVX2 the
encoder gives the same file, but about 24 times slower.

## Test

```
cargo test
cargo run --release --example movie -- IN.yuv 1920 1080 30 96 OUT.webm SOUND.raw
```

## Origin and license

BSD-3-Clause. The crate `vp9` started from the VP9 parts of
[nanocodec](https://github.com/cribbinsb/nanocodec) 0.14.0. The folder `vp9/src/offline` and the crate
`webm` are new. See [THIRD_PARTY.md](THIRD_PARTY.md) for all sources and their licenses.
