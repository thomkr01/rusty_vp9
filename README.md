# rusty_vp9

A VP9 encoder for finished recordings. Rust only.

- `vp9` (`rusty_vp9`): the encoder, profile 0 (8-bit 4:2:0). It looks ahead, codes groups of eight
  pictures with hidden references and compound prediction, and uses all processor cores. The stream
  does not depend on the number of threads or on the processor. The matching decoder is included, for
  the tests.

The quality goes from 0 (best) to 255 (smallest). To stop from another thread, set the flag that
`Encoder::stopper` returns.

The encoder is slower than real time on large pictures. It is not for live recording.

## Limits

- Pictures up to 16384 pixels a side and 8192x8192 pixels in all.
- Memory: about 230 MB for 1920x1080 and 720 MB for 3840x2160.

## Requirements

Rust 1.90 or later and an x86-64 processor. AVX2 is used when the processor has it. Without AVX2 the
encoder gives the same file, but about 24 times slower.

## Test

```
cargo test
cargo run --release --example offline -- IN.yuv 1920 1080 30 96 OUT.ivf
```

## Origin and license

BSD-3-Clause. The crate `vp9` started from the VP9 parts of
[nanocodec](https://github.com/cribbinsb/nanocodec) 0.14.0. The folder `vp9/src/offline` is new. See [THIRD_PARTY.md](THIRD_PARTY.md) for all sources and their licenses.
