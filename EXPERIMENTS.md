# MonoKernel-MIDI Experiments

This report records the architecture sizing, dataset splits, NVIDIA L4 two-stage quantization-aware training results, musicality metrics, and Apple AUv3 / Metal verification for `MonoKernel-MIDI`. Raw JSON outputs are stored in [samples/training_results.json](samples/training_results.json) and [samples/samples_manifest.json](samples/samples_manifest.json).

## 1. Architecture and packed footprint

File sizes come from checkpoint bytes or layout calculations. The KV cache sizes are analytical.

Symbolic MIDI needs a small vocabulary compared with natural-language subwords. Using an exact `V = 512` REMI vocabulary (`16` special/mode/meter tokens, `32` bar positions, `88` piano pitches, `61` GM drum pitches, `8` velocity bins, `16` duration bins, `32` tempo bins, `145` chord markers, `24` keys, `24` style tags, `16` micro-timing shifts, and `50` structural tokens) cuts the embedding and output head by `32x` relative to an English `V = 16,384` model.

Model configuration (`MonoKernelMidiConfig`):
- Layers: `6` (`d_model = 256`, `n_heads = 4`, `n_kv_heads = 2` GQA, `head_dim = 64`, `d_ff = 1024` SwiGLU, RoPE `theta = 10000`, BitNet SubLN before `o_proj` and `down_proj`, `max_seq_len = 512`, untied embeddings)
- Body quantization: BitNet b1.58 per-row absmean ternary weights `{-1, 0, +1}` with FP16 row scales + per-token absmax INT8 activations
- Embedding and LM head quantization: symmetric 4-bit `[-7, +7]` with group size `128` and FP16 group scales
- Parameters: `6,171,392` total (`5,898,240` ternary body linears, `10,496` FP16 RMSNorm/SubLN weights, `262,144` 4-bit embedding + LM head weights)
- Learned ternary sparsity after Stage 2 QAT: `32.20%` exact zeros across body weights

| Variant | Header | Body weights + scales + norms | Vocab emb + head (4-bit) | Total packed weights | Compression vs FP16 | + FP16 KV cache (`T=512`) | Body / vocab weight split |
|---|---:|---:|---:|---:|---:|---:|---|
| FP16 baseline | - | 11.270 MiB | 0.500 MiB | 11.771 MiB (`12,342,784 B`) | 1.00x | 13.271 MiB | 95.8% / 4.2% |
| `.mkmd` 5-per-byte (`pack_code=1`) | 60 B | 1,238,546 B | 135,168 B | 1.310 MiB (`1,373,774 B`) | 8.98x | 2.810 MiB | 90.16% / 9.84% |
| `.mkmd` 2-bit Metal SIMD (`pack_code=2`) | 60 B | 1,533,440 B | 135,168 B | 1.591 MiB (`1,668,668 B`) | 7.40x | 3.091 MiB | 91.90% / 8.10% |
| Reference English `V=16,384` (5-per-byte) | 60 B | 1,238,546 B | 4,325,376 B | 5.306 MiB (`5,563,982 B`) | - | 6.806 MiB | 22.26% / 77.74% |

Both exported checkpoints ([samples/monokernel_midi_158bit.mkmd](samples/monokernel_midi_158bit.mkmd) and [samples/monokernel_midi_2bit.mkmd](samples/monokernel_midi_2bit.mkmd)) match `compute_footprint()` to the exact byte.

## 2. Datasets and published splits

Training used the official MIDI-only archives and published train/validation/test CSV splits from Google Magenta:

1. Groove MIDI Dataset v1.0.0 (`CC-BY-4.0`, `groove-v1.0.0-midionly.zip`, SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`): `1,150` drum performances (`897` train, `124` validation, `129` test).
2. MAESTRO v3.0.0 MIDI-only (`CC-BY-NC-SA-4.0`, `maestro-v3.0.0-midi.zip`, SHA-256 `70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c`): `520` concert piano performances (`360` train augmented with `{-3, 0, +3}` semitone transpositions, `80` validation, `80` test), tokenized with sustain-pedal extension.

| Split | Source files | Bar-aligned `T=512` windows | Non-pad REMI tokens |
|---|---:|---:|---:|
| `groove_train` | 897 | 12,913 | 6,354,716 |
| `groove_validation` | 124 | 452 | 190,660 |
| `groove_test` | 129 | 445 | 189,518 |
| `maestro_train` | 360 (`x3` shifts) | 81,372 | 41,493,956 |
| `maestro_validation` | 80 | 2,377 | 1,198,748 |
| `maestro_test` | 80 | 2,837 | 1,433,067 |

Round-trip unit tests (`tests/test_tokenizer.py`) confirm `100%` token idempotency after first grid quantization (`tok.encode(tok.decode(tok.encode(piece))) == tok.encode(piece)`) and exact note reconstruction on grid-aligned piano and drum MIDI.

## 3. Two-stage training on Colab NVIDIA L4

Training ran on a single NVIDIA L4 GPU (`torch 2.14.1+cu130`, `amp_dtype=float16`, `batch_size=32`, mixed domain sampling `p_groove=0.35`, `dropout=0.08`, `seed=42`):

- Stage 1 (FP16 pretraining): `1,800` steps (`28,953,611` non-pad tokens), cosine learning rate `8.0e-4 -> 4.0e-5` (`180` warmup steps), `weight_decay=0.05`. Completed in `279.2 s` (`103.7k tok/s`). Balanced validation perplexity dropped from `5.43` (step 300) to `4.12` (step 1,800).
- Stage 2 (1.58-bit STE QAT + 4-bit head QAT): `1,800` steps (`28,958,889` non-pad tokens) initialized from the best Stage 1 checkpoint, `216`-step linear quantization ramp (`qat_alpha: 0 -> 1`), cosine learning rate `5.0e-4 -> 2.0e-5` (`150` warmup steps), `weight_decay=0.025`. Completed in `385.6 s` (`75.1k tok/s`). All validation checkpoints were evaluated at full `qat_alpha = 1.0`; balanced validation perplexity dropped from `4.36` (step 300) to `3.98` (step 1,800).

### Measured validation trajectory on Colab NVIDIA L4

| Stage | Step | `qat_alpha` | Train loss | Groove val NLL (PPL) | MAESTRO val NLL (PPL) | Balanced val PPL | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 FP16 | 300 | 0.00 | 2.695 | 1.184 (3.27) | 2.199 (9.02) | 5.43 | 101.4k tok/s |
| Stage 1 FP16 | 900 | 0.00 | 1.537 | 0.985 (2.68) | 2.013 (7.48) | 4.48 | 103.4k tok/s |
| Stage 1 FP16 | 1800 | 0.00 | 1.392 | 0.906 (2.47) | 1.926 (6.86) | 4.12 | 103.7k tok/s |
| Stage 2 QAT 1.58b | 300 | 1.00 | 1.432 | 0.969 (2.63) | 1.974 (7.20) | 4.36 | 66.9k tok/s |
| Stage 2 QAT 1.58b | 900 | 1.00 | 1.393 | 0.912 (2.49) | 1.923 (6.84) | 4.13 | 73.4k tok/s |
| Stage 2 QAT 1.58b | 1800 | 1.00 | 1.322 | 0.884 (2.42) | 1.877 (6.53) | 3.98 | 75.1k tok/s |

### Measured held-out test results on Colab NVIDIA L4

Evaluated across all `445` Groove test windows (`189,073` predicted tokens) and `2,837` MAESTRO test windows (`1,430,230` predicted tokens). The dataset table counts all non-padding tokens. Prediction skips the first token in each window.

| Model / checkpoint | Weight size | Groove test NLL | Groove PPL | Groove top-1 / top-5 | MAESTRO test NLL | MAESTRO PPL | MAESTRO top-1 / top-5 | Balanced test PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 FP16 best | 11.771 MiB | 0.8730 | 2.394 | 68.26% / 96.60% | 1.7053 | 5.503 | 46.52% / 83.87% | 3.630 |
| Zero-shot 1.58b + 4b PTQ | 1.310 MiB | 1.2332 | 3.432 | 58.03% / 91.56% | 2.1119 | 8.264 | 36.48% / 75.37% | 5.326 |
| Stage 2 1.58b + 4b STE QAT | 1.310 MiB | 0.8523 | 2.345 | 69.49% / 96.87% | 1.6470 | 5.192 | 48.10% / 85.02% | 3.489 |
| Reloaded `monokernel_midi_158bit.mkmd` | 1.310 MiB | 0.8525 | 2.346 | 69.49% / 96.89% | 1.6472 | 5.192 | 48.09% / 85.01% | 3.490 |

Zero-shot PTQ degraded balanced test perplexity from `3.630` to `5.326`. Stage 2 QAT recovered that gap and outperformed Stage 1 FP16 (`3.490` vs `3.630` balanced PPL) because continuing training under ternary + INT8 STE noise regularized the 6.17M model while adapting scales and norms. Packing to `monokernel_midi_158bit.mkmd` and unpacking back changed held-out NLL by `0.0002` nats/token.

## 4. Held-out musicality evaluation on Colab NVIDIA L4

On `8` held-out test prompts per domain (2-bar seed -> 256-token continuation at `T = 0.85, top_p = 0.92, repetition_penalty = 1.05`):

| Domain & source | Note syntax valid | Monotonic bar pos | Unique bar ratio | Distinct 4-gram / 8-gram | Adj-bar groove sim | Downbeat / backbeat | In-scale ratio | Chord-tone match | Mean polyphony |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Groove ground truth | 99.55% | 100.0% | 100.0% | 0.516 / 0.812 | 0.826 | 88.6% / 91.5% | - | - | - |
| Groove Stage 1 FP16 | 99.57% | 100.0% | 100.0% | 0.621 / 0.928 | 0.878 | 92.9% / 96.1% | - | - | - |
| Groove `1.58b .mkmd` | 99.78% | 100.0% | 100.0% | 0.611 / 0.906 | 0.898 | 97.5% / 97.5% | - | - | - |
| MAESTRO ground truth | 99.27% | 100.0% | 100.0% | 0.981 / 0.999 | 0.498 | 59.3% / 78.5% | 93.66% | 73.66% | 5.50 |
| MAESTRO Stage 1 FP16 | 99.48% | 100.0% | 100.0% | 0.954 / 0.998 | 0.567 | 71.0% / 85.3% | 95.26% | 81.20% | 4.38 |
| MAESTRO `1.58b .mkmd` | 99.44% | 100.0% | 100.0% | 0.945 / 0.997 | 0.659 | 81.4% / 89.8% | 95.72% | 82.21% | 4.43 |

## 5. Playable demo continuations (`samples/`)

All 6 demo tracks in [samples/](samples/) were generated from [samples/monokernel_midi_158bit.mkmd](samples/monokernel_midi_158bit.mkmd) starting from original 2-bar written seeds (`8` continuation bars, `10` sounding bars total) and synthesized to `16 kHz` 16-bit stereo WAV (`8,964,134 bytes` = `8.549 MiB` total across all `.mid` and `.wav` files). Every track has `100%` valid REMI note syntax and `100%` monotonic bar positions.

| Demo | Audio | MIDI | Tokens (seed -> total) | Notes | Duration | WAV size (KiB) | RMS / peak | Musical highlights |
|---|---|---|---:|---:|---:|---:|---:|---|
| `01_groove_funk_108bpm` | [WAV](samples/01_groove_funk_108bpm.wav) | [MID](samples/01_groove_funk_108bpm.mid) | 118 -> 520 | 138 | 23.08 s | 1,443 | 0.0865 / 0.89 | Adj groove sim `0.922`, backbeat `1.00`, downbeat `0.90` |
| `02_groove_jazz_swing` | [WAV](samples/02_groove_jazz_swing.wav) | [MID](samples/02_groove_jazz_swing.mid) | 82 -> 443 | 114 | 19.75 s | 1,234 | 0.0828 / 0.89 | Adj groove sim `0.858`, unique bars `1.00`, distinct-8 `0.915` |
| `03_groove_hiphop_pocket` | [WAV](samples/03_groove_hiphop_pocket.wav) | [MID](samples/03_groove_hiphop_pocket.mid) | 107 -> 514 | 138 | 26.65 s | 1,665 | 0.0837 / 0.89 | Adj groove sim `0.911`, 2-bar sim `0.921`, backbeat `1.00` |
| `04_piano_lyrical` | [WAV](samples/04_piano_lyrical.wav) | [MID](samples/04_piano_lyrical.mid) | 86 -> 625 | 160 | 25.61 s | 1,601 | 0.1526 / 0.89 | In-scale `99.43%`, chord match `95.80%`, polyphony `3.71` |
| `05_piano_expressive` | [WAV](samples/05_piano_expressive.wav) | [MID](samples/05_piano_expressive.mid) | 86 -> 476 | 114 | 23.70 s | 1,481 | 0.1374 / 0.89 | In-scale `100.0%`, chord match `94.74%`, polyphony `4.11` |
| `06_piano_chord_progression` | [WAV](samples/06_piano_chord_progression.wav) | [MID](samples/06_piano_chord_progression.mid) | 110 -> 883 | 264 | 21.15 s | 1,322 | 0.1484 / 0.89 | In-scale `95.89%`, chord match `85.61%`, polyphony `4.93` |

## 6. Latency model and AUv3 / Metal verification

### Analytical Apple Silicon cache roofline vs Python reference

At `batch = 1` autoregressive decode with average KV length `256` (`786,432 B` FP16 KV read per step), each token streams `2,160,206 B` (5-per-byte) or `2,455,100 B` (2-bit Metal SIMD). The table models cache-resident throughput for a `2.810–3.091 MiB` working set. Every latency here is an analytical estimate derived by dividing bytes read by assumed cache bandwidth. A 64-sample buffer at 48 kHz lasts `1.333 ms`.

| Hardware and assumed cache path | Cache BW assumption | Estimated latency / token (5pb / 2bit) | Estimated latency / 32 tokens (5pb / 2bit) | 1.333 ms buffer / estimate |
|---|---:|---:|---:|---:|
| Apple M4 (16 GB), SLC | 400 GB/s | 5.40 us / 6.14 us | 0.173 ms / 0.196 ms | 7.7x / 6.8x |

By contrast, uncompiled eager PyTorch in Python on the Colab L4 measured `15.96 ms/token` (`510.8 ms` per 32-token bar) because Python dispatches `6` layers of eager module calls and kernel launches per token. Eliminating per-layer dispatch overhead is why [auv3_swift/MonoKernelMidi.metal](auv3_swift/MonoKernelMidi.metal) fuses all 6 layers, RMSNorm/SubLN, INT8 activation quantization, RoPE, GQA online-softmax attention, SwiGLU, and the 4-bit LM head into a single `256`-thread persistent Metal compute kernel keeping activations in `~11 KB` of threadgroup SRAM.

### Verified vs not yet measured

- macOS build and ABI checks:
  - `swiftc -typecheck -sdk "$(xcrun --show-sdk-path)" auv3_swift/*.swift` passes with `0` errors.
  - `xcrun metal -c auv3_swift/MonoKernelMidi.metal` compiles cleanly into Apple `.air` bytecode (`tests/test_auv3_compat.py`).
  - `MkmdHeader` (`60 bytes`, `MKMD0001`) and `ModelOffsets` in Swift/Metal match the Python `.mkmd` serializer byte-for-byte.
  - `internalRenderBlock` in [auv3_swift/MonoKernelMidiEngine.swift](auv3_swift/MonoKernelMidiEngine.swift) uses only [auv3_swift/LockFreeRingBuffer.swift](auv3_swift/LockFreeRingBuffer.swift) (`LockFreeSPSCRingBuffer`), performing zero locks, heap allocations, ARC traffic, or Metal submissions on the CoreAudio thread.
- Remaining hardware validation:
  - Wrapping `auv3_swift/` in an Xcode Audio Unit Extension `.appex` bundle, loading it inside Logic Pro or AU Lab, and measuring real on-device Metal decode latency against the analytical roofline table above.
