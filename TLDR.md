# MonoKernel-MIDI TLDR

`MonoKernel-MIDI` is a 6-layer, 6.17M-parameter BitNet b1.58 symbolic MIDI Transformer (`1.310 MiB` packed 5-per-byte, `1.591 MiB` packed 2-bit Metal SIMD) trained on Google Magenta Groove MIDI drums and MAESTRO v3 piano performances.

## Playable audio and MIDI demos

Each track starts from an original 2-bar seed prompt and generates 8 continuation bars (`10` bars total) from the packed `1.310 MiB` checkpoint ([samples/monokernel_midi_158bit.mkmd](samples/monokernel_midi_158bit.mkmd)) at `T = 0.85, top_p = 0.92`. Audio is rendered locally with the zero-dependency NumPy synthesizer (`16 kHz` 16-bit stereo, `8.549 MiB` total across all 6 WAV + MIDI pairs).

| Track | Style & tempo | Audio (`.wav`) | MIDI (`.mid`) | Length | Notes | Key metrics |
|---|---|---|---|---:|---:|---|
| 01 | Funky syncopated drums (`108 BPM`) | [01_groove_funk_108bpm.wav](samples/01_groove_funk_108bpm.wav) | [01_groove_funk_108bpm.mid](samples/01_groove_funk_108bpm.mid) | 23.08 s | 138 | Groove sim `0.92`, backbeat `1.00` |
| 02 | Jazz ride & pocket drums (`128 BPM`) | [02_groove_jazz_swing.wav](samples/02_groove_jazz_swing.wav) | [02_groove_jazz_swing.mid](samples/02_groove_jazz_swing.mid) | 19.75 s | 114 | Groove sim `0.86`, unique bars `1.00` |
| 03 | Hip-hop / soul backbeat (`93 BPM`) | [03_groove_hiphop_pocket.wav](samples/03_groove_hiphop_pocket.wav) | [03_groove_hiphop_pocket.mid](samples/03_groove_hiphop_pocket.mid) | 26.65 s | 138 | Groove sim `0.91`, backbeat `1.00` |
| 04 | Lyrical minor piano arpeggio (`103 BPM`) | [04_piano_lyrical.wav](samples/04_piano_lyrical.wav) | [04_piano_lyrical.mid](samples/04_piano_lyrical.mid) | 25.61 s | 160 | In-scale `99.4%`, chord match `95.8%`, polyphony `3.71` |
| 05 | Expressive piano arpeggio (`113 BPM`) | [05_piano_expressive.wav](samples/05_piano_expressive.wav) | [05_piano_expressive.mid](samples/05_piano_expressive.mid) | 23.70 s | 114 | In-scale `100.0%`, chord match `94.7%`, polyphony `4.11` |
| 06 | Polyphonic C / Am / F / G7 piano (`118 BPM`) | [06_piano_chord_progression.wav](samples/06_piano_chord_progression.wav) | [06_piano_chord_progression.mid](samples/06_piano_chord_progression.mid) | 21.15 s | 264 | In-scale `95.9%`, chord match `85.6%`, polyphony `4.93` |

## What worked

1. Tiny symbolic vocabulary frees the cache budget. An English `V = 16,384` model at this width spends `77.7%` of its packed bytes on token embeddings and the output head (`5.306 MiB` total). Our compact `V = 512` REMI MIDI vocabulary flips that split so `90.2%` of the `1.310 MiB` checkpoint goes into 6 Transformer layers (`d = 256, H = 4/2 GQA, d_ff = 1024 SwiGLU, SubLN`).
2. QAT beats Stage 1 FP16 at `9.0x` smaller size. Zero-shot post-training quantization to 1.58-bit ternary weights and a 4-bit head hurt held-out perplexity (`Groove 2.39 -> 3.43`, `MAESTRO 5.50 -> 8.26`). Running 1,800 steps of straight-through-estimator QAT on a Colab NVIDIA L4 recovered and beat the FP16 baseline on both held-out test splits:
   - Groove test: `NLL 0.8525` (`PPL 2.346`) from the reloaded `1.310 MiB` `.mkmd` binary vs `NLL 0.8730` (`PPL 2.394`) in `11.771 MiB` FP16.
   - MAESTRO test: `NLL 1.6472` (`PPL 5.192`) from the reloaded `1.310 MiB` `.mkmd` binary vs `NLL 1.7053` (`PPL 5.503`) in `11.771 MiB` FP16.
3. Real-time AUv3 MIDI FX skeleton compiles cleanly on macOS. [auv3_swift/](auv3_swift/) holds a lock-free SPSC ring buffer, an `AUAudioUnit` MIDI processor (`'aumi'`) with zero locks or allocations on `internalRenderBlock`, and a single-threadgroup persistent Metal compute kernel ([auv3_swift/MonoKernelMidi.metal](auv3_swift/MonoKernelMidi.metal)) paired with [samples/monokernel_midi_2bit.mkmd](samples/monokernel_midi_2bit.mkmd) (`1.591 MiB`). For the 2-bit layout, the model estimates `0.196 ms` per 32 tokens on Apple M4 (16 GB) at an assumed 400 GB/s. A 64-sample buffer at 48 kHz lasts `1.333 ms`. DAW latency remains unmeasured.

## Files and reproduction

- Full experimental metrics and tables: [EXPERIMENTS.md](EXPERIMENTS.md) and [samples/training_results.json](samples/training_results.json)
- Packed checkpoints: [samples/monokernel_midi_158bit.mkmd](samples/monokernel_midi_158bit.mkmd) (`1.310 MiB`) and [samples/monokernel_midi_2bit.mkmd](samples/monokernel_midi_2bit.mkmd) (`1.591 MiB`)
- AUv3 Swift + Metal plugin skeleton: [auv3_swift/README.md](auv3_swift/README.md)
- Licensing (Apache 2.0 code, CC BY 4.0 / CC BY-NC-SA 4.0 datasets and checkpoints): [LICENSE](LICENSE) and [NOTICE](NOTICE)

Run local unit, Swift typecheck, and Metal shader compilation tests:

```bash
python3 -m unittest discover -s tests -v
swiftc -typecheck -sdk "$(xcrun --show-sdk-path)" auv3_swift/*.swift
```

Re-render the 6 MIDI + WAV demos from the packed `1.310 MiB` checkpoint (requires PyTorch + NumPy):

```bash
python3 scripts/generate_samples.py --mkmd samples/monokernel_midi_158bit.mkmd --sample-rate 16000
```
