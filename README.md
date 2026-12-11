# Tresillo

Tresillo takes a MIDI prompt and generates its continuation locally on Apple Silicon. It includes six example WAVs and editable MIDI files that extend original two-bar prompts by eight bars for drums or piano. The AUv3 MIDI effect source for Xcode passes events to a local Metal worker and runs without Python or a cloud connection.

The name comes from the accents in a 3+3+2 rhythm. It also nods to the three values in the 1.58-bit projections, `{-1, 0, +1}`.

![Piano roll playback of bars 7–8 from the generated chord progression, with active notes highlighted.](assets/piano-roll-demo.gif)

![Stage 2 QAT and FP16 compared on packed size and held-out Groove MIDI and MAESTRO perplexity.](assets/model-comparison.svg)

## Listen and play

Open a WAV to hear a continuation or drag its MIDI file into a DAW track and choose an instrument.

| Track | Listen | MIDI |
| --- | --- | --- |
| Funk drums | [WAV](samples/01_groove_funk_108bpm.wav) | [MIDI](samples/01_groove_funk_108bpm.mid) |
| Jazz swing drums | [WAV](samples/02_groove_jazz_swing.wav) | [MIDI](samples/02_groove_jazz_swing.mid) |
| Hip-hop pocket drums | [WAV](samples/03_groove_hiphop_pocket.wav) | [MIDI](samples/03_groove_hiphop_pocket.mid) |
| Lyrical piano | [WAV](samples/04_piano_lyrical.wav) | [MIDI](samples/04_piano_lyrical.mid) |
| Expressive piano | [WAV](samples/05_piano_expressive.wav) | [MIDI](samples/05_piano_expressive.mid) |
| Piano chord progression | [WAV](samples/06_piano_chord_progression.wav) | [MIDI](samples/06_piano_chord_progression.mid) |

## Run the AUv3 example

```text
DAW MIDI + tempo -> AUv3 input queue -> Metal worker + .mkmd weights
                 -> AUv3 output queue -> instrument in the DAW
```

Create an Audio Unit Extension target in Xcode, add the four files from
`auv3_swift/` and bundle `samples/monokernel_midi_2bit.mkmd`. Run the
containing app, then load Tresillo in a MIDI FX slot before an instrument.
[Full Xcode setup](auv3_swift/README.md)

## The model and the AUv3

In the measured Colab NVIDIA L4 evaluation, quantization-aware training gave the six-layer, 6.17M-parameter model lower held-out perplexity (PPL) than its FP16 baseline on both datasets. The 1.58-bit ternary projections and 4-bit embeddings fit in a 1.31 MiB packed checkpoint. [Experiment results](EXPERIMENTS.md)

| Model | Weight size | Groove PPL ↓ | MAESTRO PPL ↓ |
| --- | ---: | ---: | ---: |
| FP16 baseline | 11.77 MiB | 2.394 | 5.503 |
| Reloaded 1.58-bit QAT checkpoint | **1.31 MiB** | **2.346** | **5.192** |

The AUv3 source includes a MIDI processor and an Xcode setup guide. It loads the same ternary weights in a 1.591 MiB Metal SIMD layout and runs inference on a dedicated worker queue. For 32 tokens, the cache-bandwidth model estimates **0.196 ms** on Apple M4 (16 GB) at an assumed 400 GB/s. Local Swift type-checking and Metal compilation are verified. Latency inside a DAW still needs measurement. [AUv3 setup](auv3_swift/README.md) · [Latency model](EXPERIMENTS.md#6-latency-model-and-auv3--metal-verification)

See the text-generation kernels and the companion Swift runtime for more Apple Silicon examples. [MonoKernel showcase](https://github.com/deeflect/monokernel) · [MonoKernel Swift](https://github.com/deeflect/monokernel-swift)

## License

The source is Apache 2.0. The demo continuations and checkpoints are available for noncommercial research under CC BY-NC-SA 4.0. [LICENSE](LICENSE) · [NOTICE](NOTICE) · [TRADEMARK.md](TRADEMARK.md)
