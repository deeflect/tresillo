# Tresillo AUv3 MIDI FX

This folder contains an Apple Audio Unit v3 MIDI Processor (`kAudioUnitType_MIDIProcessor` / `'aumi'`) skeleton for Tresillo’s six-layer Transformer. It uses the packed 2-bit SIMD checkpoint (1.591 MiB). For 32 tokens, the bandwidth model estimates 0.196 ms on Apple M4 (16 GB) at an assumed 400 GB/s. [Analytical latency model](../EXPERIMENTS.md#6-latency-model-and-auv3--metal-verification) Host playback and on-device latency still need measurement.

## Real-time audio safety architecture

```
+-------------------------------------------------------------------+
| CoreAudio Real-Time Render Thread (internalRenderBlock)           |
|   - ZERO locks, ZERO malloc, ZERO Obj-C/ARC, ZERO Metal calls     |
|   - Reads host tempo/beat via musicalContextBlock                 |
|   - Pushes live MIDI + bar boundaries -> audioToMlRing (SPSC)     |
|   - Pops generated MIDI notes <- mlToAudioRing (SPSC)             |
|   - Emits sample-accurate MIDI via midiOutputEventBlock           |
+------------------------+-----------------------^------------------+
                         | lock-free SPSC        | lock-free SPSC
                         v                       |
+------------------------------------------------+------------------+
| Dedicated Metal Worker Queue (qos: .userInteractive)              |
|   - Loads `monokernel_midi_2bit.mkmd` (1.591 MiB, .storageModeShared)
|   - Dispatches `monokernel_midi_decode_step` (1 threadgroup, 256T)|
|   - All 6 layers execute in ~11 KB threadgroup SRAM (0 spills!)   |
|   - Decodes V=512 REMI tokens -> sample-timestamped MIDI packets  |
+-------------------------------------------------------------------+
```

## Files

| File | Purpose |
|---|---|
| `LockFreeRingBuffer.swift` | Cache-line-padded, wait-free SPSC ring buffer (`OSMemoryBarrier` acquire/release) + POD `MidiEventPacket`. |
| `MonoKernelMidi.metal` | Persistent single-threadgroup Metal compute kernel (`monokernel_midi_decode_step`): 4-bit group-128 embedding/LM-head, pure integer add/sub 2-bit ternary `BitLinear`, BitNet b1.58 per-token INT8 activation quantization, SubLN, RoPE, GQA (`4/2`) FP16 KV attention, SwiGLU. |
| `MonoKernelMidiEngine.swift` | `MonoKernelMidiAudioUnit` (`AUAudioUnit`) + `MonoKernelMetalRunner` parsing canonical `MKMD0001` binary headers (`60 bytes`) and scheduling generated REMI bars with sample accuracy. |
| `AudioUnitViewController.swift` | Cross-platform macOS/iOS `AUViewController` + `AUAudioUnitFactory` with SwiftUI HUD (Mode, Temperature, Top-p, live bar latency & KV occupancy). |

## Xcode target wiring (Logic Pro, GarageBand, Ableton, AU Lab)

1. Create a macOS or iOS app target in Xcode and add an **Audio Unit Extension** target. Use type `aumi`, manufacturer `MKMD`, and subtype `MIDI`.
2. Add the four files in `auv3_swift/` to the Audio Unit Extension target (ensure `MonoKernelMidi.metal` is included in **Compile Sources** so Xcode compiles it into `default.metallib`).
3. Drag `samples/monokernel_midi_2bit.mkmd` (`1.591 MiB`) into the extension's **Copy Bundle Resources**.
4. In the extension's `Info.plist`, set `NSExtensionPrincipalClass` to `$(PRODUCT_MODULE_NAME).AudioUnitViewController`. In the first `AudioComponents` entry, set `name` to `deeflect: Tresillo` and `type` to `aumi`.
5. Build and run the containing app to register the extension, then load **Tresillo** in a Logic Pro MIDI FX slot ahead of a piano or drum software instrument.
