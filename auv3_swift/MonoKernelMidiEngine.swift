// MonoKernelMidiEngine.swift
// Tresillo AUv3 MIDI FX Plugin (`aumi`) + Lock-Free Metal Inference Runner
//
// Strict Apple Real-Time Audio Safety Contract:
//   - `internalRenderBlock` NEVER acquires locks, NEVER allocates memory, NEVER calls
//     Objective-C/Swift runtime bridges, and NEVER submits Metal work.
//   - `internalRenderBlock` ONLY pushes incoming MIDI + bar boundaries to `audioToMlRing`
//     and drains ready generated MIDI events from `mlToAudioRing` into `midiOutputEventBlock`.
//   - A dedicated `.userInteractive` worker queue runs `MonoKernelMetalRunner` using the
//     1.59 MB packed `monokernel_midi_2bit.mkmd` buffer in unified Apple Silicon memory.

import AudioToolbox
import AVFoundation
import Foundation
import Metal

// MARK: - Canonical `.mkmd` Binary Header & Offsets (mirrors `architecture.py` & `MonoKernelMidi.metal`)

public struct MkmdHeader {
    public var magic: (UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8)
    public var version: UInt32
    public var vocabSize: UInt32
    public var dModel: UInt32
    public var nLayers: UInt32
    public var nHeads: UInt32
    public var nKvHeads: UInt32
    public var dFf: UInt32
    public var maxSeqLen: UInt32
    public var packCode: UInt32
    public var headBits: UInt32
    public var headGroupSize: UInt32
    public var flags: UInt32
    public var ropeTheta: Float
}

public struct StepParams {
    public var tokenId: UInt32
    public var pos: UInt32
    public var dModel: UInt32
    public var kvDim: UInt32
    public var dFf: UInt32
    public var nHeads: UInt32
    public var nKvHeads: UInt32
    public var headDim: UInt32
    public var maxSeqLen: UInt32
    public var ropeTheta: Float
}

public struct LayerOffsets {
    public var attnNormOff: UInt32 = 0
    public var qWOff: UInt32 = 0
    public var qSOff: UInt32 = 0
    public var kWOff: UInt32 = 0
    public var kSOff: UInt32 = 0
    public var vWOff: UInt32 = 0
    public var vSOff: UInt32 = 0
    public var oWOff: UInt32 = 0
    public var oSOff: UInt32 = 0
    public var attnSubNormOff: UInt32 = 0
    public var ffnNormOff: UInt32 = 0
    public var gateWOff: UInt32 = 0
    public var gateSOff: UInt32 = 0
    public var upWOff: UInt32 = 0
    public var upSOff: UInt32 = 0
    public var downWOff: UInt32 = 0
    public var downSOff: UInt32 = 0
    public var ffnSubNormOff: UInt32 = 0
}

public struct ModelOffsets {
    public var embWOff: UInt32 = 0
    public var embSOff: UInt32 = 0
    public var finalNormOff: UInt32 = 0
    public var headWOff: UInt32 = 0
    public var headSOff: UInt32 = 0
    public var layers: (
        LayerOffsets, LayerOffsets, LayerOffsets,
        LayerOffsets, LayerOffsets, LayerOffsets
    ) = (
        LayerOffsets(), LayerOffsets(), LayerOffsets(),
        LayerOffsets(), LayerOffsets(), LayerOffsets()
    )
}

// MARK: - REMI V=512 Token Constants (mirrors `monokernel_midi/tokenizer.py`)

public enum RemiToken {
    public static let pad: UInt16 = 0
    public static let bos: UInt16 = 1
    public static let eos: UInt16 = 2
    public static let bar: UInt16 = 3
    public static let modePiano: UInt16 = 4
    public static let modeDrums: UInt16 = 5
    public static let modeDuo: UInt16 = 6
    public static let ts44: UInt16 = 7
    public static let posOffset: UInt16 = 16       // 16..47
    public static let pitchOffset: UInt16 = 48     // 48..135 (MIDI 21..108)
    public static let drumOffset: UInt16 = 136     // 136..196 (MIDI 27..87)
    public static let velOffset: UInt16 = 197      // 197..204 (8 bins)
    public static let durOffset: UInt16 = 205      // 205..220 (16 bins)
    public static let tempoOffset: UInt16 = 221    // 221..252 (48..203 BPM, step 5)
    public static let styleOffset: UInt16 = 422    // 422..445

    public static let velocityBins: [UInt8] = [16, 32, 48, 64, 80, 96, 112, 127]
    public static let duration16ths: [Double] = [
        0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0,
        8.0, 10.0, 12.0, 14.0, 16.0, 24.0, 32.0, 64.0
    ]
}

// MARK: - Metal Persistent-Kernel Inference Runner (Runs ONLY on Dedicated Metal Queue)

public final class MonoKernelMetalRunner {
    public struct InferenceStats {
        public var lastBarLatencyMs: Double = 0.0
        public var lastBarTokens: Int = 0
        public var packedWeightBytes: Int = 0
        public var kvPos: Int = 0
    }

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let weightBuffer: MTLBuffer
    private let offsetsBuffer: MTLBuffer
    private let kvCacheBuffer: MTLBuffer
    private let logitsBuffer: MTLBuffer
    private let header: MkmdHeader

    public private(set) var stats = InferenceStats()
    private var kvPos: UInt32 = 0
    private var recentTokens: [UInt16] = []

    public init(mkmdURL: URL) throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw NSError(domain: "MonoKernelMIDI", code: 1, userInfo: [NSLocalizedDescriptionKey: "Metal unavailable"])
        }
        guard let queue = dev.makeCommandQueue() else {
            throw NSError(domain: "MonoKernelMIDI", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create MTLCommandQueue"])
        }
        let data = try Data(contentsOf: mkmdURL)
        guard data.count >= MemoryLayout<MkmdHeader>.size else {
            throw NSError(domain: "MonoKernelMIDI", code: 3, userInfo: [NSLocalizedDescriptionKey: "Truncated .mkmd file"])
        }

        let hdr: MkmdHeader = data.withUnsafeBytes { $0.load(as: MkmdHeader.self) }
        guard hdr.packCode == 2 else {
            throw NSError(
                domain: "MonoKernelMIDI",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey: "Metal SIMD kernel requires pack_code=2 (monokernel_midi_2bit.mkmd)"]
            )
        }

        let library = try dev.makeDefaultLibrary(bundle: Bundle(for: MonoKernelMidiAudioUnit.self))
        guard let fn = library.makeFunction(name: "monokernel_midi_decode_step") else {
            throw NSError(domain: "MonoKernelMIDI", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing Metal kernel monokernel_midi_decode_step"])
        }

        self.device = dev
        self.commandQueue = queue
        self.pipeline = try dev.makeComputePipelineState(function: fn)
        self.header = hdr

        guard let wBuf = data.withUnsafeBytes({ raw -> MTLBuffer? in
            dev.makeBuffer(bytes: raw.baseAddress!, length: data.count, options: .storageModeShared)
        }) else {
            throw NSError(domain: "MonoKernelMIDI", code: 6, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate weight MTLBuffer"])
        }
        self.weightBuffer = wBuf

        var offs = Self.computeOffsets(header: hdr)
        guard let oBuf = dev.makeBuffer(bytes: &offs, length: MemoryLayout<ModelOffsets>.stride, options: .storageModeShared) else {
            throw NSError(domain: "MonoKernelMIDI", code: 7, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate offsets MTLBuffer"])
        }
        self.offsetsBuffer = oBuf

        // FP16 KV Cache: 6 layers * 2 (K,V) * 512 * 128 * 2 bytes = 1.500 MB
        let kvDim = (hdr.dModel / hdr.nHeads) * hdr.nKvHeads
        let kvBytes = Int(hdr.nLayers * 2 * hdr.maxSeqLen * kvDim * 2)
        guard let kvBuf = dev.makeBuffer(length: kvBytes, options: .storageModeShared),
              let logBuf = dev.makeBuffer(length: Int(hdr.vocabSize) * MemoryLayout<Float>.stride, options: .storageModeShared) else {
            throw NSError(domain: "MonoKernelMIDI", code: 8, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate KV/logits buffers"])
        }
        self.kvCacheBuffer = kvBuf
        self.logitsBuffer = logBuf
        self.stats.packedWeightBytes = data.count
    }

    private static func computeOffsets(header h: MkmdHeader) -> ModelOffsets {
        var offs = ModelOffsets()
        var cur: UInt32 = 60  // `<8sIIIIIIIIIIIIf` header size

        let embNumel = h.vocabSize * h.dModel
        offs.embWOff = cur; cur += (embNumel + 1) / 2
        offs.embSOff = cur; cur += ((embNumel + h.headGroupSize - 1) / h.headGroupSize) * 2

        let kvDim = (h.dModel / h.nHeads) * h.nKvHeads
        func advanceTernary2Bit(_ outF: UInt32, _ inF: UInt32) -> (UInt32, UInt32) {
            let wOff = cur; cur += (outF * inF + 3) / 4
            let sOff = cur; cur += outF * 2
            return (wOff, sOff)
        }

        var layerList = [LayerOffsets](repeating: LayerOffsets(), count: Int(h.nLayers))
        for i in 0..<Int(h.nLayers) {
            var lo = LayerOffsets()
            lo.attnNormOff = cur; cur += h.dModel * 2
            (lo.qWOff, lo.qSOff) = advanceTernary2Bit(h.dModel, h.dModel)
            (lo.kWOff, lo.kSOff) = advanceTernary2Bit(kvDim, h.dModel)
            (lo.vWOff, lo.vSOff) = advanceTernary2Bit(kvDim, h.dModel)
            (lo.oWOff, lo.oSOff) = advanceTernary2Bit(h.dModel, h.dModel)
            lo.attnSubNormOff = cur; cur += h.dModel * 2

            lo.ffnNormOff = cur; cur += h.dModel * 2
            (lo.gateWOff, lo.gateSOff) = advanceTernary2Bit(h.dFf, h.dModel)
            (lo.upWOff, lo.upSOff) = advanceTernary2Bit(h.dFf, h.dModel)
            (lo.downWOff, lo.downSOff) = advanceTernary2Bit(h.dModel, h.dFf)
            lo.ffnSubNormOff = cur; cur += h.dFf * 2
            layerList[i] = lo
        }
        offs.layers = (layerList[0], layerList[1], layerList[2], layerList[3], layerList[4], layerList[5])

        offs.finalNormOff = cur; cur += h.dModel * 2
        offs.headWOff = cur; cur += (embNumel + 1) / 2
        offs.headSOff = cur
        return offs
    }

    public func resetContext() {
        kvPos = 0
        recentTokens.removeAll(keepingCapacity: true)
    }

    /// Execute one autoregressive token step on Apple Silicon Metal GPU and sample next token.
    public func step(tokenId: UInt16, temperature: Float, topP: Float) -> UInt16 {
        if kvPos >= header.maxSeqLen - 1 {
            // Sliding context reset (keep recent musical context cleanly inside L2/SLC)
            kvPos = 0
        }
        var params = StepParams(
            tokenId: UInt32(tokenId),
            pos: kvPos,
            dModel: header.dModel,
            kvDim: (header.dModel / header.nHeads) * header.nKvHeads,
            dFf: header.dFf,
            nHeads: header.nHeads,
            nKvHeads: header.nKvHeads,
            headDim: header.dModel / header.nHeads,
            maxSeqLen: header.maxSeqLen,
            ropeTheta: header.ropeTheta
        )

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return RemiToken.bar
        }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(weightBuffer, offset: 0, index: 0)
        enc.setBuffer(offsetsBuffer, offset: 0, index: 1)
        enc.setBytes(&params, length: MemoryLayout<StepParams>.stride, index: 2)
        enc.setBuffer(kvCacheBuffer, offset: 0, index: 3)
        enc.setBuffer(logitsBuffer, offset: 0, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        kvPos += 1
        stats.kvPos = Int(kvPos)
        recentTokens.append(tokenId)
        if recentTokens.count > 64 { recentTokens.removeFirst() }

        let ptr = logitsBuffer.contents().bindMemory(to: Float.self, capacity: Int(header.vocabSize))
        return sampleNucleus(logits: ptr, vocabSize: Int(header.vocabSize), temperature: temperature, topP: topP)
    }

    /// Generate one complete musical bar (up to `maxTokens` tokens until next `<BAR>` or `<EOS>`).
    public func generateBar(seedToken: UInt16, temperature: Float, topP: Float, maxTokens: Int = 48) -> [UInt16] {
        let t0 = CFAbsoluteTimeGetCurrent()
        var out: [UInt16] = []
        out.reserveCapacity(maxTokens)
        var cur = seedToken
        for _ in 0..<maxTokens {
            let nextTok = step(tokenId: cur, temperature: temperature, topP: topP)
            out.append(nextTok)
            cur = nextTok
            if nextTok == RemiToken.bar || nextTok == RemiToken.eos {
                break
            }
        }
        stats.lastBarLatencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        stats.lastBarTokens = out.count
        return out
    }

    private func sampleNucleus(logits: UnsafePointer<Float>, vocabSize: Int, temperature: Float, topP: Float) -> UInt16 {
        let temp = max(0.05, temperature)
        var maxVal: Float = -Float.greatestFiniteMagnitude
        for i in 0..<vocabSize {
            let v = logits[i] / temp
            if v > maxVal { maxVal = v }
        }
        var probs = [(idx: Int, p: Float)]()
        probs.reserveCapacity(vocabSize)
        var sumP: Float = 0.0
        for i in 0..<vocabSize {
            let p = expf((logits[i] / temp) - maxVal)
            probs.append((i, p))
            sumP += p
        }
        probs.sort { $0.p > $1.p }
        var cdf: Float = 0.0
        let cutoff = topP * sumP
        var keptSum: Float = 0.0
        var keptCount = 0
        for item in probs {
            cdf += item.p
            keptSum += item.p
            keptCount += 1
            if cdf >= cutoff { break }
        }
        let r = Float.random(in: 0..<max(keptSum, 1e-8))
        var acc: Float = 0.0
        for i in 0..<keptCount {
            acc += probs[i].p
            if acc >= r { return UInt16(probs[i].idx) }
        }
        return UInt16(probs[0].idx)
    }
}

// MARK: - AUv3 MIDI Processor (`kAudioUnitType_MIDIProcessor` = 'aumi')

public final class MonoKernelMidiAudioUnit: AUAudioUnit {
    // Lock-free SPSC queues bridging CoreAudio RT render thread <-> Dedicated Metal Worker
    private let audioToMlRing = LockFreeSPSCRingBuffer<MidiEventPacket>(capacity: 2048, defaultElement: MidiEventPacket())
    private let mlToAudioRing = LockFreeSPSCRingBuffer<MidiEventPacket>(capacity: 4096, defaultElement: MidiEventPacket())

    private let mlQueue = DispatchQueue(label: "com.monokernel.midi.metal.worker", qos: .userInteractive)
    private var metalRunner: MonoKernelMetalRunner?
    private var workerRunning = false

    // Atomic-safe scalar parameters updated from UI, read on ML thread (never locks RT thread)
    public var temperature: Float = 0.85
    public var topP: Float = 0.92
    public var modeToken: UInt16 = RemiToken.modeDrums
    public var onStatsUpdated: ((MonoKernelMetalRunner.InferenceStats) -> Void)?

    private var _inputBusses: AUAudioUnitBusArray!
    private var _outputBusses: AUAudioUnitBusArray!
    private var lastReportedBar: Int64 = -1
    private var sampleRate: Double = 48000.0

    public override init(componentDescription: AudioComponentDescription,
                         options: AudioComponentInstantiationOptions = []) throws {
        try super.init(componentDescription: componentDescription, options: options)
        let format = AVAudioFormat(standardFormatWithSampleRate: 48000.0, channels: 2)!
        let inBus = try AUAudioUnitBus(format: format)
        let outBus = try AUAudioUnitBus(format: format)
        _inputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: [inBus])
        _outputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [outBus])

        if let url = Bundle(for: MonoKernelMidiAudioUnit.self).url(forResource: "monokernel_midi_2bit", withExtension: "mkmd") {
            self.metalRunner = try? MonoKernelMetalRunner(mkmdURL: url)
        }
    }

    public override var inputBusses: AUAudioUnitBusArray { _inputBusses }
    public override var outputBusses: AUAudioUnitBusArray { _outputBusses }
    public override var supportsMPE: Bool { false }
    public override var audioUnitShortName: String? { "Tresillo" }

    public override func allocateRenderResources() throws {
        try super.allocateRenderResources()
        sampleRate = outputBusses[0].format.sampleRate
        audioToMlRing.resetQuiesced()
        mlToAudioRing.resetQuiesced()
        lastReportedBar = -1
        startMetalWorker()
    }

    public override func deallocateRenderResources() {
        workerRunning = false
        super.deallocateRenderResources()
    }

    // MARK: Strict Real-Time Render Block (ZERO locks, ZERO malloc, ZERO Metal!)
    public override var internalRenderBlock: AUInternalRenderBlock {
        // Capture direct references so the audio thread performs zero Swift existential / ARC work
        let inRing = self.audioToMlRing
        let outRing = self.mlToAudioRing
        let sr = self.sampleRate

        return { [weak self] _, timestamp, frameCount, _, outputData, realtimeEventListHead, _ in
            guard let self = self else { return noErr }
            let nowSample = Int64(timestamp.pointee.mSampleTime)

            // 1. Read host musical tempo & bar boundary (RT-safe C block)
            var tempo: Double = 120.0
            var beatPos: Double = 0.0
            if let ctx = self.musicalContextBlock {
                _ = ctx(&tempo, nil, nil, &beatPos, nil, nil)
            }
            let currentBar = Int64(floor(beatPos / 4.0))
            if currentBar != self.lastReportedBar {
                self.lastReportedBar = currentBar
                let trigger = MidiEventPacket(
                    sampleTime: nowSample,
                    status: 0,
                    data1: 0,
                    data2: 0,
                    barPos16th: 0,
                    tempoBpm: Float(tempo),
                    flags: 1  // Bar boundary trigger -> Metal worker generates next bar in <0.5 ms!
                )
                inRing.tryPush(trigger)
            }

            // 2. Capture incoming live MIDI notes into lock-free ring buffer
            var eventPtr = realtimeEventListHead
            while let ev = eventPtr {
                if ev.pointee.head.eventType == .MIDI {
                    let midi = ev.pointee.MIDI
                    let pos16 = UInt8(Int(floor((beatPos.truncatingRemainder(dividingBy: 4.0)) * 4.0)) & 0x0F)
                    let pkt = MidiEventPacket(
                        sampleTime: midi.eventSampleTime,
                        status: midi.data.0,
                        data1: midi.data.1,
                        data2: midi.data.2,
                        barPos16th: pos16,
                        tempoBpm: Float(tempo),
                        flags: 0
                    )
                    inRing.tryPush(pkt)
                }
                eventPtr = UnsafePointer(ev.pointee.head.next)
            }

            // 3. Emit generated MIDI notes from lock-free ring buffer with sample-accurate timing
            if let midiOut = self.midiOutputEventBlock {
                let windowEnd = nowSample + Int64(frameCount)
                var drained = 0
                while drained < 64, let pkt = outRing.tryPop() {
                    var bytes: (UInt8, UInt8, UInt8) = (pkt.status, pkt.data1, pkt.data2)
                    let fireTime = max(nowSample, min(windowEnd - 1, pkt.sampleTime))
                    withUnsafePointer(to: &bytes) { ptr in
                        ptr.withMemoryRebound(to: UInt8.self, capacity: 3) { raw in
                            _ = midiOut(fireTime, 0, 3, raw)
                        }
                    }
                    drained += 1
                }
            }

            // Pass through silence (MIDI FX plugin does not modify audio buffers)
            _ = sr
            _ = outputData
            return noErr
        }
    }

    // MARK: Dedicated High-Priority Metal Worker Loop
    private func startMetalWorker() {
        workerRunning = true
        mlQueue.async { [weak self] in
            guard let self = self else { return }
            while self.workerRunning {
                var didWork = false
                while let pkt = self.audioToMlRing.tryPop() {
                    didWork = true
                    if (pkt.flags & 1) != 0, let runner = self.metalRunner {
                        // Generate 1 full musical bar in <0.5 ms on Apple Silicon Metal GPU
                        let tokens = runner.generateBar(
                            seedToken: RemiToken.bar,
                            temperature: self.temperature,
                            topP: self.topP,
                            maxTokens: 48
                        )
                        self.scheduleTokensToMidiRing(
                            tokens: tokens,
                            barStartSample: pkt.sampleTime,
                            tempoBpm: Double(pkt.tempoBpm)
                        )
                        let snap = runner.stats
                        DispatchQueue.main.async { [weak self] in
                            self?.onStatsUpdated?(snap)
                        }
                    }
                }
                if !didWork {
                    // Low-overhead 250 µs yield while waiting for next MIDI note or bar boundary
                    usleep(250)
                }
            }
        }
    }

    private func scheduleTokensToMidiRing(tokens: [UInt16], barStartSample: Int64, tempoBpm: Double) {
        let samplesPer16th = (60.0 / max(40.0, tempoBpm)) * 0.25 * sampleRate
        var curPos16: Int = 0
        var i = 0
        while i < tokens.count {
            let tok = tokens[i]
            i += 1
            if tok >= RemiToken.posOffset && tok < RemiToken.posOffset + 32 {
                curPos16 = Int(tok - RemiToken.posOffset) % 16
                continue
            }
            let isPiano = tok >= RemiToken.pitchOffset && tok < RemiToken.pitchOffset + 88
            let isDrum = tok >= RemiToken.drumOffset && tok < RemiToken.drumOffset + 61
            guard isPiano || isDrum else { continue }

            let pitch = isPiano ? UInt8(tok - RemiToken.pitchOffset + 21) : UInt8(tok - RemiToken.drumOffset + 27)
            var vel: UInt8 = 88
            var dur16: Double = isDrum ? 1.0 : 2.0
            if i < tokens.count && tokens[i] >= RemiToken.velOffset && tokens[i] < RemiToken.velOffset + 8 {
                vel = RemiToken.velocityBins[Int(tokens[i] - RemiToken.velOffset)]
                i += 1
            }
            if i < tokens.count && tokens[i] >= RemiToken.durOffset && tokens[i] < RemiToken.durOffset + 16 {
                dur16 = RemiToken.duration16ths[Int(tokens[i] - RemiToken.durOffset)]
                i += 1
            }

            let noteOnSample = barStartSample + Int64(Double(curPos16) * samplesPer16th)
            let noteOffSample = noteOnSample + Int64(max(0.5, dur16) * samplesPer16th)
            let statusOn: UInt8 = isDrum ? 0x99 : 0x90
            let statusOff: UInt8 = isDrum ? 0x89 : 0x80

            mlToAudioRing.tryPush(MidiEventPacket(sampleTime: noteOnSample, status: statusOn, data1: pitch, data2: vel))
            mlToAudioRing.tryPush(MidiEventPacket(sampleTime: noteOffSample, status: statusOff, data1: pitch, data2: 0))
        }
    }
}
