// AudioUnitViewController.swift
// Tresillo AUv3 MIDI FX Plugin UI & Factory (`AUAudioUnitFactory`)
// Works cleanly on macOS (Logic Pro / GarageBand / Ableton Live / AU Lab) and iOS/iPadOS.

import AudioToolbox
import CoreAudioKit
import SwiftUI

#if os(macOS)
import AppKit
public typealias PlatformHostingController = NSHostingController
#else
import UIKit
public typealias PlatformHostingController = UIHostingController
#endif

public final class MonoKernelHUDModel: ObservableObject {
    @Published public var modeIndex: Int = 0         // 0 = Drums (Groove), 1 = Piano (MAESTRO)
    @Published public var temperature: Double = 0.85
    @Published public var topP: Double = 0.92
    @Published public var lastBarLatencyMs: Double = 0.19
    @Published public var lastBarTokens: Int = 32
    @Published public var packedWeightMB: Double = 1.59
    @Published public var kvPos: Int = 0
}

public struct MonoKernelMidiHUDView: View {
    @ObservedObject public var model: MonoKernelHUDModel
    public var onApplyParams: () -> Void

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Tresillo")
                    .font(.headline.monospaced())
                Spacer()
                Text(String(format: "1.58-bit • %.2f MiB weights", model.packedWeightMB))
                    .font(.caption.monospaced())
                    .foregroundColor(.secondary)
            }

            Picker("Mode", selection: $model.modeIndex) {
                Text("Drums (Groove)").tag(0)
                Text("Piano (MAESTRO)").tag(1)
            }
            .pickerStyle(.segmented)
            .onChange(of: model.modeIndex) { _, _ in onApplyParams() }

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Temperature")
                    Spacer()
                    Text(String(format: "%.2f", model.temperature)).monospacedDigit()
                }
                Slider(value: $model.temperature, in: 0.50...1.20, step: 0.05) { _ in onApplyParams() }

                HStack {
                    Text("Top-p Nucleus")
                    Spacer()
                    Text(String(format: "%.2f", model.topP)).monospacedDigit()
                }
                Slider(value: $model.topP, in: 0.70...0.99, step: 0.01) { _ in onApplyParams() }
            }
            .font(.caption)

            Divider()

            HStack(spacing: 16) {
                VStack(alignment: .leading) {
                    Text("BAR LATENCY").font(.caption2).foregroundColor(.secondary)
                    Text(String(format: "%.2f ms", model.lastBarLatencyMs))
                        .font(.subheadline.monospaced().bold())
                }
                VStack(alignment: .leading) {
                    Text("64-SMP BUFFER").font(.caption2).foregroundColor(.secondary)
                    Text("1.33 ms")
                        .font(.subheadline.monospaced())
                }
                VStack(alignment: .leading) {
                    Text("KV CONTEXT").font(.caption2).foregroundColor(.secondary)
                    Text("\(model.kvPos) / 512")
                        .font(.subheadline.monospaced())
                }
            }
        }
        .padding(16)
        .frame(minWidth: 340, minHeight: 220)
    }
}

public class AudioUnitViewController: AUViewController, AUAudioUnitFactory {
    public var audioUnit: MonoKernelMidiAudioUnit?
    private let hudModel = MonoKernelHUDModel()

    public func createAudioUnit(with componentDescription: AudioComponentDescription) throws -> AUAudioUnit {
        let au = try MonoKernelMidiAudioUnit(componentDescription: componentDescription)
        self.audioUnit = au
        au.onStatsUpdated = { [weak self] stats in
            guard let self = self else { return }
            self.hudModel.lastBarLatencyMs = stats.lastBarLatencyMs
            self.hudModel.lastBarTokens = stats.lastBarTokens
            if stats.packedWeightBytes > 0 {
                self.hudModel.packedWeightMB = Double(stats.packedWeightBytes) / 1_048_576.0
            }
            self.hudModel.kvPos = stats.kvPos
        }
        return au
    }

    public override func viewDidLoad() {
        super.viewDidLoad()
        let swiftUIView = MonoKernelMidiHUDView(model: hudModel) { [weak self] in
            guard let self = self, let au = self.audioUnit else { return }
            au.temperature = Float(self.hudModel.temperature)
            au.topP = Float(self.hudModel.topP)
            au.modeToken = (self.hudModel.modeIndex == 0) ? RemiToken.modeDrums : RemiToken.modePiano
        }
        let host = PlatformHostingController(rootView: swiftUIView)
        addChild(host)
        host.view.frame = view.bounds
        host.view.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(host.view)
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
    }
}
