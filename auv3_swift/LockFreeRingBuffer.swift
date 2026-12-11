// LockFreeRingBuffer.swift
// MonoKernel-MIDI AUv3 MIDI FX — Real-Time Safe Lock-Free SPSC Ring Buffer
//
// Obeys Apple CoreAudio real-time thread rules:
//   - Zero locks, zero semaphores, zero mutexes, zero DispatchQueue.sync
//   - Zero heap allocations / ARC traffic inside tryPush() and tryPop()
//   - Fixed power-of-two capacity with Acquire/Release memory barriers (Darwin OSAtomic / C11 atomics)

import Foundation
import Darwin

/// POD value-type MIDI packet passed lock-free between `internalRenderBlock` and the Metal worker thread.
public struct MidiEventPacket {
    public var sampleTime: Int64      // Host sample timestamp (AUEventSampleTime)
    public var status: UInt8          // MIDI status byte (e.g., 0x90 note-on, 0x80 note-off, 0x99 drum)
    public var data1: UInt8           // Pitch (0..127)
    public var data2: UInt8           // Velocity (0..127)
    public var barPos16th: UInt8      // Quantized 16th-note position in bar (0..15)
    public var tempoBpm: Float        // Current host tempo (BPM)
    public var flags: UInt32          // Bit 0: bar boundary trigger; Bit 1: flush/reset

    @inline(__always)
    public init(
        sampleTime: Int64 = 0,
        status: UInt8 = 0,
        data1: UInt8 = 0,
        data2: UInt8 = 0,
        barPos16th: UInt8 = 0,
        tempoBpm: Float = 120.0,
        flags: UInt32 = 0
    ) {
        self.sampleTime = sampleTime
        self.status = status
        self.data1 = data1
        self.data2 = data2
        self.barPos16th = barPos16th
        self.tempoBpm = tempoBpm
        self.flags = flags
    }
}

/// Wait-free Single-Producer Single-Consumer (SPSC) ring buffer for CoreAudio <-> Metal bridging.
///
/// Memory ordering:
///   - Producer writes slot `buffer[head & mask]`, issues full barrier (`OSMemoryBarrier`), then updates `head`.
///   - Consumer reads `head`, issues full barrier, reads `buffer[tail & mask]`, issues barrier, updates `tail`.
///   - Capacity is rounded up to a power of two; `head` and `tail` are kept on separate 64-byte cache lines
///     to prevent false sharing between the audio real-time core and the Metal dispatch core.
public final class LockFreeSPSCRingBuffer<Element> {
    private let capacity: Int
    private let mask: Int
    private let storage: UnsafeMutablePointer<Element>

    // Separate cache-line-aligned pointers for head (producer) and tail (consumer)
    private let headPtr: UnsafeMutablePointer<Int64>
    private let tailPtr: UnsafeMutablePointer<Int64>

    public init(capacity requestedCapacity: Int, defaultElement: Element) {
        var cap = 1
        while cap < max(2, requestedCapacity) {
            cap <<= 1
        }
        self.capacity = cap
        self.mask = cap - 1

        self.storage = UnsafeMutablePointer<Element>.allocate(capacity: cap)
        self.storage.initialize(repeating: defaultElement, count: cap)

        // Allocate 128 bytes (2 cache lines on Apple Silicon) for head & tail to eliminate false sharing
        let rawCounters = UnsafeMutableRawPointer.allocate(byteCount: 128, alignment: 64)
        self.headPtr = rawCounters.assumingMemoryBound(to: Int64.self)
        self.tailPtr = rawCounters.advanced(by: 64).assumingMemoryBound(to: Int64.self)
        self.headPtr.initialize(to: 0)
        self.tailPtr.initialize(to: 0)
    }

    deinit {
        storage.deinitialize(count: capacity)
        storage.deallocate()
        UnsafeMutableRawPointer(headPtr).deallocate()
    }

    /// Real-time safe push (producer thread only). Returns `false` if buffer is full (never blocks).
    @inline(__always)
    @discardableResult
    public func tryPush(_ element: Element) -> Bool {
        let head = headPtr.pointee
        OSMemoryBarrier()
        let tail = tailPtr.pointee
        if (head &- tail) >= Int64(capacity) {
            return false
        }
        storage[Int(head) & mask] = element
        OSMemoryBarrier()
        headPtr.pointee = head &+ 1
        return true
    }

    /// Real-time safe pop (consumer thread only). Returns `nil` if buffer is empty (never blocks).
    @inline(__always)
    public func tryPop() -> Element? {
        let tail = tailPtr.pointee
        OSMemoryBarrier()
        let head = headPtr.pointee
        if tail == head {
            return nil
        }
        let elem = storage[Int(tail) & mask]
        OSMemoryBarrier()
        tailPtr.pointee = tail &+ 1
        return elem
    }

    /// Approximate unread element count (diagnostic only).
    @inline(__always)
    public var availableToRead: Int {
        OSMemoryBarrier()
        return max(0, Int(headPtr.pointee &- tailPtr.pointee))
    }

    /// Reset indices (call ONLY while audio render & Metal worker are quiesced).
    public func resetQuiesced() {
        headPtr.pointee = 0
        tailPtr.pointee = 0
        OSMemoryBarrier()
    }
}
