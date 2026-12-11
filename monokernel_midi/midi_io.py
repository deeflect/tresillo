"""Pure-Python Standard MIDI File (SMF Type 0/1) parser and writer.

Zero external dependencies: handles running status, variable-length quantities,
tempo/time-signature meta events, sustain pedal (CC64) elongation for piano,
and both melodic (ch 0-15 excl. 9) and General MIDI percussion (ch 9) tracks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple, Union


@dataclass(frozen=True)
class MidiNote:
    start_tick: int
    end_tick: int
    pitch: int
    velocity: int
    channel: int = 0
    is_drum: bool = False

    def __post_init__(self) -> None:
        if self.end_tick <= self.start_tick:
            object.__setattr__(self, "end_tick", self.start_tick + 1)
        object.__setattr__(self, "pitch", max(0, min(127, int(self.pitch))))
        object.__setattr__(self, "velocity", max(1, min(127, int(self.velocity))))
        object.__setattr__(self, "channel", max(0, min(15, int(self.channel))))
        if self.channel == 9 and not self.is_drum:
            object.__setattr__(self, "is_drum", True)


@dataclass(frozen=True)
class TempoEvent:
    tick: int
    bpm: float


@dataclass(frozen=True)
class TimeSigEvent:
    tick: int
    numerator: int = 4
    denominator: int = 4


@dataclass
class MidiPiece:
    ticks_per_quarter: int = 480
    notes: List[MidiNote] = field(default_factory=list)
    tempos: List[TempoEvent] = field(default_factory=lambda: [TempoEvent(0, 120.0)])
    time_sigs: List[TimeSigEvent] = field(default_factory=lambda: [TimeSigEvent(0, 4, 4)])

    @property
    def primary_bpm(self) -> float:
        return self.tempos[0].bpm if self.tempos else 120.0

    @property
    def primary_time_sig(self) -> Tuple[int, int]:
        if self.time_sigs:
            return (self.time_sigs[0].numerator, self.time_sigs[0].denominator)
        return (4, 4)

    def duration_ticks(self) -> int:
        if not self.notes:
            return 0
        return max(n.end_tick for n in self.notes)

    def duration_seconds(self) -> float:
        end_tick = self.duration_ticks()
        if end_tick == 0:
            return 0.0
        tempos = sorted(self.tempos, key=lambda t: t.tick) or [TempoEvent(0, 120.0)]
        sec = 0.0
        cur_tick = 0
        cur_bpm = tempos[0].bpm
        for te in tempos:
            if te.tick >= end_tick:
                break
            if te.tick > cur_tick:
                sec += ((te.tick - cur_tick) / self.ticks_per_quarter) * (60.0 / cur_bpm)
                cur_tick = te.tick
            cur_bpm = te.bpm
        sec += ((end_tick - cur_tick) / self.ticks_per_quarter) * (60.0 / cur_bpm)
        return sec


def _read_vlq(data: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    for _ in range(4):
        if pos >= len(data):
            raise ValueError("Unexpected EOF while reading VLQ")
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos
    raise ValueError("VLQ exceeds 4 bytes")


def _encode_vlq(val: int) -> bytes:
    if val < 0:
        raise ValueError(f"VLQ value must be non-negative, got {val}")
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.reverse()
    return bytes(out)


def parse_midi_bytes(data: bytes, apply_sustain: bool = True) -> MidiPiece:
    """Parse Standard MIDI File bytes into a MidiPiece."""
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Invalid MIDI file: missing MThd header")

    header_len = struct.unpack(">I", data[4:8])[0]
    fmt, num_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        # SMPTE timecode fallback: approximate 480 TPQ
        ticks_per_quarter = 480
    else:
        ticks_per_quarter = max(1, division)

    pos = 8 + header_len
    notes: List[MidiNote] = []
    tempos: List[TempoEvent] = []
    time_sigs: List[TimeSigEvent] = []

    for _ in range(num_tracks):
        if pos + 8 > len(data):
            break
        chunk_id = data[pos : pos + 4]
        chunk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        pos += 8
        track_end = min(len(data), pos + chunk_len)
        if chunk_id != b"MTrk":
            pos = track_end
            continue

        tick = 0
        running_status = 0
        # Active notes: (channel, pitch) -> list of (start_tick, velocity)
        active: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        # Notes released while sustain pedal (CC64 >= 64) is held on channel
        sustained: Dict[int, List[Tuple[int, int, int]]] = {}  # ch -> [(start_tick, pitch, vel)]
        pedal_down: Dict[int, bool] = {}

        while pos < track_end:
            delta, pos = _read_vlq(data, pos)
            tick += delta
            if pos >= track_end:
                break

            status = data[pos]
            if status < 0x80:
                if running_status == 0:
                    raise ValueError(f"Data byte {status:#x} without running status at offset {pos}")
                status = running_status
            else:
                pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                # Meta event
                if pos >= track_end:
                    break
                meta_type = data[pos]
                pos += 1
                length, pos = _read_vlq(data, pos)
                meta_data = data[pos : pos + length]
                pos += length
                if meta_type == 0x51 and len(meta_data) == 3:
                    us_per_quarter = (meta_data[0] << 16) | (meta_data[1] << 8) | meta_data[2]
                    if us_per_quarter > 0:
                        tempos.append(TempoEvent(tick, 60_000_000.0 / us_per_quarter))
                elif meta_type == 0x58 and len(meta_data) >= 2:
                    num = meta_data[0]
                    denom = 1 << meta_data[1]
                    if num > 0 and denom > 0:
                        time_sigs.append(TimeSigEvent(tick, num, denom))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                # SysEx event
                length, pos = _read_vlq(data, pos)
                pos += length
            elif status >= 0xF1:
                # System common / realtime (rare in SMF)
                if status in (0xF1, 0xF3):
                    pos += 1
                elif status == 0xF2:
                    pos += 2
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    pos += 1
                else:
                    if pos + 2 > track_end:
                        break
                    d1 = data[pos]
                    d2 = data[pos + 1]
                    pos += 2

                    if msg_type == 0x90 and d2 > 0:
                        # Note On
                        key = (ch, d1)
                        # If re-struck while sustained, close prior sustained note first
                        if apply_sustain and ch != 9 and ch in sustained:
                            kept = []
                            for st, sp, sv in sustained[ch]:
                                if sp == d1:
                                    notes.append(MidiNote(st, max(st + 1, tick), sp, sv, ch, False))
                                else:
                                    kept.append((st, sp, sv))
                            sustained[ch] = kept
                        active.setdefault(key, []).append((tick, d2))
                    elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                        # Note Off
                        key = (ch, d1)
                        stack = active.get(key)
                        if stack:
                            start_t, vel = stack.pop(0)
                            if apply_sustain and ch != 9 and pedal_down.get(ch, False):
                                sustained.setdefault(ch, []).append((start_t, d1, vel))
                            else:
                                notes.append(
                                    MidiNote(
                                        start_tick=start_t,
                                        end_tick=max(start_t + 1, tick),
                                        pitch=d1,
                                        velocity=vel,
                                        channel=ch,
                                        is_drum=(ch == 9),
                                    )
                                )
                    elif msg_type == 0xB0 and d1 == 64 and apply_sustain and ch != 9:
                        # Sustain pedal CC64
                        is_down = d2 >= 64
                        was_down = pedal_down.get(ch, False)
                        pedal_down[ch] = is_down
                        if was_down and not is_down and ch in sustained:
                            for st, sp, sv in sustained[ch]:
                                notes.append(
                                    MidiNote(st, max(st + 1, tick), sp, sv, ch, False)
                                )
                            sustained[ch] = []

        # Flush any dangling active / sustained notes at end of track
        for (ch, pitch), stack in active.items():
            for start_t, vel in stack:
                end_t = max(start_t + ticks_per_quarter // 4, tick)
                notes.append(MidiNote(start_t, end_t, pitch, vel, ch, ch == 9))
        for ch, items in sustained.items():
            for start_t, pitch, vel in items:
                end_t = max(start_t + ticks_per_quarter // 4, tick)
                notes.append(MidiNote(start_t, end_t, pitch, vel, ch, False))

        pos = track_end

    notes.sort(key=lambda n: (n.start_tick, int(n.is_drum), n.pitch, n.end_tick))
    tempos.sort(key=lambda t: t.tick)
    time_sigs.sort(key=lambda ts: ts.tick)

    # Deduplicate same-tick tempos / time_sigs (keep last at tick)
    dedup_tempos: List[TempoEvent] = []
    for te in tempos:
        if dedup_tempos and dedup_tempos[-1].tick == te.tick:
            dedup_tempos[-1] = te
        else:
            dedup_tempos.append(te)
    if not dedup_tempos:
        dedup_tempos = [TempoEvent(0, 120.0)]

    dedup_ts: List[TimeSigEvent] = []
    for ts in time_sigs:
        if dedup_ts and dedup_ts[-1].tick == ts.tick:
            dedup_ts[-1] = ts
        else:
            dedup_ts.append(ts)
    if not dedup_ts:
        dedup_ts = [TimeSigEvent(0, 4, 4)]

    return MidiPiece(
        ticks_per_quarter=ticks_per_quarter,
        notes=notes,
        tempos=dedup_tempos,
        time_sigs=dedup_ts,
    )


def read_midi(path: Union[str, Path], apply_sustain: bool = True) -> MidiPiece:
    """Read a Standard MIDI File from disk."""
    return parse_midi_bytes(Path(path).read_bytes(), apply_sustain=apply_sustain)


def _build_track(events: List[Tuple[int, int, bytes]]) -> bytes:
    """Build an MTrk chunk from (abs_tick, sort_order, raw_bytes) events."""
    events.sort(key=lambda e: (e[0], e[1]))
    body = bytearray()
    last_tick = 0
    for abs_tick, _, payload in events:
        delta = max(0, abs_tick - last_tick)
        body.extend(_encode_vlq(delta))
        body.extend(payload)
        last_tick = abs_tick
    # End of Track meta event
    body.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def serialize_midi_bytes(piece: MidiPiece) -> bytes:
    """Serialize a MidiPiece into Standard MIDI File Type 1 bytes."""
    tpq = max(1, int(piece.ticks_per_quarter))
    tracks: List[bytes] = []

    # Track 0: Tempo & Time Signature meta track
    meta_events: List[Tuple[int, int, bytes]] = []
    for ts in piece.time_sigs or [TimeSigEvent(0, 4, 4)]:
        denom_pow2 = 0
        d = max(1, ts.denominator)
        while (1 << denom_pow2) < d and denom_pow2 < 7:
            denom_pow2 += 1
        meta_events.append(
            (ts.tick, 0, bytes([0xFF, 0x58, 0x04, ts.numerator & 0xFF, denom_pow2, 24, 8]))
        )
    for te in piece.tempos or [TempoEvent(0, 120.0)]:
        us_per_q = max(1, int(round(60_000_000.0 / max(1.0, te.bpm))))
        meta_events.append(
            (
                te.tick,
                1,
                bytes(
                    [
                        0xFF,
                        0x51,
                        0x03,
                        (us_per_q >> 16) & 0xFF,
                        (us_per_q >> 8) & 0xFF,
                        us_per_q & 0xFF,
                    ]
                ),
            )
        )
    tracks.append(_build_track(meta_events))

    piano_notes = [n for n in piece.notes if not n.is_drum and n.channel != 9]
    drum_notes = [n for n in piece.notes if n.is_drum or n.channel == 9]

    if piano_notes:
        ev: List[Tuple[int, int, bytes]] = [(0, 0, bytes([0xC0, 0x00]))]  # Acoustic Grand Piano
        for n in piano_notes:
            ch = 0 if n.channel == 9 else (n.channel & 0x0F)
            ev.append((n.start_tick, 2, bytes([0x90 | ch, n.pitch & 0x7F, n.velocity & 0x7F])))
            ev.append((n.end_tick, 1, bytes([0x80 | ch, n.pitch & 0x7F, 0])))
        tracks.append(_build_track(ev))

    if drum_notes:
        ev = []
        for n in drum_notes:
            ev.append((n.start_tick, 2, bytes([0x99, n.pitch & 0x7F, n.velocity & 0x7F])))
            ev.append((n.end_tick, 1, bytes([0x89, n.pitch & 0x7F, 0])))
        tracks.append(_build_track(ev))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), tpq)
    return header + b"".join(tracks)


def write_midi(piece: MidiPiece, path: Union[str, Path]) -> Path:
    """Write a MidiPiece to a Standard MIDI File on disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(serialize_midi_bytes(piece))
    return out_path
