import struct
import tempfile
import unittest
from pathlib import Path

from monokernel_midi.dataset import make_demo_drum_piece, make_demo_piano_piece
from monokernel_midi.midi_io import (
    MidiNote,
    MidiPiece,
    TempoEvent,
    TimeSigEvent,
    parse_midi_bytes,
    read_midi,
    serialize_midi_bytes,
    write_midi,
)


class TestMidiIO(unittest.TestCase):
    def test_piano_and_drum_file_roundtrip(self) -> None:
        piano = make_demo_piano_piece(bars=4, bpm=118.0)
        drums = make_demo_drum_piece(bars=4, bpm=108.0)

        for piece in (piano, drums):
            raw = serialize_midi_bytes(piece)
            parsed = parse_midi_bytes(raw)
            self.assertEqual(parsed.ticks_per_quarter, piece.ticks_per_quarter)
            self.assertEqual(len(parsed.notes), len(piece.notes))
            self.assertAlmostEqual(parsed.primary_bpm, piece.primary_bpm, places=2)
            self.assertEqual(parsed.primary_time_sig, piece.primary_time_sig)
            for a, b in zip(piece.notes, parsed.notes):
                self.assertEqual((a.start_tick, a.end_tick, a.pitch, a.velocity, a.is_drum),
                                 (b.start_tick, b.end_tick, b.pitch, b.velocity, b.is_drum))

    def test_disk_write_and_read_duo(self) -> None:
        piano = make_demo_piano_piece(bars=2, bpm=120.0)
        drums = make_demo_drum_piece(bars=2, bpm=120.0)
        duo = MidiPiece(
            ticks_per_quarter=480,
            notes=sorted(piano.notes + drums.notes, key=lambda n: (n.start_tick, int(n.is_drum), n.pitch)),
            tempos=[TempoEvent(0, 120.0)],
            time_sigs=[TimeSigEvent(0, 4, 4)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "duo.mid"
            write_midi(duo, p)
            loaded = read_midi(p)
            self.assertEqual(len(loaded.notes), len(duo.notes))
            self.assertTrue(any(n.is_drum for n in loaded.notes))
            self.assertTrue(any(not n.is_drum for n in loaded.notes))

    def test_running_status_and_sustain_pedal(self) -> None:
        # Hand-craft a minimal SMF Type 0 with running status + CC64 sustain pedal
        # t=0: CC64=127 (pedal down)
        # t=0: Note On C4 (60, vel=90)
        # t=120: Running status Note On C4 (60, vel=0 -> Note Off, held by sustain!)
        # t=480: CC64=0 (pedal up -> releases C4 at t=480!)
        trk = bytearray()
        trk += b"\x00\xB0\x40\x7F"        # t=0, ch0 CC64=127
        trk += b"\x00\x90\x3C\x5A"        # t=0, Note On 60 vel 90
        trk += b"\x78\x3C\x00"            # delta=120, running status 0x90, pitch 60 vel 0
        trk += b"\x82\x68\xB0\x40\x00"    # delta=360 (0x82 0x68), ch0 CC64=0 -> abs t=480
        trk += b"\x00\xFF\x2F\x00"        # End of Track
        header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        raw = header + b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)

        piece_sustained = parse_midi_bytes(raw, apply_sustain=True)
        self.assertEqual(len(piece_sustained.notes), 1)
        self.assertEqual(piece_sustained.notes[0].start_tick, 0)
        self.assertEqual(piece_sustained.notes[0].end_tick, 480)

        piece_raw = parse_midi_bytes(raw, apply_sustain=False)
        self.assertEqual(piece_raw.notes[0].end_tick, 120)


if __name__ == "__main__":
    unittest.main()
