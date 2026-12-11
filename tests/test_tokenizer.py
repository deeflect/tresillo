import random
import unittest

from monokernel_midi.dataset import make_demo_drum_piece, make_demo_piano_piece, slice_token_windows
from monokernel_midi.midi_io import (
    MidiNote,
    MidiPiece,
    TempoEvent,
    TimeSigEvent,
    parse_midi_bytes,
    serialize_midi_bytes,
)
from monokernel_midi.tokenizer import (
    BAR_ID,
    BOS_ID,
    EOS_ID,
    VOCAB_SIZE,
    RemiMidiTokenizer,
    TokenizerConfig,
)


class TestRemiMidiTokenizer(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = RemiMidiTokenizer(TokenizerConfig(grid_per_bar=16))

    def test_exact_vocab_size_and_uniqueness(self) -> None:
        self.assertEqual(VOCAB_SIZE, 512)
        self.assertEqual(self.tok.vocab_size, 512)
        self.assertLessEqual(self.tok.vocab_size, 1024)
        self.assertEqual(len(self.tok.id_to_token), 512)
        self.assertEqual(len(set(self.tok.id_to_token)), 512)
        # Verify required REMI groups exist
        for name in ("<BAR>", "POS_0", "POS_15", "PITCH_21", "PITCH_108",
                     "DRUM_36", "DRUM_38", "VEL_0", "VEL_7", "DUR_0", "DUR_15",
                     "TEMPO_118", "CHORD_C_maj", "CHORD_A_min", "CHORD_G_7"):
            self.assertIn(name, self.tok.token_to_id)

    def test_lossless_roundtrip_grid_aligned_piano_and_drums(self) -> None:
        # Tempo 118 and 108 are exact TEMPO_BINS centers (48 + 5*14 = 118, 48 + 5*12 = 108)
        for piece, style in (
            (make_demo_piano_piece(bars=4, bpm=118.0), "classical"),
            (make_demo_drum_piece(bars=4, bpm=108.0), "funk"),
        ):
            tokens = self.tok.encode(piece, style=style)
            self.assertTrue(all(0 <= t < VOCAB_SIZE for t in tokens))
            self.assertEqual(tokens[0], BOS_ID)
            self.assertEqual(tokens[-1], EOS_ID)

            decoded = self.tok.decode(tokens)
            # Full MIDI file serialization round-trip too!
            re_parsed = parse_midi_bytes(serialize_midi_bytes(decoded))

            self.assertEqual(len(re_parsed.notes), len(piece.notes))
            self.assertAlmostEqual(re_parsed.primary_bpm, piece.primary_bpm, places=1)
            for orig, rec in zip(piece.notes, re_parsed.notes):
                self.assertEqual(orig.start_tick, rec.start_tick)
                self.assertEqual(orig.end_tick, rec.end_tick)
                self.assertEqual(orig.pitch, rec.pitch)
                self.assertEqual(orig.velocity, rec.velocity)
                self.assertEqual(orig.is_drum, rec.is_drum)

            rep = self.tok.round_trip_report(piece)
            self.assertEqual(rep["token_idempotent"], 1.0)
            self.assertEqual(rep["pitch_exact_ratio"], 1.0)
            self.assertEqual(rep["max_onset_err_16ths"], 0.0)
            self.assertEqual(rep["max_vel_err"], 0.0)

    def test_chord_detection_on_progression(self) -> None:
        piano = make_demo_piano_piece(bars=4, bpm=118.0)
        tokens = self.tok.encode(piano, style="classical")
        names = self.tok.tokens_to_names(tokens)
        chords = [n for n in names if n.startswith("CHORD_")]
        self.assertEqual(chords, ["CHORD_C_maj", "CHORD_A_min", "CHORD_F_maj", "CHORD_G_7"])

    def test_unquantized_human_midi_idempotency_and_bounded_error(self) -> None:
        rng = random.Random(42)
        notes = []
        for i in range(48):
            base_start = i * 120
            jitter = rng.randint(-25, 25)
            st = max(0, base_start + jitter)
            dur = rng.randint(80, 500)
            pitch = rng.randint(36, 90)
            vel = rng.randint(20, 125)
            notes.append(MidiNote(st, st + dur, pitch, vel, channel=0, is_drum=False))
        piece = MidiPiece(480, notes, [TempoEvent(0, 122.3)], [TimeSigEvent(0, 4, 4)])

        rep = self.tok.round_trip_report(piece)
        self.assertEqual(rep["token_idempotent"], 1.0)
        self.assertEqual(rep["pitch_exact_ratio"], 1.0)
        # Onset error must be <= 0.5 of a 16th-note grid step
        self.assertLessEqual(rep["max_onset_err_16ths"], 0.51)
        # 8 velocity bins spaced by 16 -> max nearest-bin error <= 8
        self.assertLessEqual(rep["max_vel_err"], 8.0)

    def test_decoder_resilience_to_noisy_sampled_tokens(self) -> None:
        # Stray VEL/DUR, consecutive pitches without VEL, missing BAR before first note
        noisy = [BOS_ID, 200, 210, 48 + 39, 48 + 43, BAR_ID, 16 + 4, 136 + 9, EOS_ID]
        decoded = self.tok.decode(noisy)
        self.assertEqual(len(decoded.notes), 3)
        self.assertEqual(decoded.notes[0].pitch, 60)
        self.assertEqual(decoded.notes[1].pitch, 64)
        self.assertTrue(decoded.notes[2].is_drum)
        self.assertEqual(decoded.notes[2].pitch, 36)

    def test_bar_aligned_window_slicing(self) -> None:
        piano = make_demo_piano_piece(bars=24, bpm=118.0)
        tokens = self.tok.encode(piano, style="classical")
        windows = slice_token_windows(tokens, window_len=256, stride=128)
        self.assertGreater(len(windows), 2)
        for w in windows:
            self.assertLessEqual(len(w), 256)
            self.assertIn(BAR_ID, w)


if __name__ == "__main__":
    unittest.main()
