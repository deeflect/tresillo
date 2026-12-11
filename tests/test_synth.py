"""Unit tests for the pure-NumPy Acoustic Piano + GM Drum Kit WAV synthesizer."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import wave

from monokernel_midi.dataset import make_demo_drum_piece, make_demo_piano_piece
from monokernel_midi.synth import render_midi_to_wav


class TestSynth(unittest.TestCase):
    def test_render_piano_and_drum_wavs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_wav = Path(tmp) / "piano.wav"
            d_wav = Path(tmp) / "drums.wav"
            p_stats = render_midi_to_wav(make_demo_piano_piece(bars=2, bpm=120.0), p_wav, sample_rate=22050)
            d_stats = render_midi_to_wav(make_demo_drum_piece(bars=2, bpm=120.0), d_wav, sample_rate=22050)

            for wav_path, st in ((p_wav, p_stats), (d_wav, d_stats)):
                self.assertTrue(wav_path.exists())
                self.assertGreater(st["duration_sec"], 3.5)
                self.assertGreater(st["rms"], 0.04)
                self.assertLessEqual(st["peak"], 0.91)
                with wave.open(str(wav_path), "rb") as wf:
                    self.assertEqual(wf.getnchannels(), 2)
                    self.assertEqual(wf.getsampwidth(), 2)
                    self.assertEqual(wf.getframerate(), 22050)


if __name__ == "__main__":
    unittest.main()
