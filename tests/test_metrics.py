"""Unit tests for musical evaluation metrics and packed .mkmd round-trip logit parity."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
    from monokernel_midi.model import MonoKernelMidiLM
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    MonoKernelMidiLM = None  # type: ignore[assignment]
    HAS_TORCH = False

from monokernel_midi.architecture import MonoKernelMidiConfig
from monokernel_midi.dataset import make_demo_drum_piece, make_demo_piano_piece
from monokernel_midi.metrics import (
    evaluate_lm_nll,
    evaluate_sequence_musicality,
)
from monokernel_midi.tokenizer import BAR_ID, EOS_ID, RemiMidiTokenizer


class TestMetricsAndMkmdParity(unittest.TestCase):
    def test_demo_piano_high_scale_coherence_and_syntax(self) -> None:
        tok = RemiMidiTokenizer()
        piece = make_demo_piano_piece(bars=8)
        seq = tok.encode(piece, style="classical", add_bos_eos=True)
        m = evaluate_sequence_musicality(seq, tok)
        self.assertGreaterEqual(m["in_scale_ratio"], 0.99)
        self.assertGreaterEqual(m["mean_polyphony"], 4.0)
        self.assertEqual(m["pos_monotonic_ratio"], 1.0)
        self.assertEqual(m["note_syntax_valid_ratio"], 1.0)
        self.assertGreaterEqual(m["chord_tone_agreement"], 0.70)

    def test_demo_drum_groove_consistency(self) -> None:
        tok = RemiMidiTokenizer()
        piece = make_demo_drum_piece(bars=8)
        seq = tok.encode(piece, style="funk", add_bos_eos=True)
        m = evaluate_sequence_musicality(seq, tok)
        self.assertGreaterEqual(m["adj_bar_groove_sim"], 0.99)
        self.assertGreaterEqual(m["backbeat_ratio"], 0.99)
        self.assertGreaterEqual(m["downbeat_ratio"], 0.99)
        self.assertEqual(m["note_syntax_valid_ratio"], 1.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local python3")
    def test_mkmd_export_reload_logit_parity(self) -> None:
        reloaded_by_mode = {}
        for pack_mode in ("ternary_5perbyte", "ternary_2bit"):
            torch.manual_seed(42)
            cfg = MonoKernelMidiConfig(
                vocab_size=512,
                d_model=128,
                n_layers=2,
                n_heads=4,
                n_kv_heads=2,
                d_ff=256,
                max_seq_len=64,
                body_pack_mode=pack_mode,
                dropout=0.0,
            )
            model = MonoKernelMidiLM(cfg)
            model.eval()
            model.set_quant_mode("bitnet_158", "int4", qat_alpha=1.0)

            x = torch.randint(1, 512, (2, 32))
            with torch.no_grad():
                logits_qat, _, _ = model(x)

            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / f"test_{pack_mode}.mkmd"
                model.export_packed_mkmd(p, pack_mode=pack_mode)
                reloaded = MonoKernelMidiLM.from_packed_mkmd(p)
                with torch.no_grad():
                    logits_mkmd, _, _ = reloaded(x)

            diff = (logits_qat - logits_mkmd).abs()
            mean_diff = float(diff.mean().item())
            max_diff = float(diff.max().item())
            # FP16 scale storage in .mkmd vs FP32 scales in PyTorch STE + INT8 activation rounding
            self.assertLess(mean_diff, 6e-3, f"pack_mode={pack_mode} mean_diff={mean_diff}")
            self.assertLess(max_diff, 6e-2, f"pack_mode={pack_mode} max_diff={max_diff}")
            reloaded_by_mode[pack_mode] = logits_mkmd

        # 5-per-byte and 2-bit SIMD packings represent identical ternary weights & FP16 scales
        exact_pack_diff = float((reloaded_by_mode["ternary_5perbyte"] - reloaded_by_mode["ternary_2bit"]).abs().max().item())
        self.assertEqual(exact_pack_diff, 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local python3")
    def test_evaluate_lm_nll_runs(self) -> None:
        torch.manual_seed(0)
        cfg = MonoKernelMidiConfig(d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=128, max_seq_len=32, dropout=0.0)
        model = MonoKernelMidiLM(cfg)
        windows = np.random.randint(1, 512, size=(8, 32), dtype=np.uint16)
        res = evaluate_lm_nll(model, windows, batch_size=4, use_amp=False)
        self.assertGreater(res["nll"], 4.0)
        self.assertGreater(res["perplexity"], 50.0)
        self.assertEqual(res["num_tokens"], 8 * 31)


    @unittest.skipUnless(HAS_TORCH, "PyTorch is unavailable")
    def test_bar_bounded_generation_preserves_a_long_seed(self) -> None:
        cfg = MonoKernelMidiConfig(d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=8)
        model = MonoKernelMidiLM(cfg)
        prompt = [1, BAR_ID, 24, 56, 61, BAR_ID, 24, 59, 61, BAR_ID]
        logits = torch.zeros(1, 1, cfg.vocab_size)
        logits[0, 0, EOS_ID] = 10
        logits[0, 0, BAR_ID] = 5

        with patch.object(model.lm_head, "forward", return_value=logits):
            result = model.generate(
                torch.tensor(prompt), max_new_tokens=4, temperature=0,
                repetition_penalty=1, stop_after_bars=4,
            )

        self.assertEqual(result.tolist(), [prompt + [BAR_ID, BAR_ID]])
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
