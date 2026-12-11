import unittest

import numpy as np

from monokernel_midi.architecture import (
    MKMD_MAGIC,
    MonoKernelMidiConfig,
    compute_footprint,
    compute_roofline,
    format_architecture_summary,
    layer_linear_shapes,
    pack_ternary_2bit,
    pack_ternary_5perbyte,
    quantize_pack_int4,
    quantize_ternary_absmean,
    unpack_dequant_int4,
    unpack_ternary_2bit,
    unpack_ternary_5perbyte,
)


class TestArchitectureAndPacking(unittest.TestCase):
    def test_ternary_5perbyte_and_2bit_bit_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(1234)
        for shape in ((256, 256), (1024, 256), (37, 19), (1, 1), (5, 7)):
            w = rng.standard_normal(shape).astype(np.float32)
            w_q, scales = quantize_ternary_absmean(w)
            self.assertEqual(scales.dtype, np.float16)
            self.assertEqual(scales.shape, (shape[0],))
            self.assertTrue(set(np.unique(w_q).tolist()).issubset({-1, 0, 1}))

            p5 = pack_ternary_5perbyte(w_q)
            u5 = unpack_ternary_5perbyte(p5, shape)
            np.testing.assert_array_equal(w_q, u5)

            p2 = pack_ternary_2bit(w_q)
            u2 = unpack_ternary_2bit(p2, shape)
            np.testing.assert_array_equal(w_q, u2)

    def test_int4_group_pack_unpack_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        w = rng.normal(0.0, 0.05, size=(512, 256)).astype(np.float32)
        packed, scales = quantize_pack_int4(w, group_size=128)
        self.assertEqual(len(packed), (512 * 256) // 2)
        self.assertEqual(scales.shape, ((512 * 256) // 128,))
        deq = unpack_dequant_int4(packed, scales, w.shape, group_size=128)
        # Relative L2 error for 4-bit symmetric quantization of Gaussian weights is ~8-10%
        rel_err = np.linalg.norm(w - deq) / np.linalg.norm(w)
        self.assertLess(rel_err, 0.12)

    def test_simulated_full_model_pack_matches_footprint_exact_bytes(self) -> None:
        rng = np.random.default_rng(99)
        for pack_mode in ("ternary_5perbyte", "ternary_2bit"):
            cfg = MonoKernelMidiConfig(
                vocab_size=512,
                d_model=256,
                n_layers=6,
                n_heads=4,
                n_kv_heads=2,
                d_ff=1024,
                max_seq_len=512,
                body_pack_mode=pack_mode,  # type: ignore[arg-type]
            )
            packer = pack_ternary_5perbyte if pack_mode == "ternary_5perbyte" else pack_ternary_2bit
            buf = bytearray()
            hdr = cfg.pack_header_bytes()
            self.assertTrue(hdr.startswith(MKMD_MAGIC))
            buf.extend(hdr)

            # Embedding (4-bit)
            p_emb, s_emb = quantize_pack_int4(rng.standard_normal((cfg.vocab_size, cfg.d_model)), cfg.head_group_size)
            buf.extend(p_emb)
            buf.extend(s_emb.tobytes())

            # 6 layers
            shapes = layer_linear_shapes(cfg)
            for _ in range(cfg.n_layers):
                buf.extend(np.ones(cfg.d_model, dtype=np.float16).tobytes())  # attn_norm
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    wq, sc = quantize_ternary_absmean(rng.standard_normal(shapes[name]))
                    buf.extend(packer(wq))
                    buf.extend(sc.tobytes())
                if cfg.use_subln:
                    buf.extend(np.ones(cfg.d_model, dtype=np.float16).tobytes())

                buf.extend(np.ones(cfg.d_model, dtype=np.float16).tobytes())  # ffn_norm
                for name in ("gate_proj", "up_proj", "down_proj"):
                    wq, sc = quantize_ternary_absmean(rng.standard_normal(shapes[name]))
                    buf.extend(packer(wq))
                    buf.extend(sc.tobytes())
                if cfg.use_subln:
                    buf.extend(np.ones(cfg.d_ff, dtype=np.float16).tobytes())

            # Final norm + LM head
            buf.extend(np.ones(cfg.d_model, dtype=np.float16).tobytes())
            p_head, s_head = quantize_pack_int4(rng.standard_normal((cfg.vocab_size, cfg.d_model)), cfg.head_group_size)
            buf.extend(p_head)
            buf.extend(s_head.tobytes())

            fp = compute_footprint(cfg)
            self.assertEqual(len(buf), fp.total_packed_bytes)

    def test_tiny_vocab_physics_and_sub_half_ms_roofline(self) -> None:
        cfg_midi = MonoKernelMidiConfig(vocab_size=512, d_model=256, n_layers=6, n_heads=4, n_kv_heads=2, d_ff=1024)
        cfg_eng = MonoKernelMidiConfig(vocab_size=16384, d_model=256, n_layers=6, n_heads=4, n_kv_heads=2, d_ff=1024)

        fp_midi = compute_footprint(cfg_midi)
        fp_eng = compute_footprint(cfg_eng)

        # MIDI spends ~90%+ on 6 deep layers; English spends >65% on vocab head!
        self.assertGreater(fp_midi.body_fraction_pct, 88.0)
        self.assertLess(fp_midi.vocab_fraction_pct, 12.0)
        self.assertGreater(fp_eng.vocab_fraction_pct, 65.0)

        # Total resident working set (packed weights + 512-tok FP16 KV cache) fits inside 2.0-3.2 MB!
        self.assertGreater(fp_midi.total_working_set_mb, 2.0)
        self.assertLess(fp_midi.total_working_set_mb, 3.2)
        self.assertLess(fp_midi.total_packed_mb, 1.8)

        # Roofline latency < 0.5 ms per 32-token bar on BOTH Apple M4 and Apple A18 Pro SLC!
        roof = compute_roofline(cfg_midi, tokens_per_bar=32, avg_kv_len=256)
        self.assertLess(roof["apple_m4_slc"].ms_per_32tok_bar, 0.25)
        self.assertLess(roof["apple_a18_pro_slc"].ms_per_32tok_bar, 0.35)
        self.assertGreater(roof["apple_m4_slc"].headroom_vs_64smp_buffer, 5.0)

        summary = format_architecture_summary(cfg_midi)
        self.assertIn("MonoKernel-MIDI", summary)


if __name__ == "__main__":
    unittest.main()
