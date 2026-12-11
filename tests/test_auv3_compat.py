"""Verify Apple AUv3 Swift & Metal shader compilation + MKMD0001 header ABI compatibility."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from monokernel_midi.architecture import MonoKernelMidiConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
AUV3_DIR = REPO_ROOT / "auv3_swift"


class TestAuv3Compatibility(unittest.TestCase):
    def test_mkmd_header_exact_60_byte_abi(self) -> None:
        cfg = MonoKernelMidiConfig(body_pack_mode="ternary_2bit")
        raw = cfg.pack_header_bytes()
        self.assertEqual(len(raw), 60)
        self.assertTrue(raw.startswith(b"MKMD0001"))
        unpacked = MonoKernelMidiConfig.unpack_header_bytes(raw)
        self.assertEqual(unpacked.vocab_size, cfg.vocab_size)
        self.assertEqual(unpacked.d_model, cfg.d_model)
        self.assertEqual(unpacked.n_layers, cfg.n_layers)
        self.assertEqual(unpacked.body_pack_mode, "ternary_2bit")

    @unittest.skipUnless(shutil.which("swiftc"), "swiftc not installed")
    def test_swift_auv3_typechecks_cleanly(self) -> None:
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        cmd = [
            "swiftc",
            "-typecheck",
            "-sdk",
            sdk,
            str(AUV3_DIR / "LockFreeRingBuffer.swift"),
            str(AUV3_DIR / "MonoKernelMidiEngine.swift"),
            str(AUV3_DIR / "AudioUnitViewController.swift"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=f"swiftc failed:\n{res.stderr}\n{res.stdout}")

    @unittest.skipUnless(shutil.which("xcrun"), "xcrun not installed")
    def test_metal_persistent_kernel_compiles_cleanly(self) -> None:
        metal_bin = subprocess.run(["xcrun", "-f", "metal"], capture_output=True, text=True)
        if metal_bin.returncode != 0:
            self.skipTest("Apple Metal toolchain not installed")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_air = Path(tmpdir) / "MonoKernelMidi.air"
            res = subprocess.run(
                ["xcrun", "metal", "-c", str(AUV3_DIR / "MonoKernelMidi.metal"), "-o", str(out_air)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=f"metal compile failed:\n{res.stderr}\n{res.stdout}")
            self.assertGreater(out_air.stat().st_size, 1024)


if __name__ == "__main__":
    unittest.main()
