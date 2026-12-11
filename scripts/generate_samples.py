#!/usr/bin/env python3
"""Generate 6 playable 8-bar MIDI + WAV continuations from the trained 1.58-bit .mkmd checkpoint.

Loads the exact packed 1.31 MB `monokernel_midi_158bit.mkmd` weights, seeds each track
with a 2-bar musical prompt (3 drum grooves + 3 piano phrases),
generates 8-bar continuations at T=0.85, top_p=0.92, and renders clean playable `.mid` + `.wav`
files into `samples/` (<10 MB total!).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monokernel_midi.dataset import make_demo_drum_piece, make_demo_piano_piece
from monokernel_midi.metrics import evaluate_sequence_musicality, split_tokens_into_bars
from monokernel_midi.midi_io import MidiNote, MidiPiece, TempoEvent, TimeSigEvent, write_midi
from monokernel_midi.model import MonoKernelMidiLM
from monokernel_midi.synth import render_midi_to_wav
from monokernel_midi.tokenizer import BAR_ID, EOS_ID, PAD_ID, RemiMidiTokenizer


def _make_hiphop_seed(bpm: float = 92.0, tpq: int = 480) -> MidiPiece:
    step = tpq // 4
    notes: List[MidiNote] = []
    for b in range(2):
        bt = b * 16 * step
        for s in range(0, 16, 2):
            notes.append(MidiNote(bt + s * step, bt + (s + 1) * step, 42, 80 if s % 4 == 0 else 48, 9, True))
        for s in (0, 7, 10) if b == 0 else (0, 2, 7, 10):
            notes.append(MidiNote(bt + s * step, bt + (s + 1) * step, 36, 112, 9, True))
        for s in (4, 12):
            notes.append(MidiNote(bt + s * step, bt + (s + 1) * step, 38, 112, 9, True))
    notes.sort(key=lambda n: (n.start_tick, n.pitch))
    return MidiPiece(tpq, notes, [TempoEvent(0, bpm)], [TimeSigEvent(0, 4, 4)])


def _make_jazz_seed(bpm: float = 128.0, tpq: int = 480) -> MidiPiece:
    step = tpq // 4
    notes: List[MidiNote] = []
    ride_slots = (0, 4, 7, 8, 12, 15)
    for b in range(2):
        bt = b * 16 * step
        for s in ride_slots:
            vel = 96 if s in (0, 4, 8, 12) else 64
            notes.append(MidiNote(bt + s * step, bt + (s + 1) * step, 51, vel, 9, True))
        for s in (4, 12):
            notes.append(MidiNote(bt + s * step, bt + (s + 1) * step, 44, 64, 9, True))
        notes.append(MidiNote(bt + 0 * step, bt + 1 * step, 36, 80, 9, True))
        notes.append(MidiNote(bt + (10 if b == 0 else 14) * step, bt + (11 if b == 0 else 15) * step, 38, 80, 9, True))
    notes.sort(key=lambda n: (n.start_tick, n.pitch))
    return MidiPiece(tpq, notes, [TempoEvent(0, bpm)], [TimeSigEvent(0, 4, 4)])


def _make_minor_arpeggio_piano_seed(bpm: float = 104.0, tpq: int = 480, shift: int = 0) -> MidiPiece:
    step = tpq // 4
    notes: List[MidiNote] = []
    # 2 bars of D minor -> Bb major lyrical arpeggio
    bars_data = [
        (50, [57, 62, 65, 69, 65, 62, 69, 74]),
        (46, [53, 58, 62, 65, 62, 58, 65, 70]),
    ]
    for b, (bass, arp) in enumerate(bars_data):
        bt = b * 16 * step
        bass += shift
        notes.append(MidiNote(bt, bt + 16 * step, bass, 80, 0, False))
        notes.append(MidiNote(bt, bt + 16 * step, bass - 12, 64, 0, False))
        for idx, p in enumerate(arp):
            st = bt + idx * 2 * step
            notes.append(MidiNote(st, st + 3 * step, p + shift, 80 if idx % 2 == 0 else 64, 0, False))
    notes.sort(key=lambda n: (n.start_tick, n.pitch))
    return MidiPiece(tpq, notes, [TempoEvent(0, bpm)], [TimeSigEvent(0, 4, 4)])


def _trim_to_exact_bars(tokens: Sequence[int], target_bars: int = 10) -> List[int]:
    """Trim a REMI sequence cleanly at `target_bars` bars (e.g., 2 seed bars + 8 generated bars)."""
    out: List[int] = []
    bar_count = 0
    for t in tokens:
        ti = int(t)
        if ti == PAD_ID:
            continue
        if ti == EOS_ID:
            break
        if ti == BAR_ID:
            bar_count += 1
            if bar_count > target_bars:
                break
        out.append(ti)
    out.append(EOS_ID)
    return out


def build_default_prompts(tok: RemiMidiTokenizer, heldout_seeds_path: Optional[Path] = None) -> List[Dict[str, object]]:
    """Build 6 diverse 2-bar prompts (3 drum grooves + 3 piano phrases)."""
    heldout: Dict[str, List[int]] = {}
    if heldout_seeds_path and heldout_seeds_path.exists():
        heldout = json.loads(heldout_seeds_path.read_text())

    def _from_piece(piece: MidiPiece, style: str) -> List[int]:
        seq = tok.encode(piece, style=style, add_bos_eos=True)
        # Drop EOS and append <BAR> to cue bar 3
        if seq and seq[-1] == EOS_ID:
            seq = seq[:-1]
        seq.append(BAR_ID)
        return seq

    return [
        {
            "slug": "01_groove_funk_108bpm",
            "title": "Funky Syncopated Drum Groove",
            "domain": "drums",
            "prompt_tokens": heldout.get("groove_funk") or _from_piece(make_demo_drum_piece(2, 108.0), "funk"),
        },
        {
            "slug": "02_groove_jazz_swing",
            "title": "Jazz Ride & Pocket Groove",
            "domain": "drums",
            "prompt_tokens": heldout.get("groove_jazz") or _from_piece(_make_jazz_seed(128.0), "jazz"),
        },
        {
            "slug": "03_groove_hiphop_pocket",
            "title": "Hip-Hop / Soul Backbeat Groove",
            "domain": "drums",
            "prompt_tokens": heldout.get("groove_hiphop") or _from_piece(_make_hiphop_seed(92.0), "hiphop"),
        },
        {
            "slug": "04_piano_lyrical",
            "title": "Lyrical Piano Arpeggio",
            "domain": "piano",
            "prompt_tokens": heldout.get("maestro_lyrical") or _from_piece(_make_minor_arpeggio_piano_seed(104.0), "classical"),
        },
        {
            "slug": "05_piano_expressive",
            "title": "Expressive Piano Arpeggio",
            "domain": "piano",
            "prompt_tokens": heldout.get("maestro_expressive") or _from_piece(_make_minor_arpeggio_piano_seed(114.0, shift=5), "classical"),
        },
        {
            "slug": "06_piano_chord_progression",
            "title": "Polyphonic C-Maj / A-Min / F / G7 Piano Continuation",
            "domain": "piano",
            "prompt_tokens": _from_piece(make_demo_piano_piece(2, 116.0), "classical"),
        },
    ]


@torch.no_grad()
def generate_all_samples(
    mkmd_path: Path,
    samples_dir: Path,
    heldout_seeds_path: Optional[Path] = None,
    temperature: float = 0.85,
    top_p: float = 0.92,
    sample_rate: int = 22050,
    seed: int = 2025,
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MonoKernelMidiLM.from_packed_mkmd(mkmd_path).to(device)
    model.eval()
    tok = RemiMidiTokenizer()

    prompts = build_default_prompts(tok, heldout_seeds_path=heldout_seeds_path)
    samples_dir.mkdir(parents=True, exist_ok=True)

    pieces: List[Tuple[Dict[str, object], MidiPiece, List[int], int]] = []
    for idx, item in enumerate(prompts):
        torch.manual_seed(seed + idx * 17)
        prompt_toks = list(item["prompt_tokens"])  # type: ignore[arg-type]
        prompt_ids = torch.tensor([prompt_toks], dtype=torch.long, device=device)
        assert prompt_toks.count(BAR_ID) == 3 and prompt_toks[-1] == BAR_ID

        for attempt in range(5):
            output = model.generate(
                prompt_ids,
                max_new_tokens=1440,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.05,
                stop_after_bars=10,
            )[0].cpu().tolist()
            if output.count(BAR_ID) != 11:
                continue
            trimmed = _trim_to_exact_bars(output)
            piece = tok.decode(trimmed)
            numerator, denominator = piece.primary_time_sig
            bar_ticks = piece.ticks_per_quarter * numerator * 4 // denominator
            sounding_bars = {note.start_tick // bar_ticks for note in piece.notes}
            if (
                sounding_bars == set(range(10))
                and all((ts.numerator, ts.denominator) == (numerator, denominator) for ts in piece.time_sigs)
                and all(note.is_drum == (item["domain"] == "drums") for note in piece.notes)
            ):
                pieces.append((item, piece, trimmed, len(prompt_toks)))
                print(f"[decode] {item['slug']}: attempt {attempt + 1}, {len(trimmed)} tokens")
                break
        else:
            raise RuntimeError(f"{item['slug']}: could not sample eight complete, sounding continuation bars")

    def _render_pass(sr: int) -> Tuple[List[Dict[str, object]], int]:
        pass_results: List[Dict[str, object]] = []
        pass_bytes = 0
        for idx, (item, piece, trimmed, n_prompt) in enumerate(pieces):
            metrics = {
                key: value for key, value in evaluate_sequence_musicality(trimmed, tok).items()
                if math.isfinite(value)
            }
            slug = str(item["slug"])
            mid_path = samples_dir / f"{slug}.mid"
            wav_path = samples_dir / f"{slug}.wav"
            write_midi(piece, mid_path)
            audio_stats = render_midi_to_wav(piece, wav_path, sample_rate=sr, seed=seed + idx)

            mid_bytes = mid_path.stat().st_size
            wav_bytes = wav_path.stat().st_size
            pass_bytes += mid_bytes + wav_bytes

            rec = {
                "slug": slug,
                "title": item["title"],
                "domain": item["domain"],
                "prompt_tokens": n_prompt,
                "total_tokens": len(trimmed),
                "bars": len(split_tokens_into_bars(trimmed)),
                "seed_bars": 2,
                "continuation_bars": 8,
                "num_notes": len(piece.notes),
                "midi_file": f"samples/{slug}.mid",
                "wav_file": f"samples/{slug}.wav",
                "midi_bytes": mid_bytes,
                "wav_bytes": wav_bytes,
                "duration_sec": round(audio_stats["duration_sec"], 2),
                "metrics": metrics,
            }
            pass_results.append(rec)
        return pass_results, pass_bytes

    used_sr = sample_rate
    results, total_bytes = _render_pass(used_sr)
    if total_bytes >= 10_000_000 and used_sr > 16000:
        print(f"[info] Total WAV+MID size {total_bytes/1048576:.2f} MiB exceeds 10 MB; re-rendering at 16000 Hz stereo...")
        used_sr = 16000
        results, total_bytes = _render_pass(used_sr)

    if total_bytes >= 10_000_000:
        raise RuntimeError(f"Sample files exceed 10 MB: {total_bytes:,} bytes")

    for idx, rec in enumerate(results):
        metrics = rec["metrics"]  # type: ignore[assignment]
        print(
            f"[sample {idx+1}/6] {rec['slug']:28s} | {rec['bars']:2d} bars | {rec['num_notes']:3d} notes | "
            f"{rec['duration_sec']:5.1f}s | {rec['wav_bytes']/1024:.0f} KB | "
            f"groove_sim={metrics.get('adj_bar_groove_sim', 0):.2f} | "
            f"in_scale={metrics.get('in_scale_ratio', float('nan')):.2f}"
        )

    manifest = {
        "checkpoint": str(mkmd_path),
        "checkpoint_bytes": mkmd_path.stat().st_size,
        "temperature": temperature,
        "top_p": top_p,
        "sample_rate": used_sr,
        "total_samples_bytes": total_bytes,
        "total_samples_mb": round(total_bytes / 1048576.0, 3),
        "samples": results,
    }
    (samples_dir / "samples_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[done] Generated 6 .mid + .wav samples in {samples_dir} (total {total_bytes/1048576:.2f} MB)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate playable .mid + .wav demos from 1.58-bit .mkmd")
    parser.add_argument("--mkmd", type=Path, default=Path("checkpoints/monokernel_midi_158bit.mkmd"))
    parser.add_argument("--samples-dir", type=Path, default=Path("samples"))
    parser.add_argument("--heldout-seeds", type=Path, default=Path("samples/heldout_seeds.json"))
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    generate_all_samples(
        mkmd_path=args.mkmd,
        samples_dir=args.samples_dir,
        heldout_seeds_path=args.heldout_seeds,
        temperature=args.temperature,
        top_p=args.top_p,
        sample_rate=args.sample_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
