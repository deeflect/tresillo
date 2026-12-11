"""Legal, openly downloadable MIDI dataset pipeline for MonoKernel-MIDI.

Verified legal open datasets (Google Magenta):
  1. Groove MIDI Dataset v1.0.0 — License: CC-BY-4.0
     https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip (~3.2 MB)
  2. MAESTRO v3.0.0 (MIDI-only) — License: CC-BY-NC-SA 4.0
     https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip (~57 MB)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import urllib.request
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .midi_io import MidiNote, MidiPiece, TempoEvent, TimeSigEvent, read_midi
from .tokenizer import BAR_ID, RemiMidiTokenizer


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    url: str
    license_id: str
    homepage: str
    approx_mb: float
    kind: str  # "drums" or "piano"


LEGAL_DATASETS: Dict[str, DatasetSpec] = {
    "groove": DatasetSpec(
        name="Google Magenta Groove MIDI Dataset v1.0.0",
        url="https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip",
        license_id="CC-BY-4.0",
        homepage="https://magenta.tensorflow.org/datasets/groove",
        approx_mb=3.2,
        kind="drums",
    ),
    "maestro": DatasetSpec(
        name="Google Magenta MAESTRO v3.0.0 (MIDI-only)",
        url="https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip",
        license_id="CC-BY-NC-SA-4.0",
        homepage="https://magenta.tensorflow.org/datasets/maestro",
        approx_mb=57.0,
        kind="piano",
    ),
}


def download_and_extract(dataset_key: str, data_root: Path) -> Path:
    """Download and extract a verified legal MIDI dataset cleanly."""
    if dataset_key not in LEGAL_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Allowed: {list(LEGAL_DATASETS)}")
    spec = LEGAL_DATASETS[dataset_key]
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / f"{dataset_key}.zip"
    extract_dir = data_root / dataset_key

    if extract_dir.exists() and any(extract_dir.rglob("*.mid*")):
        return extract_dir

    if not zip_path.exists():
        print(f"[dataset] Downloading {spec.name} ({spec.license_id}, ~{spec.approx_mb:.1f} MB)...")
        urllib.request.urlretrieve(spec.url, zip_path)

    print(f"[dataset] Extracting {zip_path} -> {extract_dir}...")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def _collect_groove_entries(extract_dir: Path) -> List[Tuple[Path, str, str]]:
    """Return list of (midi_path, split, style) from Groove MIDI info.csv."""
    csv_files = list(extract_dir.rglob("info.csv"))
    entries: List[Tuple[Path, str, str]] = []
    if csv_files:
        csv_path = csv_files[0]
        base = csv_path.parent
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel = row.get("midi_filename", "").strip()
                if not rel:
                    continue
                p = base / rel
                if not p.exists():
                    continue
                split = row.get("split", "train").strip().lower()
                if split not in ("train", "validation", "test"):
                    split = "train"
                style = row.get("style", "other").strip().split("/")[0]
                entries.append((p, split, style))
    else:
        for idx, p in enumerate(sorted(extract_dir.rglob("*.mid*"))):
            split = "test" if idx % 10 == 0 else ("validation" if idx % 10 == 1 else "train")
            entries.append((p, split, "other"))
    return entries


def _collect_maestro_entries(
    extract_dir: Path,
    max_files_per_split: Optional[Dict[str, int]] = None,
) -> List[Tuple[Path, str, str]]:
    """Return list of (midi_path, split, style) from MAESTRO v3 CSV."""
    csv_files = list(extract_dir.rglob("maestro-v3.0.0.csv"))
    entries: List[Tuple[Path, str, str]] = []
    counts: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    if csv_files:
        csv_path = csv_files[0]
        base = csv_path.parent
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel = row.get("midi_filename", "").strip()
                if not rel:
                    continue
                p = base / rel
                if not p.exists():
                    continue
                split = row.get("split", "train").strip().lower()
                if split not in counts:
                    split = "train"
                if max_files_per_split and counts[split] >= max_files_per_split.get(split, 10**9):
                    continue
                counts[split] += 1
                entries.append((p, split, "classical"))
    return entries


def transpose_piano_piece(piece: MidiPiece, semitones: int) -> MidiPiece:
    """Transpose melodic/piano notes safely while leaving GM drum notes untouched."""
    if semitones == 0:
        return piece
    out_notes: List[MidiNote] = []
    for n in piece.notes:
        if n.is_drum or n.channel == 9:
            out_notes.append(n)
        else:
            p = max(21, min(108, n.pitch + semitones))
            out_notes.append(MidiNote(n.start_tick, n.end_tick, p, n.velocity, n.channel, False))
    return MidiPiece(piece.ticks_per_quarter, out_notes, list(piece.tempos), list(piece.time_sigs))


def slice_token_windows(
    tokens: Sequence[int],
    window_len: int = 512,
    stride: int = 256,
    min_tokens: int = 32,
) -> List[List[int]]:
    """Slice long tokenized pieces into bar-aligned training windows."""
    if len(tokens) < min_tokens:
        return []
    if len(tokens) <= window_len:
        return [list(tokens)]

    # Keep header tokens (everything before first BAR_ID) as conditioning prefix for every window
    try:
        first_bar = list(tokens).index(BAR_ID)
    except ValueError:
        first_bar = 0
    header = list(tokens[:first_bar])
    body = list(tokens[first_bar:])
    bar_positions = [i for i, t in enumerate(body) if t == BAR_ID]
    if not bar_positions:
        bar_positions = [0]

    body_budget = max(32, window_len - len(header))
    windows: List[List[int]] = []
    pos = 0
    while pos < len(body):
        # Snap window start to nearest BAR_ID at or after pos
        bar_start = next((b for b in bar_positions if b >= pos), pos)
        chunk = header + body[bar_start : bar_start + body_budget]
        if len(chunk) >= min_tokens:
            windows.append(chunk)
        if bar_start + body_budget >= len(body):
            break
        pos = bar_start + stride
    return windows


def prepare_tokenized_corpus(
    data_root: Path,
    out_dir: Path,
    datasets: Sequence[str] = ("groove", "maestro"),
    tokenizer: Optional[RemiMidiTokenizer] = None,
    maestro_max_files: Optional[Dict[str, int]] = None,
    piano_transpose_shifts: Sequence[int] = (0,),
    window_len: int = 512,
    stride: int = 256,
) -> Dict[str, object]:
    """Download, tokenize, and pack Groove MIDI and/or MAESTRO into uint16 train/val/test blobs."""
    tok = tokenizer or RemiMidiTokenizer()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_tokens: Dict[str, List[int]] = {"train": [], "validation": [], "test": []}
    split_windows: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    file_counts: Dict[str, Dict[str, int]] = {}
    errors = 0

    for ds_key in datasets:
        extract_dir = download_and_extract(ds_key, data_root)
        if ds_key == "groove":
            entries = _collect_groove_entries(extract_dir)
        elif ds_key == "maestro":
            entries = _collect_maestro_entries(extract_dir, max_files_per_split=maestro_max_files)
        else:
            continue

        file_counts[ds_key] = {"train": 0, "validation": 0, "test": 0}
        for midi_path, split, style in entries:
            try:
                piece = read_midi(midi_path, apply_sustain=(ds_key == "maestro"))
                if len(piece.notes) < 8:
                    continue
                shifts = piano_transpose_shifts if (ds_key == "maestro" and split == "train") else (0,)
                for sh in shifts:
                    p_use = transpose_piano_piece(piece, sh) if sh != 0 else piece
                    seq = tok.encode(p_use, style=style, add_bos_eos=True)
                    windows = slice_token_windows(seq, window_len=window_len, stride=stride)
                    for w in windows:
                        splits_tokens[split].extend(w)
                        split_windows[split] += 1
                file_counts[ds_key][split] += 1
            except Exception:
                errors += 1

    stats: Dict[str, object] = {
        "datasets": list(datasets),
        "vocab_size": tok.vocab_size,
        "window_len": window_len,
        "file_counts": file_counts,
        "windows": split_windows,
        "tokens": {},
        "parse_errors": errors,
    }
    for split, arr_list in splits_tokens.items():
        arr = np.asarray(arr_list, dtype=np.uint16)
        np.save(out_dir / f"{split}.npy", arr)
        stats["tokens"][split] = int(arr.size)  # type: ignore[index]

    (out_dir / "manifest.json").write_text(json.dumps(stats, indent=2))
    return stats


# ---------------------------------------------------------------------------
# Deterministic offline synthetic MIDI pieces (for unit tests & smoke checks)
# ---------------------------------------------------------------------------

def make_demo_piano_piece(bars: int = 4, bpm: float = 118.0, tpq: int = 480) -> MidiPiece:
    """Create a grid-exact polyphonic C-major / A-minor / F-major / G7 piano progression."""
    step = tpq // 4  # 16th note = 120 ticks
    chords = [
        (48, 55, 60, 64, 67),  # C maj
        (45, 52, 57, 60, 64),  # A min
        (41, 48, 53, 57, 60),  # F maj
        (43, 50, 55, 59, 65),  # G7
    ]
    melody_pattern = [
        (0, 72, 2, 96),
        (4, 76, 2, 80),
        (6, 74, 2, 80),
        (8, 72, 4, 96),
        (12, 67, 4, 64),
    ]
    notes: List[MidiNote] = []
    for b in range(bars):
        bar_tick = b * 16 * step
        chord = chords[b % len(chords)]
        # Half-note chord voicings on beats 1 and 3
        for beat_slot in (0, 8):
            st = bar_tick + beat_slot * step
            for p in chord:
                notes.append(MidiNote(st, st + 8 * step, p, 80, channel=0, is_drum=False))
        # Arpeggiated melody on top
        shift = (b % 4) * 0
        for pos_s, p, dur_s, vel in melody_pattern:
            st = bar_tick + pos_s * step
            notes.append(MidiNote(st, st + dur_s * step, p + shift, vel, channel=0, is_drum=False))
    notes.sort(key=lambda n: (n.start_tick, n.pitch))
    return MidiPiece(tpq, notes, [TempoEvent(0, bpm)], [TimeSigEvent(0, 4, 4)])


def make_demo_drum_piece(bars: int = 4, bpm: float = 108.0, tpq: int = 480) -> MidiPiece:
    """Create a grid-exact funky syncopated GM drum groove (kick=36, snare=38, hihat=42/46)."""
    step = tpq // 4  # 16th note
    notes: List[MidiNote] = []
    kick_slots = (0, 6, 10)
    snare_slots = (4, 12)
    ghost_snare_slots = (7, 15)
    for b in range(bars):
        bar_tick = b * 16 * step
        for s in range(0, 16, 2):
            st = bar_tick + s * step
            hh_pitch = 46 if s == 14 else 42
            vel = 96 if s % 4 == 0 else 64
            notes.append(MidiNote(st, st + step, hh_pitch, vel, channel=9, is_drum=True))
        for s in kick_slots:
            st = bar_tick + s * step
            notes.append(MidiNote(st, st + step, 36, 112, channel=9, is_drum=True))
        for s in snare_slots:
            st = bar_tick + s * step
            notes.append(MidiNote(st, st + step, 38, 112, channel=9, is_drum=True))
        for s in ghost_snare_slots:
            st = bar_tick + s * step
            notes.append(MidiNote(st, st + step, 38, 32, channel=9, is_drum=True))
    notes.sort(key=lambda n: (n.start_tick, n.pitch))
    return MidiPiece(tpq, notes, [TempoEvent(0, bpm)], [TimeSigEvent(0, 4, 4)])
