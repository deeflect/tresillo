"""Musical & language-modeling evaluation metrics for MonoKernel-MIDI.

Evaluates:
  1. Held-out NLL, Perplexity, Bits/Token, Top-1 & Top-5 token accuracy
     (FP16 vs Zero-Shot 1.58-bit PTQ vs 1.58-bit STE QAT + 4-bit Head QAT).
  2. Rhythmic Groove Consistency: adjacent & 2-bar 16th-note onset cosine similarity,
     downbeat/backbeat structure, bar density stability.
  3. Pitch & Scale Coherence: best-fitting major/minor key diatonic adherence,
     chord-marker-to-note agreement, polyphony, and pitch range.
  4. Repetition & Diversity: distinct 4-gram / 8-gram ratios, unique bar ratio,
     and REMI token grammar validity.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional for pure-NumPy musicality metrics
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch as torch_typing

from .midi_io import MidiNote, MidiPiece
from .tokenizer import (
    BAR_ID,
    CHORD_OFFSET,
    CHORD_QUALITIES,
    DRUM_OFFSET,
    DUR_OFFSET,
    EOS_ID,
    NUM_CHORD,
    NUM_DRUM,
    NUM_DUR,
    NUM_PITCH,
    NUM_POS,
    NUM_VEL,
    PAD_ID,
    PITCH_OFFSET,
    POS_OFFSET,
    VEL_OFFSET,
    RemiMidiTokenizer,
)

# Diatonic scales (pitch-class masks) for all 12 major + 12 natural/harmonic minor keys
_MAJOR_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_INTERVALS = (0, 2, 3, 5, 7, 8, 10, 11)  # natural + raised 7th (harmonic minor)
_KEY_SCALES: List[frozenset] = [
    frozenset((r + iv) % 12 for iv in _MAJOR_INTERVALS) for r in range(12)
] + [
    frozenset((r + iv) % 12 for iv in _MINOR_INTERVALS) for r in range(12)
]

# Precompute chord token -> pitch class set
_CHORD_TOK_TO_PCS: Dict[int, frozenset] = {}
for _r in range(12):
    for _q_idx, (_, _ivs) in enumerate(CHORD_QUALITIES):
        _tok = CHORD_OFFSET + 1 + _r * len(CHORD_QUALITIES) + _q_idx
        _CHORD_TOK_TO_PCS[_tok] = frozenset((_r + iv) % 12 for iv in _ivs)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def split_tokens_into_bars(tokens: Sequence[int]) -> List[List[int]]:
    """Split a REMI token sequence into per-bar token lists (excluding header before first BAR)."""
    bars: List[List[int]] = []
    cur: Optional[List[int]] = None
    for t in tokens:
        t_int = int(t)
        if t_int == EOS_ID:
            break
        if t_int == BAR_ID:
            if cur is not None:
                bars.append(cur)
            cur = []
        elif cur is not None and t_int != PAD_ID:
            cur.append(t_int)
    if cur:
        bars.append(cur)
    return bars


def compute_syntax_and_repetition_metrics(tokens: Sequence[int]) -> Dict[str, float]:
    """Measure REMI grammar validity, n-gram diversity, and bar-level uniqueness."""
    toks = [int(t) for t in tokens if int(t) != PAD_ID]
    if EOS_ID in toks:
        toks = toks[: toks.index(EOS_ID)]

    bars = split_tokens_into_bars(toks)
    non_empty_bars = [b for b in bars if len(b) > 0]
    unique_bars = len({tuple(b) for b in non_empty_bars})
    unique_bar_ratio = (unique_bars / len(non_empty_bars)) if non_empty_bars else 0.0

    def distinct_n(n: int) -> float:
        if len(toks) < n:
            return 0.0
        grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
        return len(set(grams)) / len(grams)

    # Check REMI grammar validity:
    # 1) POS tokens strictly/monotonically non-decreasing inside each bar
    # 2) Note tokens (PITCH or DRUM) followed by VEL and DUR
    pos_transitions = 0
    pos_monotonic = 0
    note_events = 0
    well_formed_notes = 0
    chord_checks = 0
    chord_matches = 0

    for bar in non_empty_bars:
        last_pos = -1
        bar_chord_pcs: Optional[frozenset] = None
        bar_melodic_pcs: List[int] = []
        i = 0
        while i < len(bar):
            t = bar[i]
            if CHORD_OFFSET < t < CHORD_OFFSET + NUM_CHORD:
                bar_chord_pcs = _CHORD_TOK_TO_PCS.get(t)
            elif POS_OFFSET <= t < POS_OFFSET + NUM_POS:
                p_val = t - POS_OFFSET
                if last_pos >= 0:
                    pos_transitions += 1
                    if p_val >= last_pos:
                        pos_monotonic += 1
                last_pos = p_val
            elif PITCH_OFFSET <= t < PITCH_OFFSET + NUM_PITCH:
                note_events += 1
                bar_melodic_pcs.append((t - PITCH_OFFSET + 21) % 12)
                ok_vel = (i + 1 < len(bar)) and (VEL_OFFSET <= bar[i + 1] < VEL_OFFSET + NUM_VEL)
                ok_dur = (i + 2 < len(bar)) and (DUR_OFFSET <= bar[i + 2] < DUR_OFFSET + NUM_DUR)
                if ok_vel and ok_dur:
                    well_formed_notes += 1
            elif DRUM_OFFSET <= t < DRUM_OFFSET + NUM_DRUM:
                note_events += 1
                ok_vel = (i + 1 < len(bar)) and (VEL_OFFSET <= bar[i + 1] < VEL_OFFSET + NUM_VEL)
                ok_dur = (i + 2 < len(bar)) and (DUR_OFFSET <= bar[i + 2] < DUR_OFFSET + NUM_DUR)
                if ok_vel and ok_dur:
                    well_formed_notes += 1
            i += 1
        if bar_chord_pcs is not None and bar_melodic_pcs:
            chord_checks += len(bar_melodic_pcs)
            chord_matches += sum(1 for pc in bar_melodic_pcs if pc in bar_chord_pcs)

    return {
        "num_bars": float(len(non_empty_bars)),
        "unique_bar_ratio": float(unique_bar_ratio),
        "distinct_4gram": float(distinct_n(4)),
        "distinct_8gram": float(distinct_n(8)),
        "pos_monotonic_ratio": float(pos_monotonic / pos_transitions) if pos_transitions else 1.0,
        "note_syntax_valid_ratio": float(well_formed_notes / note_events) if note_events else 0.0,
        "chord_tone_agreement": float(chord_matches / chord_checks) if chord_checks else float("nan"),
    }


def compute_rhythmic_groove_metrics(piece: MidiPiece, grid_per_bar: int = 16) -> Dict[str, float]:
    """Compute bar-to-bar rhythmic groove consistency & drum/beat structure metrics."""
    if not piece.notes:
        return {
            "adj_bar_groove_sim": 0.0,
            "two_bar_groove_sim": 0.0,
            "notes_per_bar_mean": 0.0,
            "notes_per_bar_cv": 0.0,
            "backbeat_ratio": 0.0,
            "downbeat_ratio": 0.0,
        }

    tpq = max(1, piece.ticks_per_quarter)
    num, denom = piece.primary_time_sig
    ticks_per_bar = tpq * (num * 4.0 / denom)
    ticks_per_slot = ticks_per_bar / grid_per_bar

    max_bar = max(int(round(n.start_tick / ticks_per_slot)) // grid_per_bar for n in piece.notes)
    n_bars = max_bar + 1
    onset_mat = np.zeros((n_bars, grid_per_bar), dtype=np.float32)
    kick_snare_mat = np.zeros((n_bars, grid_per_bar), dtype=np.float32)
    bar_counts = np.zeros(n_bars, dtype=np.float32)

    has_drums = any(n.is_drum or n.channel == 9 for n in piece.notes)

    for n in piece.notes:
        g = int(round(n.start_tick / ticks_per_slot))
        b = g // grid_per_bar
        s = g % grid_per_bar
        if 0 <= b < n_bars:
            w = n.velocity / 127.0
            onset_mat[b, s] += w
            bar_counts[b] += 1.0
            if (n.is_drum or n.channel == 9) and n.pitch in (35, 36, 38, 40):
                kick_snare_mat[b, s] += w

    # Filter to active bars
    active_idx = [b for b in range(n_bars) if bar_counts[b] > 0]
    if len(active_idx) < 2:
        mean_cnt = float(bar_counts[active_idx].mean()) if active_idx else 0.0
        return {
            "adj_bar_groove_sim": 0.0,
            "two_bar_groove_sim": 0.0,
            "notes_per_bar_mean": mean_cnt,
            "notes_per_bar_cv": 0.0,
            "backbeat_ratio": 0.0,
            "downbeat_ratio": 0.0,
        }

    active_onsets = onset_mat[active_idx]
    adj_sims = [_cosine_sim(active_onsets[i], active_onsets[i + 1]) for i in range(len(active_idx) - 1)]
    two_bar_sims = (
        [_cosine_sim(active_onsets[i], active_onsets[i + 2]) for i in range(len(active_idx) - 2)]
        if len(active_idx) >= 3
        else adj_sims
    )

    active_counts = bar_counts[active_idx]
    mean_cnt = float(active_counts.mean())
    cv_cnt = float(active_counts.std() / max(mean_cnt, 1e-6))

    # Downbeat (slot 0) and backbeat (slots 4 and 12 in 4/4) presence
    ref_mat = kick_snare_mat[active_idx] if (has_drums and kick_snare_mat.sum() > 0) else active_onsets
    downbeat_ratio = float(np.mean(ref_mat[:, 0] > 0))
    if grid_per_bar >= 16:
        backbeat_ratio = float(np.mean((ref_mat[:, 4] > 0) | (ref_mat[:, 12] > 0)))
    else:
        backbeat_ratio = 0.0

    return {
        "adj_bar_groove_sim": float(np.mean(adj_sims)),
        "two_bar_groove_sim": float(np.mean(two_bar_sims)),
        "notes_per_bar_mean": mean_cnt,
        "notes_per_bar_cv": cv_cnt,
        "backbeat_ratio": backbeat_ratio,
        "downbeat_ratio": downbeat_ratio,
    }


def compute_pitch_scale_metrics(piece: MidiPiece) -> Dict[str, float]:
    """Compute tonal scale coherence, pitch range, and polyphony for melodic/piano pieces."""
    melodic: List[MidiNote] = [n for n in piece.notes if not n.is_drum and n.channel != 9]
    if not melodic:
        return {
            "in_scale_ratio": float("nan"),
            "pitch_range_p95_p05": float("nan"),
            "mean_polyphony": float("nan"),
            "unique_pitch_classes": 0.0,
        }

    pc_weights = np.zeros(12, dtype=np.float64)
    pitches = np.array([n.pitch for n in melodic], dtype=np.float64)
    for n in melodic:
        dur_w = max(1.0, float(n.end_tick - n.start_tick))
        pc_weights[n.pitch % 12] += dur_w

    total_w = float(pc_weights.sum())
    best_in_scale = 0.0
    if total_w > 0:
        for scale in _KEY_SCALES:
            in_w = sum(pc_weights[pc] for pc in scale) / total_w
            if in_w > best_in_scale:
                best_in_scale = float(in_w)

    # Compute mean active polyphony via sweep-line over note start/end ticks
    events: List[Tuple[int, int]] = []
    for n in melodic:
        events.append((n.start_tick, 1))
        events.append((max(n.start_tick + 1, n.end_tick), -1))
    events.sort(key=lambda e: (e[0], e[1]))

    active = 0
    weighted_poly = 0.0
    total_active_ticks = 0.0
    prev_tick = events[0][0]
    for tick, delta in events:
        dt = tick - prev_tick
        if dt > 0 and active > 0:
            weighted_poly += active * dt
            total_active_ticks += dt
        active += delta
        prev_tick = tick
    mean_poly = (weighted_poly / total_active_ticks) if total_active_ticks > 0 else 1.0

    p05, p95 = np.percentile(pitches, [5, 95])
    return {
        "in_scale_ratio": best_in_scale,
        "pitch_range_p95_p05": float(p95 - p05),
        "mean_polyphony": float(mean_poly),
        "unique_pitch_classes": float(np.sum(pc_weights > 0)),
    }


def evaluate_sequence_musicality(
    tokens: Sequence[int],
    tokenizer: Optional[RemiMidiTokenizer] = None,
) -> Dict[str, float]:
    """Run full musicality suite on a single REMI token sequence."""
    tok = tokenizer or RemiMidiTokenizer()
    piece = tok.decode(tokens)
    out: Dict[str, float] = {}
    out.update(compute_syntax_and_repetition_metrics(tokens))
    out.update(compute_rhythmic_groove_metrics(piece, grid_per_bar=tok.config.grid_per_bar))
    out.update(compute_pitch_scale_metrics(piece))
    return out


def aggregate_metrics(records: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Mean-aggregate metric dicts while safely ignoring NaNs."""
    if not records:
        return {}
    keys = list(records[0].keys())
    agg: Dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in records if k in r and not math.isnan(r[k])]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    return agg


def evaluate_lm_nll(
    model: "torch_typing.nn.Module",
    windows: np.ndarray,
    batch_size: int = 32,
    device: Optional["torch_typing.device"] = None,
    use_amp: bool = True,
    amp_dtype: Optional["torch_typing.dtype"] = None,
    max_windows: Optional[int] = None,
) -> Dict[str, float]:
    """Compute held-out NLL, perplexity, bits/token, top-1 and top-5 accuracy.

    `windows` is an int/uint16 array of shape `[N, T]` padded with `PAD_ID = 0`.
    """
    if torch is None:
        raise ImportError("PyTorch is required for evaluate_lm_nll")
    if amp_dtype is None:
        amp_dtype = torch.bfloat16
    was_training = model.training
    model.eval()
    dev = device or next(model.parameters()).device

    n_total = len(windows) if max_windows is None else min(len(windows), max_windows)
    total_nll = 0.0
    total_toks = 0
    top1_hits = 0
    top5_hits = 0

    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            batch_np = windows[start : start + batch_size]
            batch = torch.from_numpy(batch_np.astype(np.int64)).to(dev, non_blocking=True)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            mask = tgt != PAD_ID
            n_valid = int(mask.sum().item())
            if n_valid == 0:
                continue

            if use_amp and dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, _, _ = model(inp)
            else:
                logits, _, _ = model(inp)

            loss_sum = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                ignore_index=PAD_ID,
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_toks += n_valid

            valid_logits = logits.reshape(-1, logits.shape[-1])[mask.reshape(-1)]
            valid_tgt = tgt.reshape(-1)[mask.reshape(-1)]
            top5 = valid_logits.topk(5, dim=-1).indices
            top1_hits += int((top5[:, 0] == valid_tgt).sum().item())
            top5_hits += int((top5 == valid_tgt.unsqueeze(-1)).any(dim=-1).sum().item())

    if was_training:
        model.train()

    if total_toks == 0:
        return {"nll": float("nan"), "perplexity": float("nan"), "bits_per_token": float("nan"),
                "top1_acc": 0.0, "top5_acc": 0.0, "num_tokens": 0.0}

    mean_nll = total_nll / total_toks
    return {
        "nll": mean_nll,
        "perplexity": math.exp(min(mean_nll, 20.0)),
        "bits_per_token": mean_nll / math.log(2.0),
        "top1_acc": top1_hits / total_toks,
        "top5_acc": top5_hits / total_toks,
        "num_tokens": float(total_toks),
    }
