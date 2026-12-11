"""Compact V=512 REMI-style Symbolic MIDI Tokenizer for MonoKernel-MIDI.

Vocab layout (exact power-of-2 V = 512 — 32x smaller than English 16,384 vocab!):
  [  0.. 15]  16  Special & Control tokens (PAD, BOS, EOS, BAR, MODE_*, TS_*, PEDAL_*, SECTION_*)
  [ 16.. 47]  32  Position tokens (POS_0..POS_15 for 16th-note grid; POS_16..POS_31 for 32nd/extended)
  [ 48..135]  88  Piano / Melodic pitches (PITCH_21..PITCH_108, A0..C8)
  [136..196]  61  General MIDI Percussion pitches (DRUM_27..DRUM_87, ch 9)
  [197..204]   8  Velocity bins (VEL_0..VEL_7 -> [16, 32, 48, 64, 80, 96, 112, 127])
  [205..220]  16  Duration bins (DUR_0..DUR_15 in 16th-note units: 0.5..64)
  [221..252]  32  Tempo bins (TEMPO_0..TEMPO_31 -> 48..203 BPM, step 5 BPM)
  [253..397] 145  Chord markers (CHORD_N + 12 roots x 12 qualities)
  [398..421]  24  Key signatures (12 major + 12 minor)
  [422..445]  24  Musical style / groove tags (Groove MIDI + Classical genres)
  [446..461]  16  Micro-timing shift bins (SHIFT_-7..SHIFT_+8, optional)
  [462..511]  50  Structural markers (BAR_NUM_0..31, DENSITY_0..7, REG_*, DYN_*, RESERVED_0..3)
  ---------------------------------------------------------------------------
  TOTAL = 512 tokens exact!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .midi_io import MidiNote, MidiPiece, TempoEvent, TimeSigEvent

VOCAB_SIZE = 512

# ---- Exact token group offsets ----
SPECIAL_OFFSET = 0
SPECIAL_TOKENS = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<BAR>",
    "<MODE_PIANO>",
    "<MODE_DRUMS>",
    "<MODE_DUO>",
    "<TS_4_4>",
    "<TS_3_4>",
    "<TS_6_8>",
    "<TS_5_4>",
    "<PEDAL_ON>",
    "<PEDAL_OFF>",
    "<SECTION_A>",
    "<SECTION_B>",
    "<SECTION_FILL>",
)
NUM_SPECIAL = len(SPECIAL_TOKENS)  # 16

POS_OFFSET = SPECIAL_OFFSET + NUM_SPECIAL  # 16
NUM_POS = 32  # 16..47

PITCH_MIN = 21  # A0
PITCH_MAX = 108  # C8
PITCH_OFFSET = POS_OFFSET + NUM_POS  # 48
NUM_PITCH = PITCH_MAX - PITCH_MIN + 1  # 88 (48..135)

DRUM_MIN = 27
DRUM_MAX = 87
DRUM_OFFSET = PITCH_OFFSET + NUM_PITCH  # 136
NUM_DRUM = DRUM_MAX - DRUM_MIN + 1  # 61 (136..196)

VELOCITY_BINS: Tuple[int, ...] = (16, 32, 48, 64, 80, 96, 112, 127)
VEL_OFFSET = DRUM_OFFSET + NUM_DRUM  # 197
NUM_VEL = len(VELOCITY_BINS)  # 8 (197..204)

# Musical durations measured in 16th-note units (1.0 = one 16th note = 0.25 quarter note)
DURATION_16TH_BINS: Tuple[float, ...] = (
    0.5,   # 32nd note
    1.0,   # 16th note
    1.5,   # dotted 16th
    2.0,   # 8th note
    3.0,   # dotted 8th
    4.0,   # quarter note
    5.0,   # quarter + 16th
    6.0,   # dotted quarter
    8.0,   # half note
    10.0,  # half + 8th
    12.0,  # dotted half
    14.0,  # double-dotted half
    16.0,  # whole note (1 bar in 4/4)
    24.0,  # 1.5 bars
    32.0,  # 2 bars
    64.0,  # 4 bars
)
DUR_OFFSET = VEL_OFFSET + NUM_VEL  # 205
NUM_DUR = len(DURATION_16TH_BINS)  # 16 (205..220)

TEMPO_MIN_BPM = 48
TEMPO_STEP_BPM = 5
NUM_TEMPO = 32
TEMPO_BINS: Tuple[int, ...] = tuple(TEMPO_MIN_BPM + i * TEMPO_STEP_BPM for i in range(NUM_TEMPO))
TEMPO_OFFSET = DUR_OFFSET + NUM_DUR  # 221 (221..252)

PITCH_CLASSES: Tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)
CHORD_QUALITIES: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("maj", (0, 4, 7)),
    ("min", (0, 3, 7)),
    ("dim", (0, 3, 6)),
    ("aug", (0, 4, 8)),
    ("sus2", (0, 2, 7)),
    ("sus4", (0, 5, 7)),
    ("5", (0, 7)),
    ("6", (0, 4, 7, 9)),
    ("7", (0, 4, 7, 10)),
    ("maj7", (0, 4, 7, 11)),
    ("min7", (0, 3, 7, 10)),
    ("m7b5", (0, 3, 6, 10)),
)
CHORD_OFFSET = TEMPO_OFFSET + NUM_TEMPO  # 253
NUM_CHORD = 1 + len(PITCH_CLASSES) * len(CHORD_QUALITIES)  # 145 (253..397)

KEY_OFFSET = CHORD_OFFSET + NUM_CHORD  # 398
NUM_KEY = 24  # 12 maj + 12 min (398..421)

STYLE_NAMES: Tuple[str, ...] = (
    "classical",
    "rock",
    "jazz",
    "funk",
    "hiphop",
    "soul",
    "latin",
    "afrobeat",
    "blues",
    "punk",
    "reggae",
    "country",
    "gospel",
    "pop",
    "fusion",
    "neworleans",
    "dance",
    "middleeastern",
    "swing",
    "straight",
    "ballad",
    "upbeat",
    "fill",
    "other",
)
STYLE_OFFSET = KEY_OFFSET + NUM_KEY  # 422
NUM_STYLE = len(STYLE_NAMES)  # 24 (422..445)

SHIFT_OFFSET = STYLE_OFFSET + NUM_STYLE  # 446
NUM_SHIFT = 16  # SHIFT_-7..SHIFT_+8 (446..461)

STRUCT_OFFSET = SHIFT_OFFSET + NUM_SHIFT  # 462
NUM_BAR_NUM = 32  # 462..493
DENSITY_OFFSET = STRUCT_OFFSET + NUM_BAR_NUM  # 494
NUM_DENSITY = 8  # 494..501
REG_OFFSET = DENSITY_OFFSET + NUM_DENSITY  # 502
NUM_REG = 3  # REG_LOW, REG_MID, REG_HIGH (502..504)
DYN_OFFSET = REG_OFFSET + NUM_REG  # 505
NUM_DYN = 3  # DYN_SOFT, DYN_MED, DYN_LOUD (505..507)
RESERVED_OFFSET = DYN_OFFSET + NUM_DYN  # 508
NUM_RESERVED = 4  # 508..511

assert RESERVED_OFFSET + NUM_RESERVED == VOCAB_SIZE, (
    f"Vocab math mismatch: {RESERVED_OFFSET + NUM_RESERVED} != {VOCAB_SIZE}"
)

# Common special token IDs
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BAR_ID = 3
MODE_PIANO_ID = 4
MODE_DRUMS_ID = 5
MODE_DUO_ID = 6
TS_4_4_ID = 7
TS_3_4_ID = 8
TS_6_8_ID = 9
TS_5_4_ID = 10

# Precomputed chord template sets (root_pc, quality_idx) -> frozenset of pitch classes
_CHORD_TEMPLATES: List[Tuple[int, frozenset]] = []
for _r in range(12):
    for _q_idx, (_, _intervals) in enumerate(CHORD_QUALITIES):
        _tok_id = CHORD_OFFSET + 1 + _r * len(CHORD_QUALITIES) + _q_idx
        _pcs = frozenset((_r + iv) % 12 for iv in _intervals)
        _CHORD_TEMPLATES.append((_tok_id, _pcs))


def _nearest_bin_index(val: float, bins: Sequence[float]) -> int:
    best_idx = 0
    best_err = abs(val - bins[0])
    for i in range(1, len(bins)):
        err = abs(val - bins[i])
        if err < best_err:
            best_err = err
            best_idx = i
    return best_idx


@dataclass(frozen=True)
class TokenizerConfig:
    grid_per_bar: int = 16  # 16 = 16th-note grid (POS_0..15); 32 = 32nd-note grid (POS_0..31)
    include_chords: bool = True
    include_tempo: bool = True
    emit_drum_duration: bool = True
    ticks_per_quarter: int = 480
    max_empty_bars: int = 2

    def __post_init__(self) -> None:
        if not (1 <= self.grid_per_bar <= NUM_POS):
            raise ValueError(f"grid_per_bar must be in [1, {NUM_POS}], got {self.grid_per_bar}")


class RemiMidiTokenizer:
    """Compact V=512 REMI-style MIDI tokenizer supporting piano + GM drums."""

    vocab_size: int = VOCAB_SIZE

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        self.config = config or TokenizerConfig()
        self.id_to_token: List[str] = self._build_vocab_names()
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.id_to_token)}
        assert len(self.id_to_token) == VOCAB_SIZE
        assert len(self.token_to_id) == VOCAB_SIZE

    @staticmethod
    def _build_vocab_names() -> List[str]:
        names: List[str] = []
        names.extend(SPECIAL_TOKENS)
        names.extend(f"POS_{i}" for i in range(NUM_POS))
        names.extend(f"PITCH_{p}" for p in range(PITCH_MIN, PITCH_MAX + 1))
        names.extend(f"DRUM_{p}" for p in range(DRUM_MIN, DRUM_MAX + 1))
        names.extend(f"VEL_{i}" for i in range(NUM_VEL))
        names.extend(f"DUR_{i}" for i in range(NUM_DUR))
        names.extend(f"TEMPO_{bpm}" for bpm in TEMPO_BINS)
        names.append("CHORD_N")
        for r in PITCH_CLASSES:
            for q_name, _ in CHORD_QUALITIES:
                names.append(f"CHORD_{r}_{q_name}")
        for r in PITCH_CLASSES:
            names.append(f"KEY_{r}_MAJ")
        for r in PITCH_CLASSES:
            names.append(f"KEY_{r}_MIN")
        names.extend(f"STYLE_{s.upper()}" for s in STYLE_NAMES)
        names.extend(f"SHIFT_{i - 7:+d}" for i in range(NUM_SHIFT))
        names.extend(f"BAR_NUM_{i}" for i in range(NUM_BAR_NUM))
        names.extend(f"DENSITY_{i}" for i in range(NUM_DENSITY))
        names.extend(("REG_LOW", "REG_MID", "REG_HIGH"))
        names.extend(("DYN_SOFT", "DYN_MED", "DYN_LOUD"))
        names.extend(f"RESERVED_{i}" for i in range(NUM_RESERVED))
        return names

    def velocity_to_token(self, vel: int) -> int:
        return VEL_OFFSET + _nearest_bin_index(float(vel), VELOCITY_BINS)

    def token_to_velocity(self, tok: int) -> int:
        return VELOCITY_BINS[tok - VEL_OFFSET]

    def duration_16ths_to_token(self, dur_16ths: float) -> int:
        return DUR_OFFSET + _nearest_bin_index(max(0.25, float(dur_16ths)), DURATION_16TH_BINS)

    def token_to_duration_16ths(self, tok: int) -> float:
        return DURATION_16TH_BINS[tok - DUR_OFFSET]

    def tempo_to_token(self, bpm: float) -> int:
        return TEMPO_OFFSET + _nearest_bin_index(float(bpm), TEMPO_BINS)

    def token_to_tempo(self, tok: int) -> float:
        return float(TEMPO_BINS[tok - TEMPO_OFFSET])

    def style_to_token(self, style: Optional[str]) -> Optional[int]:
        if not style:
            return None
        s = style.lower().replace("-", "").replace("_", "").replace(" ", "")
        for idx, name in enumerate(STYLE_NAMES):
            if name in s:
                return STYLE_OFFSET + idx
        return STYLE_OFFSET + STYLE_NAMES.index("other")

    @staticmethod
    def detect_chord_token(notes: Sequence[MidiNote]) -> int:
        """Lightweight pitch-class template matcher returning a CHORD_* token ID."""
        melodic = [n for n in notes if not n.is_drum and n.channel != 9]
        if len(melodic) < 2:
            return CHORD_OFFSET  # CHORD_N
        weights = [0.0] * 12
        lowest_pc = min(melodic, key=lambda n: n.pitch).pitch % 12
        for n in melodic:
            dur_w = max(1.0, float(n.end_tick - n.start_tick))
            weights[n.pitch % 12] += dur_w * (n.velocity / 127.0)
        total_w = sum(weights)
        if total_w <= 0:
            return CHORD_OFFSET
        norm = [w / total_w for w in weights]

        best_tok = CHORD_OFFSET
        best_score = 0.45  # threshold to avoid spurious chord labels on chromatic runs
        for tok_id, pcs in _CHORD_TEMPLATES:
            in_chord = sum(norm[pc] for pc in pcs)
            out_chord = 1.0 - in_chord
            missing_tones = sum(1 for pc in pcs if norm[pc] < 0.04)
            # Slight bonus for bass note matching chord root and compact triads
            root_pc = (tok_id - (CHORD_OFFSET + 1)) // len(CHORD_QUALITIES)
            bass_bonus = 0.08 if root_pc == lowest_pc else 0.0
            size_penalty = 0.04 * (len(pcs) - 3)
            score = in_chord - 0.65 * out_chord - 0.15 * missing_tones + bass_bonus - size_penalty
            if score > best_score:
                best_score = score
                best_tok = tok_id
        return best_tok

    @staticmethod
    def _time_sig_to_token(num: int, denom: int) -> int:
        if (num, denom) == (3, 4):
            return TS_3_4_ID
        if (num, denom) == (6, 8):
            return TS_6_8_ID
        if (num, denom) == (5, 4):
            return TS_5_4_ID
        return TS_4_4_ID

    @staticmethod
    def _token_to_time_sig(tok: int) -> Tuple[int, int]:
        if tok == TS_3_4_ID:
            return (3, 4)
        if tok == TS_6_8_ID:
            return (6, 8)
        if tok == TS_5_4_ID:
            return (5, 4)
        return (4, 4)

    def encode(
        self,
        piece: MidiPiece,
        style: Optional[str] = None,
        add_bos_eos: bool = True,
    ) -> List[int]:
        """Encode a MidiPiece into a compact sequence of V=512 REMI token IDs."""
        cfg = self.config
        tpq = max(1, piece.ticks_per_quarter)
        num, denom = piece.primary_time_sig
        beats_per_bar = num * (4.0 / denom)
        ticks_per_bar = tpq * beats_per_bar
        ticks_per_16th = tpq / 4.0
        ticks_per_grid = ticks_per_bar / cfg.grid_per_bar

        has_piano = any(not n.is_drum and n.channel != 9 for n in piece.notes)
        has_drums = any(n.is_drum or n.channel == 9 for n in piece.notes)
        if has_piano and has_drums:
            mode_tok = MODE_DUO_ID
        elif has_drums:
            mode_tok = MODE_DRUMS_ID
        else:
            mode_tok = MODE_PIANO_ID

        tokens: List[int] = []
        if add_bos_eos:
            tokens.append(BOS_ID)
        tokens.append(mode_tok)
        style_tok = self.style_to_token(style)
        if style_tok is not None:
            tokens.append(style_tok)
        tokens.append(self._time_sig_to_token(num, denom))

        tempos = sorted(piece.tempos, key=lambda t: t.tick) or [TempoEvent(0, 120.0)]
        init_tempo_tok = self.tempo_to_token(tempos[0].bpm)
        if cfg.include_tempo:
            tokens.append(init_tempo_tok)

        if not piece.notes:
            if add_bos_eos:
                tokens.append(EOS_ID)
            return tokens

        # Quantize every note to (bar_idx, pos_idx)
        bars: Dict[int, List[Tuple[int, MidiNote]]] = {}
        max_bar = 0
        for n in piece.notes:
            grid_total = int(round(n.start_tick / ticks_per_grid))
            bar_idx = grid_total // cfg.grid_per_bar
            pos_idx = grid_total % cfg.grid_per_bar
            bars.setdefault(bar_idx, []).append((pos_idx, n))
            if bar_idx > max_bar:
                max_bar = bar_idx

        # Map tempo changes to bar indices
        tempo_by_bar: Dict[int, int] = {}
        for te in tempos[1:]:
            b_idx = int(te.tick // ticks_per_bar)
            tempo_by_bar[b_idx] = self.tempo_to_token(te.bpm)

        last_tempo_tok = init_tempo_tok
        consecutive_empty = 0

        for b in range(max_bar + 1):
            bar_items = bars.get(b)
            if not bar_items:
                consecutive_empty += 1
                if consecutive_empty > cfg.max_empty_bars:
                    continue
                tokens.append(BAR_ID)
                continue
            consecutive_empty = 0
            tokens.append(BAR_ID)

            if cfg.include_tempo and b in tempo_by_bar and tempo_by_bar[b] != last_tempo_tok:
                tokens.append(tempo_by_bar[b])
                last_tempo_tok = tempo_by_bar[b]

            if cfg.include_chords and has_piano:
                chord_tok = self.detect_chord_token([n for _, n in bar_items])
                if chord_tok != CHORD_OFFSET:
                    tokens.append(chord_tok)

            bar_items.sort(key=lambda item: (item[0], int(item[1].is_drum), item[1].pitch, item[1].velocity))
            last_pos = -1
            for pos_idx, n in bar_items:
                if pos_idx != last_pos:
                    tokens.append(POS_OFFSET + pos_idx)
                    last_pos = pos_idx
                is_drum = n.is_drum or n.channel == 9
                if is_drum:
                    clamped = max(DRUM_MIN, min(DRUM_MAX, n.pitch))
                    tokens.append(DRUM_OFFSET + (clamped - DRUM_MIN))
                else:
                    clamped = max(PITCH_MIN, min(PITCH_MAX, n.pitch))
                    tokens.append(PITCH_OFFSET + (clamped - PITCH_MIN))
                tokens.append(self.velocity_to_token(n.velocity))
                if (not is_drum) or cfg.emit_drum_duration:
                    dur_16ths = max(0.5, (n.end_tick - n.start_tick) / ticks_per_16th)
                    tokens.append(self.duration_16ths_to_token(dur_16ths))

        if add_bos_eos:
            tokens.append(EOS_ID)
        return tokens

    def decode(self, tokens: Sequence[int]) -> MidiPiece:
        """Decode a sequence of V=512 REMI token IDs back into a MidiPiece.

        Gracefully tolerates noisy / sampled token sequences from neural decoding.
        """
        cfg = self.config
        tpq = cfg.ticks_per_quarter
        ticks_per_16th = tpq / 4.0

        num, denom = (4, 4)
        ticks_per_bar = tpq * (num * 4.0 / denom)
        ticks_per_grid = ticks_per_bar / cfg.grid_per_bar

        notes: List[MidiNote] = []
        tempos: List[TempoEvent] = []
        time_sigs: List[TimeSigEvent] = []

        bar_idx = -1
        pos_idx = 0
        i = 0
        n_toks = len(tokens)

        while i < n_toks:
            tok = int(tokens[i])
            i += 1
            if tok == PAD_ID or tok == BOS_ID:
                continue
            if tok == EOS_ID:
                break
            if tok == BAR_ID:
                bar_idx += 1
                pos_idx = 0
                continue
            if tok in (TS_4_4_ID, TS_3_4_ID, TS_6_8_ID, TS_5_4_ID):
                num, denom = self._token_to_time_sig(tok)
                ticks_per_bar = tpq * (num * 4.0 / denom)
                ticks_per_grid = ticks_per_bar / cfg.grid_per_bar
                cur_tick = max(0, bar_idx) * int(round(ticks_per_bar))
                time_sigs.append(TimeSigEvent(cur_tick, num, denom))
                continue
            if TEMPO_OFFSET <= tok < TEMPO_OFFSET + NUM_TEMPO:
                bpm = self.token_to_tempo(tok)
                cur_tick = max(0, bar_idx) * int(round(ticks_per_bar))
                tempos.append(TempoEvent(cur_tick, bpm))
                continue
            if POS_OFFSET <= tok < POS_OFFSET + NUM_POS:
                pos_idx = min(cfg.grid_per_bar - 1, tok - POS_OFFSET)
                if bar_idx < 0:
                    bar_idx = 0
                continue

            is_piano = PITCH_OFFSET <= tok < PITCH_OFFSET + NUM_PITCH
            is_drum = DRUM_OFFSET <= tok < DRUM_OFFSET + NUM_DRUM
            if is_piano or is_drum:
                if bar_idx < 0:
                    bar_idx = 0
                pitch = (tok - PITCH_OFFSET + PITCH_MIN) if is_piano else (tok - DRUM_OFFSET + DRUM_MIN)
                vel = 80
                dur_16ths = 1.0 if is_drum else 2.0

                # Consume optional VEL and DUR immediately following pitch
                if i < n_toks and VEL_OFFSET <= int(tokens[i]) < VEL_OFFSET + NUM_VEL:
                    vel = self.token_to_velocity(int(tokens[i]))
                    i += 1
                if i < n_toks and DUR_OFFSET <= int(tokens[i]) < DUR_OFFSET + NUM_DUR:
                    dur_16ths = self.token_to_duration_16ths(int(tokens[i]))
                    i += 1

                start_tick = int(round((bar_idx * cfg.grid_per_bar + pos_idx) * ticks_per_grid))
                dur_ticks = max(1, int(round(dur_16ths * ticks_per_16th)))
                notes.append(
                    MidiNote(
                        start_tick=start_tick,
                        end_tick=start_tick + dur_ticks,
                        pitch=pitch,
                        velocity=vel,
                        channel=9 if is_drum else 0,
                        is_drum=is_drum,
                    )
                )

        if not tempos:
            tempos = [TempoEvent(0, 120.0)]
        if not time_sigs:
            time_sigs = [TimeSigEvent(0, 4, 4)]

        notes.sort(key=lambda n: (n.start_tick, int(n.is_drum), n.pitch, n.end_tick))
        return MidiPiece(
            ticks_per_quarter=tpq,
            notes=notes,
            tempos=tempos,
            time_sigs=time_sigs,
        )

    def tokens_to_names(self, tokens: Iterable[int]) -> List[str]:
        return [self.id_to_token[t] for t in tokens]

    def round_trip_report(self, piece: MidiPiece) -> Dict[str, float]:
        """Quantify MIDI -> tokens -> MIDI round-trip fidelity and idempotency."""
        toks1 = self.encode(piece)
        reconstructed = self.decode(toks1)
        toks2 = self.encode(reconstructed)

        idempotent = toks1 == toks2
        n_orig = len(piece.notes)
        n_rec = len(reconstructed.notes)

        tpq = max(1, piece.ticks_per_quarter)
        scale = self.config.ticks_per_quarter / tpq
        pitch_exact = 0
        onset_errs_16th: List[float] = []
        vel_errs: List[int] = []

        if n_orig == n_rec and n_orig > 0:
            orig_sorted = sorted(piece.notes, key=lambda n: (n.start_tick, int(n.is_drum), n.pitch))
            rec_sorted = sorted(reconstructed.notes, key=lambda n: (n.start_tick, int(n.is_drum), n.pitch))
            t16 = self.config.ticks_per_quarter / 4.0
            for o, r in zip(orig_sorted, rec_sorted):
                if o.pitch == r.pitch and o.is_drum == r.is_drum:
                    pitch_exact += 1
                onset_errs_16th.append(abs(o.start_tick * scale - r.start_tick) / t16)
                vel_errs.append(abs(o.velocity - r.velocity))

        return {
            "vocab_size": float(self.vocab_size),
            "num_tokens": float(len(toks1)),
            "num_notes_orig": float(n_orig),
            "num_notes_reconstructed": float(n_rec),
            "token_idempotent": 1.0 if idempotent else 0.0,
            "pitch_exact_ratio": (pitch_exact / n_orig) if n_orig else 1.0,
            "max_onset_err_16ths": max(onset_errs_16th) if onset_errs_16th else 0.0,
            "max_vel_err": float(max(vel_errs)) if vel_errs else 0.0,
        }
