"""Zero-dependency pure-NumPy musical synthesizer (Acoustic Piano + GM Drum Kit -> Stereo WAV).

Renders `MidiPiece` objects into clean, warm 44.1 kHz 16-bit stereo `.wav` files
without requiring FluidSynth or any external copyrighted soundfonts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import wave

import numpy as np

from .midi_io import MidiNote, MidiPiece


def _midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def _tick_to_sec_mapper(piece: MidiPiece):
    """Build a piecewise-linear tick -> seconds mapper honoring all tempo events."""
    tpq = max(1, piece.ticks_per_quarter)
    tempos = sorted(piece.tempos, key=lambda t: t.tick) or []
    if not tempos or tempos[0].tick > 0:
        tempos = [(0, 120.0)] + [(t.tick, t.bpm) for t in tempos]
    else:
        tempos = [(t.tick, t.bpm) for t in tempos]

    # Precompute cumulative seconds at each tempo breakpoint
    breaks: List[Tuple[int, float, float]] = []  # (tick, sec_at_tick, sec_per_tick)
    cur_sec = 0.0
    for idx, (tk, bpm) in enumerate(tempos):
        spt = (60.0 / max(20.0, bpm)) / tpq
        if idx > 0:
            prev_tk, _, prev_spt = breaks[-1]
            cur_sec += (tk - prev_tk) * prev_spt
        breaks.append((tk, cur_sec, spt))

    def tick_to_sec(tick: int) -> float:
        # Linear scan (tempo tables are tiny)
        b_tk, b_sec, b_spt = breaks[0]
        for tk, sec, spt in breaks[1:]:
            if tick < tk:
                break
            b_tk, b_sec, b_spt = tk, sec, spt
        return b_sec + (tick - b_tk) * b_spt

    return tick_to_sec


def _synth_piano_note(
    pitch: int,
    vel: int,
    dur_sec: float,
    sr: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Synthesize an expressive inharmonic acoustic piano tone with hammer transient."""
    f0 = _midi_to_hz(pitch)
    vel_norm = max(0.08, min(1.0, vel / 127.0))
    # Natural release tail scales with register (lower strings ring longer)
    release_sec = 0.22 + 0.25 * max(0.0, (72 - pitch) / 50.0)
    total_sec = min(6.0, max(0.08, dur_sec) + release_sec)
    n_smp = int(total_sec * sr)
    t = np.arange(n_smp, dtype=np.float32) / float(sr)

    # Piano string inharmonicity coefficient B (larger in bass/treble extremes)
    B = 0.00012 * (2.0 ** ((pitch - 60) / 24.0))
    # Velocity-controlled harmonic brightness
    n_harm = min(10, max(3, int(sr * 0.42 / f0)))
    brightness = 0.55 + 0.85 * vel_norm

    sig = np.zeros(n_smp, dtype=np.float32)
    base_decay = 1.15 + 2.4 * max(0.0, (84 - pitch) / 63.0)

    for k in range(1, n_harm + 1):
        fk = f0 * k * math.sqrt(1.0 + B * k * k)
        if fk >= sr * 0.45:
            break
        # Natural harmonic rolloff & faster decay for upper partials
        amp = (1.0 / (k ** (1.35 / brightness))) * (1.0 if k <= 2 else 0.85)
        tau_k = base_decay / (1.0 + 0.42 * (k - 1) ** 1.25)
        env_k = np.exp(-t / max(0.04, tau_k))
        phase = 2.0 * math.pi * fk * t
        # Subtle dual-string chorus detune on fundamental & 2nd harmonic
        if k <= 2:
            detune = 1.0 + 0.00045 * (1 if k == 1 else -1)
            wave_k = 0.58 * np.sin(phase) + 0.42 * np.sin(phase * detune + 0.3)
        else:
            wave_k = np.sin(phase)
        sig += (amp * env_k * wave_k).astype(np.float32)

    # Subtle felt hammer transient (first 12 ms)
    n_ham = min(n_smp, int(0.014 * sr))
    if n_ham > 4:
        ht = np.arange(n_ham, dtype=np.float32) / float(sr)
        noise = rng.standard_normal(n_ham).astype(np.float32)
        # Simple 1-pole lowpass for warm felt thump
        thump = np.convolve(noise, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        sig[:n_ham] += (0.12 * vel_norm * np.exp(-ht / 0.0035) * thump)

    # Smooth attack (3 ms) & key-up damper release
    atk_smp = max(1, int(0.003 * sr))
    sig[:atk_smp] *= np.linspace(0.0, 1.0, atk_smp, dtype=np.float32)
    rel_start = min(n_smp, int(max(0.06, dur_sec) * sr))
    if rel_start < n_smp:
        rt = np.arange(n_smp - rel_start, dtype=np.float32) / float(sr)
        sig[rel_start:] *= np.exp(-rt / max(0.04, release_sec * 0.38))

    # Normalize & scale by velocity curve
    peak = float(np.max(np.abs(sig))) + 1e-6
    gain = 0.26 * (vel_norm ** 1.35)
    sig = (sig / peak) * gain

    # Stereo panning: low piano notes slightly left (-0.32), high slightly right (+0.32)
    pan = max(-0.35, min(0.35, (pitch - 60) / 48.0 * 0.35))
    return sig, pan


def _one_pole_hp(x: np.ndarray, alpha: float = 0.92) -> np.ndarray:
    out = np.empty_like(x)
    prev_x = 0.0
    prev_y = 0.0
    for i in range(len(x)):
        y = alpha * (prev_y + float(x[i]) - prev_x)
        out[i] = y
        prev_x = float(x[i])
        prev_y = y
    return out


def _synth_drum_hit(
    pitch: int,
    vel: int,
    sr: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Synthesize punchy General MIDI drum & percussion hits."""
    vel_norm = max(0.10, min(1.0, vel / 127.0))

    # ---- KICK (35, 36) ----
    if pitch in (35, 36):
        n = int(0.32 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        f_start = 155.0 if pitch == 36 else 135.0
        f_end = 46.0 if pitch == 36 else 42.0
        # Exponential pitch drop integrated analytically
        tau_f = 0.032
        phase = 2.0 * math.pi * (f_end * t + (f_start - f_end) * tau_f * (1.0 - np.exp(-t / tau_f)))
        body = np.sin(phase) * np.exp(-t / 0.11)
        click = np.sin(2.0 * math.pi * 1600.0 * t) * np.exp(-t / 0.004) * 0.25
        sig = np.tanh((body + click) * 1.45).astype(np.float32) * (0.58 * vel_norm)
        return sig, 0.0

    # ---- SNARE (38, 40) ----
    if pitch in (38, 40):
        n = int(0.24 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        f_body = 185.0 if pitch == 38 else 210.0
        body = (
            np.sin(2.0 * math.pi * f_body * t + 1.8 * np.exp(-t / 0.015)) * np.exp(-t / 0.055)
            + 0.45 * np.sin(2.0 * math.pi * (f_body * 1.72) * t) * np.exp(-t / 0.035)
        )
        noise = rng.standard_normal(n).astype(np.float32)
        # Band-shaped snare wires
        wires = (noise - np.roll(noise, 1)) * 0.65 * np.exp(-t / (0.075 if pitch == 38 else 0.095))
        snap = np.exp(-t / 0.003) * rng.standard_normal(n).astype(np.float32) * 0.4
        sig = np.tanh((0.7 * body + 0.85 * wires + snap) * 1.25).astype(np.float32) * (0.46 * vel_norm)
        return sig, -0.06

    # ---- SIDE STICK / RIMSHOT (37) or CLAP (39) ----
    if pitch == 37:
        n = int(0.08 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = (
            np.sin(2.0 * math.pi * 780.0 * t) * np.exp(-t / 0.012)
            + 0.5 * np.sin(2.0 * math.pi * 1640.0 * t) * np.exp(-t / 0.008)
        ).astype(np.float32) * (0.35 * vel_norm)
        return sig, -0.10

    if pitch == 39:
        n = int(0.18 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        noise = rng.standard_normal(n).astype(np.float32)
        env = np.zeros(n, dtype=np.float32)
        for ms in (0.0, 0.011, 0.022):
            idx = int(ms * sr)
            if idx < n:
                dt = t[idx:] - ms
                env[idx:] += np.exp(-dt / 0.008) * 0.6
        env += 0.5 * np.exp(-t / 0.055)
        sig = ((noise - np.roll(noise, 1)) * env).astype(np.float32) * (0.32 * vel_norm)
        return sig, 0.08

    # ---- HI-HATS (42 closed, 44 pedal, 46 open) ----
    if pitch in (42, 44, 46):
        dur = 0.34 if pitch == 46 else (0.075 if pitch == 44 else 0.06)
        tau = 0.12 if pitch == 46 else (0.024 if pitch == 44 else 0.018)
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        noise = rng.standard_normal(n).astype(np.float32)
        # Double-diff highpass + metallic FM shimmer
        hp = noise - 1.5 * np.roll(noise, 1) + 0.55 * np.roll(noise, 2)
        metal = np.zeros(n, dtype=np.float32)
        for f in (3120.0, 4470.0, 5810.0, 7420.0, 9130.0):
            metal += np.sign(np.sin(2.0 * math.pi * f * t)).astype(np.float32)
        sig = ((0.65 * hp + 0.08 * metal) * np.exp(-t / tau)).astype(np.float32) * (0.20 * vel_norm)
        return sig, 0.24

    # ---- TOMS (41, 43, 45, 47, 48, 50) ----
    tom_freqs = {41: 72.0, 43: 84.0, 45: 102.0, 47: 122.0, 48: 145.0, 50: 172.0}
    tom_pans = {41: 0.35, 43: 0.25, 45: 0.12, 47: -0.05, 48: -0.18, 50: -0.28}
    if pitch in tom_freqs:
        f_end = tom_freqs[pitch]
        f_start = f_end * 1.65
        n = int(0.32 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        tau_f = 0.04
        phase = 2.0 * math.pi * (f_end * t + (f_start - f_end) * tau_f * (1.0 - np.exp(-t / tau_f)))
        sig = (np.sin(phase) * np.exp(-t / 0.11)).astype(np.float32) * (0.42 * vel_norm)
        return sig, tom_pans[pitch]

    # ---- CYMBALS (49, 51, 52, 53, 55, 57, 59) ----
    if pitch in (49, 51, 52, 53, 55, 57, 59):
        is_crash = pitch in (49, 52, 55, 57)
        dur = 0.95 if is_crash else 0.55
        tau = 0.34 if is_crash else 0.18
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        noise = rng.standard_normal(n).astype(np.float32)
        hp = noise - 1.4 * np.roll(noise, 1) + 0.5 * np.roll(noise, 2)
        bell = np.sin(2.0 * math.pi * (2480.0 if pitch == 53 else 3620.0) * t) * np.exp(-t / 0.09)
        sig = ((0.55 * hp + (0.35 if pitch == 53 else 0.15) * bell) * np.exp(-t / tau)).astype(np.float32)
        sig *= 0.22 * vel_norm
        pan = -0.30 if pitch in (49, 55) else 0.30
        return sig, pan

    # ---- FALLBACK PERCUSSION (cowbell, woodblock, shaker, etc.) ----
    n = int(0.10 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    f = 420.0 + (pitch % 12) * 65.0
    sig = (np.sin(2.0 * math.pi * f * t) * np.exp(-t / 0.028)).astype(np.float32) * (0.24 * vel_norm)
    return sig, 0.15


def _add_subtle_room_reverb(stereo: np.ndarray, sr: int, wet: float = 0.14) -> np.ndarray:
    """Lightweight multi-tap stereo room reverb for natural acoustic polish."""
    out = stereo.copy()
    taps_ms = [(19.0, 0.42, 0.34), (31.0, 0.31, 0.39), (47.0, 0.24, 0.20), (67.0, 0.17, 0.22)]
    n = stereo.shape[0]
    for ms, g_l, g_r in taps_ms:
        d = int(ms * 0.001 * sr)
        if d < n:
            out[d:, 0] += wet * g_l * stereo[:-d, 1]
            out[d:, 1] += wet * g_r * stereo[:-d, 0]
    return out


def render_midi_to_audio(
    piece: MidiPiece,
    sample_rate: int = 44100,
    tail_sec: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Render a MidiPiece into float32 stereo audio array of shape `[N, 2]` in [-1, 1]."""
    if not piece.notes:
        return np.zeros((int(sample_rate * 0.5), 2), dtype=np.float32)

    tick_to_sec = _tick_to_sec_mapper(piece)
    note_times = [
        (tick_to_sec(n.start_tick), max(0.05, tick_to_sec(n.end_tick) - tick_to_sec(n.start_tick)), n)
        for n in piece.notes
    ]
    end_sec = max(st + dur for st, dur, _ in note_times) + tail_sec
    total_samples = int(math.ceil(end_sec * sample_rate))
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    rng = np.random.default_rng(seed)
    has_piano = any(not n.is_drum and n.channel != 9 for n in piece.notes)

    for st_sec, dur_sec, n in note_times:
        start_idx = int(round(st_sec * sample_rate))
        if start_idx < 0 or start_idx >= total_samples:
            continue
        if n.is_drum or n.channel == 9:
            mono, pan = _synth_drum_hit(n.pitch, n.velocity, sample_rate, rng)
        else:
            mono, pan = _synth_piano_note(n.pitch, n.velocity, dur_sec, sample_rate, rng)

        end_idx = min(total_samples, start_idx + len(mono))
        seg = mono[: end_idx - start_idx]
        # Constant-power pan law
        angle = (pan + 1.0) * 0.25 * math.pi
        g_l = math.cos(angle)
        g_r = math.sin(angle)
        stereo[start_idx:end_idx, 0] += seg * g_l
        stereo[start_idx:end_idx, 1] += seg * g_r

    # Add warm room reverb (more for piano, tighter for drums)
    stereo = _add_subtle_room_reverb(stereo, sample_rate, wet=0.16 if has_piano else 0.08)

    # Gentle soft-clip limiter + peak normalize to -1.0 dBFS (~0.89)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        if peak > 0.9:
            stereo = np.tanh(stereo / peak * 1.15)
            peak = float(np.max(np.abs(stereo)))
        stereo = stereo * (0.89 / peak)

    return np.clip(stereo, -1.0, 1.0).astype(np.float32)


def write_wav(path: Union[str, Path], stereo: np.ndarray, sample_rate: int = 44100) -> Path:
    """Write float32 stereo audio in [-1, 1] to 16-bit PCM WAV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out


def render_midi_to_wav(
    piece: MidiPiece,
    wav_path: Union[str, Path],
    sample_rate: int = 44100,
    seed: int = 0,
) -> Dict[str, float]:
    """Render a MidiPiece directly to a 16-bit stereo WAV file and return audio stats."""
    audio = render_midi_to_audio(piece, sample_rate=sample_rate, seed=seed)
    write_wav(wav_path, audio, sample_rate=sample_rate)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    return {
        "duration_sec": float(audio.shape[0] / sample_rate),
        "sample_rate": float(sample_rate),
        "rms": rms,
        "peak": float(np.max(np.abs(audio))),
        "file_bytes": float(Path(wav_path).stat().st_size),
    }
