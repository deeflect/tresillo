#!/usr/bin/env python3
"""Train 6-layer 1.58-bit MonoKernel-MIDI (FP16 -> BitNet b1.58 STE QAT + 4-bit Head QAT).

Datasets (100% legal, openly downloadable from Google Magenta):
  - Groove MIDI Dataset v1.0.0 (CC-BY-4.0) — expressive human drum grooves
  - MAESTRO v3.0.0 MIDI-only (CC-BY-NC-SA-4.0) — concert classical piano performances

Produces:
  - checkpoints/monokernel_midi_fp16_best.pt
  - checkpoints/monokernel_midi_qat_best.pt
  - checkpoints/monokernel_midi_158bit.mkmd  (1.31 MB 5-per-byte packed binary)
  - checkpoints/monokernel_midi_2bit.mkmd    (1.59 MB 2-bit Metal SIMD packed binary)
  - metrics/iter2_training_metrics.json      (full curves, NLL/PPL, musicality, latency)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Ensure repo root is importable when invoked as `python3 scripts/train_colab.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monokernel_midi.architecture import (
    MonoKernelMidiConfig,
    compute_footprint,
    compute_roofline,
    format_architecture_summary,
)
from monokernel_midi.dataset import (
    LEGAL_DATASETS,
    _collect_groove_entries,
    _collect_maestro_entries,
    download_and_extract,
    make_demo_drum_piece,
    make_demo_piano_piece,
    slice_token_windows,
    transpose_piano_piece,
)
from monokernel_midi.metrics import (
    aggregate_metrics,
    evaluate_lm_nll,
    evaluate_sequence_musicality,
    split_tokens_into_bars,
)
from monokernel_midi.midi_io import read_midi
from monokernel_midi.model import MonoKernelMidiLM
from monokernel_midi.tokenizer import BAR_ID, PAD_ID, RemiMidiTokenizer


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tokenize_worker(args: Tuple[str, str, str, Tuple[int, ...], int, int, bool]) -> List[List[int]]:
    """Worker process: read MIDI, apply optional transpositions, encode, and slice windows."""
    midi_path_s, ds_key, style, shifts, window_len, stride, apply_sustain = args
    tok = RemiMidiTokenizer()
    try:
        piece = read_midi(midi_path_s, apply_sustain=apply_sustain)
        if len(piece.notes) < 8:
            return []
        out_windows: List[List[int]] = []
        for sh in shifts:
            p_use = transpose_piano_piece(piece, sh) if sh != 0 else piece
            seq = tok.encode(p_use, style=style, add_bos_eos=True)
            out_windows.extend(slice_token_windows(seq, window_len=window_len, stride=stride, min_tokens=32))
        return out_windows
    except Exception:
        return []


def _pack_windows_uint16(windows: Sequence[Sequence[int]], window_len: int) -> np.ndarray:
    arr = np.full((len(windows), window_len), PAD_ID, dtype=np.uint16)
    for i, w in enumerate(windows):
        n = min(len(w), window_len)
        arr[i, :n] = np.asarray(w[:n], dtype=np.uint16)
    return arr


def prepare_domain_datasets(
    data_root: Path,
    cache_dir: Path,
    window_len: int = 512,
    maestro_train_max: int = 360,
    maestro_eval_max: int = 80,
    maestro_shifts: Tuple[int, ...] = (-3, 0, 3),
    num_workers: int = 4,
    smoke: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Download & tokenize Groove MIDI + MAESTRO into per-domain padded uint16 window arrays."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "dataset_manifest.json"
    keys = [
        "groove_train", "groove_validation", "groove_test",
        "maestro_train", "maestro_validation", "maestro_test",
    ]
    if not smoke and manifest_path.exists() and all((cache_dir / f"{k}.npy").exists() for k in keys):
        print(f"[data] Loading cached tokenized windows from {cache_dir}")
        arrays = {k: np.load(cache_dir / f"{k}.npy") for k in keys}
        manifest = json.loads(manifest_path.read_text())
        return arrays, manifest

    if smoke:
        tok = RemiMidiTokenizer()
        g_wins = [tok.encode(make_demo_drum_piece(bars=8, bpm=bpm), style="funk") for bpm in (95, 108, 120, 128)]
        m_wins = [tok.encode(make_demo_piano_piece(bars=8, bpm=bpm), style="classical") for bpm in (92, 112, 118, 130)]
        arrays = {
            "groove_train": _pack_windows_uint16(g_wins * 8, window_len),
            "groove_validation": _pack_windows_uint16(g_wins * 2, window_len),
            "groove_test": _pack_windows_uint16(g_wins * 2, window_len),
            "maestro_train": _pack_windows_uint16(m_wins * 8, window_len),
            "maestro_validation": _pack_windows_uint16(m_wins * 2, window_len),
            "maestro_test": _pack_windows_uint16(m_wins * 2, window_len),
        }
        manifest = {"mode": "smoke_synthetic", "windows": {k: int(len(v)) for k, v in arrays.items()}}
        return arrays, manifest

    t0 = time.time()
    groove_dir = download_and_extract("groove", data_root)
    maestro_dir = download_and_extract("maestro", data_root)

    groove_entries = _collect_groove_entries(groove_dir)
    maestro_entries = _collect_maestro_entries(
        maestro_dir,
        max_files_per_split={
            "train": maestro_train_max,
            "validation": maestro_eval_max,
            "test": maestro_eval_max,
        },
    )
    print(
        f"[data] Collected {len(groove_entries)} Groove MIDI files and "
        f"{len(maestro_entries)} MAESTRO files in {time.time() - t0:.1f}s"
    )

    arrays = {}
    stats: Dict[str, object] = {
        "licenses": {k: LEGAL_DATASETS[k].license_id for k in ("groove", "maestro")},
        "window_len": window_len,
        "maestro_train_shifts": list(maestro_shifts),
        "file_counts": {},
        "windows": {},
        "non_pad_tokens": {},
    }

    for ds_key, entries in (("groove", groove_entries), ("maestro", maestro_entries)):
        by_split: Dict[str, List[Tuple[Path, str]]] = {"train": [], "validation": [], "test": []}
        for p, sp, style in entries:
            by_split[sp].append((p, style))
        stats["file_counts"][ds_key] = {sp: len(v) for sp, v in by_split.items()}  # type: ignore[index]

        for sp in ("train", "validation", "test"):
            t_sp = time.time()
            shifts = maestro_shifts if (ds_key == "maestro" and sp == "train") else (0,)
            stride = 64 if (ds_key == "groove" and sp == "train") else (256 if sp == "train" else 384)
            apply_sustain = ds_key == "maestro"
            jobs = [
                (str(p), ds_key, style, shifts, window_len, stride, apply_sustain)
                for p, style in by_split[sp]
            ]
            all_wins: List[List[int]] = []
            if num_workers > 1 and len(jobs) > 16:
                with ProcessPoolExecutor(max_workers=num_workers) as ex:
                    for res in ex.map(_tokenize_worker, jobs, chunksize=8):
                        all_wins.extend(res)
            else:
                for j in jobs:
                    all_wins.extend(_tokenize_worker(j))

            # Deterministic shuffle of train windows; keep eval deterministic
            rng = random.Random(1337)
            if sp == "train":
                rng.shuffle(all_wins)

            key = f"{ds_key}_{sp}"
            arr = _pack_windows_uint16(all_wins, window_len)
            np.save(cache_dir / f"{key}.npy", arr)
            arrays[key] = arr
            n_tok = int((arr != PAD_ID).sum())
            stats["windows"][key] = int(len(arr))  # type: ignore[index]
            stats["non_pad_tokens"][key] = n_tok  # type: ignore[index]
            print(f"[data] {key:20s}: {len(arr):6d} windows | {n_tok:10,d} tokens ({time.time() - t_sp:.1f}s)")

    manifest_path.write_text(json.dumps(stats, indent=2))
    return arrays, stats


def build_optimizer(model: MonoKernelMidiLM, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def sample_mixed_batch(
    groove_arr: np.ndarray,
    maestro_arr: np.ndarray,
    batch_size: int,
    p_groove: float,
    rng: np.random.Generator,
) -> torch.Tensor:
    n_g = max(1, int(round(batch_size * p_groove)))
    n_m = batch_size - n_g
    idx_g = rng.integers(0, len(groove_arr), size=n_g)
    idx_m = rng.integers(0, len(maestro_arr), size=n_m)
    batch_np = np.concatenate([groove_arr[idx_g], maestro_arr[idx_m]], axis=0)
    return torch.from_numpy(batch_np.astype(np.int64))


def run_stage(
    stage_name: str,
    model: MonoKernelMidiLM,
    arrays: Dict[str, np.ndarray],
    device: torch.device,
    steps: int,
    batch_size: int,
    p_groove: float,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    weight_decay: float,
    eval_every: int,
    eval_max_windows: int,
    body_mode: str,
    head_mode: str,
    qat_ramp_steps: int,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    best_ckpt_path: Path,
    seed: int,
) -> Dict[str, object]:
    """Run one training stage (Stage 1 FP16 or Stage 2 BitNet 1.58-bit STE QAT)."""
    model.set_quant_mode(body_mode, head_mode, qat_alpha=0.0 if qat_ramp_steps > 0 else 1.0)
    optimizer = build_optimizer(model, lr=max_lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler and device.type == "cuda")
    rng = np.random.default_rng(seed)

    history: List[Dict[str, float]] = []
    best_balanced_nll = float("inf")
    best_step = 0
    t_stage = time.time()
    tokens_seen = 0
    running_loss = 0.0
    running_count = 0

    model.train()
    for step in range(1, steps + 1):
        lr = cosine_lr(step - 1, steps, warmup_steps, max_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if body_mode == "bitnet_158":
            alpha = min(1.0, step / max(1, qat_ramp_steps)) if qat_ramp_steps > 0 else 1.0
            model.set_quant_mode("bitnet_158", head_mode, qat_alpha=alpha)
        else:
            alpha = 0.0

        batch = sample_mixed_batch(
            arrays["groove_train"], arrays["maestro_train"], batch_size, p_groove, rng
        ).to(device, non_blocking=True)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss, _ = model(inp, targets=tgt, ignore_index=PAD_ID)
        else:
            _, loss, _ = model(inp, targets=tgt, ignore_index=PAD_ID)

        assert loss is not None
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        n_valid = int((tgt != PAD_ID).sum().item())
        tokens_seen += n_valid
        running_loss += float(loss.item())
        running_count += 1

        if step % eval_every == 0 or step == steps:
            # Always evaluate QAT at pure alpha=1.0 so metrics reflect true 1.58-bit inference
            if body_mode == "bitnet_158":
                model.set_quant_mode("bitnet_158", head_mode, qat_alpha=1.0)
            val_g = evaluate_lm_nll(
                model, arrays["groove_validation"], batch_size=batch_size,
                device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype,
                max_windows=eval_max_windows,
            )
            val_m = evaluate_lm_nll(
                model, arrays["maestro_validation"], batch_size=batch_size,
                device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype,
                max_windows=eval_max_windows,
            )
            bal_nll = 0.5 * (val_g["nll"] + val_m["nll"])
            bal_ppl = math.exp(min(bal_nll, 20.0))
            elapsed = time.time() - t_stage
            tok_s = tokens_seen / max(elapsed, 1e-6)
            tr_loss = running_loss / max(running_count, 1)
            running_loss = 0.0
            running_count = 0

            rec = {
                "step": float(step),
                "lr": float(lr),
                "qat_alpha": float(alpha),
                "train_loss": float(tr_loss),
                "val_groove_nll": float(val_g["nll"]),
                "val_groove_ppl": float(val_g["perplexity"]),
                "val_maestro_nll": float(val_m["nll"]),
                "val_maestro_ppl": float(val_m["perplexity"]),
                "val_balanced_nll": float(bal_nll),
                "val_balanced_ppl": float(bal_ppl),
                "elapsed_s": float(elapsed),
                "tok_per_sec": float(tok_s),
            }
            history.append(rec)
            print(
                f"[{stage_name}] step {step:4d}/{steps} | alpha={alpha:.2f} | lr={lr:.2e} | "
                f"tr={tr_loss:.3f} | val_G={val_g['nll']:.3f} (ppl {val_g['perplexity']:.2f}) | "
                f"val_M={val_m['nll']:.3f} (ppl {val_m['perplexity']:.2f}) | "
                f"bal_ppl={bal_ppl:.2f} | {tok_s/1e3:.1f}k tok/s"
            )

            # Save best checkpoint (only once QAT ramp has reached full 1.58-bit alpha >= 0.999)
            if (body_mode != "bitnet_158" or alpha >= 0.999) and bal_nll < best_balanced_nll:
                best_balanced_nll = bal_nll
                best_step = step
                best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "cfg": model.cfg.to_dict(),
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "body_mode": body_mode,
                        "head_mode": head_mode,
                        "best_step": best_step,
                        "val_balanced_nll": best_balanced_nll,
                    },
                    best_ckpt_path,
                )
            model.train()

    return {
        "stage": stage_name,
        "steps": steps,
        "best_step": best_step,
        "best_val_balanced_nll": best_balanced_nll,
        "best_val_balanced_ppl": math.exp(min(best_balanced_nll, 20.0)),
        "elapsed_s": time.time() - t_stage,
        "tokens_seen": tokens_seen,
        "history": history,
    }


def extract_2bar_prompt(tokens: Sequence[int]) -> Optional[List[int]]:
    """Extract header + first 2 bars from a tokenized window as a continuation prompt."""
    toks = [int(t) for t in tokens if int(t) != PAD_ID]
    bar_idxs = [i for i, t in enumerate(toks) if t == BAR_ID]
    if len(bar_idxs) < 4:
        return None
    # Keep header + bar 0 + bar 1 + start marker of bar 2
    prompt = toks[: bar_idxs[2] + 1]
    if len(prompt) < 12 or len(prompt) > 220:
        return None
    return prompt


@torch.no_grad()
def evaluate_generations(
    model: MonoKernelMidiLM,
    eval_windows: np.ndarray,
    device: torch.device,
    domain: str,
    n_samples: int = 12,
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: float = 0.92,
) -> Dict[str, Dict[str, float]]:
    """Generate continuations from held-out 2-bar prompts and compare vs ground truth."""
    tok = RemiMidiTokenizer()
    model.eval()
    gen_records: List[Dict[str, float]] = []
    gt_records: List[Dict[str, float]] = []

    step_stride = max(1, len(eval_windows) // max(1, n_samples * 3))
    for i in range(0, len(eval_windows), step_stride):
        if len(gen_records) >= n_samples:
            break
        row = eval_windows[i].tolist()
        prompt = extract_2bar_prompt(row)
        if prompt is None:
            continue
        prompt_t = torch.tensor(prompt, dtype=torch.long, device=device).unsqueeze(0)
        out = model.generate(
            prompt_t,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.05,
        )[0].cpu().tolist()
        # Evaluate full generated piece AND continuation-only slice
        gen_records.append(evaluate_sequence_musicality(out, tok))
        gt_trim = [int(t) for t in row if int(t) != PAD_ID][: len(out)]
        gt_records.append(evaluate_sequence_musicality(gt_trim, tok))

    generated = aggregate_metrics(gen_records)
    ground_truth = aggregate_metrics(gt_records)
    return {
        f"{domain}_generated": {key: value for key, value in generated.items() if math.isfinite(value)},
        f"{domain}_ground_truth": {key: value for key, value in ground_truth.items() if math.isfinite(value)},
        "num_evaluated": {"count": float(len(gen_records))},
    }


@torch.no_grad()
def benchmark_decode_latency(
    model: MonoKernelMidiLM,
    device: torch.device,
    prompt_len: int = 64,
    gen_tokens: int = 32,
    repeats: int = 5,
) -> Dict[str, float]:
    """Measure PyTorch eager KV-cached decode latency on current device (for reference vs Metal roofline)."""
    model.eval()
    prompt = torch.randint(4, 200, (1, prompt_len), device=device)
    # Warmup
    _ = model.generate(prompt, max_new_tokens=8, temperature=0.0, eos_token_id=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = model.generate(prompt, max_new_tokens=gen_tokens, temperature=0.85, top_p=0.92, eos_token_id=None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(times_ms))
    return {
        "device": str(device),
        "gen_tokens": float(gen_tokens),
        "median_ms_per_32tok_bar_pytorch_eager": median_ms,
        "ms_per_token_pytorch_eager": median_ms / gen_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 6-layer 1.58-bit MonoKernel-MIDI")
    parser.add_argument("--data-root", type=Path, default=Path("/content/monokernel_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/monokernel_cache"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--metrics-out", type=Path, default=Path("metrics/iter2_training_metrics.json"))
    parser.add_argument("--seeds-out", type=Path, default=Path("samples/heldout_seeds.json"))
    parser.add_argument("--fp16-steps", type=int, default=0, help="0 = auto based on GPU")
    parser.add_argument("--qat-steps", type=int, default=0, help="0 = auto based on GPU")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--p-groove", type=float, default=0.35)
    parser.add_argument("--fp16-lr", type=float, default=8e-4)
    parser.add_argument("--qat-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-max-windows", type=int, default=512)
    parser.add_argument("--maestro-train-max", type=int, default=360)
    parser.add_argument("--maestro-eval-max", type=int, default=80)
    parser.add_argument("--num-workers", type=int, default=max(2, min(8, (os.cpu_count() or 4))))
    parser.add_argument("--gen-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp-dtype", choices=("auto", "fp16"), default="auto")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke dry-run on synthetic MIDI")
    args = parser.parse_args()

    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    if device.type != "cuda" and not args.smoke:
        parser.error("Real-data training requires a CUDA GPU.")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    use_bf16 = device.type == "cuda" and args.amp_dtype == "auto" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16

    if args.smoke:
        fp16_steps = args.fp16_steps or 12
        qat_steps = args.qat_steps or 12
        batch_size = min(args.batch_size, 8)
        eval_every = 6
        gen_samples = 2
    else:
        # Auto-tune step budget cleanly for L4 vs T4 (~15–20 min total)
        default_steps = 4000 if use_bf16 else 2800
        fp16_steps = args.fp16_steps or default_steps
        qat_steps = args.qat_steps or default_steps
        batch_size = args.batch_size
        eval_every = args.eval_every
        gen_samples = args.gen_samples

    cfg = MonoKernelMidiConfig(
        vocab_size=512,
        d_model=256,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        d_ff=1024,
        max_seq_len=512,
        tie_word_embeddings=False,
        swiglu=True,
        use_subln=True,
        body_pack_mode="ternary_5perbyte",
        head_bits=4,
        head_group_size=128,
        dropout=args.dropout,
    )
    print(format_architecture_summary(cfg))
    print(f"[env] device={device} ({gpu_name}) | amp_dtype={amp_dtype} | fp16_steps={fp16_steps} | qat_steps={qat_steps}")

    arrays, data_stats = prepare_domain_datasets(
        data_root=args.data_root,
        cache_dir=args.cache_dir,
        window_len=cfg.max_seq_len,
        maestro_train_max=args.maestro_train_max,
        maestro_eval_max=args.maestro_eval_max,
        num_workers=args.num_workers,
        smoke=args.smoke,
    )

    model = MonoKernelMidiLM(cfg).to(device)
    fp16_ckpt = args.ckpt_dir / "monokernel_midi_fp16_best.pt"
    qat_ckpt = args.ckpt_dir / "monokernel_midi_qat_best.pt"

    # ---- Stage 1: FP16 / BF16 Pretraining ----
    print("\n=== STAGE 1: FP16/BF16 Pretraining ===")
    stage1_stats = run_stage(
        stage_name="FP16",
        model=model,
        arrays=arrays,
        device=device,
        steps=fp16_steps,
        batch_size=batch_size,
        p_groove=args.p_groove,
        max_lr=args.fp16_lr,
        min_lr=args.fp16_lr * 0.05,
        warmup_steps=max(2, min(200, fp16_steps // 10)),
        weight_decay=args.weight_decay,
        eval_every=eval_every,
        eval_max_windows=args.eval_max_windows,
        body_mode="fp16",
        head_mode="fp16",
        qat_ramp_steps=0,
        amp_dtype=amp_dtype,
        use_scaler=use_scaler,
        best_ckpt_path=fp16_ckpt,
        seed=args.seed,
    )

    # Reload best FP16 checkpoint for clean held-out test eval + PTQ ablation + Stage 2 init
    ckpt1 = torch.load(fp16_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt1["state_dict"])

    print("\n=== Evaluating Best FP16 on Held-Out Test Splits ===")
    model.set_quant_mode("fp16", "fp16", qat_alpha=0.0)
    test_fp16_g = evaluate_lm_nll(model, arrays["groove_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    test_fp16_m = evaluate_lm_nll(model, arrays["maestro_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    print(f"[TEST FP16]     Groove NLL={test_fp16_g['nll']:.4f} (PPL {test_fp16_g['perplexity']:.2f}) | MAESTRO NLL={test_fp16_m['nll']:.4f} (PPL {test_fp16_m['perplexity']:.2f})")

    # Zero-shot PTQ ablation (before QAT!)
    model.set_quant_mode("bitnet_158", "int4", qat_alpha=1.0)
    test_ptq_g = evaluate_lm_nll(model, arrays["groove_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    test_ptq_m = evaluate_lm_nll(model, arrays["maestro_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    print(f"[TEST PTQ 1.58] Groove NLL={test_ptq_g['nll']:.4f} (PPL {test_ptq_g['perplexity']:.2f}) | MAESTRO NLL={test_ptq_m['nll']:.4f} (PPL {test_ptq_m['perplexity']:.2f})")

    # Musical generation eval for FP16
    model.set_quant_mode("fp16", "fp16", qat_alpha=0.0)
    fp16_gen_g = evaluate_generations(model, arrays["groove_test"], device, "groove", n_samples=gen_samples)
    fp16_gen_m = evaluate_generations(model, arrays["maestro_test"], device, "maestro", n_samples=gen_samples)

    # ---- Stage 2: BitNet b1.58 STE QAT + 4-bit Head QAT ----
    print("\n=== STAGE 2: 1.58-bit STE QAT + 4-bit Head QAT ===")
    stage2_stats = run_stage(
        stage_name="QAT1.58",
        model=model,
        arrays=arrays,
        device=device,
        steps=qat_steps,
        batch_size=batch_size,
        p_groove=args.p_groove,
        max_lr=args.qat_lr,
        min_lr=args.qat_lr * 0.04,
        warmup_steps=max(2, min(150, qat_steps // 12)),
        weight_decay=args.weight_decay * 0.5,
        eval_every=eval_every,
        eval_max_windows=args.eval_max_windows,
        body_mode="bitnet_158",
        head_mode="int4",
        qat_ramp_steps=max(2, int(qat_steps * 0.12)),
        amp_dtype=amp_dtype,
        use_scaler=use_scaler,
        best_ckpt_path=qat_ckpt,
        seed=args.seed + 1000,
    )

    ckpt2 = torch.load(qat_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt2["state_dict"])
    model.set_quant_mode("bitnet_158", "int4", qat_alpha=1.0)

    print("\n=== Evaluating Best 1.58-bit QAT on Held-Out Test Splits ===")
    test_qat_g = evaluate_lm_nll(model, arrays["groove_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    test_qat_m = evaluate_lm_nll(model, arrays["maestro_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    print(f"[TEST QAT 1.58] Groove NLL={test_qat_g['nll']:.4f} (PPL {test_qat_g['perplexity']:.2f}) | MAESTRO NLL={test_qat_m['nll']:.4f} (PPL {test_qat_m['perplexity']:.2f})")

    # Export exact packed binary `.mkmd` files (5-per-byte 1.31 MB + 2-bit SIMD 1.59 MB)
    mkmd_5pb = args.ckpt_dir / "monokernel_midi_158bit.mkmd"
    mkmd_2b = args.ckpt_dir / "monokernel_midi_2bit.mkmd"
    pack_5pb = model.export_packed_mkmd(mkmd_5pb, pack_mode="ternary_5perbyte")
    pack_2b = model.export_packed_mkmd(mkmd_2b, pack_mode="ternary_2bit")
    print(f"[export] 5-per-byte .mkmd: {pack_5pb['written_bytes']:,} bytes ({pack_5pb['written_bytes']/1048576:.3f} MB)")
    print(f"[export] 2-bit SIMD .mkmd: {pack_2b['written_bytes']:,} bytes ({pack_2b['written_bytes']/1048576:.3f} MB)")

    # Verify exact reloaded `.mkmd` NLL matches QAT model!
    reloaded = MonoKernelMidiLM.from_packed_mkmd(mkmd_5pb).to(device)
    test_mkmd_g = evaluate_lm_nll(reloaded, arrays["groove_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    test_mkmd_m = evaluate_lm_nll(reloaded, arrays["maestro_test"], batch_size=batch_size, device=device, use_amp=(device.type == "cuda"), amp_dtype=amp_dtype)
    print(f"[TEST MKMD BIN] Groove NLL={test_mkmd_g['nll']:.4f} (PPL {test_mkmd_g['perplexity']:.2f}) | MAESTRO NLL={test_mkmd_m['nll']:.4f} (PPL {test_mkmd_m['perplexity']:.2f})")

    # Musical generation eval for 1.58-bit QAT (from exact unpacked .mkmd weights!)
    qat_gen_g = evaluate_generations(reloaded, arrays["groove_test"], device, "groove", n_samples=gen_samples)
    qat_gen_m = evaluate_generations(reloaded, arrays["maestro_test"], device, "maestro", n_samples=gen_samples)

    # Ternary weight sparsity diagnostics (% zeros in {-1, 0, +1})
    zero_cnt = 0
    total_body_w = 0
    for m in model.modules():
        if m.__class__.__name__ == "BitLinear158":
            w = m.weight.detach()
            s = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
            q = (w / s).round().clamp(-1.0, 1.0)
            zero_cnt += int((q == 0).sum().item())
            total_body_w += q.numel()

    latency_ref = benchmark_decode_latency(reloaded, device=device)

    fp_5pb = compute_footprint(cfg)
    cfg_2b = MonoKernelMidiConfig(**{**cfg.to_dict(), "body_pack_mode": "ternary_2bit"})
    fp_2b = compute_footprint(cfg_2b)
    roof_5pb = compute_roofline(cfg)

    def _bal(g: Dict[str, float], m: Dict[str, float]) -> Dict[str, float]:
        nll = 0.5 * (g["nll"] + m["nll"])
        return {
            "balanced_nll": nll,
            "balanced_ppl": math.exp(min(nll, 20.0)),
            "groove": g,
            "maestro": m,
        }

    report = {
        "environment": {
            "device": str(device),
            "gpu_name": gpu_name,
            "amp_dtype": str(amp_dtype),
            "torch_version": torch.__version__,
            "smoke": args.smoke,
        },
        "config": cfg.to_dict(),
        "run_arguments": vars(args),
        "footprint": {
            "total_params": fp_5pb.total_params,
            "fp16_mb": fp_5pb.fp16_bytes / 1048576,
            "packed_5perbyte_bytes": pack_5pb["written_bytes"],
            "packed_5perbyte_mb": pack_5pb["written_bytes"] / 1048576,
            "packed_2bit_bytes": pack_2b["written_bytes"],
            "packed_2bit_mb": pack_2b["written_bytes"] / 1048576,
            "body_fraction_pct_5pb": fp_5pb.body_fraction_pct,
            "vocab_fraction_pct_5pb": fp_5pb.vocab_fraction_pct,
            "working_set_mb_5pb": fp_5pb.total_working_set_mb,
            "working_set_mb_2bit": fp_2b.total_working_set_mb,
            "ternary_zero_sparsity_pct": 100.0 * zero_cnt / max(total_body_w, 1),
            "apple_m4_slc_ms_per_32tok_bar": roof_5pb["apple_m4_slc"].ms_per_32tok_bar,
            "apple_a18_slc_ms_per_32tok_bar": roof_5pb["apple_a18_pro_slc"].ms_per_32tok_bar,
        },
        "datasets": data_stats,
        "stage1_fp16": stage1_stats,
        "stage2_qat_158": stage2_stats,
        "test_nll_comparison": {
            "fp16": _bal(test_fp16_g, test_fp16_m),
            "ptq_158bit_zeroshot": _bal(test_ptq_g, test_ptq_m),
            "qat_158bit_4bithead": _bal(test_qat_g, test_qat_m),
            "exported_mkmd_binary": _bal(test_mkmd_g, test_mkmd_m),
        },
        "musical_generation_eval": {
            "fp16": {"groove": fp16_gen_g, "maestro": fp16_gen_m},
            "qat_158bit_mkmd": {"groove": qat_gen_g, "maestro": qat_gen_m},
        },
        "latency_reference": latency_ref,
    }

    # Export real held-out 2-bar test seeds for Iteration 3 sample generation
    heldout_seeds: Dict[str, List[int]] = {}
    g_picked: List[List[int]] = []
    for row in arrays["groove_test"]:
        p = extract_2bar_prompt(row.tolist())
        if p is not None and 25 <= len(p) <= 160:
            g_picked.append(p)
    if g_picked:
        idxs = [0, len(g_picked) // 3, (2 * len(g_picked)) // 3]
        for name, ii in zip(("groove_funk", "groove_jazz", "groove_hiphop"), idxs):
            heldout_seeds[name] = g_picked[min(ii, len(g_picked) - 1)]
    m_picked: List[List[int]] = []
    for row in arrays["maestro_test"]:
        p = extract_2bar_prompt(row.tolist())
        if p is not None and 35 <= len(p) <= 180:
            m_picked.append(p)
    if m_picked:
        for name, ii in zip(("maestro_lyrical", "maestro_expressive"), (0, len(m_picked) // 2)):
            heldout_seeds[name] = m_picked[min(ii, len(m_picked) - 1)]
    seeds_path = args.seeds_out
    seeds_path.parent.mkdir(parents=True, exist_ok=True)
    seeds_path.write_text(json.dumps(heldout_seeds))

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(report, indent=2, default=str, allow_nan=False))
    print(f"\n[done] Saved full training & evaluation report to {args.metrics_out}")


if __name__ == "__main__":
    main()
