"""PyTorch 6-Layer 1.58-bit MonoKernel-MIDI Transformer + 4-bit Vocab Head QAT.

Supports clean two-stage training:
  Stage 1: FP16/BF16 pretraining (set_quant_mode("fp16", "fp16"))
  Stage 2: BitNet b1.58 STE QAT for all 6 Transformer layers + 4-bit symmetric
           group-wise STE QAT for token embedding & LM head
           (set_quant_mode("bitnet_158", "int4"))

Includes exact binary `.mkmd` weight packer matching `architecture.compute_footprint`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .architecture import (
    MonoKernelMidiConfig,
    compute_footprint,
    layer_linear_shapes,
    pack_ternary_2bit,
    pack_ternary_5perbyte,
    quantize_pack_int4,
    quantize_ternary_absmean,
    unpack_dequant_int4,
    unpack_ternary_2bit,
    unpack_ternary_5perbyte,
)

from .tokenizer import BAR_ID, EOS_ID

BodyQuantMode = Literal["fp16", "bitnet_158", "bitnet_158_prequant"]
HeadQuantMode = Literal["fp16", "int4"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(orig_dtype) * self.weight


def _build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # [T, head_dim/2]
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    orig_dtype = x.dtype
    x_f = x.float()
    x1 = x_f[..., 0::2]
    x2 = x_f[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    return out.to(orig_dtype)


def _ste_quant_act_int8(x: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 per-token absmax 8-bit activation quantization with STE."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    x_q = (x / scale).round().clamp(-128.0, 127.0) * scale
    return x + (x_q - x).detach()


def _ste_quant_weight_158(w: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 per-row absmean ternary {-1, 0, +1} weight quantization with STE."""
    scale = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    w_q = (w / scale).round().clamp(-1.0, 1.0) * scale
    return w + (w_q - w).detach()


def _ste_quant_weight_int4(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Symmetric group-wise 4-bit [-7, +7] quantization with STE."""
    orig_shape = w.shape
    flat = w.reshape(-1)
    pad = (-flat.numel()) % group_size
    if pad:
        flat_p = F.pad(flat, (0, pad))
    else:
        flat_p = flat
    groups = flat_p.reshape(-1, group_size)
    scale = (groups.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-6)
    q = (groups / scale).round().clamp(-7.0, 7.0) * scale
    w_q = q.reshape(-1)[: flat.numel()].reshape(orig_shape)
    return w + (w_q - w).detach()


class BitLinear158(nn.Module):
    """Linear layer supporting seamless FP16 -> BitNet b1.58 STE QAT."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.quant_mode: BodyQuantMode = "fp16"
        self.qat_alpha: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "bitnet_158":
            x_q = _ste_quant_act_int8(x)
            w_q = _ste_quant_weight_158(self.weight)
            if self.qat_alpha < 1.0:
                x_eff = (1.0 - self.qat_alpha) * x + self.qat_alpha * x_q
                w_eff = (1.0 - self.qat_alpha) * self.weight + self.qat_alpha * w_q
            else:
                x_eff, w_eff = x_q, w_q
            return F.linear(x_eff, w_eff)
        if self.quant_mode == "bitnet_158_prequant":
            return F.linear(_ste_quant_act_int8(x), self.weight)
        return F.linear(x, self.weight)


class QuantizedEmbedding4Bit(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, group_size: int = 128) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.group_size = group_size
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.quant_mode: HeadQuantMode = "fp16"

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w = _ste_quant_weight_int4(self.weight, self.group_size) if self.quant_mode == "int4" else self.weight
        return F.embedding(input_ids, w)


class QuantizedLinear4Bit(nn.Module):
    def __init__(self, in_features: int, out_features: int, group_size: int = 128) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.quant_mode: HeadQuantMode = "fp16"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _ste_quant_weight_int4(self.weight, self.group_size) if self.quant_mode == "int4" else self.weight
        return F.linear(x, w)


class MonoKernelAttention(nn.Module):
    def __init__(self, cfg: MonoKernelMidiConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_repeat = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout

        self.q_proj = BitLinear158(cfg.d_model, cfg.d_model)
        self.k_proj = BitLinear158(cfg.d_model, cfg.kv_dim)
        self.v_proj = BitLinear158(cfg.d_model, cfg.kv_dim)
        self.o_proj = BitLinear158(cfg.d_model, cfg.d_model)
        self.sub_norm = RMSNorm(cfg.d_model) if cfg.use_subln else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)

        if self.kv_repeat > 1:
            k_attn = k.repeat_interleave(self.kv_repeat, dim=1)
            v_attn = v.repeat_interleave(self.kv_repeat, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = past_kv is None and T > 1
        attn_drop = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=attn_drop, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.o_proj(self.sub_norm(y))
        return y, new_kv


class MonoKernelFFN(nn.Module):
    def __init__(self, cfg: MonoKernelMidiConfig) -> None:
        super().__init__()
        self.swiglu = cfg.swiglu
        if cfg.swiglu:
            self.gate_proj = BitLinear158(cfg.d_model, cfg.d_ff)
            self.up_proj = BitLinear158(cfg.d_model, cfg.d_ff)
        else:
            self.up_proj = BitLinear158(cfg.d_model, cfg.d_ff)
        self.sub_norm = RMSNorm(cfg.d_ff) if cfg.use_subln else nn.Identity()
        self.down_proj = BitLinear158(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swiglu:
            h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        else:
            h = F.gelu(self.up_proj(x))
        return self.down_proj(self.drop(self.sub_norm(h)))


class MonoKernelBlock(nn.Module):
    def __init__(self, cfg: MonoKernelMidiConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = MonoKernelAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = MonoKernelFFN(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h, new_kv = self.attn(self.attn_norm(x), cos, sin, past_kv=past_kv)
        x = x + self.drop(h)
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x, new_kv


class MonoKernelMidiLM(nn.Module):
    """6-layer 1.58-bit Symbolic MIDI Transformer (<1.6 MB packed weights)."""

    def __init__(self, cfg: Optional[MonoKernelMidiConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MonoKernelMidiConfig()
        c = self.cfg

        self.tok_emb = QuantizedEmbedding4Bit(c.vocab_size, c.d_model, group_size=c.head_group_size)
        self.emb_drop = nn.Dropout(c.dropout)
        self.layers = nn.ModuleList([MonoKernelBlock(c) for _ in range(c.n_layers)])
        self.final_norm = RMSNorm(c.d_model)
        if c.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = QuantizedLinear4Bit(c.d_model, c.vocab_size, group_size=c.head_group_size)

        cos, sin = _build_rope_cache(c.max_seq_len, c.head_dim, theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Scaled residual init for stable deep BitNet training
        scale_factor = 1.0 / math.sqrt(2.0 * c.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=0.02 * scale_factor)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=0.02 * scale_factor)

    def set_quant_mode(
        self,
        body_mode: BodyQuantMode,
        head_mode: HeadQuantMode,
        qat_alpha: float = 1.0,
    ) -> None:
        self.tok_emb.quant_mode = head_mode
        if self.lm_head is not None:
            self.lm_head.quant_mode = head_mode
        for m in self.modules():
            if isinstance(m, BitLinear158):
                m.quant_mode = body_mode
                m.qat_alpha = float(qat_alpha)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        ignore_index: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T = input_ids.shape
        start_pos = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        if start_pos + T > self.cfg.max_seq_len:
            raise ValueError(f"Sequence position {start_pos + T} exceeds max_seq_len={self.cfg.max_seq_len}")

        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]

        x = self.emb_drop(self.tok_emb(input_ids))
        new_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, nkv = layer(x, cos, sin, past_kv=pkv)
            new_kvs.append(nkv)

        x = self.final_norm(x)
        if self.lm_head is not None:
            logits = self.lm_head(x)
        else:
            w = (
                _ste_quant_weight_int4(self.tok_emb.weight, self.cfg.head_group_size)
                if self.tok_emb.quant_mode == "int4"
                else self.tok_emb.weight
            )
            logits = F.linear(x, w)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return logits, loss, new_kvs

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.85,
        top_p: float = 0.92,
        repetition_penalty: float = 1.05,
        eos_token_id: Optional[int] = EOS_ID,
        stop_after_bars: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive KV-cached nucleus sampling with sliding context window."""
        was_training = self.training
        self.eval()
        ids = prompt_ids.clone()
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)

        bars = 0
        if stop_after_bars is not None:
            if ids.shape[0] != 1:
                raise ValueError("Bar-bounded generation takes one prompt at a time.")
            bars = int((ids == BAR_ID).sum().item())
            if bars > stop_after_bars:
                if was_training:
                    self.train()
                return ids

        # Truncate only the context, preserving the full sequence for the caller.
        context = ids[:, -(self.cfg.max_seq_len - 1) :]
        logits, _, past_kvs = self.forward(context)

        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                recent = ids[:, -64:]
                for b in range(ids.shape[0]):
                    uniq = torch.unique(recent[b])
                    vals = next_logits[b, uniq]
                    next_logits[b, uniq] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty
                    )

            if stop_after_bars is not None:
                next_logits[:, EOS_ID] = -torch.inf

            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_probs, dim=-1)
                    mask = (cdf - sorted_probs) > top_p
                    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    sampled = torch.multinomial(sorted_probs, num_samples=1)
                    next_tok = torch.gather(sorted_idx, -1, sampled)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1)

            ids = torch.cat([ids, next_tok], dim=1)
            if stop_after_bars is not None:
                bars += int(next_tok.item() == BAR_ID)
                if bars > stop_after_bars:
                    break
            elif eos_token_id is not None and (next_tok == eos_token_id).all():
                break

            # If KV cache hits max_seq_len, slide window cleanly by re-prefilling recent half
            cur_kv_len = past_kvs[0][0].shape[2]
            if cur_kv_len >= self.cfg.max_seq_len:
                window = ids[:, -(self.cfg.max_seq_len // 2) :]
                logits, _, past_kvs = self.forward(window)
            else:
                logits, _, past_kvs = self.forward(next_tok, past_kvs=past_kvs)

        if was_training:
            self.train()
        return ids

    def export_packed_mkmd(self, path: Union[str, Path], pack_mode: Optional[str] = None) -> Dict[str, int]:
        """Serialize trained weights into the exact `.mkmd` packed binary format."""
        cfg = self.cfg
        if pack_mode is not None and pack_mode != cfg.body_pack_mode:
            cfg = MonoKernelMidiConfig(**{**cfg.to_dict(), "body_pack_mode": pack_mode})
        packer = pack_ternary_5perbyte if cfg.body_pack_mode == "ternary_5perbyte" else pack_ternary_2bit

        buf = bytearray()
        buf.extend(cfg.pack_header_bytes())

        # 1. Token embedding (4-bit + FP16 scales)
        emb_packed, emb_scales = quantize_pack_int4(
            self.tok_emb.weight.detach().cpu().float().numpy(),
            group_size=cfg.head_group_size,
        )
        buf.extend(emb_packed)
        buf.extend(emb_scales.tobytes())

        # 2. Layers: ternary linears + FP16 per-row scales + FP16 RMSNorm weights
        expected_shapes = layer_linear_shapes(cfg)
        for layer in self.layers:
            buf.extend(layer.attn_norm.weight.detach().cpu().to(torch.float16).numpy().tobytes())
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.attn, name)
                w_np = lin.weight.detach().cpu().float().numpy()
                assert tuple(w_np.shape) == expected_shapes[name]
                w_q, scales = quantize_ternary_absmean(w_np)
                buf.extend(packer(w_q))
                buf.extend(scales.tobytes())
            if cfg.use_subln:
                buf.extend(layer.attn.sub_norm.weight.detach().cpu().to(torch.float16).numpy().tobytes())

            buf.extend(layer.ffn_norm.weight.detach().cpu().to(torch.float16).numpy().tobytes())
            ffn_names = ("gate_proj", "up_proj", "down_proj") if cfg.swiglu else ("up_proj", "down_proj")
            for name in ffn_names:
                lin = getattr(layer.ffn, name)
                w_np = lin.weight.detach().cpu().float().numpy()
                assert tuple(w_np.shape) == expected_shapes[name]
                w_q, scales = quantize_ternary_absmean(w_np)
                buf.extend(packer(w_q))
                buf.extend(scales.tobytes())
            if cfg.use_subln:
                buf.extend(layer.ffn.sub_norm.weight.detach().cpu().to(torch.float16).numpy().tobytes())

        # 3. Final norm (FP16)
        buf.extend(self.final_norm.weight.detach().cpu().to(torch.float16).numpy().tobytes())

        # 4. LM Head (4-bit + FP16 scales if untied)
        if not cfg.tie_word_embeddings and self.lm_head is not None:
            head_packed, head_scales = quantize_pack_int4(
                self.lm_head.weight.detach().cpu().float().numpy(),
                group_size=cfg.head_group_size,
            )
            buf.extend(head_packed)
            buf.extend(head_scales.tobytes())

        expected = compute_footprint(cfg).total_packed_bytes
        if len(buf) != expected:
            raise AssertionError(f"Packed byte mismatch: wrote {len(buf)} != predicted {expected}")

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(buf))
        return {"written_bytes": len(buf), "predicted_bytes": expected}

    @classmethod
    def from_packed_mkmd(cls, path: Union[str, Path]) -> "MonoKernelMidiLM":
        """Load a packed `.mkmd` binary directly into a quantized MonoKernelMidiLM."""
        raw = Path(path).read_bytes()
        cfg = MonoKernelMidiConfig.unpack_header_bytes(raw)
        model = cls(cfg)
        model.eval()
        unpacker = unpack_ternary_5perbyte if cfg.body_pack_mode == "ternary_5perbyte" else unpack_ternary_2bit
        weights_per_byte = 5 if cfg.body_pack_mode == "ternary_5perbyte" else 4

        pos = len(cfg.pack_header_bytes())

        def read_slice(n_bytes: int) -> bytes:
            nonlocal pos
            chunk = raw[pos : pos + n_bytes]
            if len(chunk) != n_bytes:
                raise ValueError(f"Unexpected EOF reading {n_bytes} bytes at offset {pos}")
            pos += n_bytes
            return chunk

        def read_fp16(n_elems: int) -> torch.Tensor:
            arr = np.frombuffer(read_slice(n_elems * 2), dtype=np.float16).astype(np.float32).copy()
            return torch.from_numpy(arr)

        def read_int4(shape: Tuple[int, int]) -> torch.Tensor:
            numel = shape[0] * shape[1]
            n_packed = math.ceil(numel / 2)
            n_scales = math.ceil(numel / cfg.head_group_size)
            packed = read_slice(n_packed)
            scales = np.frombuffer(read_slice(n_scales * 2), dtype=np.float16)
            arr = unpack_dequant_int4(packed, scales, shape, group_size=cfg.head_group_size)
            return torch.from_numpy(arr.copy())

        def read_ternary(shape: Tuple[int, int]) -> torch.Tensor:
            out_f, in_f = shape
            n_packed = math.ceil((out_f * in_f) / weights_per_byte)
            packed = read_slice(n_packed)
            scales = np.frombuffer(read_slice(out_f * 2), dtype=np.float16).astype(np.float32)
            w_q = unpacker(packed, shape).astype(np.float32)
            return torch.from_numpy((w_q * scales[:, None]).copy())

        with torch.no_grad():
            model.tok_emb.weight.copy_(read_int4((cfg.vocab_size, cfg.d_model)))
            expected_shapes = layer_linear_shapes(cfg)
            for layer in model.layers:
                layer.attn_norm.weight.copy_(read_fp16(cfg.d_model))
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(layer.attn, name).weight.copy_(read_ternary(expected_shapes[name]))
                if cfg.use_subln:
                    layer.attn.sub_norm.weight.copy_(read_fp16(cfg.d_model))

                layer.ffn_norm.weight.copy_(read_fp16(cfg.d_model))
                ffn_names = ("gate_proj", "up_proj", "down_proj") if cfg.swiglu else ("up_proj", "down_proj")
                for name in ffn_names:
                    getattr(layer.ffn, name).weight.copy_(read_ternary(expected_shapes[name]))
                if cfg.use_subln:
                    layer.ffn.sub_norm.weight.copy_(read_fp16(cfg.d_ff))

            model.final_norm.weight.copy_(read_fp16(cfg.d_model))
            if not cfg.tie_word_embeddings and model.lm_head is not None:
                model.lm_head.weight.copy_(read_int4((cfg.vocab_size, cfg.d_model)))

        if pos != len(raw):
            raise ValueError(f"Trailing bytes in MKMD file: consumed {pos} != total {len(raw)}")
        # Weights are already exact unpacked ternary*fp16_scale & int4*fp16_scale;
        # keep BitNet b1.58 per-token INT8 activation quantization active on body.
        model.set_quant_mode("bitnet_158_prequant", "fp16", qat_alpha=1.0)
        return model
