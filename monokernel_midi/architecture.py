"""Architecture sizing, exact 1.58-bit/4-bit bit-packing, and Apple Silicon roofline model.

Demonstrates the Tiny-Vocab Physics Cheat Code:
  - English MonoKernel (V=16,384) spends 64–78% of its cache budget on the vocabulary.
  - MonoKernel-MIDI (V=512) spends 90–95% of its 1.3–1.6 MB packed weights on 6 deep
    musical Transformer layers, staying 100% resident inside Apple M4/A18 L2/SLC
    (2.8–3.1 MB total including 512-token FP16 KV cache) and generating a 32-token
    musical bar in <0.5 ms (<1.33 ms 64-sample @ 48 kHz audio buffer!).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import struct
from typing import Dict, Literal, Tuple

import numpy as np

MKMD_MAGIC = b"MKMD0001"  # 8-byte binary header magic for packed MonoKernel-MIDI weights
PackMode = Literal["ternary_5perbyte", "ternary_2bit"]


@dataclass(frozen=True)
class MonoKernelMidiConfig:
    vocab_size: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 1024
    max_seq_len: int = 512
    tie_word_embeddings: bool = False
    swiglu: bool = True
    use_subln: bool = True  # BitNet b1.58 sub-LayerNorm before o_proj and down_proj
    body_pack_mode: PackMode = "ternary_5perbyte"
    head_bits: int = 4
    head_group_size: int = 128
    rope_theta: float = 10000.0
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.body_pack_mode not in ("ternary_5perbyte", "ternary_2bit"):
            raise ValueError(f"Unsupported body_pack_mode: {self.body_pack_mode}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def pack_header_bytes(self) -> bytes:
        """60-byte canonical binary header shared with Swift/Metal AUv3 runtime."""
        pack_code = 1 if self.body_pack_mode == "ternary_5perbyte" else 2
        flags = (int(self.tie_word_embeddings) << 0) | (int(self.swiglu) << 1) | (int(self.use_subln) << 2)
        return struct.pack(
            "<8sIIIIIIIIIIIIf",
            MKMD_MAGIC,
            1,  # format version
            self.vocab_size,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.d_ff,
            self.max_seq_len,
            pack_code,
            self.head_bits,
            self.head_group_size,
            flags,
            float(self.rope_theta),
        )

    @classmethod
    def unpack_header_bytes(cls, data: bytes) -> "MonoKernelMidiConfig":
        """Parse the 60-byte canonical binary header back into a MonoKernelMidiConfig."""
        fmt = "<8sIIIIIIIIIIIIf"
        sz = struct.calcsize(fmt)
        if len(data) < sz:
            raise ValueError(f"Header too short: {len(data)} < {sz}")
        (
            magic,
            version,
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            d_ff,
            max_seq_len,
            pack_code,
            head_bits,
            head_group_size,
            flags,
            rope_theta,
        ) = struct.unpack(fmt, data[:sz])
        if magic != MKMD_MAGIC:
            raise ValueError(f"Invalid MKMD magic: {magic!r}")
        if version != 1:
            raise ValueError(f"Unsupported MKMD version: {version}")
        pack_mode: PackMode = "ternary_5perbyte" if pack_code == 1 else "ternary_2bit"
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            tie_word_embeddings=bool(flags & 1),
            swiglu=bool(flags & 2),
            use_subln=bool(flags & 4),
            body_pack_mode=pack_mode,
            head_bits=head_bits,
            head_group_size=head_group_size,
            rope_theta=float(rope_theta),
            dropout=0.0,
        )


# ---------------------------------------------------------------------------
# Bit-exact 1.58-bit ternary & 4-bit group-wise packers / unpackers (NumPy)
# ---------------------------------------------------------------------------

def quantize_ternary_absmean(w: np.ndarray, eps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """BitNet b1.58 per-row absmean quantization -> (int8 in {-1, 0, +1}, fp16 scales)."""
    w_f32 = np.asarray(w, dtype=np.float32)
    scales = np.maximum(np.mean(np.abs(w_f32), axis=-1, keepdims=True), eps)
    q = np.clip(np.rint(w_f32 / scales), -1, 1).astype(np.int8)
    return q, scales.squeeze(-1).astype(np.float16)


def pack_ternary_5perbyte(w_q: np.ndarray) -> bytes:
    """Pack ternary {-1, 0, +1} int8 tensor into base-3 uint8 bytes (5 trits/byte = 1.60 bits/wt).

    Maps {-1, 0, +1} -> {0, 1, 2}. Since 3^5 = 243 <= 255, 5 weights pack losslessly per byte.
    """
    flat = np.asarray(w_q, dtype=np.int8).ravel()
    if flat.size == 0:
        return b""
    trits = (flat + 1).astype(np.uint16)  # {-1,0,+1} -> {0,1,2}
    pad = (-trits.size) % 5
    if pad:
        trits = np.pad(trits, (0, pad), constant_values=1)  # pad with 0 weight (trit=1)
    groups = trits.reshape(-1, 5)
    packed = (
        groups[:, 0]
        + groups[:, 1] * 3
        + groups[:, 2] * 9
        + groups[:, 3] * 27
        + groups[:, 4] * 81
    ).astype(np.uint8)
    return packed.tobytes()


def unpack_ternary_5perbyte(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Unpack base-3 5-per-byte ternary weights back to int8 {-1, 0, +1}."""
    numel = int(math.prod(shape))
    if numel == 0:
        return np.zeros(shape, dtype=np.int8)
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.uint16)
    expected_bytes = math.ceil(numel / 5)
    if arr.size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} packed bytes for shape {shape}, got {arr.size}")
    out = np.empty((arr.size, 5), dtype=np.int8)
    rem = arr.copy()
    for k in range(5):
        out[:, k] = (rem % 3).astype(np.int8) - 1
        rem //= 3
    return out.ravel()[:numel].reshape(shape)


def pack_ternary_2bit(w_q: np.ndarray) -> bytes:
    """Pack ternary {-1, 0, +1} int8 tensor into 2-bit Metal SIMD layout (4 weights/byte = 2.0 bits/wt).

    Encoding: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10 (zero division/modulo needed in Metal shader!).
    """
    flat = np.asarray(w_q, dtype=np.int8).ravel()
    if flat.size == 0:
        return b""
    codes = np.zeros(flat.size, dtype=np.uint8)
    codes[flat == 1] = 1
    codes[flat == -1] = 2
    pad = (-codes.size) % 4
    if pad:
        codes = np.pad(codes, (0, pad), constant_values=0)
    g = codes.reshape(-1, 4)
    packed = (g[:, 0] | (g[:, 1] << 2) | (g[:, 2] << 4) | (g[:, 3] << 6)).astype(np.uint8)
    return packed.tobytes()


def unpack_ternary_2bit(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Unpack 2-bit Metal SIMD ternary bytes back to int8 {-1, 0, +1}."""
    numel = int(math.prod(shape))
    if numel == 0:
        return np.zeros(shape, dtype=np.int8)
    arr = np.frombuffer(data, dtype=np.uint8)
    expected_bytes = math.ceil(numel / 4)
    if arr.size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} packed bytes for shape {shape}, got {arr.size}")
    lut = np.array([0, 1, -1, 0], dtype=np.int8)
    out = np.empty((arr.size, 4), dtype=np.int8)
    out[:, 0] = lut[arr & 0x03]
    out[:, 1] = lut[(arr >> 2) & 0x03]
    out[:, 2] = lut[(arr >> 4) & 0x03]
    out[:, 3] = lut[(arr >> 6) & 0x03]
    return out.ravel()[:numel].reshape(shape)


def quantize_pack_int4(w: np.ndarray, group_size: int = 128) -> Tuple[bytes, np.ndarray]:
    """Symmetric group-wise 4-bit quantization [-7, +7], packed 2 nibbles/byte + FP16 scales."""
    flat = np.asarray(w, dtype=np.float32).ravel()
    pad = (-flat.size) % group_size
    if pad:
        flat_padded = np.pad(flat, (0, pad), constant_values=0.0)
    else:
        flat_padded = flat
    groups = flat_padded.reshape(-1, group_size)
    max_abs = np.max(np.abs(groups), axis=1, keepdims=True)
    scales = np.maximum(max_abs / 7.0, 1e-6).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.clip(np.rint(groups / scales_f32), -7, 7).astype(np.int8)
    # Trim padding before byte-packing (keep exact numel)
    q_trim = q.ravel()[: flat.size]
    if q_trim.size % 2:
        q_trim = np.pad(q_trim, (0, 1), constant_values=0)
    u4 = (q_trim.astype(np.int16) + 8).astype(np.uint8)  # [-7..+7] -> [1..15]
    pairs = u4.reshape(-1, 2)
    packed = (pairs[:, 0] | (pairs[:, 1] << 4)).astype(np.uint8)
    return packed.tobytes(), scales.squeeze(-1)


def unpack_dequant_int4(
    packed: bytes,
    scales: np.ndarray,
    shape: Tuple[int, ...],
    group_size: int = 128,
) -> np.ndarray:
    """Unpack symmetric 4-bit weights and dequantize using FP16 group scales."""
    numel = int(math.prod(shape))
    arr = np.frombuffer(packed, dtype=np.uint8)
    expected_bytes = math.ceil(numel / 2)
    if arr.size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} int4 bytes for shape {shape}, got {arr.size}")
    lo = (arr & 0x0F).astype(np.int8) - 8
    hi = ((arr >> 4) & 0x0F).astype(np.int8) - 8
    interleaved = np.empty(arr.size * 2, dtype=np.int8)
    interleaved[0::2] = lo
    interleaved[1::2] = hi
    q = interleaved[:numel].astype(np.float32)
    s_f32 = np.asarray(scales, dtype=np.float32)
    group_idx = np.arange(numel) // group_size
    return (q * s_f32[group_idx]).reshape(shape)


# ---------------------------------------------------------------------------
# Exact Footprint & Roofline Latency Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FootprintReport:
    total_params: int
    body_linear_params: int
    norm_params: int
    vocab_params: int
    body_weight_bytes: int
    body_scale_bytes: int
    norm_bytes: int
    vocab_weight_bytes: int
    vocab_scale_bytes: int
    header_bytes: int
    total_packed_bytes: int
    fp16_bytes: int
    kv_cache_fp16_bytes: int
    kv_cache_int8_bytes: int
    total_working_set_fp16_kv_bytes: int
    body_fraction_pct: float
    vocab_fraction_pct: float
    compression_vs_fp16: float

    @property
    def total_packed_mb(self) -> float:
        return self.total_packed_bytes / (1024 * 1024)

    @property
    def total_working_set_mb(self) -> float:
        return self.total_working_set_fp16_kv_bytes / (1024 * 1024)


def layer_linear_shapes(cfg: MonoKernelMidiConfig) -> Dict[str, Tuple[int, int]]:
    """Exact (out_features, in_features) shapes of all ternary linears in one Transformer layer."""
    shapes: Dict[str, Tuple[int, int]] = {
        "q_proj": (cfg.d_model, cfg.d_model),
        "k_proj": (cfg.kv_dim, cfg.d_model),
        "v_proj": (cfg.kv_dim, cfg.d_model),
        "o_proj": (cfg.d_model, cfg.d_model),
    }
    if cfg.swiglu:
        shapes["gate_proj"] = (cfg.d_ff, cfg.d_model)
        shapes["up_proj"] = (cfg.d_ff, cfg.d_model)
        shapes["down_proj"] = (cfg.d_model, cfg.d_ff)
    else:
        shapes["up_proj"] = (cfg.d_ff, cfg.d_model)
        shapes["down_proj"] = (cfg.d_model, cfg.d_ff)
    return shapes


def compute_footprint(cfg: MonoKernelMidiConfig) -> FootprintReport:
    """Compute exact byte-accurate packed footprint matching the binary serializer."""
    shapes = layer_linear_shapes(cfg)
    weights_per_byte = 5 if cfg.body_pack_mode == "ternary_5perbyte" else 4

    layer_linear_params = 0
    layer_weight_bytes = 0
    layer_scale_bytes = 0
    for out_f, in_f in shapes.values():
        numel = out_f * in_f
        layer_linear_params += numel
        layer_weight_bytes += math.ceil(numel / weights_per_byte)
        layer_scale_bytes += out_f * 2  # FP16 per-row absmean scale

    body_linear_params = cfg.n_layers * layer_linear_params
    body_weight_bytes = cfg.n_layers * layer_weight_bytes
    body_scale_bytes = cfg.n_layers * layer_scale_bytes

    # Norms: attn_norm (d), ffn_norm (d), optional subln attn_sub_norm (d) & ffn_sub_norm (d_ff) + final_norm (d)
    norm_params_per_layer = 2 * cfg.d_model + ((cfg.d_model + cfg.d_ff) if cfg.use_subln else 0)
    norm_params = cfg.n_layers * norm_params_per_layer + cfg.d_model
    norm_bytes = norm_params * 2  # FP16

    emb_params = cfg.vocab_size * cfg.d_model
    head_params = 0 if cfg.tie_word_embeddings else cfg.vocab_size * cfg.d_model
    vocab_params = emb_params + head_params

    # 4-bit quantized embedding & LM head (computed per tensor, matching serializer)
    vocab_weight_bytes = math.ceil(emb_params / 2) + (0 if cfg.tie_word_embeddings else math.ceil(head_params / 2))
    vocab_scale_bytes = (
        math.ceil(emb_params / cfg.head_group_size) * 2
        + (0 if cfg.tie_word_embeddings else math.ceil(head_params / cfg.head_group_size) * 2)
    )

    header_bytes = len(cfg.pack_header_bytes())
    body_total = body_weight_bytes + body_scale_bytes + norm_bytes
    vocab_total = vocab_weight_bytes + vocab_scale_bytes
    total_packed_bytes = header_bytes + body_total + vocab_total

    total_params = body_linear_params + norm_params + vocab_params
    fp16_bytes = total_params * 2

    # KV cache: L layers x 2 (K,V) x max_seq_len x kv_dim
    kv_elems = cfg.n_layers * 2 * cfg.max_seq_len * cfg.kv_dim
    kv_cache_fp16_bytes = kv_elems * 2
    kv_cache_int8_bytes = kv_elems * 1 + cfg.n_layers * 2 * cfg.max_seq_len * 2  # + FP16 scale per token

    total_working_set = total_packed_bytes + kv_cache_fp16_bytes
    weight_only_total = body_total + vocab_total
    body_frac = 100.0 * body_total / weight_only_total
    vocab_frac = 100.0 * vocab_total / weight_only_total

    return FootprintReport(
        total_params=total_params,
        body_linear_params=body_linear_params,
        norm_params=norm_params,
        vocab_params=vocab_params,
        body_weight_bytes=body_weight_bytes,
        body_scale_bytes=body_scale_bytes,
        norm_bytes=norm_bytes,
        vocab_weight_bytes=vocab_weight_bytes,
        vocab_scale_bytes=vocab_scale_bytes,
        header_bytes=header_bytes,
        total_packed_bytes=total_packed_bytes,
        fp16_bytes=fp16_bytes,
        kv_cache_fp16_bytes=kv_cache_fp16_bytes,
        kv_cache_int8_bytes=kv_cache_int8_bytes,
        total_working_set_fp16_kv_bytes=total_working_set,
        body_fraction_pct=body_frac,
        vocab_fraction_pct=vocab_frac,
        compression_vs_fp16=fp16_bytes / total_packed_bytes,
    )


@dataclass(frozen=True)
class RooflineResult:
    target_name: str
    effective_bw_gb_s: float
    bytes_read_per_token: int
    us_per_token: float
    ms_per_32tok_bar: float
    tokens_per_sec: float
    audio_buffer_64smp_48khz_ms: float
    headroom_vs_64smp_buffer: float


def compute_roofline(
    cfg: MonoKernelMidiConfig,
    tokens_per_bar: int = 32,
    avg_kv_len: int = 256,
) -> Dict[str, RooflineResult]:
    """Memory-bandwidth roofline for batch=1 autoregressive decode in resident L2/SLC.

    At batch=1 decode, every token streams the packed weights + active KV cache once.
    Because total working set (~2.8–3.1 MB) fits 100% inside Apple Silicon L2/SLC
    on the modeled targets, this estimate uses on-chip cache bandwidth.
    """
    fp = compute_footprint(cfg)
    kv_read_bytes = cfg.n_layers * 2 * avg_kv_len * cfg.kv_dim * 2
    bytes_per_tok = fp.total_packed_bytes + kv_read_bytes
    audio_buf_ms = (64.0 / 48000.0) * 1000.0  # 1.3333 ms

    targets = {
        "apple_a18_pro_slc": ("Apple A18 Pro (SLC, conservative)", 250.0),
        "apple_m4_slc": ("Apple M4 (16 GB), SLC resident", 400.0),
    }

    out: Dict[str, RooflineResult] = {}
    for key, (name, bw_gbs) in targets.items():
        sec_per_tok = bytes_per_tok / (bw_gbs * 1e9)
        us_per_tok = sec_per_tok * 1e6
        ms_per_bar = sec_per_tok * tokens_per_bar * 1e3
        out[key] = RooflineResult(
            target_name=name,
            effective_bw_gb_s=bw_gbs,
            bytes_read_per_token=bytes_per_tok,
            us_per_token=us_per_tok,
            ms_per_32tok_bar=ms_per_bar,
            tokens_per_sec=1.0 / sec_per_tok,
            audio_buffer_64smp_48khz_ms=audio_buf_ms,
            headroom_vs_64smp_buffer=audio_buf_ms / ms_per_bar,
        )
    return out


def format_architecture_summary(cfg: MonoKernelMidiConfig) -> str:
    """Human-readable architecture, cache-budget, and roofline report."""
    fp = compute_footprint(cfg)
    eng_cfg = MonoKernelMidiConfig(
        vocab_size=16384,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        d_ff=cfg.d_ff,
        max_seq_len=cfg.max_seq_len,
        tie_word_embeddings=cfg.tie_word_embeddings,
        swiglu=cfg.swiglu,
        use_subln=cfg.use_subln,
        body_pack_mode=cfg.body_pack_mode,
    )
    eng_fp = compute_footprint(eng_cfg)
    roof = compute_roofline(cfg)

    lines = [
        f"MonoKernel-MIDI ({cfg.n_layers}L, d={cfg.d_model}, H={cfg.n_heads}/{cfg.n_kv_heads}, "
        f"d_ff={cfg.d_ff}, V={cfg.vocab_size}, pack={cfg.body_pack_mode})",
        f"  Parameters         : {fp.total_params / 1e6:.2f}M "
        f"(body={fp.body_linear_params / 1e6:.2f}M, vocab={fp.vocab_params / 1e6:.2f}M)",
        f"  Packed weights     : {fp.total_packed_bytes / 1024:.1f} KB ({fp.total_packed_mb:.3f} MB) "
        f"[{fp.compression_vs_fp16:.1f}x smaller than {fp.fp16_bytes / (1024*1024):.2f} MB FP16]",
        f"  Cache budget split : {fp.body_fraction_pct:.1f}% Transformer layers | {fp.vocab_fraction_pct:.1f}% Vocab",
        f"  vs English V=16384 : {eng_fp.body_fraction_pct:.1f}% Transformer layers | {eng_fp.vocab_fraction_pct:.1f}% Vocab "
        f"({eng_fp.total_packed_mb:.3f} MB packed)",
        f"  + KV cache (T={cfg.max_seq_len}) : {fp.kv_cache_fp16_bytes / 1024:.0f} KB FP16 "
        f"-> {fp.total_working_set_mb:.3f} MB total on-chip working set",
        "  Roofline (32-token bar, avg KV=256):",
    ]
    for r in roof.values():
        lines.append(
            f"    - {r.target_name:34s}: {r.us_per_token:5.2f} us/tok -> "
            f"{r.ms_per_32tok_bar:.3f} ms/bar ({r.headroom_vs_64smp_buffer:.1f}x faster than 1.33 ms audio buffer)"
        )
    return "\n".join(lines)
