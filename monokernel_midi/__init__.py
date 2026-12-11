"""MonoKernel-MIDI: <0.5 ms, <4 MB 6-layer 1.58-bit Symbolic MIDI Transformer."""

from .architecture import (
    MKMD_MAGIC,
    FootprintReport,
    MonoKernelMidiConfig,
    RooflineResult,
    compute_footprint,
    compute_roofline,
    format_architecture_summary,
    pack_ternary_2bit,
    pack_ternary_5perbyte,
    quantize_pack_int4,
    quantize_ternary_absmean,
    unpack_dequant_int4,
    unpack_ternary_2bit,
    unpack_ternary_5perbyte,
)
from .midi_io import MidiNote, MidiPiece, TempoEvent, TimeSigEvent, parse_midi_bytes, read_midi, serialize_midi_bytes, write_midi
from .tokenizer import VOCAB_SIZE, RemiMidiTokenizer, TokenizerConfig

__all__ = [
    "MKMD_MAGIC",
    "VOCAB_SIZE",
    "FootprintReport",
    "MidiNote",
    "MidiPiece",
    "MonoKernelMidiConfig",
    "RemiMidiTokenizer",
    "RooflineResult",
    "TempoEvent",
    "TimeSigEvent",
    "TokenizerConfig",
    "compute_footprint",
    "compute_roofline",
    "format_architecture_summary",
    "pack_ternary_2bit",
    "pack_ternary_5perbyte",
    "parse_midi_bytes",
    "quantize_pack_int4",
    "quantize_ternary_absmean",
    "read_midi",
    "serialize_midi_bytes",
    "unpack_dequant_int4",
    "unpack_ternary_2bit",
    "unpack_ternary_5perbyte",
    "write_midi",
]
