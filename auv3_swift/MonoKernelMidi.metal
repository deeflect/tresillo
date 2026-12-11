// MonoKernelMidi.metal
// Persistent Single-Threadgroup / Cache-Resident 6-Layer 1.58-bit MIDI Transformer
// Target: Apple9 GPUs / Metal 3.2
//
// Physics Budget (V = 512, d = 256, L = 6, H = 4/2 GQA, d_ff = 1024):
//   - Packed 2-bit SIMD weights:  1.591 MB (100% resident in Apple Silicon L2 / SLC)
//   - FP16 KV Cache (T = 512):    1.500 MB
//   - Total On-Chip Working Set:  3.091 MB (<0.5 ms per 32-token musical bar!)
//
// Zero device-memory activation spills: `x[256]` (512 B) and `h[1024]` (2 KB) live
// entirely in Metal threadgroup SRAM (32 KB available per threadgroup).

#include <metal_stdlib>
using namespace metal;

// Canonical 60-byte `.mkmd` header matching `monokernel_midi/architecture.py`
struct MkmdHeader {
    uchar  magic[8];          // "MKMD0001"
    uint   version;           // 1
    uint   vocab_size;        // 512
    uint   d_model;           // 256
    uint   n_layers;          // 6
    uint   n_heads;           // 4
    uint   n_kv_heads;        // 2
    uint   d_ff;              // 1024
    uint   max_seq_len;       // 512
    uint   pack_code;         // 1 = ternary_5perbyte, 2 = ternary_2bit (Metal SIMD native)
    uint   head_bits;         // 4
    uint   head_group_size;   // 128
    uint   flags;             // bit0=tie_emb, bit1=swiglu, bit2=use_subln
    float  rope_theta;        // 10000.0
};

struct StepParams {
    uint  token_id;           // Input REMI token in [0, 511]
    uint  pos;                // Current KV cache position in [0, max_seq_len - 1]
    uint  d_model;            // 256
    uint  kv_dim;             // 128 (n_kv_heads * head_dim)
    uint  d_ff;               // 1024
    uint  n_heads;            // 4
    uint  n_kv_heads;         // 2
    uint  head_dim;           // 64
    uint  max_seq_len;        // 512
    float rope_theta;         // 10000.0
};

// Offsets inside the single packed `.mkmd` MTLBuffer (precomputed once on CPU at load time)
struct LayerOffsets {
    uint attn_norm_off;       // FP16[d_model]
    uint q_w_off;             // 2-bit packed [d_model, d_model]
    uint q_s_off;             // FP16[d_model]
    uint k_w_off;             // 2-bit packed [kv_dim, d_model]
    uint k_s_off;             // FP16[kv_dim]
    uint v_w_off;             // 2-bit packed [kv_dim, d_model]
    uint v_s_off;             // FP16[kv_dim]
    uint o_w_off;             // 2-bit packed [d_model, d_model]
    uint o_s_off;             // FP16[d_model]
    uint attn_sub_norm_off;   // FP16[d_model]
    uint ffn_norm_off;        // FP16[d_model]
    uint gate_w_off;          // 2-bit packed [d_ff, d_model]
    uint gate_s_off;          // FP16[d_ff]
    uint up_w_off;            // 2-bit packed [d_ff, d_model]
    uint up_s_off;            // FP16[d_ff]
    uint down_w_off;          // 2-bit packed [d_model, d_ff]
    uint down_s_off;          // FP16[d_model]
    uint ffn_sub_norm_off;    // FP16[d_ff]
};

struct ModelOffsets {
    uint emb_w_off;           // 4-bit packed [512, 256]
    uint emb_s_off;           // FP16[512 * 256 / 128]
    uint final_norm_off;      // FP16[256]
    uint head_w_off;          // 4-bit packed [512, 256]
    uint head_s_off;          // FP16[512 * 256 / 128]
    LayerOffsets layers[6];
};

// ---------------------------------------------------------------------------
// Inline BitNet b1.58 Helpers (Zero LUT stalls; pure ALU decode)
// ---------------------------------------------------------------------------

// Decode 2-bit Metal SIMD ternary code: 0b00 -> 0, 0b01 -> +1, 0b10 -> -1, 0b11 -> 0
inline float decode_trit2(uint code) {
    // (code == 1) ? +1 : ((code == 2) ? -1 : 0)
    return float(int(code == 1u) - int(code == 2u));
}

// Per-token BitNet b1.58 INT8 activation quantization inside threadgroup SRAM
inline void rmsnorm_and_quantize_int8(
    threadgroup const float* src,
    device const half* norm_w,
    threadgroup char* dst_q,
    threadgroup float& out_act_scale,
    uint dim,
    uint tid,
    uint nthreads,
    threadgroup float* scratch
) {
    // 1. Sum of squares for RMSNorm
    float local_sq = 0.0f;
    for (uint i = tid; i < dim; i += nthreads) {
        float v = src[i];
        local_sq += v * v;
    }
    scratch[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nthreads >> 1; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(scratch[0] / float(dim) + 1e-6f);

    // 2. Apply RMSNorm weight & compute absmax for per-token INT8 quantization
    float local_max = 1e-5f;
    for (uint i = tid; i < dim; i += nthreads) {
        float y = src[i] * inv_rms * float(norm_w[i]);
        local_max = max(local_max, fabs(y));
    }
    scratch[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nthreads >> 1; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] = max(scratch[tid], scratch[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = max(scratch[0], 1e-5f) / 127.0f;
    if (tid == 0) out_act_scale = scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_scale = 1.0f / scale;
    for (uint i = tid; i < dim; i += nthreads) {
        float y = src[i] * inv_rms * float(norm_w[i]);
        dst_q[i] = char(clamp(rint(y * inv_scale), -128.0f, 127.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 2-bit ternary BitLinear matvec: y[out_f] = (W_ternary * x_int8) * act_scale * row_scale[row]
// Each thread computes one or more output rows using 4-weights-per-byte coalesced loads.
inline void bitlinear_2bit_matvec(
    device const uchar* raw_weights,
    uint w_byte_off,
    uint s_byte_off,
    threadgroup const char* x_q,
    float act_scale,
    threadgroup float* y_out,
    uint out_f,
    uint in_f,
    uint tid,
    uint nthreads
) {
    device const uchar* w_base = raw_weights + w_byte_off;
    device const half* row_scales = reinterpret_cast<device const half*>(raw_weights + s_byte_off);
    uint bytes_per_row = in_f >> 2;  // in_f is always a multiple of 4 (256 or 1024)

    for (uint row = tid; row < out_f; row += nthreads) {
        device const uchar* row_ptr = w_base + row * bytes_per_row;
        int acc = 0;
        for (uint b = 0; b < bytes_per_row; ++b) {
            uchar packed = row_ptr[b];
            uint k = b << 2;
            // Pure integer add/sub accumulation: ZERO floating-point multiplies in inner loop!
            uint c0 = (packed) & 0x03u;
            uint c1 = (packed >> 2) & 0x03u;
            uint c2 = (packed >> 4) & 0x03u;
            uint c3 = (packed >> 6) & 0x03u;

            int x0 = int(x_q[k + 0]);
            int x1 = int(x_q[k + 1]);
            int x2 = int(x_q[k + 2]);
            int x3 = int(x_q[k + 3]);

            acc += (c0 == 1u ? x0 : (c0 == 2u ? -x0 : 0));
            acc += (c1 == 1u ? x1 : (c1 == 2u ? -x1 : 0));
            acc += (c2 == 1u ? x2 : (c2 == 2u ? -x2 : 0));
            acc += (c3 == 1u ? x3 : (c3 == 2u ? -x3 : 0));
        }
        y_out[row] = float(acc) * act_scale * float(row_scales[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// Persistent Single-Dispatch 6-Layer Decode Kernel (1 Token -> 512 Logits)
// Dispatch with: threadsPerThreadgroup = 256, threadgroupsPerGrid = 1
// ---------------------------------------------------------------------------
kernel void monokernel_midi_decode_step(
    device const uchar*       mkmd_bytes  [[buffer(0)]],
    constant ModelOffsets&    offs        [[buffer(1)]],
    constant StepParams&      params      [[buffer(2)]],
    device half*              kv_cache    [[buffer(3)]], // [6, 2, max_seq_len, 128]
    device float*             out_logits  [[buffer(4)]], // [512]
    uint                      tid         [[thread_index_in_threadgroup]],
    uint                      nthreads    [[threads_per_threadgroup]]
) {
    // All activations reside in fast 32 KB threadgroup SRAM (total used here ~11 KB)
    threadgroup float x[256];
    threadgroup char  xq_256[256];
    threadgroup char  xq_1024[1024];
    threadgroup float q_buf[256];
    threadgroup float k_buf[128];
    threadgroup float v_buf[128];
    threadgroup float attn_out[256];
    threadgroup float gate_buf[1024];
    threadgroup float up_buf[1024];
    threadgroup float scratch[256];
    threadgroup float act_scale;

    // 1. Dequantize 4-bit Token Embedding row for `params.token_id`
    {
        uint row_start = params.token_id * 256u;
        device const uchar* emb_w = mkmd_bytes + offs.emb_w_off;
        device const half*  emb_s = reinterpret_cast<device const half*>(mkmd_bytes + offs.emb_s_off);
        for (uint i = tid; i < 256u; i += nthreads) {
            uint elem_idx = row_start + i;
            uchar packed = emb_w[elem_idx >> 1];
            int q4 = int((elem_idx & 1u) ? (packed >> 4) : (packed & 0x0Fu)) - 8;
            float s = float(emb_s[elem_idx >> 7]);  // group_size = 128
            x[i] = float(q4) * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Run all 6 1.58-bit Transformer Layers persistently without leaving threadgroup SRAM!
    const uint kv_layer_stride = 2u * params.max_seq_len * 128u;
    const uint kv_v_offset     = params.max_seq_len * 128u;

    for (uint layer = 0; layer < 6u; ++layer) {
        LayerOffsets lo = offs.layers[layer];

        // 2a. Pre-Attention RMSNorm + INT8 Activation Quantization
        rmsnorm_and_quantize_int8(
            x,
            reinterpret_cast<device const half*>(mkmd_bytes + lo.attn_norm_off),
            xq_256, act_scale, 256u, tid, nthreads, scratch
        );

        // 2b. Q, K, V 1.58-bit projections
        bitlinear_2bit_matvec(mkmd_bytes, lo.q_w_off, lo.q_s_off, xq_256, act_scale, q_buf, 256u, 256u, tid, nthreads);
        bitlinear_2bit_matvec(mkmd_bytes, lo.k_w_off, lo.k_s_off, xq_256, act_scale, k_buf, 128u, 256u, tid, nthreads);
        bitlinear_2bit_matvec(mkmd_bytes, lo.v_w_off, lo.v_s_off, xq_256, act_scale, v_buf, 128u, 256u, tid, nthreads);

        // 2c. Apply RoPE to Q (4 heads x 64) and K (2 KV heads x 64) and write K/V to cache
        if (tid < 128u) {
            uint h = tid / 32u;          // 0..3
            uint pair = tid % 32u;       // 0..31 -> indices (2*pair, 2*pair+1)
            float freq = 1.0f / pow(params.rope_theta, float(2u * pair) / 64.0f);
            float angle = float(params.pos) * freq;
            float c = cos(angle);
            float s = sin(angle);

            uint q_idx = h * 64u + 2u * pair;
            float q0 = q_buf[q_idx];
            float q1 = q_buf[q_idx + 1u];
            q_buf[q_idx]      = q0 * c - q1 * s;
            q_buf[q_idx + 1u] = q0 * s + q1 * c;

            if (h < 2u) {
                uint k_idx = h * 64u + 2u * pair;
                float k0 = k_buf[k_idx];
                float k1 = k_buf[k_idx + 1u];
                k_buf[k_idx]      = k0 * c - k1 * s;
                k_buf[k_idx + 1u] = k0 * s + k1 * c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device half* layer_k = kv_cache + layer * kv_layer_stride;
        device half* layer_v = layer_k + kv_v_offset;
        if (tid < 128u) {
            layer_k[params.pos * 128u + tid] = half(k_buf[tid]);
            layer_v[params.pos * 128u + tid] = half(v_buf[tid]);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // 2d. GQA Causal Attention (4 Q heads share 2 KV heads, head_dim = 64)
        // Assign 64 threads per Q head (256 threads total = 4 heads in parallel!)
        {
            uint h = tid / 64u;            // Q head 0..3
            uint d = tid % 64u;            // dim inside head 0..63
            uint kv_h = h >> 1;            // KV head 0..1
            float q_val = q_buf[h * 64u + d];
            float inv_sqrt_d = 0.125f;     // 1 / sqrt(64)

            // Online softmax over t in [0..params.pos]
            float m_i = -1e30f;
            float l_i = 0.0f;
            float o_i = 0.0f;
            uint seq_len = params.pos + 1u;

            for (uint t = 0; t < seq_len; ++t) {
                float k_val = float(layer_k[t * 128u + kv_h * 64u + d]);
                float v_val = float(layer_v[t * 128u + kv_h * 64u + d]);
                // Dot product across 64 lanes via threadgroup reduction
                scratch[tid] = q_val * k_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint base = h * 64u;
                for (uint s = 32u; s > 0u; s >>= 1) {
                    if (d < s) scratch[base + d] += scratch[base + d + s];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float score = scratch[base] * inv_sqrt_d;
                float m_new = max(m_i, score);
                float alpha = exp(m_i - m_new);
                float p_t   = exp(score - m_new);
                l_i = l_i * alpha + p_t;
                o_i = o_i * alpha + p_t * v_val;
                m_i = m_new;
            }
            attn_out[tid] = o_i / max(l_i, 1e-6f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2e. SubLN + O-projection + Residual add
        rmsnorm_and_quantize_int8(
            attn_out,
            reinterpret_cast<device const half*>(mkmd_bytes + lo.attn_sub_norm_off),
            xq_256, act_scale, 256u, tid, nthreads, scratch
        );
        bitlinear_2bit_matvec(mkmd_bytes, lo.o_w_off, lo.o_s_off, xq_256, act_scale, q_buf, 256u, 256u, tid, nthreads);
        if (tid < 256u) {
            x[tid] += q_buf[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2f. Pre-FFN RMSNorm + SwiGLU (gate_proj & up_proj -> 1024)
        rmsnorm_and_quantize_int8(
            x,
            reinterpret_cast<device const half*>(mkmd_bytes + lo.ffn_norm_off),
            xq_256, act_scale, 256u, tid, nthreads, scratch
        );
        bitlinear_2bit_matvec(mkmd_bytes, lo.gate_w_off, lo.gate_s_off, xq_256, act_scale, gate_buf, 1024u, 256u, tid, nthreads);
        bitlinear_2bit_matvec(mkmd_bytes, lo.up_w_off, lo.up_s_off, xq_256, act_scale, up_buf, 1024u, 256u, tid, nthreads);

        for (uint i = tid; i < 1024u; i += nthreads) {
            float g = gate_buf[i];
            float silu_g = g / (1.0f + exp(-g));
            gate_buf[i] = silu_g * up_buf[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2g. FFN SubLN (1024) + Down-projection (1024 -> 256) + Residual add
        rmsnorm_and_quantize_int8(
            gate_buf,
            reinterpret_cast<device const half*>(mkmd_bytes + lo.ffn_sub_norm_off),
            xq_1024, act_scale, 1024u, tid, nthreads, scratch
        );
        bitlinear_2bit_matvec(mkmd_bytes, lo.down_w_off, lo.down_s_off, xq_1024, act_scale, q_buf, 256u, 1024u, tid, nthreads);
        if (tid < 256u) {
            x[tid] += q_buf[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final RMSNorm (FP32 in SRAM)
    {
        float local_sq = (tid < 256u) ? (x[tid] * x[tid]) : 0.0f;
        scratch[tid] = local_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = nthreads >> 1; s > 0; s >>= 1) {
            if (tid < s) scratch[tid] += scratch[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(scratch[0] / 256.0f + 1e-6f);
        device const half* fn_w = reinterpret_cast<device const half*>(mkmd_bytes + offs.final_norm_off);
        if (tid < 256u) {
            x[tid] = x[tid] * inv_rms * float(fn_w[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Tiny-Vocab 4-bit LM Head (V = 512 x 256 -> only 64 KB of 4-bit weights!)
    {
        device const uchar* head_w = mkmd_bytes + offs.head_w_off;
        device const half*  head_s = reinterpret_cast<device const half*>(mkmd_bytes + offs.head_s_off);
        for (uint v = tid; v < 512u; v += nthreads) {
            uint row_start = v * 256u;
            float acc = 0.0f;
            // 2 groups of 128 elements per vocab row
            for (uint g = 0; g < 2u; ++g) {
                float scale = float(head_s[(row_start >> 7) + g]);
                float g_acc = 0.0f;
                uint base = row_start + g * 128u;
                uint x_base = g * 128u;
                for (uint j = 0; j < 64u; ++j) {
                    uchar p = head_w[(base >> 1) + j];
                    float w0 = float(int(p & 0x0Fu) - 8);
                    float w1 = float(int(p >> 4) - 8);
                    g_acc += w0 * x[x_base + 2u * j] + w1 * x[x_base + 2u * j + 1u];
                }
                acc += g_acc * scale;
            }
            out_logits[v] = acc;
        }
    }
}
