// Direct-SCAL Standalone TPC-C Kernel: Sliding-Window Ring Scatter + 1M BlockPool FP4 Main-KV & Index-Key Pack.
//
// Combines ALL three DeepSeek-V4.1-Flash KV cache write operations in one LUT-free kernel (controlled via flags):
//   1. Sliding-Window Ring Write (flags & 1):
//        Writes BF16 kv_in [512, R] into window_kv_cache [512, ring, B] (e.g. ring=134 = 128 + 6 spec tokens)
//        at (win_slots[0, r], win_slots[1, r]) (skips if slot < 0).
//   2. K6 Packed Main-KV FP4 Write (flags & 2, bit-exact port of long_ctx/kv/kernels/kvp_pack.c KVP_G=16):
//        Packs BF16 latent_in [512, R] -> U8 [288, pool_rows] (256 E2M1 nibble bytes + 32 per-16 E4M3 scale bytes)
//        directly into BlockPool physical row main_pool_slots[r] (skips if < 0)!
//   3. K6 Packed Index-Key MXFP4 Write (flags & 4, bit-exact port of long_ctx/kv/kernels/kvp_pack.c KVP_G=32):
//        Packs BF16 key_in [128, R] -> U8 [68, pool_rows] (64 E2M1 nibble bytes + 4 per-32 UE8M0 scale bytes)
//        directly into BlockPool physical row key_pool_slots[r] (skips if < 0)!
//
// Tensors (dim 0 fastest):
//   0 kv_in            BF16 [512, R]          post-RoPE window KV rows in SRAM (unread if !(flags & 1))
//   1 win_slots        I32  [2, R]            [0, r]=ring slot (<0 skips), [1, r]=batch idx
//   2 win_cache        BF16 [512, ring, B]    HBM sliding-window ring buffer (e.g. ring=134)
//   3 latent_in        BF16 [512, R]          post-RoPE compressed latent rows (unread if !(flags & 2))
//   4 main_pool_slots  I32  [R]               physical BlockPool row (<0 skips)
//   5 main_pool        U8   [288, pool_rows]  HBM 1M BlockPool main KV records
//   6 key_in           BF16 [128, R]          post-RoPE indexer key rows (unread if !(flags & 4))
//   7 key_pool_slots   I32  [R]               physical BlockPool row (<0 skips)
//   8 key_pool         U8   [68, pool_rows]   HBM 1M BlockPool index key records
// Scalar SRFs:
//   S0 int flags  (bit 0: do_window_ring; bit 1: do_fp4_pack_main; bit 2: do_fp4_pack_key)
// Index space: dim 1 = row r [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#define KVP_ALL 0xffffffffu

static inline uint64 kvp_code_g16(float64 x, float64 scale) {
    const float64 value = v_f32_abs_b(x);
    uint64 code = v_u32_sel_grt_f32_b(value, scale * 0.25f, 1u, 0u);
    code += v_u32_sel_geq_f32_b(value, scale * 0.75f, 1u, 0u);
    code += v_u32_sel_grt_f32_b(value, scale * 1.25f, 1u, 0u);
    code += v_u32_sel_geq_f32_b(value, scale * 1.75f, 1u, 0u);
    code += v_u32_sel_grt_f32_b(value, scale * 2.5f, 1u, 0u);
    code += v_u32_sel_geq_f32_b(value, scale * 3.5f, 1u, 0u);
    code += v_u32_sel_grt_f32_b(value, scale * 5.0f, 1u, 0u);
    return code | ((as_uint64(x) >> 28) & 8u);
}

static inline uint64 kvp_code_g32(float64 x, float64 scale) {
    const float64 value = v_f32_abs_b(x);
    uint64 code = v_u32_sel_grt_f32_b(value, scale * 0.25f, 1u, 0u);
    code += v_u32_sel_geq_f32_b(value, scale * 0.75f, 1u, 0u);
    code += v_u32_sel_grt_f32_b(value, scale * 1.25f, 1u, 0u);
    code += v_u32_sel_geq_f32_b(value, scale * 1.75f, 1u, 0u);
    code += v_u32_sel_grt_f32_b(value, scale * 2.5f, 1u, 0u);
    code += v_u32_sel_geq_f32_b(value, scale * 3.5f, 1u, 0u);
    code += v_u32_sel_grt_f32_b(value, scale * 5.0f, 1u, 0u);
    code = v_u32_sel_eq_f32_b(value, 0.0f, 0u, code);
    return code | ((as_uint64(x) >> 28) & 8u);
}

static inline uchar256 kvp_narrow(uint64 v1, uint64 v2) {
    uint256 wide = {0};
    wide.v1 = v1;
    wide.v2 = v2;
    const uchar256 codes = convert_uint256_to_uchar256(wide, SW_LINEAR);
    const ushort128 pairs = *((const ushort128*)&codes);
    ushort256 words = {0};
    words.v1 = (pairs & (unsigned short)15u) | ((pairs >> 4) & (unsigned short)240u);
    return convert_ushort256_to_uchar256(words, SW_LINEAR);
}

static inline ushort128 kvp_group_max_16(ushort128 value) {
    ushort128 maximum = value;
    const uchar256 lane = read_lane_id_1b_b();
#pragma loop_unroll(4)
    for (int offset = 2; offset <= 16; offset *= 2) {
        const uchar256 selector = ((lane ^ (unsigned char)offset) & 63) | 0x80;
        const uchar256 shuffled = v_u8_shuffle_b(*((const uchar256*)&maximum), selector, 0, (uchar256)0);
        maximum = v_u16_max_b(maximum, *((const ushort128*)&shuffled));
    }
    return maximum;
}

static inline ushort128 kvp_group_max_32(ushort128 value) {
    ushort128 maximum = v_u16_max_b(value, v_u16_mov_group_b(value, KVP_ALL, 63, 0));
    const uchar256 lane = read_lane_id_1b_b();
#pragma loop_unroll(4)
    for (int offset = 2; offset <= 16; offset *= 2) {
        const uchar256 selector = ((lane ^ (unsigned char)offset) & 31) | 0x80;
        const uchar256 shuffled = v_u8_shuffle_b(*((const uchar256*)&maximum), selector, 0, (uchar256)0);
        maximum = v_u16_max_b(maximum, *((const ushort128*)&shuffled));
    }
    return maximum;
}

static inline uint64 kvp_e4m3_rounded(uint64 bits) {
    const int64 exponent = (int64)(bits >> 7) - 127;
    const uint64 mantissa = (bits & 127u) + 128u;
    const uint64 normal_shift = v_u32_sel_geq_u32_b(mantissa, 192u, 1u, 0u);
    const uint64 shift = v_u32_sel_leq_i32_b(exponent, -4, (uint64)(-exponent - 3), normal_shift);
    const uint64 denominator = (uint64)12u << shift;
    const uint128 product = v_u32_mul_b(mantissa, 43691u);
    const uint64 quotient = product.v1 >> (19u + shift);
    const uint64 remainder_twice = 2u * (mantissa - (((quotient << 3) + (quotient << 2)) << shift));
    const uint64 tie = v_u32_sel_eq_u32_b(remainder_twice, denominator, quotient & 1u, 0u);
    return quotient + v_u32_sel_grt_u32_b(remainder_twice, denominator, 1u, tie);
}

static inline uint64 kvp_e4m3_unit(uint64 bits) {
    const int64 exponent = (int64)(bits >> 7) - 127;
    const uint64 normal_shift = v_u32_sel_geq_u32_b((bits & 127u) + 128u, 192u, 1u, 0u);
    const int64 e = v_i32_sel_leq_i32_b(exponent, -4, -9, exponent - 6 + (int64)normal_shift);
    return (uint64)(e + 127);
}

static inline uint64 kvp_gather_codes(uint64 code, uint64 byte_shift) {
    uint64 word = code << byte_shift;
    word |= v_u32_mov_dual_group_all_b(word, KVP_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), (uint64)0);
    word |= v_u32_mov_dual_group_all_b(word, KVP_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), (uint64)0);
    return word;
}

static inline uint64 kvp_ue8m0(float64 amax) {
    const uint64 bits = as_uint64(v_f32_mul_b(amax, as_float64((int64)0x3e2aaaab)));
    return (bits >> 23) + v_u32_sel_neq_u32_b(bits & 0x7fffffu, 0u, 1u, 0u);
}

void main(tensor kv_in, tensor win_slots, tensor win_cache,
          tensor latent_in, tensor main_pool_slots, tensor main_pool,
          tensor key_in, tensor key_pool_slots, tensor key_pool,
          int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int do_win = flags & 1;
    const int do_main = (flags >> 1) & 1;
    const int do_key = (flags >> 2) & 1;
    const int win_ring = do_win ? get_dim_size(win_cache, 1) : 0;
    const int win_B = do_win ? get_dim_size(win_cache, 2) : 0;
    const int main_rows = do_main ? get_dim_size(main_pool, 1) : 0;
    const int key_rows = do_key ? get_dim_size(key_pool, 1) : 0;

    const uint64 lanes = V_LANE_ID_32;
    const uint64 byte_shift16 = ((lanes >> 4) & 3u) << 3;
    const uint64 byte_shift32 = ((lanes >> 5) & 1u) << 3;

    for (int r = start[1]; r < end[1]; ++r) {
        // ---- 1. Sliding-Window Ring Write (512 BF16 -> win_cache[:, slot, batch]) ----
        if (do_win) {
            const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, win_slots));
            if ((unsigned int)slot < (unsigned int)win_ring) {
                const int batch = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, win_slots));
                if ((unsigned int)batch < (unsigned int)win_B) {
                const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, kv_in);
                const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, kv_in);
                const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, kv_in);
                const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, kv_in);
                v_bf16_st_tnsr((int5){0, slot, batch, 0, 0}, win_cache, k0);
                v_bf16_st_tnsr((int5){128, slot, batch, 0, 0}, win_cache, k1);
                v_bf16_st_tnsr((int5){256, slot, batch, 0, 0}, win_cache, k2);
                v_bf16_st_tnsr((int5){384, slot, batch, 0, 0}, win_cache, k3);
                }
            }
        }

        // ---- 2. 1M BlockPool Main-KV FP4 Pack (512 BF16 -> 288 U8: 256 nibbles + 32 E4M3 scales) ----
        if (do_main) {
            const int dst_row = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, main_pool_slots));
            if ((unsigned int)dst_row < (unsigned int)main_rows) {
                uint64 scales = 0;
#pragma nounroll
                for (int tile = 0; tile < 4; ++tile) {
                    const bfloat128 source = v_bf16_ld_tnsr_b((int5){tile << 7, r, 0, 0, 0}, latent_in);
                    const ushort128 original = *((const ushort128*)&source);
                    ushort128 maximum = kvp_group_max_16(original & (unsigned short)0x7fffu);
                    maximum = v_u16_min_b(v_u16_max_b(maximum, (unsigned short)0x3c40u), (unsigned short)0x4528u);
                    const uint128 wide_bits = convert_ushort128_to_uint128(maximum, SW_LINEAR);
                    const float128 values = convert_bfloat128_to_float128(source, SW_LINEAR);
                    const uint64 r1 = kvp_e4m3_rounded(wide_bits.v1), u1 = kvp_e4m3_unit(wide_bits.v1);
                    const uint64 r2 = kvp_e4m3_rounded(wide_bits.v2), u2 = kvp_e4m3_unit(wide_bits.v2);
                    const float64 s1 = convert_uint64_to_float64(r1, 0) * as_float64(u1 << 23);
                    const float64 s2 = convert_uint64_to_float64(r2, 0) * as_float64(u2 << 23);
                    const uchar256 packed = kvp_narrow(kvp_code_g16(values.v1, s1), kvp_code_g16(values.v2, s2));
                    const uint64 w1 = kvp_gather_codes(((u1 - 117u) << 3) + r1 - 8u, byte_shift16);
                    const uint64 w2 = kvp_gather_codes(((u2 - 117u) << 3) + r2 - 8u, byte_shift16);
                    scales = v_u32_sel_eq_u32_b(lanes, (unsigned int)(tile << 1), w1, scales);
                    scales = v_u32_sel_eq_u32_b(lanes, (unsigned int)((tile << 1) + 1), w2, scales);
                    v_u8_st_tnsr_partial((int5){tile << 6, dst_row, 0, 0, 0}, main_pool, packed, 63, 0);
                }
                v_u8_st_tnsr_partial((int5){256, dst_row, 0, 0, 0}, main_pool, *((const uchar256*)&scales), 31, 0);
            }
        }

        // ---- 3. 1M BlockPool Index-Key MXFP4 Pack (128 BF16 -> 68 U8: 64 nibbles + 4 UE8M0 scales) ----
        if (do_key) {
            const int dst_row = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, key_pool_slots));
            if ((unsigned int)dst_row < (unsigned int)key_rows) {
                const bfloat128 source = v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, key_in);
                const ushort128 original = *((const ushort128*)&source);
                ushort128 maximum = kvp_group_max_32(original & (unsigned short)0x7fffu);
                maximum = v_u16_max_b(maximum, (unsigned short)0x01c0u);
                const ushort128 maxbits = maximum;
                const float128 amax = convert_bfloat128_to_float128(*((const bfloat128*)&maxbits), SW_LINEAR);
                const float128 values = convert_bfloat128_to_float128(source, SW_LINEAR);
                const uint64 c1 = kvp_ue8m0(amax.v1), c2 = kvp_ue8m0(amax.v2);
                const uchar256 packed = kvp_narrow(kvp_code_g32(values.v1, as_float64(c1 << 23)),
                                                   kvp_code_g32(values.v2, as_float64(c2 << 23)));
                uint64 w1 = c1 << byte_shift32;
                uint64 w2 = c2 << (byte_shift32 + 16u);
                w1 |= v_u32_mov_dual_group_all_b(w1, KVP_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), (uint64)0);
                w2 |= v_u32_mov_dual_group_all_b(w2, KVP_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), (uint64)0);
                const uint64 scales = w1 | w2;
                v_u8_st_tnsr_partial((int5){0, dst_row, 0, 0, 0}, key_pool, packed, 63, 0);
                v_u8_st_tnsr_partial((int5){64, dst_row, 0, 0, 0}, key_pool, *((const uchar256*)&scales), 3, 0);
            }
        }
    }
}
