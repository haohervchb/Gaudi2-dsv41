// Direct-SCAL Standalone TPC-C Kernel: Fast Engram Row Decoder (Layers 1 & 14).
//
// Clean standalone port of silicon-proven ep4/metal/kernels/metal_engram_decode.c:
//   Decodes packed [264, R] (256 IEEE E4M3FN code bytes + 8 E8M0 scale bytes per row) into BF16 [256, R]
//   using Gaudi2's 1-cycle 256-entry HW LUT (set_lut_256 + v_u16_lookup_2c) + exact BF16 exponent scaling.
//
// Tensors (dim 0 fastest):
//   0 packed  U8   [264, R]  256 E4M3FN bytes + 8 E8M0 scale bytes per row
//   1 lut     I32  [256]     lo16 = bf16_bits(v[b]) with NaN->0; hi16 = bf16_bits(2^(b-127))
//   2 out     BF16 [256, R]  decoded BF16 rows in SRAM/HBM
// Scalar SRFs: none (0 SRFs).
// Index space: dim 1 = row r [0..R) -> DirectPlan::add_tpc(isa, tensors, {}, R, 24).
#pragma clang fp contract(off)

#define ENG_UNPK8 (SW_UNPACK | SW_UNPCK_8_TO_16)

static inline unsigned short scale_to_bf16_bits(unsigned char e) {
    return (e >= 1 && e <= 254) ? (unsigned short)((unsigned int)e << 7) : (unsigned short)0;
}

void main(tensor packed, tensor lut, tensor out) {
    set_lut_256(lut);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int R = get_dim_size(packed, 1);
    const int r0 = start[1];
    int r1 = end[1];
    if (r1 > R) r1 = R;
    if (r0 >= r1) return;

    const ushort128 lanes = V_LANE_ID_16;
    const bool128 p1 = v_u16_cmp_geq_b(lanes, (unsigned short)32) & v_u16_cmp_less_b(lanes, (unsigned short)64);
    const bool128 p2 = v_u16_cmp_geq_b(lanes, (unsigned short)64) & v_u16_cmp_less_b(lanes, (unsigned short)96);
    const bool128 p3 = v_u16_cmp_geq_b(lanes, (unsigned short)96);
    const ushort128 z16 = (ushort128)0;

    for (int r = r0; r < r1; ++r) {
        const ushort128 idx0 = v_u16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, packed, 127, 0, ENG_UNPK8, z16);
        const ushort128 idx1 = v_u16_ld_tnsr_partial_b((int5){128, r, 0, 0, 0}, packed, 127, 0, ENG_UNPK8, z16);

        const unsigned int w0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){256, r, 0, 0, 0}, packed));
        const unsigned int w1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){260, r, 0, 0, 0}, packed));

        const ushort256 lu0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, z16});
        const ushort256 lu1 = v_u16_lookup_2c(idx1, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx1, z16});

        ushort128 sc0 = v_u16_mov_b(scale_to_bf16_bits((unsigned char)(w0 & 0xffu)), 0, z16);
        sc0 = v_u16_mov_vb(scale_to_bf16_bits((unsigned char)((w0 >> 8) & 0xffu)), 0, sc0, p1, 0);
        sc0 = v_u16_mov_vb(scale_to_bf16_bits((unsigned char)((w0 >> 16) & 0xffu)), 0, sc0, p2, 0);
        sc0 = v_u16_mov_vb(scale_to_bf16_bits((unsigned char)((w0 >> 24) & 0xffu)), 0, sc0, p3, 0);

        ushort128 sc1 = v_u16_mov_b(scale_to_bf16_bits((unsigned char)(w1 & 0xffu)), 0, z16);
        sc1 = v_u16_mov_vb(scale_to_bf16_bits((unsigned char)((w1 >> 8) & 0xffu)), 0, sc1, p1, 0);
        sc1 = v_u16_mov_vb(scale_to_bf16_bits((unsigned char)((w1 >> 16) & 0xffu)), 0, sc1, p2, 0);
        sc1 = v_u16_mov_vb(scale_to_bf16_bits((unsigned char)((w1 >> 24) & 0xffu)), 0, sc1, p3, 0);

        const bfloat128 out0 = (*((const bfloat128*)&lu0.v1)) * (*((const bfloat128*)&sc0));
        const bfloat128 out1 = (*((const bfloat128*)&lu1.v1)) * (*((const bfloat128*)&sc1));
        v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, out, out0);
        v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out, out1);
    }
}
