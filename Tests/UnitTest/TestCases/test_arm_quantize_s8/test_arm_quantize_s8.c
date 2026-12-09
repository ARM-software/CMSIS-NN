/*
 * SPDX-FileCopyrightText: Copyright 2026 Google LLC
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "arm_nnfunctions.h"
#include "unity.h"

#include "../Utils/validate.h"

static float test_f32_from_bits(const uint32_t bits)
{
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint32_t test_f32_to_bits(const float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

/* Independent double-precision reference matching TFLM AffineQuantize (half away from zero). */
static int8_t ref_quantize_f32_s8_elem(const float val, const float scale, const int32_t zero_point)
{
    const uint32_t val_bits = test_f32_to_bits(val);
    const uint32_t val_abs = val_bits & 0x7FFFFFFFUL;
    if (val_abs > 0x7F800000UL)
    {
        const int32_t clamped = (zero_point < -128) ? -128 : ((zero_point > 127) ? 127 : zero_point);
        return (int8_t)clamped;
    }
    if (val_abs == 0x7F800000UL)
    {
        return ((val_bits & 0x80000000UL) != 0UL) ? (int8_t)-128 : (int8_t)127;
    }

    /* Pre-check magnitude in binary64 so val / denom never overflows binary32. */
    const double pre = (double)val / (double)scale;
    if (pre >= 1e12)
    {
        return (int8_t)127;
    }
    if (pre <= -1e12)
    {
        return (int8_t)-128;
    }

    /* Single-precision quotient matching TFLM; volatile prevents -freciprocal-math. */
    volatile float denom = scale;
    const float scaled = val / denom;
    const double d = (double)scaled;

    if (d >= 8589934592.0)
    {
        return (int8_t)127;
    }
    if (d <= -8589934592.0)
    {
        return (int8_t)-128;
    }

    /* Exact round-half-away-from-zero in binary64 without <math.h>. */
    const int64_t rounded = (int64_t)(d + ((d >= 0.0) ? 0.5 : -0.5));
    const int64_t unclamped = rounded + (int64_t)zero_point;
    if (unclamped <= -128)
    {
        return (int8_t)-128;
    }
    if (unclamped >= 127)
    {
        return (int8_t)127;
    }
    return (int8_t)unclamped;
}

void quantize_basic_arm_quantize_f32_s8(void)
{
    /* Covers ties away from zero, 0.49999997f rounding hazard, clamping, and -0.0f. */
    const float input[16] = {
        0.0f,
        -0.0f,
        0.49999997f,
        -0.49999997f,
        0.5f,
        -0.5f,
        1.5f,
        -1.5f,
        2.5f,
        -2.5f,
        127.4f,
        127.5f,
        200.0f,
        -128.4f,
        -128.5f,
        -200.0f,
    };
    const int8_t expected[16] = {0, 0, 0, 0, 1, -1, 2, -2, 3, -3, 127, 127, 127, -128, -128, -128};
    int8_t output[16] = {0};

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, 1.0f, 0, 16));
    TEST_ASSERT_TRUE(validate(output, expected, 16));

    /* Signed zero (-0.0f vs +0.0f) across zero_points on MVE and scalar scales. */
    const float zeros_in[8] = {0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, 0.0f, -0.0f};
    const float zero_scales[4] = {0.05f, 0.3f, test_f32_from_bits(0x00000001UL), FLT_MAX};
    const int32_t zero_zps[6] = {-1, 17, -128, 127, INT32_MIN, INT32_MAX};
    for (int s = 0; s < 4; ++s)
    {
        for (int z = 0; z < 6; ++z)
        {
            const int8_t exp_val = ref_quantize_f32_s8_elem(0.0f, zero_scales[s], zero_zps[z]);
            int8_t exp_zeros[8];
            for (int i = 0; i < 8; ++i)
            {
                exp_zeros[i] = exp_val;
            }
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                              arm_quantize_f32_s8(zeros_in, output, zero_scales[s], zero_zps[z], 8));
            TEST_ASSERT_TRUE(validate(output, exp_zeros, 8));
        }
    }

    /* Clamp-boundary ties across representative zero_points. */
    const float clamp_ties_in[12] = {
        126.49999f,
        126.5f,
        127.5f,
        128.5f,
        129.5f,
        -126.5f,
        -127.49999f,
        -127.5f,
        -128.5f,
        -129.5f,
        255.5f,
        -255.5f,
    };
    const int32_t clamp_zps[5] = {0, 1, -1, -128, 127};
    int8_t clamp_ref[12];
    for (int z = 0; z < 5; ++z)
    {
        for (int i = 0; i < 12; ++i)
        {
            clamp_ref[i] = ref_quantize_f32_s8_elem(clamp_ties_in[i], 1.0f, clamp_zps[z]);
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(clamp_ties_in, output, 1.0f, clamp_zps[z], 12));
        TEST_ASSERT_TRUE(validate(output, clamp_ref, 12));
    }

    /* Non-zero zero_point and scale = 0.5f (exact power of two). */
    const float input2[10] = {-63.5f, -63.0f, -62.5f, -62.0f, -61.5f, 62.0f, 62.5f, 63.0f, 63.5f, 64.0f};
    const int8_t expected2[10] = {-128, -127, -126, -125, -124, 123, 124, 125, 126, 127};
    int8_t output2[10] = {0};

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input2, output2, 0.5f, -1, 10));
    TEST_ASSERT_TRUE(validate(output2, expected2, 10));

    /* In-place execution when output aliases input as (int8_t *)input. */
    float inplace_buf[10];
    memcpy(inplace_buf, input2, sizeof(inplace_buf));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(inplace_buf, (int8_t *)inplace_buf, 0.5f, -1, 10));
    TEST_ASSERT_TRUE(validate((int8_t *)inplace_buf, expected2, 10));

    /* Short in-place lengths (1..5), including tail-only blocks (len < 4). */
    for (int32_t len = 1; len <= 5; ++len)
    {
        memcpy(inplace_buf, input2, sizeof(inplace_buf));
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(inplace_buf, (int8_t *)inplace_buf, 0.5f, -1, len));
        TEST_ASSERT_TRUE(validate((int8_t *)inplace_buf, expected2, len));
    }

    /* In-place execution on scalar-only paths (sub-MVE scale and |zp| > 10^9). */
    const float inplace_scalar_src[7] = {
        0.0f,
        test_f32_from_bits(0x00800000UL),
        test_f32_from_bits(0x80800000UL),
        test_f32_from_bits(0x00400000UL),
        1.0f,
        -1.0f,
        test_f32_from_bits(0x7FC00000UL),
    };
    const int8_t inplace_scalar_exp[7] = {5, 6, 4, 6, 127, -128, 5};
    float inplace_scalar_buf[7];
    memcpy(inplace_scalar_buf, inplace_scalar_src, sizeof(inplace_scalar_buf));
    TEST_ASSERT_EQUAL(
        ARM_CMSIS_NN_SUCCESS,
        arm_quantize_f32_s8(inplace_scalar_buf, (int8_t *)inplace_scalar_buf, test_f32_from_bits(0x00800000UL), 5, 7));
    TEST_ASSERT_TRUE(validate((int8_t *)inplace_scalar_buf, inplace_scalar_exp, 7));

    const float inplace_bigzp_src[5] = {-500000000.0f, -500000032.0f, 0.0f, -1e20f, 1e20f};
    const int8_t inplace_bigzp_exp[5] = {1, -63, 127, -128, 127};
    float inplace_bigzp_buf[5];
    memcpy(inplace_bigzp_buf, inplace_bigzp_src, sizeof(inplace_bigzp_buf));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(inplace_bigzp_buf, (int8_t *)inplace_bigzp_buf, 0.5f, 1000000001, 5));
    TEST_ASSERT_TRUE(validate((int8_t *)inplace_bigzp_buf, inplace_bigzp_exp, 5));

    /* In-place execution triggering near_tie != 0 scalar fallback (scale = 0.3f),
     * including block 0 overlap, mixed lanes, MVE fast-path block, and partial tail. */
    const float inplace_tie_src[15] = {
        35.25f,
        0.6f,
        -0.9f,
        1.2f, /* block 0: tie in lane 0 */
        0.6f,
        -33.75f,
        1.2f,
        -1.8f, /* block 1: tie in lane 1 */
        3.0f,
        -3.0f,
        0.6f,
        -0.9f, /* block 2: no ties (MVE fast path) */
        -1.8f,
        32.25f,
        -30.75f, /* tail (3 lanes): ties in lanes 1 and 2 */
    };
    const int8_t inplace_tie_expected[15] = {
        117,
        2,
        -3,
        4,
        2,
        -112,
        4,
        -6,
        10,
        -10,
        2,
        -3,
        -6,
        107,
        -102,
    };
    float inplace_tie_buf[15];
    memcpy(inplace_tie_buf, inplace_tie_src, sizeof(inplace_tie_buf));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(inplace_tie_buf, (int8_t *)inplace_tie_buf, 0.3f, 0, 15));
    TEST_ASSERT_TRUE(validate((int8_t *)inplace_tie_buf, inplace_tie_expected, 15));
}

void quantize_ties_non_pow2_scale_arm_quantize_f32_s8(void)
{
    /* Non-power-of-two scales whose reciprocal 1/scale is inexact in binary32.
     * For every integer k in [-130, 130], probe (k + 0.5)*scale and its +/-1 ULP
     * neighbors so cases where val*(1/scale) disagrees with val/scale are exercised. */
    const float scales[5] = {
        0.054901961237192154f,
        0.1f,
        0.3f,
        0.0039215684f,
        0.333333343f,
    };
    const int32_t zero_points[5] = {-1, 0, 17, -128, 127};

    float input[12];
    int8_t output[12];
    int8_t ref[12];

    for (int s = 0; s < 5; ++s)
    {
        const float scale = scales[s];
        const int32_t zp = zero_points[s];
        for (int k = -130; k <= 130; k += 4)
        {
            int idx = 0;
            for (int j = 0; j < 4; ++j)
            {
                const float mid = ((float)(k + j) + 0.5f) * scale;
                const uint32_t mid_bits = test_f32_to_bits(mid);
                input[idx++] = test_f32_from_bits(mid_bits > 0UL ? (mid_bits - 1UL) : mid_bits);
                input[idx++] = mid;
                input[idx++] = test_f32_from_bits(mid_bits + 1UL);
            }

            for (int i = 0; i < 12; ++i)
            {
                ref[i] = ref_quantize_f32_s8_elem(input[i], scale, zp);
            }

            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, scale, zp, 12));
            TEST_ASSERT_TRUE(validate(output, ref, 12));
        }
    }

    /* Mixed tie + non-tie lanes in the same 4-lane vector (scale = 0.3f):
     * +/-35.25f, +/-33.75f, +/-32.25f, +/-30.75f disagree between val/0.3f and
     * val*(1/0.3f), so a single tie in lane 0, 1, 2, or 3 must trigger scalar fallback. */
    const float mixed_input[20] = {
        35.25f, 0.6f,    -0.9f,  1.2f,    /* tie in lane 0 */
        0.6f,   -33.75f, 1.2f,   -1.8f,   /* tie in lane 1 */
        3.0f,   -3.0f,   0.6f,   -0.9f,   /* no ties (MVE fast path) */
        -1.8f,  3.0f,    32.25f, -0.9f,   /* tie in lane 2 */
        1.2f,   -1.8f,   3.0f,   -30.75f, /* tie in lane 3 */
    };
    const int8_t mixed_expected[20] = {
        117, 2, -3, 4, 2, -112, 4, -6, 10, -10, 2, -3, -6, 10, 107, -3, 4, -6, 10, -102,
    };
    int8_t mixed_output[20] = {0};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(mixed_input, mixed_output, 0.3f, 0, 20));
    TEST_ASSERT_TRUE(validate(mixed_output, mixed_expected, 20));

    /* Large MVE-range non-pow2 scale (0x7460E0E1 ~ 7.127e31 > 2^104):
     * guards against unsafe FP reassociation hoisting inv_scale * 2^-22 to subnormal/FZ=0. */
    const float large_mve_scale = test_f32_from_bits(0x7460E0E1UL);
    const float large_mve_in[8] = {
        test_f32_from_bits(0x73E0E0E1UL), /* +0.5 exact, mul gives 0.49999997 */
        test_f32_from_bits(0xF3E0E0E1UL), /* -0.5 exact, mul gives -0.49999997 */
        test_f32_from_bits(0x75D2D2D3UL), /* +7.5 exact, mul gives 7.4999995 */
        test_f32_from_bits(0xF5D2D2D3UL), /* -7.5 exact, mul gives -7.4999995 */
        test_f32_from_bits(0x7659D9DAUL), /* +15.5 exact */
        test_f32_from_bits(0xF659D9DAUL), /* -15.5 exact */
        test_f32_from_bits(0x76901010UL), /* +20.5 exact */
        test_f32_from_bits(0xF6901010UL), /* -20.5 exact */
    };
    const int8_t large_mve_exp[8] = {1, -1, 8, -8, 16, -16, 21, -21};
    int8_t large_mve_out[8] = {0};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(large_mve_in, large_mve_out, large_mve_scale, 0, 8));
    TEST_ASSERT_TRUE(validate(large_mve_out, large_mve_exp, 8));

    /* Extreme lower & upper non-pow2 MVE scales: 0x012AAAAA (~1.333 * 2^-125) and 0x7E7FFFFF (2^126 - 1 ULP). */
    const float extreme_mve_scales[2] = {test_f32_from_bits(0x012AAAAAUL), test_f32_from_bits(0x7E7FFFFFUL)};
    const int32_t probe_ks[8] = {-128, -33, -2, -1, 0, 1, 33, 127};
    for (int s = 0; s < 2; ++s)
    {
        const float sc = extreme_mve_scales[s];
        for (int p = 0; p < 8; p += 4)
        {
            int idx = 0;
            for (int j = 0; j < 4; ++j)
            {
                const double prod = ((double)probe_ks[p + j] + 0.5) * (double)sc;
                const float mid =
                    (prod > (double)FLT_MAX) ? FLT_MAX : ((prod < -(double)FLT_MAX) ? -FLT_MAX : (float)prod);
                const uint32_t mid_bits = test_f32_to_bits(mid);
                const uint32_t mag = mid_bits & 0x7FFFFFFFUL;
                input[idx++] = (mag > 0UL) ? test_f32_from_bits(mid_bits - 1UL) : mid;
                input[idx++] = mid;
                input[idx++] = (mag < 0x7F7FFFFFUL) ? test_f32_from_bits(mid_bits + 1UL) : mid;
            }
            for (int i = 0; i < 12; ++i)
            {
                ref[i] = ref_quantize_f32_s8_elem(input[i], sc, -3);
            }
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, sc, -3, 12));
            TEST_ASSERT_TRUE(validate(output, ref, 12));
        }
    }
}

void quantize_tail_lengths_arm_quantize_f32_s8(void)
{
    const float scale = 0.054901961237192154f;
    const int32_t zp = -1;
    const int8_t canary = 0x5A;
    float input[20];
    int8_t output[21];
    int8_t ref[20];

    /* Regular non-tie inputs across lengths 0..19. */
    for (int i = 0; i < 20; ++i)
    {
        input[i] = ((float)i - 9.5f) * 0.73f;
        ref[i] = ref_quantize_f32_s8_elem(input[i], scale, zp);
    }

    for (int32_t len = 0; len <= 19; ++len)
    {
        for (int i = 0; i < 21; ++i)
        {
            output[i] = canary;
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, scale, zp, len));
        if (len > 0)
        {
            TEST_ASSERT_TRUE(validate(output, ref, len));
        }
        TEST_ASSERT_EQUAL_INT8(canary, output[len]);
    }

    /* Exact half-integer tie inputs in partial tails (len = 1..7) with canary. */
    const float tie_input[7] = {
        0.5f * 0.1f,
        -1.5f * 0.1f,
        2.5f * 0.1f,
        -3.5f * 0.1f,
        4.5f * 0.1f,
        -5.5f * 0.1f,
        6.5f * 0.1f,
    };
    const int8_t tie_expected[7] = {1, -2, 3, -4, 5, -6, 7};
    for (int32_t len = 1; len <= 7; ++len)
    {
        for (int i = 0; i < 8; ++i)
        {
            output[i] = canary;
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(tie_input, output, 0.1f, 0, len));
        TEST_ASSERT_TRUE(validate(output, tie_expected, len));
        TEST_ASSERT_EQUAL_INT8(canary, output[len]);
    }

    /* Single disagreeing tie placed in each active tail lane (0, 1, 2) AND an inactive tie
     * right at index len (must not cause overrun or bogus output). */
    const float tail_ties[4] = {35.25f, -33.75f, 32.25f, -30.75f};
    const int32_t tail_lens[6] = {1, 2, 3, 5, 6, 7};
    for (int li = 0; li < 6; ++li)
    {
        const int32_t len = tail_lens[li];
        const int32_t tail_start = len & ~3;
        const int32_t tail_rem = len - tail_start;
        for (int32_t pos = 0; pos <= tail_rem; ++pos)
        {
            float buf[8];
            int8_t exp_buf[8];
            for (int i = 0; i < 8; ++i)
            {
                buf[i] = 0.6f; /* non-tie: 0.6 / 0.3 == 2 */
                output[i] = canary;
            }
            /* Place tie at active tail lane (pos < tail_rem) or inactive lane (pos == tail_rem). */
            buf[tail_start + pos] = tail_ties[pos];
            for (int i = 0; i < len; ++i)
            {
                exp_buf[i] = ref_quantize_f32_s8_elem(buf[i], 0.3f, 0);
            }
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(buf, output, 0.3f, 0, len));
            TEST_ASSERT_TRUE(validate(output, exp_buf, len));
            TEST_ASSERT_EQUAL_INT8(canary, output[len]);
        }
    }

    /* Subnormal inputs in partial tails (len = 1..3) at MVE cutoff 0x01000000 and scalar 0x00FFFFFE. */
    const float sub_tail[4] = {
        test_f32_from_bits(0x007FFFFFUL),
        test_f32_from_bits(0x807FFFFFUL),
        test_f32_from_bits(0x007FFFFEUL),
        1.0f,
    };
    const float sub_scales[2] = {test_f32_from_bits(0x01000000UL), test_f32_from_bits(0x00FFFFFEUL)};
    const int8_t sub_exp[2][3] = {{5, 5, 5}, {6, 4, 5}};
    for (int s = 0; s < 2; ++s)
    {
        for (int32_t len = 1; len <= 3; ++len)
        {
            for (int i = 0; i < 4; ++i)
            {
                output[i] = canary;
            }
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(sub_tail, output, sub_scales[s], 5, len));
            TEST_ASSERT_TRUE(validate(output, sub_exp[s], len));
            TEST_ASSERT_EQUAL_INT8(canary, output[len]);
        }
    }
}

void quantize_malloc_and_unaligned_arm_quantize_f32_s8(void)
{
    /* Exact-sized heap buffers catch any 1-byte out-of-bounds read or write under ASan / FVP. */
    const float scales[2] = {0.054901961237192154f, 0.3f};
    const int32_t zps[2] = {-1, 0};
    for (int mode = 0; mode < 2; ++mode)
    {
        for (int32_t len = 1; len <= 19; ++len)
        {
            float *in_buf = (float *)malloc((size_t)len * sizeof(float));
            int8_t *out_buf = (int8_t *)malloc((size_t)len * sizeof(int8_t));
            int8_t ref[19];
            TEST_ASSERT_NOT_NULL(in_buf);
            TEST_ASSERT_NOT_NULL(out_buf);

            for (int32_t i = 0; i < len; ++i)
            {
                if (mode == 1 && (i % 4 == 1 || i == len - 1))
                {
                    in_buf[i] = (i & 1) ? 35.25f : -33.75f;
                }
                else
                {
                    in_buf[i] = ((float)i - 9.0f) * 0.6f;
                }
                ref[i] = ref_quantize_f32_s8_elem(in_buf[i], scales[mode], zps[mode]);
            }

            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(in_buf, out_buf, scales[mode], zps[mode], len));
            TEST_ASSERT_TRUE(validate(out_buf, ref, len));

            free(out_buf);
            free(in_buf);
        }
    }

    /* Unaligned output pointers (output + 1..3) with leading and trailing canaries. */
    const int8_t canary = 0x5A;
    float in_unaligned[15];
    int8_t out_storage[20];
    int8_t ref[15];
    for (int mode = 0; mode < 2; ++mode)
    {
        for (int i = 0; i < 15; ++i)
        {
            in_unaligned[i] = (mode == 1 && (i % 5 == 0)) ? 32.25f : (((float)i - 7.0f) * 0.45f);
            ref[i] = ref_quantize_f32_s8_elem(in_unaligned[i], scales[mode], zps[mode]);
        }
        for (int offset = 1; offset <= 3; ++offset)
        {
            for (int32_t len = 1; len <= 15; ++len)
            {
                memset(out_storage, (unsigned char)canary, sizeof(out_storage));
                TEST_ASSERT_EQUAL(
                    ARM_CMSIS_NN_SUCCESS,
                    arm_quantize_f32_s8(in_unaligned, &out_storage[offset], scales[mode], zps[mode], len));
                TEST_ASSERT_TRUE(validate(&out_storage[offset], ref, len));
                for (int i = 0; i < offset; ++i)
                {
                    TEST_ASSERT_EQUAL_INT8(canary, out_storage[i]);
                }
                TEST_ASSERT_EQUAL_INT8(canary, out_storage[offset + len]);
            }
        }
    }
}

void quantize_extremes_and_specials_arm_quantize_f32_s8(void)
{
    const float input[12] = {
        1e20f,
        -1e20f,
        FLT_MAX,
        -FLT_MAX,
        test_f32_from_bits(0x7F800000UL), /* +Inf */
        test_f32_from_bits(0xFF800000UL), /* -Inf */
        test_f32_from_bits(0x7FC00000UL), /* +qNaN */
        test_f32_from_bits(0xFFC00000UL), /* -qNaN */
        test_f32_from_bits(0x7F800001UL), /* +sNaN */
        test_f32_from_bits(0x00000001UL), /* smallest positive subnormal */
        test_f32_from_bits(0x80000001UL), /* largest negative subnormal */
        2147483648.0f,                    /* 2^31 */
    };
    int8_t output[12];

    /* Normal scale (MVE path): hardcoded golden outputs. */
    const int8_t expected_normal[12] = {127, -128, 127, -128, 127, -128, -5, -5, -5, -5, -5, 127};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, 0.05f, -5, 12));
    TEST_ASSERT_TRUE(validate(output, expected_normal, 12));

    /* Subnormal scales (0x00000100 and 0x00400001) force scalar path safely. */
    const int8_t expected_sub_lo[12] = {127, -128, 127, -128, 127, -128, 3, 3, 3, 3, 3, 127};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0x00000100UL), 3, 12));
    TEST_ASSERT_TRUE(validate(output, expected_sub_lo, 12));

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0x00400001UL), 3, 12));
    TEST_ASSERT_TRUE(validate(output, expected_sub_lo, 12));

    /* Smallest subnormal scales 0x00000001 (2^-149) and 0x00000002 with subnormal inputs. */
    const float sub_inputs[8] = {
        test_f32_from_bits(0x00000001UL),
        test_f32_from_bits(0x80000001UL),
        test_f32_from_bits(0x00000002UL),
        test_f32_from_bits(0x80000002UL),
        test_f32_from_bits(0x00000003UL),
        test_f32_from_bits(0x80000003UL),
        test_f32_from_bits(0x007FFFFFUL),
        test_f32_from_bits(0x807FFFFFUL),
    };
    const int8_t expected_min_sub1[8] = {6, 4, 7, 3, 8, 2, 127, -128};
    const int8_t expected_min_sub2[8] = {6, 4, 6, 4, 7, 3, 127, -128};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(sub_inputs, output, test_f32_from_bits(0x00000001UL), 5, 8));
    TEST_ASSERT_TRUE(validate(output, expected_min_sub1, 8));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(sub_inputs, output, test_f32_from_bits(0x00000002UL), 5, 8));
    TEST_ASSERT_TRUE(validate(output, expected_min_sub2, 8));

    /* Very large scale (1e38f): FLT_MAX / 1e38f = 3.4028235 -> round = 3, + (-12) = -9. */
    const int8_t expected_huge[12] = {-12, -12, -9, -15, 127, -128, -12, -12, -12, -12, -12, -12};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, 1.0e38f, -12, 12));
    TEST_ASSERT_TRUE(validate(output, expected_huge, 12));

    /* Largest finite scale FLT_MAX (0x7F7FFFFF). */
    const float fltmax_in[12] = {
        FLT_MAX,
        -FLT_MAX,
        test_f32_from_bits(0x7EFFFFFFUL), /* ~+0.5 * FLT_MAX (rounds to +1) */
        test_f32_from_bits(0xFEFFFFFFUL), /* ~-0.5 * FLT_MAX (rounds to -1) */
        test_f32_from_bits(0x7EFFFFFEUL), /* < +0.5 * FLT_MAX (rounds to 0) */
        test_f32_from_bits(0xFEFFFFFEUL), /* > -0.5 * FLT_MAX (rounds to 0) */
        test_f32_from_bits(0x7F800000UL),
        test_f32_from_bits(0xFF800000UL),
        test_f32_from_bits(0x7FC00000UL),
        0.0f,
        -0.0f,
        1.0f,
    };
    const int8_t expected_fltmax[12] = {-2, -4, -2, -4, -3, -3, 127, -128, -3, -3, -3, -3};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(fltmax_in, output, FLT_MAX, -3, 12));
    TEST_ASSERT_TRUE(validate(output, expected_fltmax, 12));

    /* Exercise 2^23 <= |scaled| < 2^33 and 2^33 cutoffs with opposing large zero_points. */
    const float large_exact[8] = {
        8388607.5f,                       /* 2^23 - 0.5 */
        8388608.0f,                       /* 2^23 */
        16777216.0f,                      /* 2^24 */
        -16777216.0f,                     /* -2^24 */
        2147483648.0f,                    /* 2^31 */
        2147484160.0f,                    /* 2^31 + 512 */
        test_f32_from_bits(0x4FFFFFFFUL), /* 2^33 - 512 */
        test_f32_from_bits(0x50000000UL), /* 2^33 */
    };
    int8_t large_ref[8];
    const int32_t large_zps[4] = {-8388608, -16777216, INT32_MIN, INT32_MAX};
    for (int z = 0; z < 4; ++z)
    {
        for (int i = 0; i < 8; ++i)
        {
            large_ref[i] = ref_quantize_f32_s8_elem(large_exact[i], 1.0f, large_zps[z]);
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(large_exact, output, 1.0f, large_zps[z], 8));
        TEST_ASSERT_TRUE(validate(output, large_ref, 8));
    }

    /* Exact MVE/scalar scale cutoffs in arm_nn_quantize_can_use_mve_f32:
     * 0x01000000 (2^-125, MVE) vs 0x00FFFFFF / 0x00FFFFFE / 0x00800000 / 0x007FFFFF (scalar,
     * preserving subnormal inputs against Armv8.1-M MVE architectural FZ=1), and
     * 0x7E800000 (2^126, MVE)  vs 0x7E800001 (2^126 + 1 ULP, scalar). */
    const float cutoff_lo_mve_in[8] = {
        0.0f,
        test_f32_from_bits(0x01000000UL),
        test_f32_from_bits(0x81000000UL),
        test_f32_from_bits(0x00800000UL),
        test_f32_from_bits(0x007FFFFFUL),
        test_f32_from_bits(0x807FFFFFUL),
        1.0f,
        test_f32_from_bits(0x7FC00000UL),
    };
    const int8_t expected_cutoff_mve_lo[8] = {5, 6, 4, 6, 5, 5, 127, 5};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(cutoff_lo_mve_in, output, test_f32_from_bits(0x01000000UL), 5, 8));
    TEST_ASSERT_TRUE(validate(output, expected_cutoff_mve_lo, 8));

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(cutoff_lo_mve_in, output, test_f32_from_bits(0x00FFFFFFUL), 5, 8));
    TEST_ASSERT_TRUE(validate(output, expected_cutoff_mve_lo, 8));

    /* 0x00FFFFFE: largest subnormal / scale == 0.5f exact tie (must stay on scalar path). */
    const float cutoff_lo_fz_in[8] = {
        0.0f,
        test_f32_from_bits(0x00FFFFFEUL),
        test_f32_from_bits(0x80FFFFFEUL),
        test_f32_from_bits(0x007FFFFFUL),
        test_f32_from_bits(0x807FFFFFUL),
        test_f32_from_bits(0x007FFFFEUL),
        1.0f,
        test_f32_from_bits(0x7FC00000UL),
    };
    const int8_t expected_cutoff_fz[8] = {5, 6, 4, 6, 4, 5, 127, 5};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(cutoff_lo_fz_in, output, test_f32_from_bits(0x00FFFFFEUL), 5, 8));
    TEST_ASSERT_TRUE(validate(output, expected_cutoff_fz, 8));

    const float cutoff_min_norm_in[8] = {
        0.0f,
        test_f32_from_bits(0x00800000UL),
        test_f32_from_bits(0x80800000UL),
        test_f32_from_bits(0x00400000UL),
        test_f32_from_bits(0x003FFFFFUL),
        1.0f,
        -1.0f,
        test_f32_from_bits(0x7FC00000UL),
    };
    const int8_t expected_cutoff_lo[8] = {5, 6, 4, 6, 5, 127, -128, 5};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(cutoff_min_norm_in, output, test_f32_from_bits(0x00800000UL), 5, 8));
    TEST_ASSERT_TRUE(validate(output, expected_cutoff_lo, 8));

    const float cutoff_lo_scalar_in[8] = {
        0.0f,
        test_f32_from_bits(0x007FFFFFUL),
        test_f32_from_bits(0x807FFFFFUL),
        test_f32_from_bits(0x00400000UL),
        test_f32_from_bits(0x003FFFFFUL),
        1.0f,
        -1.0f,
        test_f32_from_bits(0x7FC00000UL),
    };
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(cutoff_lo_scalar_in, output, test_f32_from_bits(0x007FFFFFUL), 5, 8));
    TEST_ASSERT_TRUE(validate(output, expected_cutoff_lo, 8));

    const float cutoff_hi_mve_in[8] = {
        0.0f,
        test_f32_from_bits(0x7E800000UL),
        test_f32_from_bits(0xFE800000UL),
        test_f32_from_bits(0x7E000000UL),
        test_f32_from_bits(0xFE000000UL),
        FLT_MAX,
        -FLT_MAX,
        test_f32_from_bits(0x7F800000UL),
    };
    const int8_t expected_cutoff_hi_mve[8] = {-10, -9, -11, -9, -11, -6, -14, 127};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(cutoff_hi_mve_in, output, test_f32_from_bits(0x7E800000UL), -10, 8));
    TEST_ASSERT_TRUE(validate(output, expected_cutoff_hi_mve, 8));

    const float cutoff_hi_scalar_in[8] = {
        0.0f,
        test_f32_from_bits(0x7E800001UL),
        test_f32_from_bits(0xFE800001UL),
        test_f32_from_bits(0x7E000000UL),
        test_f32_from_bits(0x7E000001UL),
        FLT_MAX,
        -FLT_MAX,
        test_f32_from_bits(0xFF800000UL),
    };
    const int8_t expected_cutoff_hi_scalar[8] = {-10, -9, -11, -10, -9, -6, -14, -128};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_quantize_f32_s8(cutoff_hi_scalar_in, output, test_f32_from_bits(0x7E800001UL), -10, 8));
    TEST_ASSERT_TRUE(validate(output, expected_cutoff_hi_scalar, 8));
}

void quantize_zero_point_and_nan_matrix_arm_quantize_f32_s8(void)
{
    int8_t output[12];
    int8_t ref[12];

    /* Dedicated all-NaN 4-lane blocks at MVE scale (near_tie == 0 exercises vcvtaq_s32_f32(NaN) == 0 directly). */
    const float nan_only_in[8] = {
        test_f32_from_bits(0x7FC00000UL), /* +qNaN */
        test_f32_from_bits(0xFFC00000UL), /* -qNaN */
        test_f32_from_bits(0x7F800001UL), /* +sNaN */
        test_f32_from_bits(0xFF800001UL), /* -sNaN */
        test_f32_from_bits(0x7FFFFFFFUL), /* +qNaN max payload */
        test_f32_from_bits(0xFFFFFFFFUL), /* -qNaN max payload */
        test_f32_from_bits(0x7FC00001UL), /* +qNaN payload 1 */
        test_f32_from_bits(0xFFC00001UL), /* -qNaN payload 1 */
    };
    const int32_t nan_zps[8] = {-5, 0, -128, 127, -1000000000, 1000000000, INT32_MIN, INT32_MAX};
    for (int z = 0; z < 8; ++z)
    {
        const int32_t zp = nan_zps[z];
        const int8_t exp_nan = (int8_t)((zp < -128) ? -128 : ((zp > 127) ? 127 : zp));
        for (int i = 0; i < 8; ++i)
        {
            ref[i] = exp_nan;
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(nan_only_in, output, 0.05f, zp, 8));
        TEST_ASSERT_TRUE(validate(output, ref, 8));
    }

    /* Mixed NaN + Inf + disagreeing tie in the same 4-lane block (exercises scalar-fallback path). */
    const float mixed_special_in[4] = {
        test_f32_from_bits(0x7FC00000UL),
        test_f32_from_bits(0x7F800000UL),
        test_f32_from_bits(0xFF800000UL),
        35.25f,
    };
    const int8_t mixed_special_exp[4] = {-7, 127, -128, 110};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(mixed_special_in, output, 0.3f, -7, 4));
    TEST_ASSERT_TRUE(validate(output, mixed_special_exp, 4));

    /* All 6 extreme zero_points against specials, +/-FLT_MAX, +/-0.0f, and +/-2^31. */
    const float matrix_in[12] = {
        test_f32_from_bits(0x7F800000UL), /* +Inf */
        test_f32_from_bits(0xFF800000UL), /* -Inf */
        test_f32_from_bits(0x7FC00000UL), /* +qNaN */
        test_f32_from_bits(0xFFC00000UL), /* -qNaN */
        test_f32_from_bits(0x7F800001UL), /* +sNaN */
        test_f32_from_bits(0xFF800001UL), /* -sNaN */
        FLT_MAX,
        -FLT_MAX,
        0.0f,
        -0.0f,
        2147483648.0f,  /* +2^31: +INT32_MIN == 0 */
        -2147483648.0f, /* -2^31: +INT32_MAX == -1 */
    };
    const int32_t matrix_zps[6] = {INT32_MIN, INT32_MAX, -1000000000, 1000000000, -1000000001, 1000000001};
    for (int z = 0; z < 6; ++z)
    {
        for (int i = 0; i < 12; ++i)
        {
            ref[i] = ref_quantize_f32_s8_elem(matrix_in[i], 1.0f, matrix_zps[z]);
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(matrix_in, output, 1.0f, matrix_zps[z], 12));
        TEST_ASSERT_TRUE(validate(output, ref, 12));
    }

    /* MVE zero_point guard boundaries (+/-10^9 vs +/-(10^9 + 1)) with exact cancellation. */
    const float extreme_in[8] = {
        1e20f,
        -1e20f,
        0.0f,
        1.0f,
        -500000000.0f,
        500000000.0f,
        -500000032.0f,
        500000032.0f,
    };
    const int8_t expected_neg_1e9[8] = {127, -128, -128, -128, -128, 0, -128, 64};
    const int8_t expected_neg_1e9_m1[8] = {127, -128, -128, -128, -128, -1, -128, 63};
    const int8_t expected_pos_1e9[8] = {127, -128, 127, 127, 0, 127, -64, 127};
    const int8_t expected_pos_1e9_p1[8] = {127, -128, 127, 127, 1, 127, -63, 127};
    const int8_t expected_neg_int32[8] = {127, -128, -128, -128, -128, -128, -128, -128};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(extreme_in, output, 0.5f, -1000000000, 8));
    TEST_ASSERT_TRUE(validate(output, expected_neg_1e9, 8));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(extreme_in, output, 0.5f, -1000000001, 8));
    TEST_ASSERT_TRUE(validate(output, expected_neg_1e9_m1, 8));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(extreme_in, output, 0.5f, 1000000000, 8));
    TEST_ASSERT_TRUE(validate(output, expected_pos_1e9, 8));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(extreme_in, output, 0.5f, 1000000001, 8));
    TEST_ASSERT_TRUE(validate(output, expected_pos_1e9_p1, 8));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(extreme_in, output, 0.5f, -2147483647, 8));
    TEST_ASSERT_TRUE(validate(output, expected_neg_int32, 8));
}

void quantize_1000_random_arm_quantize_f32_s8(void)
{
    static float input[1000];
    static int8_t output[1000];
    static int8_t ref[1000];
    const float scale = 0.054901961237192154f;
    const int32_t zp = -1;

    uint32_t state = 0x20261124UL;
    for (int i = 0; i < 1000; ++i)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        /* Uniform in [-10.0f, 10.0f]. */
        const float u = (float)(state >> 8) * (1.0f / 16777216.0f);
        input[i] = (u * 20.0f) - 10.0f;
        ref[i] = ref_quantize_f32_s8_elem(input[i], scale, zp);
    }

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, scale, zp, 1000));
    TEST_ASSERT_TRUE(validate(output, ref, 1000));
}

void quantize_invalid_args_arm_quantize_f32_s8(void)
{
    const float input[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    int8_t output[4] = {0x5A, 0x5A, 0x5A, 0x5A};

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(NULL, output, 1.0f, 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(input, NULL, 1.0f, 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(input, output, 1.0f, 0, -1));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(input, output, 1.0f, 0, INT32_MIN));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(input, output, 0.0f, 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(input, output, -0.0f, 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(input, output, -1.0f, 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0x80000001UL), 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0x7F800000UL), 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0xFF800000UL), 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0x7FC00000UL), 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0xFFC00000UL), 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0x7F800001UL), 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_quantize_f32_s8(input, output, test_f32_from_bits(0xFF800001UL), 0, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(input, output, 0.0f, 0, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_quantize_f32_s8(NULL, NULL, test_f32_from_bits(0x7FC00000UL), 0, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(NULL, NULL, 1.0f, 0, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_quantize_f32_s8(input, output, 1.0f, 0, 0));
    TEST_ASSERT_EQUAL_INT8(0x5A, output[0]);
}
