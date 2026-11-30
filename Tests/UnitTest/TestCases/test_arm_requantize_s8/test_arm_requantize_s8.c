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

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "arm_nnfunctions.h"
#include "unity.h"

#include "../Utils/validate.h"

/* Exact floor(x / 2^k) for 1 <= k <= 62 using unsigned bit shifts (no signed right-shift UB). */
static int64_t ref_floor_div_pow2(const int64_t x, const int32_t k)
{
    if (x >= 0)
    {
        return (int64_t)((uint64_t)x >> k);
    }
    const uint64_t u = (uint64_t)(-(x + 1)) + 1ULL;
    const uint64_t mask = (1ULL << k) - 1ULL;
    const uint64_t q = (u >> k) + (((u & mask) != 0ULL) ? 1ULL : 0ULL);
    return -(int64_t)q;
}

/* Independent pure-C int64_t reference matching TFLM MultiplyByQuantizedMultiplier
 * (both default double-rounding and CMSIS_NN_USE_SINGLE_ROUNDING). */
static void ref_requantize_s8(const int8_t *input,
                              int8_t *output,
                              const int32_t input_offset,
                              const int32_t out_offset,
                              const int32_t out_mult,
                              const int32_t out_shift,
                              const int32_t out_min,
                              const int32_t out_max,
                              const int32_t block_size)
{
    for (int32_t i = 0; i < block_size; ++i)
    {
        const int64_t shifted = (int64_t)input[i] + (int64_t)input_offset;
        int64_t res;

#if defined(CMSIS_NN_USE_SINGLE_ROUNDING)
        const int32_t total_shift = 31 - out_shift;
        const int64_t prod = shifted * (int64_t)out_mult;
        const int64_t half_step = ref_floor_div_pow2(prod, total_shift - 1);
        res = ref_floor_div_pow2(half_step + 1, 1);
#else
        const int32_t left_shift = (out_shift > 0) ? out_shift : 0;
        const int32_t right_shift = (out_shift < 0) ? -out_shift : 0;
        const int64_t lhs = shifted * ((int64_t)1 << left_shift);
        /* Step 1: SaturatingRoundingDoublingHighMul (round half toward +inf, matching VQRDMULH). */
        const int64_t prod = ref_floor_div_pow2((lhs * (int64_t)out_mult) + ((int64_t)1 << 30), 31);
        /* Step 2: RoundingDivideByPOT (round half away from zero). */
        if (right_shift > 0)
        {
            const uint64_t half_r = 1ULL << (right_shift - 1);
            if (prod >= 0)
            {
                res = (int64_t)(((uint64_t)prod + half_r) >> right_shift);
            }
            else
            {
                const uint64_t u = (uint64_t)(-(prod + 1)) + 1ULL;
                res = -(int64_t)((u + half_r) >> right_shift);
            }
        }
        else
        {
            res = prod;
        }
#endif

        int64_t val = res + (int64_t)out_offset;
        if (val < (int64_t)out_min)
        {
            val = (int64_t)out_min;
        }
        else if (val > (int64_t)out_max)
        {
            val = (int64_t)out_max;
        }
        output[i] = (int8_t)val;
    }
}

void requantize_golden_arm_requantize_s8(void)
{
    /* Independent hardcoded golden vectors (agree in both single & double rounding). */
    const int8_t input[8] = {-128, -64, -10, -1, 0, 1, 10, 127};
    int8_t output[8] = {0};

    /* Scale = 0.5 (out_mult = 2^30, out_shift = 0), input_offset = 0, out_offset = 0.
     * Halfway values round toward +inf: -1*0.5 -> 0, 1*0.5 -> 1, 127*0.5 -> 64. */
    const int8_t expected_half[8] = {-64, -32, -5, 0, 0, 1, 5, 64};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(input, output, 0, 0, 1073741824, 0, -128, 127, 8));
    TEST_ASSERT_TRUE(validate(output, expected_half, 8));

    /* Scale = 2.0 (out_mult = 2^30, out_shift = 2), input_offset = 10, out_offset = -5. */
    const int8_t expected_double[8] = {-128, -113, -5, 13, 15, 17, 35, 127};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(input, output, 10, -5, 1073741824, 2, -128, 127, 8));
    TEST_ASSERT_TRUE(validate(output, expected_double, 8));

    /* Non-power-of-two multipliers (exact golden vectors matching TFLM). */
    const int8_t input_np2[8] = {-128, -64, -10, -2, -1, 0, 1, 127};
    const int8_t expected_np2_a[8] = {-89, -45, -7, -1, -1, 0, 1, 89};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(input_np2, output, 0, 0, 1500000000, 0, -128, 127, 8));
    TEST_ASSERT_TRUE(validate(output, expected_np2_a, 8));

    const int8_t expected_np2_b[8] = {-91, -43, -2, 4, 4, 5, 6, 100};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(input_np2, output, 12, -4, 1610612736, 0, -128, 127, 8));
    TEST_ASSERT_TRUE(validate(output, expected_np2_b, 8));

    /* Explicit double-vs-single rounding discriminator (out_mult = 2^30, out_shift = -1).
     * For input = -2: double rounding gives -1, single rounding gives 0. */
    const int8_t disc_in[8] = {-6, -5, -3, -2, -1, 0, 2, 6};
#if defined(CMSIS_NN_USE_SINGLE_ROUNDING)
    const int8_t expected_disc[8] = {-1, -1, -1, 0, 0, 0, 1, 2};
#else
    const int8_t expected_disc[8] = {-2, -1, -1, -1, 0, 0, 1, 2};
#endif
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(disc_in, output, 0, 0, 1073741824, -1, -128, 127, 8));
    TEST_ASSERT_TRUE(validate(output, expected_disc, 8));

    /* out_mult = 0 maps every element to clamped out_offset across shifts {-30, 0, 22}. */
    const int32_t zero_mult_shifts[3] = {-30, 0, 22};
    const int8_t expected_zero_mult[8] = {17, 17, 17, 17, 17, 17, 17, 17};
    const int8_t expected_zero_mult_lo[8] = {-40, -40, -40, -40, -40, -40, -40, -40};
    const int8_t expected_zero_mult_hi[8] = {60, 60, 60, 60, 60, 60, 60, 60};
    for (int s = 0; s < 3; ++s)
    {
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                          arm_requantize_s8(input, output, 128, 17, 0, zero_mult_shifts[s], -128, 127, 8));
        TEST_ASSERT_TRUE(validate(output, expected_zero_mult, 8));

        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                          arm_requantize_s8(input, output, -127, -128, 0, zero_mult_shifts[s], -40, 60, 8));
        TEST_ASSERT_TRUE(validate(output, expected_zero_mult_lo, 8));

        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                          arm_requantize_s8(input, output, 128, 127, 0, zero_mult_shifts[s], -40, 60, 8));
        TEST_ASSERT_TRUE(validate(output, expected_zero_mult_hi, 8));
    }

    /* Degenerate clamps (out_activation_min == out_activation_max) at -128, 0, 42, 127. */
    const int8_t deg_vals[4] = {-128, 0, 42, 127};
    for (int d = 0; d < 4; ++d)
    {
        int8_t expected_const[8];
        memset(expected_const, (unsigned char)deg_vals[d], sizeof(expected_const));
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                          arm_requantize_s8(input, output, 0, 0, 1073741824, 1, deg_vals[d], deg_vals[d], 8));
        TEST_ASSERT_TRUE(validate(output, expected_const, 8));
    }

    /* Narrow asymmetric clamps: [-128, -100], [100, 127], [-1, 0], [0, 1]. */
    const int32_t clamp_mins[4] = {-128, 100, -1, 0};
    const int32_t clamp_maxs[4] = {-100, 127, 0, 1};
    int8_t ref[8];
    for (int c = 0; c < 4; ++c)
    {
        ref_requantize_s8(input, ref, 10, -5, 1610612736, 1, clamp_mins[c], clamp_maxs[c], 8);
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                          arm_requantize_s8(input, output, 10, -5, 1610612736, 1, clamp_mins[c], clamp_maxs[c], 8));
        TEST_ASSERT_TRUE(validate(output, ref, 8));
    }

    /* Extreme positive shift (out_shift = 22) saturates cleanly without wraparound. */
    const int8_t expected_shift22[8] = {-128, -128, -128, -128, 0, 127, 127, 127};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(input, output, 0, 0, 1073741824, 22, -128, 127, 8));
    TEST_ASSERT_TRUE(validate(output, expected_shift22, 8));

    /* Maximum magnitude saturation: out_mult = INT32_MAX, out_shift = 22, shifted = +/-255,
     * out_offset = -128 / +127 (verifies vqaddq saturation without wraparound). */
    const int8_t sat_neg_in[4] = {-128, -128, -127, 127};
    const int8_t sat_neg_exp[4] = {-128, -128, -128, -128};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_requantize_s8(sat_neg_in, output, -127, -128, INT32_MAX, 22, -128, 127, 4));
    TEST_ASSERT_TRUE(validate(output, sat_neg_exp, 4));

    const int8_t sat_pos_in[4] = {127, 127, 126, -128};
    const int8_t sat_pos_exp[4] = {127, 127, 127, 127};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_requantize_s8(sat_pos_in, output, 128, 127, INT32_MAX, 22, -128, 127, 4));
    TEST_ASSERT_TRUE(validate(output, sat_pos_exp, 4));

    /* Extreme negative shift (out_shift = -30) collapses small inputs to out_offset. */
    const int8_t expected_shift_m30[8] = {-7, -7, -7, -7, -7, -7, -7, -7};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(input, output, 0, -7, 1073741824, -30, -128, 127, 8));
    TEST_ASSERT_TRUE(validate(output, expected_shift_m30, 8));
}

void requantize_full_range_arm_requantize_s8(void)
{
    static int8_t input[256];
    static int8_t output[256];
    static int8_t ref[256];

    for (int i = 0; i < 256; ++i)
    {
        input[i] = (int8_t)(i - 128);
    }

    /* Covers negative shift, zero shift, moderate positive shift, and extreme shifts [-30, 22]. */
    const int32_t mults[7] = {1073741824, 1500000000, 1800000000, 2147483647, 1073741824, 1610612736, 2147483647};
    const int32_t shifts[7] = {-2, 0, 2, -5, -30, 15, 22};
    const int32_t in_offsets[7] = {0, 128, -127, 42, 128, -64, 128};
    const int32_t out_offsets[7] = {0, -128, 127, -13, 5, -128, -128};

    for (int c = 0; c < 7; ++c)
    {
        ref_requantize_s8(input, ref, in_offsets[c], out_offsets[c], mults[c], shifts[c], -128, 127, 256);
        TEST_ASSERT_EQUAL(
            ARM_CMSIS_NN_SUCCESS,
            arm_requantize_s8(input, output, in_offsets[c], out_offsets[c], mults[c], shifts[c], -128, 127, 256));
        TEST_ASSERT_TRUE(validate(output, ref, 256));
    }
}

void requantize_exhaustive_shifts_arm_requantize_s8(void)
{
    static int8_t input[256];
    static int8_t output[256];
    static int8_t ref[256];

    for (int i = 0; i < 256; ++i)
    {
        input[i] = (int8_t)(i - 128);
    }

    const int32_t mults[5] = {0, 1, 1073741824, 1610612736, INT32_MAX};
    const int32_t in_offsets[3] = {-127, 0, 128};
    const int32_t out_offsets[3] = {-128, 0, 127};

    for (int32_t shift = -30; shift <= 22; ++shift)
    {
        for (int m = 0; m < 5; ++m)
        {
            for (int io = 0; io < 3; ++io)
            {
                for (int oo = 0; oo < 3; ++oo)
                {
                    ref_requantize_s8(input, ref, in_offsets[io], out_offsets[oo], mults[m], shift, -128, 127, 256);
                    TEST_ASSERT_EQUAL(
                        ARM_CMSIS_NN_SUCCESS,
                        arm_requantize_s8(
                            input, output, in_offsets[io], out_offsets[oo], mults[m], shift, -128, 127, 256));
                    TEST_ASSERT_TRUE(validate(output, ref, 256));
                }
            }
        }
    }
}

void requantize_tail_lengths_arm_requantize_s8(void)
{
    const int8_t canary = 0x5A;
    int8_t input[20];
    int8_t output[21];
    int8_t ref[20];

    for (int i = 0; i < 20; ++i)
    {
        input[i] = (int8_t)((i * 13) - 120);
    }

    /* Positive shift with large input_offset exercises inactive tail lane masking. */
    const int32_t in_offset = 128;
    const int32_t out_offset = -10;
    const int32_t mult = 1610612736;
    const int32_t shift = 3;

    ref_requantize_s8(input, ref, in_offset, out_offset, mult, shift, -128, 127, 20);

    for (int32_t len = 0; len <= 19; ++len)
    {
        for (int i = 0; i < 21; ++i)
        {
            output[i] = canary;
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                          arm_requantize_s8(input, output, in_offset, out_offset, mult, shift, -128, 127, len));
        if (len > 0)
        {
            TEST_ASSERT_TRUE(validate(output, ref, len));
        }
        TEST_ASSERT_EQUAL_INT8(canary, output[len]);
    }
}

void requantize_malloc_and_unaligned_arm_requantize_s8(void)
{
    /* Exact-sized heap buffers across len = 1..19 at shifts {3, 22, -30}. */
    const int32_t shifts[3] = {3, 22, -30};
    for (int s = 0; s < 3; ++s)
    {
        for (int32_t len = 1; len <= 19; ++len)
        {
            int8_t *in_buf = (int8_t *)malloc((size_t)len * sizeof(int8_t));
            int8_t *out_buf = (int8_t *)malloc((size_t)len * sizeof(int8_t));
            int8_t ref[19];
            TEST_ASSERT_NOT_NULL(in_buf);
            TEST_ASSERT_NOT_NULL(out_buf);

            for (int32_t i = 0; i < len; ++i)
            {
                in_buf[i] = (int8_t)((i * 13) - 120);
            }
            ref_requantize_s8(in_buf, ref, 128, -10, 1610612736, shifts[s], -128, 127, len);
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                              arm_requantize_s8(in_buf, out_buf, 128, -10, 1610612736, shifts[s], -128, 127, len));
            TEST_ASSERT_TRUE(validate(out_buf, ref, len));

            free(out_buf);
            free(in_buf);
        }
    }

    /* Unaligned input + 1..3 and output + 1..3 with leading and trailing canaries. */
    const int8_t canary = 0x5A;
    int8_t in_storage[24];
    int8_t out_storage[24];
    int8_t ref[19];
    for (int in_off = 1; in_off <= 3; ++in_off)
    {
        for (int i = 0; i < 19; ++i)
        {
            in_storage[in_off + i] = (int8_t)((i * 11) - 100);
        }
        ref_requantize_s8(&in_storage[in_off], ref, 42, -13, 1800000000, 1, -100, 100, 19);

        for (int out_off = 1; out_off <= 3; ++out_off)
        {
            for (int32_t len = 1; len <= 19; ++len)
            {
                memset(out_storage, (unsigned char)canary, sizeof(out_storage));
                TEST_ASSERT_EQUAL(
                    ARM_CMSIS_NN_SUCCESS,
                    arm_requantize_s8(
                        &in_storage[in_off], &out_storage[out_off], 42, -13, 1800000000, 1, -100, 100, len));
                TEST_ASSERT_TRUE(validate(&out_storage[out_off], ref, len));
                for (int i = 0; i < out_off; ++i)
                {
                    TEST_ASSERT_EQUAL_INT8(canary, out_storage[i]);
                }
                TEST_ASSERT_EQUAL_INT8(canary, out_storage[out_off + len]);
            }
        }
    }
}

void requantize_clamp_and_inplace_arm_requantize_s8(void)
{
    const int8_t canary = 0x5A;
    int8_t src[19];
    int8_t buf[20];
    int8_t ref[19];
    for (int i = 0; i < 19; ++i)
    {
        src[i] = (int8_t)((i * 15) - 120);
    }
    ref_requantize_s8(src, ref, 10, -5, 1717986918, 1, -40, 60, 19);

    for (int32_t len = 0; len <= 19; ++len)
    {
        memset(buf, (unsigned char)canary, sizeof(buf));
        if (len > 0)
        {
            memcpy(buf, src, (size_t)len);
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(buf, buf, 10, -5, 1717986918, 1, -40, 60, len));
        if (len > 0)
        {
            TEST_ASSERT_TRUE(validate(buf, ref, len));
        }
        TEST_ASSERT_EQUAL_INT8(canary, buf[len]);
    }
}

void requantize_invalid_args_arm_requantize_s8(void)
{
    const int8_t input[4] = {0, 1, 2, 3};
    int8_t output[4] = {0x5A, 0x5A, 0x5A, 0x5A};

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(NULL, output, 0, 0, 1073741824, 0, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, NULL, 0, 0, 1073741824, 0, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, 1073741824, 0, -128, 127, -1));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_requantize_s8(input, output, 0, 0, 1073741824, 0, -128, 127, INT32_MIN));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, 1073741824, 0, 10, -10, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, 1073741824, 0, -129, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, 1073741824, 0, -128, 128, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, 1073741824, 0, INT32_MIN, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_requantize_s8(input, output, 0, 0, 1073741824, 0, -128, INT32_MAX, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, -1, 0, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, INT32_MIN, 0, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, 1073741824, -31, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(input, output, 0, 0, 1073741824, 23, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_requantize_s8(input, output, 0, 0, 1073741824, INT32_MIN, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                      arm_requantize_s8(input, output, 0, 0, 1073741824, INT32_MAX, -128, 127, 4));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(NULL, NULL, 0, 0, -1, 0, -128, 127, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(NULL, NULL, 0, 0, 1073741824, 23, -128, 127, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_requantize_s8(NULL, NULL, 0, 0, 1073741824, 0, 10, -10, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(NULL, NULL, 0, 0, 1073741824, 0, -128, 127, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_requantize_s8(input, output, 0, 0, 1073741824, 0, -128, 127, 0));
    TEST_ASSERT_EQUAL_INT8(0x5A, output[0]);
}
