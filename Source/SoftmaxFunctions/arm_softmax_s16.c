/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_softmax_s16.c
 * Description:  S16 softmax function
 *
 * $Date:        10 December 2026
 * $Revision:    V.3.0.0
 *
 * Target :  Arm(R) M-Profile Architecture
 *
 * -------------------------------------------------------------------- */

#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

/**
 * @addtogroup Softmax
 * @{
 */

__STATIC_FORCEINLINE void arm_softmax_s16_rows_scalar(const int16_t *input,
                                                      const int32_t num_rows,
                                                      const int32_t row_size,
                                                      const int32_t mult,
                                                      const int32_t shift,
                                                      const cmsis_nn_softmax_lut_s16 *softmax_params,
                                                      int16_t *output)
{
    for (int32_t row_idx = 0; row_idx < num_rows; ++row_idx)
    {
        int16_t max = *input;
        for (int32_t col = 1; col < row_size; ++col)
        {
            max = MAX(max, input[col]);
        }

        int32_t diff = 0;
        int32_t sum = 0;
        int16_t *cached_exp_results = output;

        for (int32_t col = 0; col < row_size; ++col)
        {
            diff = input[col] - max;
            const int32_t scaled_diff = arm_nn_requantize(diff, mult, shift);
            const int32_t symmetric_scaled_diff = scaled_diff + NN_Q15_MAX;
            const int16_t saturated_symmetric_scaled_diff = MIN(MAX(symmetric_scaled_diff, NN_Q15_MIN), NN_Q15_MAX);

            // Lookup from exp table and cache result for next step
            const int16_t index = (256 + (saturated_symmetric_scaled_diff >> 7));
            const int16_t offset = saturated_symmetric_scaled_diff & 0x7f;
            const int16_t base = softmax_params->exp_lut[index];
            const int16_t slope = softmax_params->exp_lut[index + 1] - softmax_params->exp_lut[index];
            const int16_t delta = (slope * offset + 64) >> 7;
            const int16_t result = (base + delta);
            cached_exp_results[col] = result;

            sum += cached_exp_results[col];
        }

        const int32_t headroom = CLZ(sum);

        // Compute the reciprocal 1/sum
        const int32_t shifted_sum = (((uint32_t)sum << (headroom - 1)) + (1U << 13)) >> 14;

        // Since LUT computes 1/(1 + x), compute x = (sum - 1) => -65536
        // Since LUT expects a symmetrical input, recenter from [UINT16_MIN, UINT16_MAX] to [INT16_MIN, INT16_MAX] =>
        // -32768 ==> So in total -65536 -32768 => -98304
        const int16_t symmetric_shifted_sum = CLAMP(shifted_sum - 98304, NN_Q15_MAX, NN_Q15_MIN);

        // Lookup from one by one table
        const int16_t index = (256 + (symmetric_shifted_sum >> 7));
        const int16_t offset = symmetric_shifted_sum & 0x7f;
        const int16_t base = softmax_params->one_by_one_lut[index];
        const int16_t slope = softmax_params->one_by_one_lut[index + 1] - softmax_params->one_by_one_lut[index];
        const int16_t delta = (slope * offset + 64) >> 7;
        const int16_t one_by_one_result = (base + delta);

        for (int32_t col = 0; col < row_size; ++col)
        {
            const int16_t right_shift = 30 - headroom;
            int32_t result = (cached_exp_results[col] * one_by_one_result) >> right_shift;
            result = (result + 1) >> 1; // Last shift position and insert round
            output[col] = (int16_t)CLAMP(result, NN_Q15_MAX, 0);
        }

        output += row_size;
        input += row_size;
    }
}

#if defined(ARM_MATH_MVEI)

    /* One Helium vector. Shorter rows stay on the scalar kernel. */
    #define ARM_SOFTMAX_S16_MVE_MIN_ROW (8)

__STATIC_FORCEINLINE int16_t arm_softmax_s16_exp(const int32_t diff,
                                                 const int32_t mult,
                                                 const int32_t shift,
                                                 const int16_t *exp_lut)
{
    const int32_t scaled_diff = arm_nn_requantize(diff, mult, shift);
    const int32_t symmetric_scaled_diff = scaled_diff + NN_Q15_MAX;
    const int16_t saturated_symmetric_scaled_diff = MIN(MAX(symmetric_scaled_diff, NN_Q15_MIN), NN_Q15_MAX);
    const int16_t index = (256 + (saturated_symmetric_scaled_diff >> 7));
    const int16_t offset = saturated_symmetric_scaled_diff & 0x7f;
    const int16_t base = exp_lut[index];
    const int16_t slope = exp_lut[index + 1] - exp_lut[index];
    const int16_t delta = (slope * offset + 64) >> 7;
    return (int16_t)(base + delta);
}

__STATIC_FORCEINLINE int16_t arm_softmax_s16_normalize(const int16_t exp_val,
                                                       const int16_t one_by_one,
                                                       const int32_t headroom)
{
    const int16_t right_shift = 30 - headroom;
    int32_t result = (exp_val * one_by_one) >> right_shift;
    result = (result + 1) >> 1;
    return (int16_t)CLAMP(result, NN_Q15_MAX, 0);
}

/* vqrdmulh matches arm_nn_doubling_high_mult_no_sat for a legal multiplier.
 * The left shift is a wrapping int32 multiply, matching val * (1 << shift). */
__STATIC_FORCEINLINE int32x4_t arm_softmax_s16_scale_mve(int32x4_t diff,
                                                         const int32_t mult,
                                                         const int32_t left_shift,
                                                         const int32_t left_mul,
                                                         const int32_t right_shift)
{
    if (left_shift > 0)
    {
        diff = vmulq_n_s32(diff, left_mul);
    }
    diff = vqrdmulhq_n_s32(diff, mult);
    if (right_shift > 0)
    {
        diff = arm_divide_by_power_of_two_mve(diff, right_shift);
    }
    diff = vaddq_n_s32(diff, (int32_t)NN_Q15_MAX);
    diff = vmaxq_s32(diff, vdupq_n_s32((int32_t)NN_Q15_MIN));
    diff = vminq_s32(diff, vdupq_n_s32((int32_t)NN_Q15_MAX));
    return diff;
}

__STATIC_FORCEINLINE int16x8_t arm_softmax_s16_interp_mve(const int32x4_t sat_lo,
                                                          const int32x4_t sat_hi,
                                                          const int16_t *exp_lut)
{
    int16x8_t sat = vdupq_n_s16(0);
    sat = vmovnbq_s32(sat, sat_lo);
    sat = vmovntq_s32(sat, sat_hi);

    const int16x8_t index = vaddq_n_s16(vshrq_n_s16(sat, 7), 256);
    const int16x8_t offset = vandq_s16(sat, vdupq_n_s16(0x7f));
    const uint16x8_t index_u = vreinterpretq_u16_s16(index);

    /* Indices are 0..511 and 1..512. Every lane is in the 513-entry table. */
    const int16x8_t base = vldrhq_gather_shifted_offset_s16(exp_lut, index_u);
    const int16x8_t next = vldrhq_gather_shifted_offset_s16(exp_lut, vaddq_n_u16(index_u, 1));
    const int16x8_t slope = vsubq_s16(next, base);

    const int32x4_t delta_lo = vshrq_n_s32(vaddq_n_s32(vmulq_s32(vmovlbq_s16(slope), vmovlbq_s16(offset)), 64), 7);
    const int32x4_t delta_hi = vshrq_n_s32(vaddq_n_s32(vmulq_s32(vmovltq_s16(slope), vmovltq_s16(offset)), 64), 7);

    int16x8_t delta = vdupq_n_s16(0);
    delta = vmovnbq_s32(delta, delta_lo);
    delta = vmovntq_s32(delta, delta_hi);
    return vaddq_s16(base, delta);
}

static void arm_softmax_s16_rows_mve(const int16_t *input,
                                     const int32_t num_rows,
                                     const int32_t row_size,
                                     const int32_t mult,
                                     const int32_t shift,
                                     const int16_t *exp_lut,
                                     const int16_t *one_by_one_lut,
                                     int16_t *output)
{
    const int32_t left_shift = shift > 0 ? shift : 0;
    const int32_t right_shift = shift < 0 ? -shift : 0;
    const int32_t left_mul = left_shift > 0 ? (int32_t)(1u << (uint32_t)left_shift) : 1;
    const int32_t full = row_size & ~7;

    for (int32_t row_idx = 0; row_idx < num_rows; ++row_idx)
    {
        int16x8_t v_max0 = vldrhq_s16(input);
        int16x8_t v_max1 = v_max0;
        int32_t col = 8;
        if (row_size >= 16)
        {
            v_max1 = vldrhq_s16(input + 8);
            col = 16;
            for (; col + 16 <= row_size; col += 16)
            {
                v_max0 = vmaxq_s16(v_max0, vldrhq_s16(input + col));
                v_max1 = vmaxq_s16(v_max1, vldrhq_s16(input + col + 8));
            }
        }
        for (; col + 8 <= row_size; col += 8)
        {
            v_max0 = vmaxq_s16(v_max0, vldrhq_s16(input + col));
        }
        int16_t max_val = vmaxvq_s16(NN_Q15_MIN, vmaxq_s16(v_max0, v_max1));
        for (; col < row_size; ++col)
        {
            max_val = MAX(max_val, input[col]);
        }

        const int32_t max_s32 = max_val;
        int32_t sum = 0;
        for (col = 0; col < full; col += 8)
        {
            const int16x8_t x = vldrhq_s16(input + col);
            const int32x4_t sat_lo = arm_softmax_s16_scale_mve(
                vsubq_n_s32(vmovlbq_s16(x), max_s32), mult, left_shift, left_mul, right_shift);
            const int32x4_t sat_hi = arm_softmax_s16_scale_mve(
                vsubq_n_s32(vmovltq_s16(x), max_s32), mult, left_shift, left_mul, right_shift);
            const int16x8_t result = arm_softmax_s16_interp_mve(sat_lo, sat_hi, exp_lut);
            vstrhq_s16(output + col, result);
            sum += vaddvq_s32(vmovlbq_s16(result));
            sum += vaddvq_s32(vmovltq_s16(result));
        }
        for (; col < row_size; ++col)
        {
            const int16_t result = arm_softmax_s16_exp((int32_t)input[col] - max_s32, mult, shift, exp_lut);
            output[col] = result;
            sum += result;
        }

        const int32_t headroom = CLZ(sum);
        const int32_t shifted_sum = (((uint32_t)sum << (headroom - 1)) + (1U << 13)) >> 14;
        const int16_t symmetric_shifted_sum = CLAMP(shifted_sum - 98304, NN_Q15_MAX, NN_Q15_MIN);
        const int16_t index = (256 + (symmetric_shifted_sum >> 7));
        const int16_t offset = symmetric_shifted_sum & 0x7f;
        const int16_t base = one_by_one_lut[index];
        const int16_t slope = one_by_one_lut[index + 1] - one_by_one_lut[index];
        const int16_t delta = (slope * offset + 64) >> 7;
        const int16_t one_by_one = (int16_t)(base + delta);

        /* 30 - CLZ(sum) is in [-2, 30]. A negative count uses the scalar shift. */
        const int32_t norm_shift = 30 - headroom;
        if ((uint32_t)norm_shift > 31u)
        {
            for (col = 0; col < row_size; ++col)
            {
                output[col] = arm_softmax_s16_normalize(output[col], one_by_one, headroom);
            }
        }
        else
        {
            const int32x4_t norm_vshift = vdupq_n_s32(-norm_shift);
            for (col = 0; col < full; col += 8)
            {
                const int16x8_t e = vldrhq_s16(output + col);
                int32x4_t lo = vshlq_s32(vmulq_n_s32(vmovlbq_s16(e), one_by_one), norm_vshift);
                int32x4_t hi = vshlq_s32(vmulq_n_s32(vmovltq_s16(e), one_by_one), norm_vshift);
                lo = vshrq_n_s32(vaddq_n_s32(lo, 1), 1);
                hi = vshrq_n_s32(vaddq_n_s32(hi, 1), 1);
                lo = vmaxq_s32(lo, vdupq_n_s32(0));
                hi = vmaxq_s32(hi, vdupq_n_s32(0));
                lo = vminq_s32(lo, vdupq_n_s32((int32_t)NN_Q15_MAX));
                hi = vminq_s32(hi, vdupq_n_s32((int32_t)NN_Q15_MAX));

                int16x8_t y = vdupq_n_s16(0);
                y = vmovnbq_s32(y, lo);
                y = vmovntq_s32(y, hi);
                vstrhq_s16(output + col, y);
            }
            for (; col < row_size; ++col)
            {
                output[col] = arm_softmax_s16_normalize(output[col], one_by_one, headroom);
            }
        }

        input += row_size;
        output += row_size;
    }
}

#endif /* ARM_MATH_MVEI */

arm_cmsis_nn_status arm_softmax_s16(const int16_t *input,
                                    const int32_t num_rows,
                                    const int32_t row_size,
                                    const int32_t mult,
                                    const int32_t shift,
                                    const cmsis_nn_softmax_lut_s16 *softmax_params,
                                    int16_t *output)
{
    if (softmax_params->exp_lut == NULL || softmax_params->one_by_one_lut == NULL)
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }

#if defined(ARM_MATH_MVEI)
    /* Shift outside [-31, 30] stays scalar: that is outside the requantize contract. */
    if (row_size >= ARM_SOFTMAX_S16_MVE_MIN_ROW && shift >= -31 && shift <= 30)
    {
        arm_softmax_s16_rows_mve(
            input, num_rows, row_size, mult, shift, softmax_params->exp_lut, softmax_params->one_by_one_lut, output);
        return ARM_CMSIS_NN_SUCCESS;
    }
#endif
    arm_softmax_s16_rows_scalar(input, num_rows, row_size, mult, shift, softmax_params, output);
    return ARM_CMSIS_NN_SUCCESS;
}

/**
 * @} end of Softmax group
 */
