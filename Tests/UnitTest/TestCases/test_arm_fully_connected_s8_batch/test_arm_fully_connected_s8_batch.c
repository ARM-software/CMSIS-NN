/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

#include <arm_nnfunctions.h>
#include <arm_nnsupportfunctions.h>
#include <unity.h>

#include <string.h>

/* Public FC uses arm_nn_fc_mat_mult_nt_t_s8, which stays inside the tensors.
 * The direct arm_nn_mat_mult_nt_t_s8 comparison below is the convolution
 * kernel and still reads up to 16 bytes past the last row. These pads keep
 * that read inside the test arrays. */
#define FC_BATCH_PAD 32

static int32_t g_mult[64];
static int32_t g_shift[64];
static int32_t g_bias[64];
static int32_t g_ksum[64];

static void reference(int per_ch,
                      int B,
                      int K,
                      int N,
                      const int8_t *in,
                      const int8_t *w,
                      const int32_t *bias,
                      int in_off,
                      int f_off,
                      int out_off,
                      int amin,
                      int amax,
                      int32_t mult,
                      int32_t shift,
                      int8_t *dst)
{
    for (int b = 0; b < B; b++)
    {
        for (int n = 0; n < N; n++)
        {
            int32_t acc = 0;
            int32_t sum_w = 0;
            int32_t sum_in = 0;
            for (int k = 0; k < K; k++)
            {
                int32_t iv = in[b * K + k];
                int32_t wv = w[n * K + k];
                acc += iv * wv;
                sum_w += wv;
                sum_in += iv;
            }
            if (in_off)
            {
                acc += in_off * (sum_w + f_off * K);
            }
            if (f_off)
            {
                acc += f_off * sum_in;
            }
            if (bias)
            {
                acc += bias[n];
            }
            int32_t m = per_ch ? g_mult[n] : mult;
            int32_t s = per_ch ? g_shift[n] : shift;
            acc = arm_nn_requantize(acc, m, s);
            acc += out_off;
            if (acc < amin)
            {
                acc = amin;
            }
            if (acc > amax)
            {
                acc = amax;
            }
            dst[b * N + n] = (int8_t)acc;
        }
    }
}

static void check_case(int per_ch,
                       int B,
                       int K,
                       int N,
                       int in_off,
                       int f_off,
                       int out_off,
                       int bias_on,
                       int amin,
                       int amax,
                       int32_t mult,
                       int32_t shift,
                       int vary)
{
    int8_t in[8 * 40 + FC_BATCH_PAD];
    int8_t w[64 * 40 + FC_BATCH_PAD];
    int8_t got[8 * 64];
    int8_t exp[8 * 64];
    uint32_t rng = 0xC0FFEEu ^ (uint32_t)(B * 131u + K * 17u + N + (unsigned)in_off + (unsigned)f_off);

    TEST_ASSERT_TRUE(B * K + FC_BATCH_PAD <= (int)sizeof(in));
    TEST_ASSERT_TRUE(N * K + FC_BATCH_PAD <= (int)sizeof(w));
    TEST_ASSERT_TRUE(B * N <= (int)sizeof(got));

    for (int i = 0; i < B * K; i++)
    {
        rng = rng * 1664525u + 1013904223u;
        in[i] = (int8_t)(rng >> 24);
    }
    memset(in + B * K, 0x5A, FC_BATCH_PAD);
    for (int i = 0; i < N * K; i++)
    {
        rng = rng * 1664525u + 1013904223u;
        w[i] = (int8_t)(rng >> 24);
    }
    memset(w + N * K, 0x5A, FC_BATCH_PAD);
    for (int n = 0; n < N; n++)
    {
        g_mult[n] = vary ? mult - (n % 5) * 1000 : mult;
        g_shift[n] = vary ? shift - (n & 1) : shift;
        g_bias[n] = bias_on ? (int32_t)((n * 13) % 201) - 100 : 0;
    }
    const int32_t *bias = bias_on ? g_bias : NULL;
    arm_vector_sum_s8(g_ksum, K, N, w, in_off, f_off, bias);
    cmsis_nn_context ctx = {.buf = g_ksum, .size = N * (int32_t)sizeof(int32_t)};
    cmsis_nn_fc_params fc = {.input_offset = in_off,
                             .filter_offset = f_off,
                             .output_offset = out_off,
                             .activation = {.min = amin, .max = amax}};
    cmsis_nn_dims id = {.n = B, .h = 1, .w = 1, .c = K};
    cmsis_nn_dims fd = {.n = K, .h = 1, .w = 1, .c = N};
    cmsis_nn_dims bd = {.n = 1, .c = N};
    cmsis_nn_dims od = {.n = B, .c = N};
    arm_cmsis_nn_status st;
    if (per_ch)
    {
        cmsis_nn_per_channel_quant_params q = {.multiplier = g_mult, .shift = g_shift};
        st = arm_fully_connected_per_channel_s8(&ctx, &fc, &q, &id, in, &fd, w, &bd, bias, &od, got);
    }
    else
    {
        cmsis_nn_per_tensor_quant_params q = {.multiplier = mult, .shift = shift};
        st = arm_fully_connected_s8(&ctx, &fc, &q, &id, in, &fd, w, &bd, bias, &od, got);
    }
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, st);
    reference(per_ch, B, K, N, in, w, bias, in_off, f_off, out_off, amin, amax, mult, shift, exp);
    TEST_ASSERT_EQUAL_INT8_ARRAY(exp, got, B * N);
    for (int i = 0; i < FC_BATCH_PAD; i++)
    {
        TEST_ASSERT_EQUAL_UINT8(0x5A, (uint8_t)in[B * K + i]);
        TEST_ASSERT_EQUAL_UINT8(0x5A, (uint8_t)w[N * K + i]);
    }
}

void fc_s8_batch_tensor(void)
{
    const int32_t mult = 1374389535;
    const int32_t shift = -7;
    for (int b = 1; b <= 7; b++)
    {
        check_case(0, b, 17, 15, 128, 0, 0, 1, -128, 127, mult, shift, 0);
        check_case(0, b, 8, 7, 0, 0, -12, 0, -128, 127, mult, shift, 0);
    }
    check_case(0, 4, 15, 9, -127, 0, 41, 1, -10, 10, mult, shift, 0);
    check_case(0, 2, 31, 6, 128, 0, 0, 1, -128, 127, 1400000000, 2, 0);
}

void fc_s8_batch_per_channel(void)
{
    const int32_t mult = 1374389535;
    const int32_t shift = -7;
    for (int b = 1; b <= 7; b++)
    {
        check_case(1, b, 17, 15, 128, 0, 0, 1, -128, 127, mult, shift, 0);
        check_case(1, b, 8, 7, 0, 0, -12, 0, -128, 127, mult, shift, 0);
    }
    check_case(1, 4, 15, 9, -127, 0, 41, 1, -10, 10, mult, shift, 0);
    check_case(1, 5, 18, 11, 128, 0, 0, 1, -128, 127, mult, shift, 1);
    check_case(1, 2, 31, 6, 128, 0, 0, 1, -128, 127, 1400000000, 2, 0);
}

void fc_s8_batch_filter_offset_falls_back(void)
{
    const int32_t mult = 1374389535;
    const int32_t shift = -7;
    check_case(0, 3, 16, 8, 128, -11, 0, 1, -128, 127, mult, shift, 0);
    check_case(1, 4, 16, 8, 128, -11, 0, 1, -128, 127, mult, shift, 0);
    check_case(0, 6, 24, 32, 128, -11, 7, 1, -20, 20, mult, shift, 0);
}

void fc_s8_batch_matches_gemm(void)
{
    enum
    {
        B = 5,
        K = 17,
        N = 9
    };
    const int32_t mult = 1374389535;
    const int32_t shift = -7;
    int8_t in[B * K + FC_BATCH_PAD];
    int8_t w[N * K + FC_BATCH_PAD];
    int8_t fc_out[B * N];
    int8_t gemm_out[B * N];
    int32_t mults[N];
    int32_t shifts[N];
    int32_t ksum[N];
    uint32_t rng = 0xA5A5u;

    for (int i = 0; i < B * K; i++)
    {
        rng = rng * 1664525u + 1013904223u;
        in[i] = (int8_t)(rng >> 24);
    }
    memset(in + B * K, 0x5A, FC_BATCH_PAD);
    for (int i = 0; i < N * K; i++)
    {
        rng = rng * 1664525u + 1013904223u;
        w[i] = (int8_t)(rng >> 24);
    }
    memset(w + N * K, 0x5A, FC_BATCH_PAD);
    for (int n = 0; n < N; n++)
    {
        g_bias[n] = n - 3;
        mults[n] = mult;
        shifts[n] = shift;
    }
    arm_vector_sum_s8(ksum, K, N, w, 128, 0, g_bias);
    cmsis_nn_context ctx = {.buf = ksum, .size = N * (int32_t)sizeof(int32_t)};
    cmsis_nn_fc_params fc = {
        .input_offset = 128, .filter_offset = 0, .output_offset = -5, .activation = {.min = -128, .max = 127}};
    cmsis_nn_dims id = {.n = B, .c = K};
    cmsis_nn_dims fd = {.n = K, .c = N};
    cmsis_nn_dims bd = {.n = 1, .c = N};
    cmsis_nn_dims od = {.n = B, .c = N};
    cmsis_nn_per_tensor_quant_params q = {.multiplier = mult, .shift = shift};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_fully_connected_s8(&ctx, &fc, &q, &id, in, &fd, w, &bd, g_bias, &od, fc_out));
    TEST_ASSERT_EQUAL(
        ARM_CMSIS_NN_SUCCESS,
        arm_nn_mat_mult_nt_t_s8(in, w, g_bias, gemm_out, mults, shifts, B, N, K, 128, -5, -128, 127, N, K));
    TEST_ASSERT_EQUAL_INT8_ARRAY(gemm_out, fc_out, B * N);
}

void fc_s8_batch_null_context(void)
{
    int32_t mult = 1374389535;
    int32_t shift = -7;
    int8_t in[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int8_t w[8] = {1, 0, 0, 1, 1, 0, 0, 1};
    int8_t out[2] = {0};
    cmsis_nn_context ctx = {.buf = NULL, .size = 0};
    cmsis_nn_fc_params fc = {
        .input_offset = 0, .filter_offset = 0, .output_offset = 0, .activation = {.min = -128, .max = 127}};
    cmsis_nn_dims id = {.n = 1, .c = 4};
    cmsis_nn_dims fd = {.n = 4, .c = 2};
    cmsis_nn_dims bd = {.n = 1, .c = 2};
    cmsis_nn_dims od = {.n = 1, .c = 2};
    cmsis_nn_per_tensor_quant_params q = {.multiplier = mult, .shift = shift};
    cmsis_nn_per_channel_quant_params qp = {.multiplier = &mult, .shift = &shift};
    arm_cmsis_nn_status st = arm_fully_connected_s8(&ctx, &fc, &q, &id, in, &fd, w, &bd, NULL, &od, out);
    arm_cmsis_nn_status st_ch =
        arm_fully_connected_per_channel_s8(&ctx, &fc, &qp, &id, in, &fd, w, &bd, NULL, &od, out);
#if defined(ARM_MATH_MVEI)
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, st);
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, st_ch);
#else
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, st);
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, st_ch);
#endif
}

void fc_s8_batch_buffer_size(void)
{
    cmsis_nn_dims fd = {.n = 17, .c = 9};
    const int32_t got = arm_fully_connected_s8_get_buffer_size(&fd);
#if defined(ARM_MATH_MVEI)
    TEST_ASSERT_EQUAL_INT32(9 * (int32_t)sizeof(int32_t), got);
#else
    TEST_ASSERT_EQUAL_INT32(0, got);
#endif
    TEST_ASSERT_EQUAL_INT32(9 * (int32_t)sizeof(int32_t), arm_fully_connected_s8_get_buffer_size_mve(&fd));
    TEST_ASSERT_EQUAL_INT32(0, arm_fully_connected_s8_get_buffer_size_dsp(&fd));
}
