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

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../test_arm_fully_connected_s8_batch.c"
#include "unity.h"

#ifdef USING_FVP_CORSTONE_300
extern void uart_init(void);
#endif

void setUp(void)
{
#ifdef USING_FVP_CORSTONE_300
    uart_init();
#endif
}

void tearDown(void) {}

void test_fc_s8_batch_tensor(void) { fc_s8_batch_tensor(); }

void test_fc_s8_batch_per_channel(void) { fc_s8_batch_per_channel(); }

void test_fc_s8_batch_filter_offset_falls_back(void) { fc_s8_batch_filter_offset_falls_back(); }

void test_fc_s8_batch_matches_gemm(void) { fc_s8_batch_matches_gemm(); }

void test_fc_s8_batch_null_context(void) { fc_s8_batch_null_context(); }

void test_fc_s8_batch_buffer_size(void) { fc_s8_batch_buffer_size(); }
