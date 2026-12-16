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

#include <arm_nnsupportfunctions.h>
#include <stdint.h>
#include <unity.h>

void arm_nn_divide_by_power_of_two_exponent_31(void)
{
    /* exponent == 31 is the documented limit; build the mask without signed overflow. */
    TEST_ASSERT_EQUAL_INT32(0, arm_nn_divide_by_power_of_two(5, 31));
    TEST_ASSERT_EQUAL_INT32(1, arm_nn_divide_by_power_of_two(INT32_MAX, 31));
    TEST_ASSERT_EQUAL_INT32(0, arm_nn_divide_by_power_of_two(-5, 31));
    TEST_ASSERT_EQUAL_INT32(-1, arm_nn_divide_by_power_of_two(INT32_MIN, 31));

    TEST_ASSERT_EQUAL_INT32(3, arm_nn_divide_by_power_of_two(13, 2));
    TEST_ASSERT_EQUAL_INT32(-3, arm_nn_divide_by_power_of_two(-13, 2));
    TEST_ASSERT_EQUAL_INT32(7, arm_nn_divide_by_power_of_two(7, 0));
}
