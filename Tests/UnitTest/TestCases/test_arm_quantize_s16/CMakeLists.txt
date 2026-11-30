#
# SPDX-FileCopyrightText: Copyright 2026 Google LLC
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the License); you may
# not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

add_cmsis_nn_unit_test_executable(test_arm_quantize_s16)

target_sources(test_arm_quantize_s16 PRIVATE
    Unity/unity_test_arm_quantize_s16.c
    Unity/TestRunner/unity_test_arm_quantize_s16_runner.c)

if (CMAKE_C_COMPILER_ID STREQUAL "ARMClang")
    target_compile_options(test_arm_quantize_s16 PRIVATE -ffp-mode=full)
elseif (CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_options(test_arm_quantize_s16 PRIVATE -fno-finite-math-only -fno-unsafe-math-optimizations)
endif()
