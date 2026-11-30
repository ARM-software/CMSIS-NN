#
# Copyright (c) 2019-2021, 2026 Arm Limited.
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

file(GLOB SRC "./*_s8*.c" "./*_s16*.c")
set(SRC_FLT "")
if (ARM_NN_ENABLE_F32)
  list(APPEND SRC_FLT arm_elementwise_add_f32.c
                      arm_elementwise_mul_f32.c
                      arm_minimum_f32.c
                      arm_maximum_f32.c)
endif()
if (ARM_NN_ENABLE_F16)
  list(APPEND SRC_FLT arm_elementwise_add_f16.c
                      arm_elementwise_mul_f16.c
                      arm_minimum_f16.c
                      arm_maximum_f16.c)
endif()
target_sources(cmsis-nn PRIVATE ${SRC} ${SRC_FLT})

# Preserve IEEE-754 special-value and division tie-fallback semantics even when
# CMSIS_OPTIMIZATION_LEVEL defaults to -Ofast.
if (CMAKE_C_COMPILER_ID STREQUAL "ARMClang")
  set_source_files_properties(
    arm_quantize_f32_s8.c
    arm_quantize_f32_s16.c
    TARGET_DIRECTORY cmsis-nn
    PROPERTIES COMPILE_OPTIONS "-ffp-mode=full")
elseif (CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  set_source_files_properties(
    arm_quantize_f32_s8.c
    arm_quantize_f32_s16.c
    TARGET_DIRECTORY cmsis-nn
    PROPERTIES COMPILE_OPTIONS "-fno-finite-math-only;-fno-unsafe-math-optimizations")
endif()
