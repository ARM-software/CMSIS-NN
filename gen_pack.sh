#!/usr/bin/env bash
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
# Version: 3.1
# Date: 2026-12-08
# This bash script generates a CMSIS-NN Software Pack.
#
# Pre-requisites:
# - Bash 5 or later (for Windows: install Git for Windows)
# - xmllint

set -o pipefail

# Set version of gen pack library
# For available versions see https://github.com/Open-CMSIS-Pack/gen-pack/tags.
# Use the tag name without the prefix "v", e.g., 0.7.0
REQUIRED_GEN_PACK_LIB="0.15.0"

# Use the v prefix when the release modes create tags.
DEFAULT_ARGS=(-c "v")

# Pack warehouse directory - destination
# Default: ./output
#
# PACK_OUTPUT=./output

# Temporary pack build directory,
# Default: ./build
#
# PACK_BUILD=./build

# Specify directory names to be added to pack base directory
# An empty list defaults to all folders next to this script.
# Default: empty (all folders)
#
PACK_DIRS="
  Documentation
  Include
  Source
"

# Specify file names to be added to pack base directory
# Default: empty
#
PACK_BASE_FILES="
  LICENSE
  README.md
"

# Specify file names to be deleted from pack build directory
# Default: empty
#
PACK_DELETE_FILES="
  Documentation/Doxygen
"

# Specify patches to be applied
# Default: empty
#
# PACK_PATCH_FILES=""

# Specify addition argument to packchk
# Default: empty
#
# PACKCHK_ARGS=()

# Specify additional dependencies for packchk
# Default: empty
#
PACKCHK_DEPS="
  ARM.CMSIS.pdsc
"

# Keep the release history from the source PDSC.
PACK_CHANGELOG_MODE="pdsc"

# custom pre-processing steps
#
# usage: preprocess <build>
#   <build>  The build folder
#
function preprocess() {
  ./Documentation/Doxygen/gen_doc.sh || exit $?
}

# custom post-processing steps
#
# usage: postprocess <build>
#   <build>  The build folder
#
function postprocess() {
  local pdsc="$1/ARM.CMSIS-NN.pdsc"
  local release_version component_version

  release_version=$("${UTILITY_XMLLINT}" --nonet --xpath 'string(/package/releases/release[1]/@version)' "${pdsc}") || exit 1
  component_version=$("${UTILITY_XMLLINT}" --nonet --xpath \
    "string(/package/components/component[@Cclass='CMSIS' and @Cgroup='NN Lib']/@Cversion)" "${pdsc}") || exit 1

  # Cversion accepts prerelease suffixes but cannot include build metadata.
  if [[ -z "${release_version}" || "${component_version}" != "${release_version%%+*}" ]]; then
    echo_err "NN Lib Cversion '${component_version}' must match release '${release_version}' without build metadata."
    exit 1
  fi
}

############ DO NOT EDIT BELOW ###########

# Set GEN_PACK_LIB_PATH to use a specific gen-pack library root
# ... instead of bootstrap based on REQUIRED_GEN_PACK_LIB
if [[ -n "${GEN_PACK_LIB_PATH:-}" && -f "${GEN_PACK_LIB_PATH}/gen-pack" ]]; then
  . "${GEN_PACK_LIB_PATH}/gen-pack" || exit 1
else
  bootstrap=$(curl -fsSL "https://raw.githubusercontent.com/Open-CMSIS-Pack/gen-pack/v${REQUIRED_GEN_PACK_LIB}/bootstrap") || exit 1
  . <(printf '%s\n' "${bootstrap}") || exit 1
fi

gen_pack "${DEFAULT_ARGS[@]}" "$@"
