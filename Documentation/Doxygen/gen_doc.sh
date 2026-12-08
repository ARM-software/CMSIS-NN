#!/usr/bin/env bash
#
# SPDX-FileCopyrightText: Copyright 2022-2024, 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
# This bash script generates CMSIS-NN Documentation:
#
# Pre-requisites:
# - Bash 5 or later (for Windows: install Git for Windows)
# - doxygen 1.9.6
# - xmllint
# - linkchecker (can be skipped with -s)

set -o pipefail

# Set version of gen pack library
# For available versions see https://github.com/Open-CMSIS-Pack/gen-pack/tags.
# Use the tag name without the prefix "v", e.g., 0.7.0
REQUIRED_GEN_PACK_LIB="0.15.0"

DIRNAME=$(dirname "$(readlink -f "$0")")
GENDIR=../html
REQ_DXY_VERSION="1.9.6"
PDSC="${DIRNAME}/../../ARM.CMSIS-NN.pdsc"

RUN_LINKCHECKER=1

function usage() {
  echo "Usage: $(basename "$0") [-h] [-s]"
  echo " -h,--help               Show usage"
  echo " -s,--no-linkcheck       Skip linkcheck"
}

function render_history() {
  local release_count="$1"
  local entry index version date url

  cat src/history.md.in || return 1
  for ((index = 1; index <= release_count; index++)); do
    entry="/package/releases/release[${index}]"
    version=$("${UTILITY_XMLLINT}" --nonet --xpath "string(${entry}/@version)" "${PDSC}") || return 1
    date=$("${UTILITY_XMLLINT}" --nonet --xpath "string(${entry}/@date)" "${PDSC}") || return 1
    url=$("${UTILITY_XMLLINT}" --nonet --xpath "string(${entry}/@url)" "${PDSC}") || return 1
    if [[ -z "${version}" ]]; then
      echo_err "Release entry ${index} in ${PDSC} has no version."
      return 1
    fi

    printf '\n## %s\n\n' "${version}" || return 1
    if [[ -n "${date}" ]]; then
      printf 'Released %s\n\n' "${date}" || return 1
    fi
    if [[ -n "${url}" ]]; then
      printf '[Release page](%s)\n\n' "${url}" || return 1
    fi

    # Strip common XML indentation while preserving paragraph breaks and nested lists.
    "${UTILITY_XMLLINT}" --nonet --xpath "string(${entry})" "${PDSC}" | awk '
      { lines[NR] = $0 }
      /[^[:space:]]/ {
        match($0, /^[[:blank:]]*/)
        if (!first || RLENGTH < indent) indent = RLENGTH
        if (!first) first = NR
        last = NR
      }
      END {
        for (i = first; first && i <= last; i++)
          print substr(lines[i], indent + 1)
      }
    ' || return 1
  done
}

while [[ $# -gt 0 ]]; do
  case $1 in
    '-h'|'--help'|'help')
      usage
      exit 0
    ;;
    '-s'|'--no-linkcheck')
      RUN_LINKCHECKER=0
    ;;
    *)
      echo "Invalid command line argument: $1" >&2
      usage
      exit 1
    ;;
  esac
  shift # past argument
done

# Set GEN_PACK_LIB_PATH to use a specific gen-pack library root
# ... instead of bootstrap based on REQUIRED_GEN_PACK_LIB
if [[ -n "${GEN_PACK_LIB_PATH:-}" && -f "${GEN_PACK_LIB_PATH}/gen-pack" ]]; then
  . "${GEN_PACK_LIB_PATH}/gen-pack" || exit 1
else
  bootstrap=$(curl -fsSL "https://raw.githubusercontent.com/Open-CMSIS-Pack/gen-pack/v${REQUIRED_GEN_PACK_LIB}/bootstrap") || exit 1
  . <(printf '%s\n' "${bootstrap}") || exit 1
fi

find_xmllint
[[ -n "${UTILITY_XMLLINT}" ]] || exit 1
find_doxygen "${REQ_DXY_VERSION}" || exit 1
if [[ ${RUN_LINKCHECKER} != 0 ]]; then
  find_linkchecker
fi

pushd "${DIRNAME}" > /dev/null || exit 1

echo "Generating documentation ..."

release_count=$("${UTILITY_XMLLINT}" --nonet --xpath 'count(/package/releases/release)' "${PDSC}") || exit 1
if [[ ${release_count} == 0 ]]; then
  echo_err "No release entries found in ${PDSC}."
  exit 1
fi

history_file=$(mktemp "${DIRNAME}/src/.history.XXXXXX") || exit 1
trap 'rm -f -- "${history_file}"' EXIT
render_history "${release_count}" > "${history_file}" || exit 1
mv -f "${history_file}" src/history.md || exit 1

projectName=$(grep -E 'PROJECT_NAME[[:space:]]+=' nn.dxy.in | sed -E 's/[^"]*"([^"]+)".*/\1/') || exit 1
projectNumberFull=$("${UTILITY_XMLLINT}" --nonet --xpath 'string(/package/releases/release[1]/@version)' "${PDSC}") || exit 1
projectNumber="${projectNumberFull%%+*}"
datetime=$(date -u +'%a %b %e %Y %H:%M:%S')
year=$(date -u +'%Y')

sed -e "s/{projectNumber}/${projectNumber}/" nn.dxy.in > nn.dxy || exit 1

echo_log "\"${UTILITY_DOXYGEN}\" nn.dxy"
"${UTILITY_DOXYGEN}" nn.dxy || exit $?

mkdir -p "${GENDIR}/search/" || exit 1
cp -f style_template/search.css "${GENDIR}/search/" || exit 1
cp -f style_template/navtree.js style_template/resize.js "${GENDIR}/" || exit 1

sed -e "s/{datetime}/${datetime}/" \
  -e "s/{year}/${year}/" \
  -e "s/{projectName}/${projectName}/" \
  -e "s/{projectNumber}/${projectNumber}/" \
  -e "s/{projectNumberFull}/${projectNumberFull}/" \
  style_template/footer.js.in > "${GENDIR}/footer.js" || exit 1

popd > /dev/null || exit 1

if [[ ${RUN_LINKCHECKER} != 0 ]]; then
  check_links "${DIRNAME}/../html/index.html" "${DIRNAME}"
fi
