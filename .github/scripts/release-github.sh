#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

# Print the verified GitHub account for the person who started this attempt.
release_caller() {
  local actor current_actor account
  current_actor="${GITHUB_TRIGGERING_ACTOR:-${GITHUB_ACTOR}}"
  for actor in "${GITHUB_ACTOR}" "${current_actor}"; do
    account=$(gh api "repos/${GITHUB_REPOSITORY}/collaborators/${actor}/permission") || return
    if ! jq -e '.permission == "admin" and .user.type == "User"' <<< "$account" >/dev/null; then
      echo "Release runs require repository admin permissions. Permission denied for ${actor}." >&2
      return 1
    fi
  done
  jq -er '.user | [.login, .id] | @tsv' <<< "$account"
}

# Include drafts, which the releases-by-tag REST endpoint does not list.
find_release() {
  gh api --paginate --slurp "repos/${GITHUB_REPOSITORY}/releases?per_page=100" |
    jq -c --arg tag "$1" 'first(.[][] | select(.tag_name == $tag)) // null'
}

# Return the commit referenced by an annotated tag on GitHub.
release_tag_commit() {
  local ref
  ref=$(gh api "repos/${GITHUB_REPOSITORY}/git/ref/tags/$1" --jq '.object | select(.type == "tag") | .sha') || return
  [[ -n "$ref" ]] || return 1
  gh api "repos/${GITHUB_REPOSITORY}/git/tags/${ref}" --jq '.object | select(.type == "commit") | .sha'
}
