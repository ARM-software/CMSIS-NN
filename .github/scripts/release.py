#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

import argparse
import re
import shutil
import stat
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


PDSC_NAME = "ARM.CMSIS-NN.pdsc"
HTML_PATH = PurePosixPath("Documentation/html")
VERSION_PATTERN = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
C_VERSION_ATTRIBUTE = re.compile(rb"(\sCversion\s*=\s*)([\"'])(.*?)\2", re.DOTALL)


def version_parts(version):
    match = VERSION_PATTERN.fullmatch(version)
    if not match:
        raise ValueError(f"Invalid semantic version {version!r}.")
    prerelease = match[4]
    if prerelease and any(
        part.isdigit() and part.startswith("0") and len(part) > 1 for part in prerelease.split(".")
    ):
        raise ValueError(f"Invalid semantic version {version!r}.")
    return tuple(map(int, match.groups()[:3])), prerelease


def stable_parts(version):
    parts, prerelease = version_parts(version)
    if prerelease or "+" in version:
        raise ValueError(f"Expected a stable X.Y.Z version, got {version!r}.")
    return parts


def pdsc_entries(pdsc):
    root = ET.fromstring(pdsc)
    release = root.find("releases/release")
    components = root.findall("components/component[@Cclass='CMSIS'][@Cgroup='NN Lib']")
    if root.tag != "package" or release is None or len(components) != 1:
        raise ValueError("Expected a first PDSC release and one CMSIS NN Lib component.")
    return release, components[0]


def validate_version(pdsc, requested):
    requested_parts = stable_parts(requested)
    release, _ = pdsc_entries(pdsc)
    current, prerelease = version_parts(release.get("version", ""))
    if requested_parts < current or (requested_parts == current and not prerelease):
        raise ValueError(f"Release {requested} must be greater than {release.get('version')}.")
    if "date" in release.attrib:
        raise ValueError("The first PDSC release entry must be undated before preparing a release.")
    major, minor, patch = requested_parts
    return f"{major}.{minor}.{patch + 1}-dev"


def sync_component(pdsc_path, version):
    version_parts(version)
    if "+" in version:
        raise ValueError("Cversion cannot contain build metadata.")
    source = pdsc_path.read_bytes()
    pdsc_entries(source)

    # Edit only the component attribute, preserving the XML formatting and release notes.
    replacements = 0
    for match in re.finditer(rb"""<!--.*?-->|<component(?=\s)(?:[^>'"]|'[^']*'|"[^"]*")*>""", source, re.DOTALL):
        opening_tag = match[0]
        if opening_tag.startswith(b"<!--"):
            continue
        component = ET.fromstring(opening_tag if opening_tag.endswith(b"/>") else opening_tag[:-1] + b"/>")
        if component.get("Cclass") != "CMSIS" or component.get("Cgroup") != "NN Lib":
            continue
        updated_tag, replacements = C_VERSION_ATTRIBUTE.subn(
            lambda attribute: attribute[1] + attribute[2] + version.encode("ascii") + attribute[2],
            opening_tag,
        )
        updated = source[:match.start()] + updated_tag + source[match.end():]
        break
    if replacements != 1 or pdsc_entries(updated)[1].get("Cversion") != version:
        raise ValueError("Could not update the NN Lib Cversion attribute.")
    pdsc_path.write_bytes(updated)


def verify_release(pdsc, version, tag):
    release, component = pdsc_entries(pdsc)
    if release.get("version") != version or component.get("Cversion") != version:
        raise ValueError(f"Expected the first release and NN Lib Cversion to both be {version}.")
    if tag:
        if release.get("tag") != tag or not release.get("date"):
            raise ValueError(f"Expected a dated release entry with tag {tag}.")
    elif "date" in release.attrib or "tag" in release.attrib:
        raise ValueError("Expected an undated, untagged development entry.")
    return release


def verify_pack(pack_path, pdsc_path, destination):
    with ZipFile(pack_path) as pack:
        if pack.namelist().count(PDSC_NAME) != 1 or pack.read(PDSC_NAME) != pdsc_path.read_bytes():
            raise ValueError("The pack PDSC differs from the tagged PDSC.")
        docs_prefix = f"{HTML_PATH}/"
        names = set()
        docs = []
        for member in pack.infolist():
            if not member.filename.startswith(docs_prefix) or member.is_dir():
                continue
            relative = member.filename.removeprefix(docs_prefix)
            target = PurePosixPath(relative)
            if (
                not relative or target.is_absolute() or ".." in target.parts or "\\" in relative
                or ".git" in (part.lower() for part in target.parts)
                or stat.S_ISLNK(member.external_attr >> 16) or target in names
            ):
                raise ValueError(f"Invalid documentation path in pack: {member.filename!r}.")
            names.add(target)
            docs.append((member, target))
        if not {PurePosixPath("index.html"), PurePosixPath("footer.js")} <= names:
            raise ValueError("The pack is missing generated documentation.")
        if destination is not None:
            destination.mkdir()
            for member, target in docs:
                output = destination / target
                output.parent.mkdir(parents=True, exist_ok=True)
                with pack.open(member) as source, output.open("xb") as handle:
                    shutil.copyfileobj(source, handle)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "sync-component", "verify"):
        subparser = commands.add_parser(command)
        subparser.add_argument("pdsc", type=Path)
        subparser.add_argument("version")
        if command == "verify":
            subparser.add_argument("--tag")
            subparser.add_argument("--notes", type=Path)
    archive_parser = commands.add_parser("verify-pack")
    archive_parser.add_argument("pack", type=Path)
    archive_parser.add_argument("pdsc", type=Path)
    archive_parser.add_argument("--docs", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "validate":
            print(validate_version(args.pdsc.read_bytes(), args.version))
        elif args.command == "sync-component":
            sync_component(args.pdsc, args.version)
        elif args.command == "verify":
            release = verify_release(args.pdsc.read_bytes(), args.version, args.tag)
            if args.notes:
                args.notes.write_text(textwrap.dedent("".join(release.itertext())).strip("\n ") + "\n")
        else:
            verify_pack(args.pack, args.pdsc, args.docs)
    except (ValueError, ET.ParseError, OSError, BadZipFile) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
