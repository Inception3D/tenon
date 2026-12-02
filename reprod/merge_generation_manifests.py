#!/usr/bin/env python3
"""Merge disjoint sharded generation manifests into one benchmark manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from generation_common import write_generation_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefer-success",
        action="store_true",
        help=(
            "allow duplicate IDs only when exactly one record succeeded; useful "
            "for merging targeted retry manifests into an earlier failed shard"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = [path.expanduser().resolve() for path in args.input]
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in inputs]
    methods = {str(payload.get("method")) for payload in payloads}
    if len(methods) != 1:
        raise ValueError(f"Shard methods do not match: {sorted(methods)}")

    by_id: dict[tuple[str, str], dict] = {}
    for path, payload in zip(inputs, payloads):
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError(f"Manifest has no records list: {path}")
        for record in records:
            key = (str(record["dataset"]), str(record["uid"]))
            if key in by_id:
                previous = by_id[key]
                previous_succeeded = previous.get("status") == "success"
                current_succeeded = record.get("status") == "success"
                if not args.prefer_success or previous_succeeded == current_succeeded:
                    raise ValueError(
                        f"Duplicate record across shards: {key[0]}/{key[1]}"
                    )
                if current_succeeded:
                    by_id[key] = record
                continue
            by_id[key] = record

    records = [by_id[key] for key in sorted(by_id)]
    settings = dict(payloads[0].get("settings") or {})
    settings.pop("rank", None)
    settings.pop("world_size", None)
    settings["merged_shards"] = [str(path) for path in inputs]
    output = args.output.expanduser().resolve()
    write_generation_manifest(output, methods.pop(), records, settings)
    print(f"Merged {len(records)} records from {len(inputs)} shards into {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
