#!/usr/bin/env python3
"""Build a 100-puzzle Super Expert (2600+) extension tier from Lichess puzzles."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import random
import secrets
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_puzzles import (
    ALLOW_MATE_IN_1,
    DEFAULT_SOURCE_URL,
    MAX_PV_LEN_EXCLUSIVE,
    MAX_RATING_DEVIATION,
    MIN_NB_PLAYS,
    MIN_POPULARITY,
    MIN_PV_LEN,
    PER_TIER_PER_SIDE,
    RESERVOIR_SIZE,
    sha256_file,
    validate_and_build_item,
)

MIN_RATING = 2600
TIER_NAME = "super_expert"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-zst", type=Path, default=root / "data/raw/lichess_db_puzzle.csv.zst")
    parser.add_argument("--exclude-jsonl", type=Path, default=root / "data/puzzles_v1.jsonl")
    parser.add_argument("--out-jsonl", type=Path, default=root / "data/super_expert_v1.jsonl")
    parser.add_argument("--out-manifest", type=Path, default=root / "data/super_expert_v1.manifest.json")
    parser.add_argument("--min-rating", type=int, default=MIN_RATING)
    parser.add_argument("--per-side", type=int, default=PER_TIER_PER_SIDE)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if not args.raw_zst.exists():
        print(f"Missing raw archive: {args.raw_zst}", file=sys.stderr)
        return 1

    excluded_ids: set[str] = set()
    excluded_keys: set[str] = set()
    if args.exclude_jsonl.exists():
        for line in args.exclude_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                excluded_ids.add(obj["id"])
                excluded_keys.add(obj["position_key"])

    seed = args.seed if args.seed is not None else secrets.randbelow(2**32)
    rng = random.Random(seed)
    print(f"Using seed: {seed} (excluding {len(excluded_ids)} existing puzzles)")

    counts: Counter[str] = Counter()
    eligible_by_side: Counter[str] = Counter()
    heaps: dict[str, list[tuple[float, int, dict[str, str]]]] = {"white": [], "black": []}

    proc = subprocess.Popen(
        ["zstd", "-dc", str(args.raw_zst)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1024 * 1024,
    )
    assert proc.stdout is not None
    seq = 0
    try:
        reader = csv.DictReader(proc.stdout)
        for row in reader:
            counts["total_rows"] += 1
            if int(row["Rating"]) < args.min_rating:
                continue
            counts["rating_gte_min"] += 1
            if int(row["NbPlays"]) < MIN_NB_PLAYS:
                continue
            counts["pass_nb_plays"] += 1
            if int(row["Popularity"]) < MIN_POPULARITY:
                continue
            counts["pass_popularity"] += 1
            if int(row["RatingDeviation"]) > MAX_RATING_DEVIATION:
                continue
            counts["pass_rating_deviation"] += 1
            pv_len = len(row["Moves"].split()) - 1
            if pv_len < MIN_PV_LEN or pv_len >= MAX_PV_LEN_EXCLUSIVE:
                continue
            counts["pass_pv_len"] += 1
            if not ALLOW_MATE_IN_1 and "mateIn1" in row["Themes"].split():
                continue
            counts["pass_no_mate_in_1_tag"] += 1
            if row["PuzzleId"] in excluded_ids:
                counts["skipped_excluded_id"] += 1
                continue

            fen_parts = row["FEN"].split(" ")
            if len(fen_parts) < 2 or fen_parts[1] not in ("w", "b"):
                continue
            side = "black" if fen_parts[1] == "w" else "white"
            eligible_by_side[side] += 1

            priority = -rng.random()
            h = heaps[side]
            if len(h) < RESERVOIR_SIZE:
                heapq.heappush(h, (priority, seq, row))
            elif priority > h[0][0]:
                heapq.heapreplace(h, (priority, seq, row))
            seq += 1
    finally:
        proc.stdout.close()
        stderr_out = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd failed with code {rc}: {stderr_out.strip()}")

    selected: list[dict[str, Any]] = []
    seen_ids = set(excluded_ids)
    seen_keys = set(excluded_keys)
    validation_drops: Counter[str] = Counter()

    for side in ("white", "black"):
        candidates = sorted(heaps[side], key=lambda t: (-t[0], t[1]))
        bucket: list[dict[str, Any]] = []
        for _, _, row in candidates:
            if len(bucket) >= args.per_side:
                break
            pid = row["PuzzleId"]
            if pid in seen_ids:
                validation_drops["duplicate_id"] += 1
                continue
            item = validate_and_build_item(row, TIER_NAME, side, ALLOW_MATE_IN_1)
            if item is None:
                validation_drops["failed_chess_validation"] += 1
                continue
            if item["position_key"] in seen_keys:
                validation_drops["duplicate_position_key"] += 1
                continue
            seen_ids.add(pid)
            seen_keys.add(item["position_key"])
            bucket.append(item)
        if len(bucket) < args.per_side:
            raise RuntimeError(
                f"Side {side} only filled {len(bucket)}/{args.per_side} "
                f"(eligible={eligible_by_side[side]})"
            )
        selected.extend(bucket)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    pv_len_dist = dict(sorted(Counter(str(x["pv_len"]) for x in selected).items()))
    top_themes = Counter(th for x in selected for th in x["themes"]).most_common(12)
    ratings = [x["rating"] for x in selected]

    manifest = {
        "dataset_version": "super_expert_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "url": DEFAULT_SOURCE_URL,
            "local_file": str(args.raw_zst),
            "sha256": sha256_file(args.raw_zst),
        },
        "config": {
            "seed": seed,
            "tier_name": TIER_NAME,
            "min_rating": args.min_rating,
            "per_side": args.per_side,
            "total_target": 2 * args.per_side,
            "min_nb_plays": MIN_NB_PLAYS,
            "min_popularity": MIN_POPULARITY,
            "max_rating_deviation": MAX_RATING_DEVIATION,
            "min_pv_len_after_premove": MIN_PV_LEN,
            "max_pv_len_after_premove_exclusive": MAX_PV_LEN_EXCLUSIVE,
            "allow_mate_in_1": ALLOW_MATE_IN_1,
            "excluded_jsonl": str(args.exclude_jsonl),
        },
        "funnel_counts": dict(counts),
        "eligible_by_side": dict(eligible_by_side),
        "validation_drops": dict(validation_drops),
        "output": {
            "jsonl_path": str(args.out_jsonl),
            "jsonl_sha256": sha256_file(args.out_jsonl),
            "item_count": len(selected),
            "side_counts": dict(Counter(x["side_to_move"] for x in selected)),
            "pv_len_distribution": pv_len_dist,
            "rating_summary": {
                "min": min(ratings),
                "max": max(ratings),
                "mean": round(sum(ratings) / len(ratings), 1),
            },
            "top_themes": top_themes,
        },
    }
    args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": seed,
        "funnel_counts": manifest["funnel_counts"],
        "eligible_by_side": manifest["eligible_by_side"],
        "validation_drops": manifest["validation_drops"],
        "output": manifest["output"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
