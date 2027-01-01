#!/usr/bin/env python3
"""Build a reproducible Short Tactics puzzle benchmark dataset from Lichess puzzles."""

from __future__ import annotations

import argparse
import csv
import hashlib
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

import chess

DEFAULT_SOURCE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"

# Locked v1 parameters
RATING_TIERS: list[tuple[str, int | None, int | None]] = [
    ("beginner", None, 999),
    ("intermediate", 1000, 1499),
    ("advanced", 1500, 1999),
    ("expert", 2000, None),
]
PER_TIER_PER_SIDE = 50  # 50 white + 50 black = 100 per tier, 400 total
MIN_NB_PLAYS = 1000
MIN_POPULARITY = 80
MAX_RATING_DEVIATION = 85
MIN_PV_LEN = 2  # ply after opponent's pre-move
MAX_PV_LEN_EXCLUSIVE = 6  # < 6 ply after opponent's pre-move (i.e. 2..5)
ALLOW_MATE_IN_1 = False
RESERVOIR_SIZE = 500  # per (tier, side) bucket to absorb validation/dedup drops


def tier_for_rating(rating: int) -> str | None:
    for name, lo, hi in RATING_TIERS:
        if (lo is None or rating >= lo) and (hi is None or rating <= hi):
            return name
    return None


def position_key(fen: str) -> str:
    return " ".join(fen.split(" ")[:4])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_and_build_item(
    row: dict[str, str],
    tier: str,
    expected_side: str,
    allow_mate_in_1: bool,
) -> dict[str, Any] | None:
    raw_fen = row["FEN"]
    raw_moves = row["Moves"].split()
    if len(raw_moves) < 2:
        return None

    try:
        board = chess.Board(raw_fen)
    except ValueError:
        return None

    # Validate full move sequence (pre-move + PV)
    premove_uci = raw_moves[0]
    pv_uci = raw_moves[1:]
    try:
        premove = chess.Move.from_uci(premove_uci)
    except ValueError:
        return None
    if premove not in board.legal_moves:
        return None
    board.push(premove)

    puzzle_fen = board.fen()
    side_to_move = "white" if board.turn == chess.WHITE else "black"
    if side_to_move != expected_side:
        return None

    # Validate all remaining PV moves
    sim = board.copy(stack=False)
    for m_uci in pv_uci:
        try:
            mv = chess.Move.from_uci(m_uci)
        except ValueError:
            return None
        if mv not in sim.legal_moves:
            return None
        sim.push(mv)

    answer_uci = pv_uci[0]
    answer_move = chess.Move.from_uci(answer_uci)
    answer_san = board.san(answer_move)

    after_answer = board.copy(stack=False)
    after_answer.push(answer_move)
    if not allow_mate_in_1 and after_answer.is_checkmate():
        return None

    themes = sorted(t for t in row.get("Themes", "").split() if t)
    if not allow_mate_in_1 and "mateIn1" in themes:
        return None

    opening_tags = [t for t in row.get("OpeningTags", "").split() if t]

    item: dict[str, Any] = {
        "id": row["PuzzleId"],
        "tier": tier,
        "side_to_move": side_to_move,
        "fen": puzzle_fen,
        "fen_before_premove": raw_fen,
        "premove_uci": premove_uci,
        "answer_uci": answer_uci,
        "answer_san": answer_san,
        "pv_uci": pv_uci,
        "pv_len": len(pv_uci),
        "position_key": position_key(puzzle_fen),
        "rating": int(row["Rating"]),
        "rating_deviation": int(row["RatingDeviation"]),
        "popularity": int(row["Popularity"]),
        "nb_plays": int(row["NbPlays"]),
        "themes": themes,
        "game_url": row.get("GameUrl", ""),
        "opening_tags": opening_tags,
    }
    if "DailyDate" in row and row["DailyDate"]:
        item["daily_date"] = row["DailyDate"]
    return item


def build_dataset(
    raw_zst: Path,
    out_jsonl: Path,
    out_manifest: Path,
    seed: int,
    per_tier_per_side: int,
    min_nb_plays: int,
    min_popularity: int,
    max_rating_deviation: int,
    min_pv_len: int,
    max_pv_len_exclusive: int,
    allow_mate_in_1: bool,
    reservoir_size: int,
    source_url: str,
) -> dict[str, Any]:
    rng = random.Random(seed)
    counts: Counter[str] = Counter()
    eligible_by_bucket: Counter[str] = Counter()
    heaps: dict[tuple[str, str], list[tuple[float, int, dict[str, str]]]] = {
        (name, side): []
        for name, _, _ in RATING_TIERS
        for side in ("white", "black")
    }

    proc = subprocess.Popen(
        ["zstd", "-dc", str(raw_zst)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1024 * 1024,
    )
    assert proc.stdout is not None

    csv_columns: list[str] = []
    seq = 0
    try:
        reader = csv.DictReader(proc.stdout)
        csv_columns = list(reader.fieldnames or [])
        for row in reader:
            counts["total_rows"] += 1

            nb_plays = int(row["NbPlays"])
            if nb_plays < min_nb_plays:
                continue
            counts["pass_nb_plays"] += 1

            popularity = int(row["Popularity"])
            if popularity < min_popularity:
                continue
            counts["pass_popularity"] += 1

            rd = int(row["RatingDeviation"])
            if rd > max_rating_deviation:
                continue
            counts["pass_rating_deviation"] += 1

            moves = row["Moves"].split()
            pv_len = len(moves) - 1  # subtract opponent's setup pre-move
            if pv_len < min_pv_len or pv_len >= max_pv_len_exclusive:
                continue
            counts["pass_pv_len"] += 1

            if not allow_mate_in_1 and "mateIn1" in row["Themes"].split():
                continue
            counts["pass_no_mate_in_1_tag"] += 1

            rating = int(row["Rating"])
            tier = tier_for_rating(rating)
            if tier is None:
                continue

            # Raw FEN turn is before opponent's pre-move, so puzzle turn is flipped.
            fen_parts = row["FEN"].split(" ")
            if len(fen_parts) < 2 or fen_parts[1] not in ("w", "b"):
                continue
            side = "black" if fen_parts[1] == "w" else "white"

            bucket_key = f"{tier}:{side}"
            eligible_by_bucket[bucket_key] += 1

            # Bottom-K by uniform random key: mathematically identical to full shuffle.
            priority = -rng.random()  # negate so heapq (min-heap) pops largest random key
            h = heaps[(tier, side)]
            if len(h) < reservoir_size:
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

    # Validate candidates in ascending true random-key order (descending negated priority).
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_pos_keys: set[str] = set()
    validation_drops: Counter[str] = Counter()

    for tier_name, _, _ in RATING_TIERS:
        for side in ("white", "black"):
            candidates = sorted(heaps[(tier_name, side)], key=lambda t: (-t[0], t[1]))
            bucket_items: list[dict[str, Any]] = []
            for _, _, row in candidates:
                if len(bucket_items) >= per_tier_per_side:
                    break
                pid = row["PuzzleId"]
                if pid in seen_ids:
                    validation_drops["duplicate_id"] += 1
                    continue
                item = validate_and_build_item(row, tier_name, side, allow_mate_in_1)
                if item is None:
                    validation_drops["failed_chess_validation"] += 1
                    continue
                if item["position_key"] in seen_pos_keys:
                    validation_drops["duplicate_position_key"] += 1
                    continue
                seen_ids.add(pid)
                seen_pos_keys.add(item["position_key"])
                bucket_items.append(item)

            if len(bucket_items) < per_tier_per_side:
                raise RuntimeError(
                    f"Bucket {tier_name}:{side} only filled {len(bucket_items)}/{per_tier_per_side} "
                    f"(eligible={eligible_by_bucket[f'{tier_name}:{side}']}, reservoir={reservoir_size})"
                )
            selected.extend(bucket_items)

    # Final global integrity assertions
    assert len(selected) == len(RATING_TIERS) * 2 * per_tier_per_side
    assert len({x["id"] for x in selected}) == len(selected)
    assert len({x["position_key"] for x in selected}) == len(selected)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Summary stats
    tier_side_counts = Counter(f"{x['tier']}:{x['side_to_move']}" for x in selected)
    pv_len_dist = dict(sorted(Counter(str(x["pv_len"]) for x in selected).items()))
    pv_len_by_tier = {
        t: dict(sorted(Counter(str(x["pv_len"]) for x in selected if x["tier"] == t).items()))
        for t, _, _ in RATING_TIERS
    }
    top_themes = Counter(th for x in selected for th in x["themes"]).most_common(15)
    top_themes_by_tier = {
        t: Counter(th for x in selected if x["tier"] == t for th in x["themes"]).most_common(8)
        for t, _, _ in RATING_TIERS
    }

    headers_path = raw_zst.with_suffix(raw_zst.suffix + ".headers")
    http_headers = headers_path.read_text(encoding="utf-8", errors="replace").strip() if headers_path.exists() else None

    manifest: dict[str, Any] = {
        "dataset_version": "puzzles_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "url": source_url,
            "local_file": str(raw_zst),
            "size_bytes": raw_zst.stat().st_size,
            "sha256": sha256_file(raw_zst),
            "csv_columns": csv_columns,
            "http_headers": http_headers,
        },
        "config": {
            "seed": seed,
            "rating_tiers": [
                {"name": name, "min_rating": lo, "max_rating": hi}
                for name, lo, hi in RATING_TIERS
            ],
            "per_tier_per_side": per_tier_per_side,
            "total_target": len(RATING_TIERS) * 2 * per_tier_per_side,
            "min_nb_plays": min_nb_plays,
            "min_popularity": min_popularity,
            "max_rating_deviation": max_rating_deviation,
            "min_pv_len_after_premove": min_pv_len,
            "max_pv_len_after_premove_exclusive": max_pv_len_exclusive,
            "allow_mate_in_1": allow_mate_in_1,
            "reservoir_size_per_bucket": reservoir_size,
        },
        "funnel_counts": dict(counts),
        "eligible_by_bucket": dict(sorted(eligible_by_bucket.items())),
        "validation_drops": dict(validation_drops),
        "output": {
            "jsonl_path": str(out_jsonl),
            "jsonl_sha256": sha256_file(out_jsonl),
            "item_count": len(selected),
            "tier_side_counts": dict(sorted(tier_side_counts.items())),
            "pv_len_distribution": pv_len_dist,
            "pv_len_by_tier": pv_len_by_tier,
            "top_themes_overall": top_themes,
            "top_themes_by_tier": top_themes_by_tier,
            "rating_summary_by_tier": {
                t: {
                    "min": min(x["rating"] for x in selected if x["tier"] == t),
                    "max": max(x["rating"] for x in selected if x["tier"] == t),
                    "mean": round(
                        sum(x["rating"] for x in selected if x["tier"] == t)
                        / sum(1 for x in selected if x["tier"] == t),
                        1,
                    ),
                }
                for t, _, _ in RATING_TIERS
            },
        },
    }

    with out_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return manifest


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-zst", type=Path, default=root / "data/raw/lichess_db_puzzle.csv.zst")
    parser.add_argument("--out-jsonl", type=Path, default=root / "data/puzzles_v1.jsonl")
    parser.add_argument("--out-manifest", type=Path, default=root / "data/puzzles_v1.manifest.json")
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL)
    parser.add_argument("--seed", type=int, default=None, help="Random seed (generated and saved if omitted)")
    parser.add_argument("--per-tier-per-side", type=int, default=PER_TIER_PER_SIDE)
    parser.add_argument("--min-nb-plays", type=int, default=MIN_NB_PLAYS)
    parser.add_argument("--min-popularity", type=int, default=MIN_POPULARITY)
    parser.add_argument("--max-rating-deviation", type=int, default=MAX_RATING_DEVIATION)
    parser.add_argument("--min-pv-len", type=int, default=MIN_PV_LEN)
    parser.add_argument("--max-pv-len-exclusive", type=int, default=MAX_PV_LEN_EXCLUSIVE)
    parser.add_argument("--allow-mate-in-1", action="store_true", default=ALLOW_MATE_IN_1)
    parser.add_argument("--reservoir-size", type=int, default=RESERVOIR_SIZE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.raw_zst.exists():
        print(f"Missing raw archive: {args.raw_zst}", file=sys.stderr)
        return 1

    seed = args.seed if args.seed is not None else secrets.randbelow(2**32)
    print(f"Using seed: {seed}")

    manifest = build_dataset(
        raw_zst=args.raw_zst,
        out_jsonl=args.out_jsonl,
        out_manifest=args.out_manifest,
        seed=seed,
        per_tier_per_side=args.per_tier_per_side,
        min_nb_plays=args.min_nb_plays,
        min_popularity=args.min_popularity,
        max_rating_deviation=args.max_rating_deviation,
        min_pv_len=args.min_pv_len,
        max_pv_len_exclusive=args.max_pv_len_exclusive,
        allow_mate_in_1=args.allow_mate_in_1,
        reservoir_size=args.reservoir_size,
        source_url=args.source_url,
    )
    print(json.dumps({
        "seed": manifest["config"]["seed"],
        "funnel_counts": manifest["funnel_counts"],
        "eligible_by_bucket": manifest["eligible_by_bucket"],
        "validation_drops": manifest["validation_drops"],
        "output": manifest["output"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
