#!/usr/bin/env python3
"""Evaluate System One decision models on Short Tactics puzzles with all legal moves as choices."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chess

DEFAULT_ENDPOINT = "https://opencode.ai/inference/go/systemone/v1/systemone"

STATE_FEN_ONLY = "You are given a chess position in FEN: {fen}."
STATE_FEN_AND_PIECES = "You are given a chess position in FEN: {fen}.\nPiece arrangement: {piece_list}"
INSTRUCTIONS = "Choose the single best legal move in UCI notation for the side to play."

PIECE_ORDER = [
    (chess.WHITE, chess.KING, "White King"),
    (chess.WHITE, chess.QUEEN, "White Queen"),
    (chess.WHITE, chess.ROOK, "White Rook"),
    (chess.WHITE, chess.BISHOP, "White Bishop"),
    (chess.WHITE, chess.KNIGHT, "White Knight"),
    (chess.WHITE, chess.PAWN, "White Pawn"),
    (chess.BLACK, chess.KING, "Black King"),
    (chess.BLACK, chess.QUEEN, "Black Queen"),
    (chess.BLACK, chess.ROOK, "Black Rook"),
    (chess.BLACK, chess.BISHOP, "Black Bishop"),
    (chess.BLACK, chess.KNIGHT, "Black Knight"),
    (chess.BLACK, chess.PAWN, "Black Pawn"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def format_piece_list(fen: str) -> str:
    board = chess.Board(fen)
    parts: list[str] = []
    for color, ptype, label in PIECE_ORDER:
        squares = sorted(chess.square_name(sq) for sq in board.pieces(ptype, color))
        if squares:
            parts.append(f"{label}: {squares}")
    return ", ".join(parts)


def read_api_key(key_file: Path | None, api_key_env: str) -> str:
    if key_file is not None:
        key = key_file.read_text(encoding="utf-8").strip()
        if not key:
            raise ValueError(f"Secret file is empty: {key_file}")
        return key
    key = os.environ.get(api_key_env, "").strip()
    if not key:
        raise ValueError(f"Set --key-file or environment variable {api_key_env}")
    return key


def call_systemone(
    endpoint: str,
    api_key: str,
    model: str,
    state: str,
    instructions: str,
    legal_moves_uci: list[str],
    timeout_s: int,
) -> dict[str, Any]:
    criteria = {uci: f"Play {uci}" for uci in legal_moves_uci}
    payload = {
        "model": model,
        "state": state,
        "questions": {
            "best_move": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "llm-bench-chess/0.1",
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"HTTP {e.code}: {body}") from e
    elapsed_s = time.monotonic() - t0
    data = json.loads(raw)
    return {"status": status, "elapsed_s": round(elapsed_s, 3), "data": data}


def score_choice(
    answer_uci: str,
    legal_moves_uci: list[str],
    ans_obj: dict[str, Any],
) -> dict[str, Any]:
    chosen = ans_obj.get("choice")
    probs = ans_obj.get("probabilities") or {}
    if isinstance(chosen, str):
        chosen_norm = chosen.strip().lower()
    else:
        chosen_norm = None

    # Sort legal moves by probability descending (ties broken deterministically by UCI).
    ranked = sorted(legal_moves_uci, key=lambda u: (-float(probs.get(u, 0.0)), u))
    gold_rank = ranked.index(answer_uci) + 1 if answer_uci in ranked else None
    p_gold = float(probs.get(answer_uci, 0.0)) if probs else None

    if probs:
        log_loss = round(-math.log(max(p_gold or 0.0, 1e-12)), 6)
        brier = round(
            sum((float(probs.get(u, 0.0)) - (1.0 if u == answer_uci else 0.0)) ** 2 for u in legal_moves_uci),
            6,
        )
    else:
        log_loss = None
        brier = None

    if chosen_norm is None or chosen_norm not in legal_moves_uci:
        outcome = "invalid_choice"
        correct = False
    elif chosen_norm == answer_uci:
        outcome = "correct"
        correct = True
    else:
        outcome = "wrong_legal"
        correct = False

    return {
        "outcome": outcome,
        "correct": correct,
        "chosen_uci": chosen_norm,
        "top3_correct": (gold_rank is not None and gold_rank <= 3) if probs else None,
        "top5_correct": (gold_rank is not None and gold_rank <= 5) if probs else None,
        "gold_rank": gold_rank,
        "gold_prob": round(p_gold, 6) if p_gold is not None else None,
        "chosen_prob": round(float(probs.get(chosen_norm, 0.0)), 6) if (probs and chosen_norm) else None,
        "confidence": ans_obj.get("confidence"),
        "log_loss": log_loss,
        "brier": brier,
        "top5_moves": [[u, round(float(probs.get(u, 0.0)), 6)] for u in ranked[:5]] if probs else None,
    }


def num_stats(vals: list[float | int]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "total": 0, "mean": 0, "median": 0, "p95": 0}
    sv = sorted(vals)
    p95_idx = min(len(sv) - 1, int(0.95 * len(sv)))
    return {
        "count": len(vals),
        "total": round(sum(vals), 4),
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "p95": round(sv[p95_idx], 4),
    }


def summarize(records: list[dict[str, Any]], config: dict[str, Any], wall_s: float) -> dict[str, Any]:
    completed = [r for r in records if r["outcome"] != "error"]
    n = len(records)
    m = len(completed)
    outcomes = dict(Counter(r["outcome"] for r in records))

    def bucket(xs: list[dict[str, Any]]) -> dict[str, Any]:
        c_xs = [x for x in xs if x["outcome"] != "error"]
        ok = sum(1 for x in c_xs if x["correct"])
        t3 = [x["top3_correct"] for x in c_xs if x.get("top3_correct") is not None]
        t5 = [x["top5_correct"] for x in c_xs if x.get("top5_correct") is not None]
        ranks = [x["gold_rank"] for x in c_xs if x.get("gold_rank") is not None]
        pg = [x["gold_prob"] for x in c_xs if x.get("gold_prob") is not None]
        rand_acc = statistics.mean(1.0 / x["num_legal_moves"] for x in c_xs) if c_xs else None
        return {
            "count": len(xs),
            "completed": len(c_xs),
            "correct": ok,
            "accuracy": round(ok / len(c_xs), 4) if c_xs else None,
            "random_baseline": round(rand_acc, 4) if rand_acc is not None else None,
            "top3_accuracy": round(sum(t3) / len(t3), 4) if t3 else None,
            "top5_accuracy": round(sum(t5) / len(t5), 4) if t5 else None,
            "mean_gold_rank": round(statistics.mean(ranks), 2) if ranks else None,
            "mean_gold_prob": round(statistics.mean(pg), 4) if pg else None,
            "outcomes": dict(Counter(x["outcome"] for x in xs)),
        }

    by_tier = {
        t: bucket([r for r in records if r["tier"] == t])
        for t in ("beginner", "intermediate", "advanced", "expert")
        if any(r["tier"] == t for r in records)
    }
    by_side = {
        s: bucket([r for r in records if r["side_to_move"] == s])
        for s in ("white", "black")
        if any(r["side_to_move"] == s for r in records)
    }
    by_pv_len = {
        str(k): bucket([r for r in records if r["pv_len"] == k])
        for k in sorted({r["pv_len"] for r in records})
    }
    theme_counts = Counter(th for r in records for th in r.get("themes", []))
    by_theme = {
        th: bucket([r for r in records if th in r.get("themes", [])])
        for th, cnt in theme_counts.most_common(15)
        if cnt >= 5
    }

    in_tokens = [int((r.get("usage") or {}).get("input_tokens") or 0) for r in completed]
    out_tokens = [int((r.get("usage") or {}).get("output_tokens") or 0) for r in completed]
    latencies = [r["elapsed_s"] for r in completed if r.get("elapsed_s") is not None]
    log_losses = [r["log_loss"] for r in completed if r.get("log_loss") is not None]
    briers = [r["brier"] for r in completed if r.get("brier") is not None]
    legal_counts = [r["num_legal_moves"] for r in completed]

    # List price lookup note saved in config if provided
    price_in = config.get("price_input_per_m")
    est_cost = round(sum(in_tokens) / 1e6 * price_in, 6) if price_in is not None else None

    return {
        "config": config,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_s": round(wall_s, 2),
        "n": n,
        "completed": m,
        "outcomes": outcomes,
        "overall": bucket(records),
        "by_tier": by_tier,
        "by_side": by_side,
        "by_pv_len": by_pv_len,
        "by_theme": by_theme,
        "num_legal_moves": num_stats(legal_counts),
        "log_loss": num_stats(log_losses),
        "brier": num_stats(briers),
        "latency_s": num_stats(latencies),
        "tokens": {
            "input": num_stats(in_tokens),
            "output": num_stats(out_tokens),
        },
        "estimated_cost_usd": est_cost,
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=root / "data/puzzles_v1.jsonl")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p.add_argument("--model", default="gemini-decision-2")
    p.add_argument("--tier", choices=("beginner", "intermediate", "advanced", "expert"), default=None)
    p.add_argument("--representation", choices=("fen", "fen+pieces"), default="fen")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--price-input-per-m", type=float, default=0.10)
    p.add_argument("--run-id", default=None)
    p.add_argument("--out-dir", type=Path, default=root / "results")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--key-file", type=Path, default=None)
    p.add_argument("--api-key-env", default="OPENCODE_API_KEY")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    api_key = read_api_key(args.key_file, args.api_key_env)

    items = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.tier is not None:
        items = [it for it in items if it["tier"] == args.tier]
    if args.limit is not None:
        items = items[: args.limit]

    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    scope = args.tier or "all"
    run_id = args.run_id or f"{safe_model}__{args.representation}__{scope}{len(items)}"
    run_dir = args.out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.jsonl"
    summary_path = run_dir / "summary.json"

    completed: dict[str, dict[str, Any]] = {}
    if args.resume and pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("outcome") != "error":
                completed[rec["id"]] = rec
        print(f"Resuming {run_id}: {len(completed)} already done")

    todo = [it for it in items if it["id"] not in completed]
    print(f"Run {run_id}: {len(todo)} to evaluate / {len(items)} total (model={args.model}, concurrency={args.concurrency})")

    state_tpl = STATE_FEN_ONLY if args.representation == "fen" else STATE_FEN_AND_PIECES
    config = {
        "run_id": run_id,
        "dataset": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "endpoint": args.endpoint,
        "model": args.model,
        "tier_filter": args.tier,
        "limit": args.limit,
        "representation": args.representation,
        "state_template_sha256": hashlib.sha256(state_tpl.encode("utf-8")).hexdigest(),
        "instructions": INSTRUCTIONS,
        "criteria_format": "Play <uci> (all python-chess legal moves, sorted alphabetically, zero SAN/check hints)",
        "price_input_per_m": args.price_input_per_m,
        "concurrency": args.concurrency,
        "timeout_s": args.timeout,
    }

    lock = threading.Lock()
    done_count = len(completed)
    ok_count = sum(1 for r in completed.values() if r.get("correct"))
    t_start = time.monotonic()

    def run_one(item: dict[str, Any]) -> dict[str, Any]:
        board = chess.Board(item["fen"])
        legal_moves = sorted(m.uci() for m in board.legal_moves)
        assert item["answer_uci"] in legal_moves, f"Gold move not legal for {item['id']}"
        assert len(legal_moves) <= 255, f"Too many legal moves ({len(legal_moves)}) for {item['id']}"

        state = (
            STATE_FEN_ONLY.format(fen=item["fen"])
            if args.representation == "fen"
            else STATE_FEN_AND_PIECES.format(fen=item["fen"], piece_list=format_piece_list(item["fen"]))
        )

        last_err: str | None = None
        for attempt in range(args.retries + 1):
            try:
                resp = call_systemone(
                    endpoint=args.endpoint,
                    api_key=api_key,
                    model=args.model,
                    state=state,
                    instructions=INSTRUCTIONS,
                    legal_moves_uci=legal_moves,
                    timeout_s=args.timeout,
                )
                data = resp["data"]
                answers = data.get("answers") or {}
                ans_obj = answers.get("best_move")
                if not isinstance(ans_obj, dict):
                    raise RuntimeError(f"Unexpected response shape (keys={list(data.keys())}): {json.dumps(data)[:400]}")
                scored = score_choice(item["answer_uci"], legal_moves, ans_obj)
                return {
                    "id": item["id"],
                    "tier": item["tier"],
                    "side_to_move": item["side_to_move"],
                    "rating": item["rating"],
                    "pv_len": item["pv_len"],
                    "themes": item["themes"],
                    "fen": item["fen"],
                    "gold_uci": item["answer_uci"],
                    "gold_san": item["answer_san"],
                    "num_legal_moves": len(legal_moves),
                    "legal_moves_uci": legal_moves,
                    **scored,
                    "probabilities": ans_obj.get("probabilities"),
                    "usage": data.get("usage"),
                    "response_model": data.get("model"),
                    "opencode_meta": data.get("opencode"),
                    "elapsed_s": resp["elapsed_s"],
                    "attempt": attempt + 1,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < args.retries:
                    time.sleep(min(2 ** attempt, 8))

        return {
            "id": item["id"],
            "tier": item["tier"],
            "side_to_move": item["side_to_move"],
            "rating": item["rating"],
            "pv_len": item["pv_len"],
            "themes": item["themes"],
            "fen": item["fen"],
            "gold_uci": item["answer_uci"],
            "gold_san": item["answer_san"],
            "num_legal_moves": len(legal_moves),
            "outcome": "error",
            "correct": False,
            "error": last_err,
        }

    mode = "a" if args.resume and pred_path.exists() else "w"
    with pred_path.open(mode, encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = {ex.submit(run_one, it): it for it in todo}
            for fut in concurrent.futures.as_completed(futures):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed[rec["id"]] = rec
                    done_count += 1
                    if rec.get("correct"):
                        ok_count += 1
                    if done_count == 1 or done_count % 10 == 0 or done_count == len(items):
                        pct = 100.0 * ok_count / done_count if done_count else 0.0
                        print(
                            f"[{done_count}/{len(items)}] acc={pct:.1f}% ({ok_count}/{done_count}) "
                            f"last={rec['id']} -> {rec['outcome']} choice={rec.get('chosen_uci')} "
                            f"gold={rec['gold_uci']} rank={rec.get('gold_rank')}/{rec['num_legal_moves']} ({rec.get('elapsed_s')}s)",
                            flush=True,
                        )

    wall_s = time.monotonic() - t_start
    ordered = [completed[it["id"]] for it in items if it["id"] in completed]
    summary = summarize(ordered, config, wall_s)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps({
        "run_id": run_id,
        "overall": summary["overall"],
        "by_side": summary["by_side"],
        "by_pv_len": summary["by_pv_len"],
        "log_loss_mean": summary["log_loss"]["mean"],
        "brier_mean": summary["brier"]["mean"],
        "latency_s": summary["latency_s"],
        "tokens": summary["tokens"],
        "estimated_cost_usd": summary["estimated_cost_usd"],
        "wall_time_s": summary["wall_time_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
