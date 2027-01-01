# gemdec2-chess

How good is Google's **`gemini-decision-2`** at chess puzzles?

It is a non-generative System 1 decision model with no text generation or search. It scores every legal move in a single forward pass as neutral `Play <uci>` options across **500 rating-tiered Lichess puzzles** (Beginner `603` to Super Expert `2792`).

**The headline:** it solves **44% of them on the first try** (`66%` Top-3, `86%` Top-10 vs. `5%` random) in **0.28 seconds per puzzle**, for **$0.027 total** and zero output tokens.

---

## Rating Curve

100 puzzles per tier (50 White, 50 Black).

| Tier | Rating | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|---:|
| Beginner | 603–999 | **66%** | 82% | 85% |
| Intermediate | 1020–1495 | **50%** | 64% | 75% |
| Advanced | 1515–1996 | **37%** | 70% | 72% |
| Expert | 2002–2644 | **42%** | 61% | 76% |
| Super Expert | 2600–2792 | **25%** | 55% | 67% |

*(The 37% → 42% wobble between Advanced and Expert is within sampling noise at `n = 100`.)*

---

## What Stands Out

### 1. A surprisingly flat rating curve
Compared to humans, the slope across a 1,700+ point rating gap is remarkably gentle: its median gold rank only moves from `1` (Beginner) to `3` (Super Expert), and it still hits **25% Top-1** (**67% Top-5**) on 2600+ puzzles despite missing a third of Beginner ones. Two caveats apply: this only scores the first move (not the full 3- to 5-ply line), and Super Expert happens to have more narrow positions (`16` puzzles with `≤ 10` legal moves vs. `6` in Beginner).

### 2. It's systematically underconfident
Across every confidence bucket, actual accuracy beats the model's stated probability by **4 to 14 percentage points**. When it puts `≥ 70%` confidence on a move, it's right **93.8% of the time** (`15/16`).

### 3. Crowded boards hit a cliff
It handles normal positions (`26–40` legal moves) cleanly at **47.4%** Top-1 (`15.8×` better than random). Past 40 legal moves (`41–62`), accuracy drops sharply to **29.9%**.

---

## Setup & Reproduce

- **Source:** Lichess Puzzles DB (`2026-12-01` snapshot), filtered to `NbPlays ≥ 1000`, `Popularity ≥ 80`, `RD ≤ 85`, 2–5 ply after the opponent's blunder, no mate-in-1.
- **Prompt:** Neutral FEN state + all legal moves as `Play <uci>` criteria (sorted alphabetically, no SAN/check/mate hints) via `POST https://opencode.ai/inference/go/systemone/v1/systemone`.
- **Files:** `data/` holds the two datasets (`puzzles_v1.jsonl`, `super_expert_v1.jsonl`) and manifests; `results/` holds per-puzzle predictions and summaries; `scripts/` builds and evaluates them.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install chess
export OPENCODE_API_KEY="your-key-here"
python scripts/eval_decisions.py --model gemini-decision-2 --concurrency 4
python scripts/eval_decisions.py --dataset data/super_expert_v1.jsonl --model gemini-decision-2 --concurrency 4
```

*(Seeds to rebuild from the Lichess archive: `build_puzzles.py --seed 3165305525` and `build_super_expert.py --seed 2868015450`.)*
