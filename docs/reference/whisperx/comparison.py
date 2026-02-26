import json
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
GOLD_FILE    = r"C:\Users\nathanjruhmann\diarscription\docs\whisperx-reference\sample-b\goldreference.json"
OUTPUT_FILES = [
    r"C:\Users\nathanjruhmann\diarscription\docs\whisperx-reference\sample-b\Normal-Normal.json",
    r"C:\Users\nathanjruhmann\diarscription\docs\whisperx-reference\sample-b\Normal-Parameters.json",
    r"C:\Users\nathanjruhmann\diarscription\docs\whisperx-reference\sample-b\Normalized-Normal.json",
    r"C:\Users\nathanjruhmann\diarscription\docs\whisperx-reference\sample-b\Normalized-Parameters.json",
]
TIME_TOLERANCE = 0.5  # seconds
# ─────────────────────────────────────────────────────────────────────────────


def load_tokens(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def detect_offset(gold: list[dict], candidate: list[dict]) -> float:
    """
    Compare the overall time range of gold vs candidate to determine offset.
    If their ranges overlap significantly, assume no offset needed.
    """
    gold_valid = [g for g in gold if g.get("token") is not None]
    cand_valid = [c for c in candidate if c.get("token") is not None]

    gold_start = gold_valid[0]["start"]
    cand_start = cand_valid[0]["start"]

    # If the ranges are close, no offset needed
    overlap_threshold = 30.0  # seconds
    if abs(gold_start - cand_start) <= overlap_threshold:
        print(f"  Ranges close ({gold_start:.2f}s vs {cand_start:.2f}s), setting offset to 0")
        return 0.0

    # Otherwise compute offset from first shared token
    first_cand_token = cand_valid[0]["token"].strip().lower()
    for g in gold_valid:
        if g["token"].strip().lower() == first_cand_token:
            offset = g["start"] - cand_valid[0]["start"]
            print(f"  Offset detected: {g['start']} - {cand_valid[0]['start']} = {offset:.3f}s")
            return offset

    print(f"  No matching token found, setting offset to 0")
    return 0.0


def apply_offset(gold: list[dict], offset: float) -> list[dict]:
    """Return a copy of gold tokens with timestamps shifted down by offset."""
    shifted = []
    for t in gold:
        shifted.append({
            **t,
            "start": round(t["start"] - offset, 3),
            "end":   round(t["end"]   - offset, 3),
        })
    return shifted


def compare_tokens(gold_shifted: list[dict], candidate: list[dict], tol: float) -> list[dict]:
    """
    For each token in gold (after offset), find the nearest token in candidate
    by timestamp midpoint within the tolerance window.
    Records whether the token text matched or was missing.
    """
    results = []

    for g in gold_shifted:
        g_mid = (g["start"] + g["end"]) / 2

        # Find all candidate tokens within the tolerance window (skip null tokens)
        nearby = [
            c for c in candidate
            if c.get("token") is not None
            and abs((c["start"] + c["end"]) / 2 - g_mid) <= tol
        ]

        if not nearby:
            results.append({
                "gold_token":  g["token"],
                "gold_start":  g["start"],
                "cand_token":  None,
                "cand_start":  None,
                "time_delta":  None,
                "text_match":  False,
                "missing":     True,
            })
            continue

        # Pick the closest by time, prefer exact text match on ties
        def normalize(t):
            return (t or "").strip().lower().strip(".,!?;:'\"")

        nearby.sort(key=lambda c: (
            abs((c["start"] + c["end"]) / 2 - g_mid),
            0 if normalize(c.get("token")) == normalize(g.get("token")) else 1
        ))
        best  = nearby[0]
        delta = abs((best["start"] + best["end"]) / 2 - g_mid)

        def normalize(t):
            return (t or "").strip().lower().strip(".,!?;:'\"")

        results.append({
            "gold_token":  g["token"],
            "gold_start":  g["start"],
            "cand_token":  best["token"],
            "cand_start":  best["start"],
            "time_delta":  round(delta, 3),
            "text_match":  normalize(best.get("token")) == normalize(g.get("token")),
            "missing":     False,
        })

    return results


def score(results: list[dict]) -> dict:
    total   = len(results)
    found   = sum(1 for r in results if not r["missing"])
    matched = sum(1 for r in results if r["text_match"])
    missing = total - found

    return {
        "total_gold_tokens":        total,
        "found_in_candidate":       found,
        "missing_in_candidate":     missing,
        "coverage_pct":             round(100 * found   / total, 1) if total else 0,
        "text_accuracy_pct":        round(100 * matched / found, 1) if found else 0,
        "text_accuracy_strict_pct": round(100 * matched / total, 1) if total else 0,
    }


def print_summary(label: str, offset: float, s: dict):
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")
    print(f"  Offset applied                   : {offset:.3f}s")
    print(f"  Gold tokens in comparison window : {s['total_gold_tokens']}")
    print(f"  Found in candidate               : {s['found_in_candidate']}  ({s['coverage_pct']}%)")
    print(f"  Missing in candidate             : {s['missing_in_candidate']}")
    print(f"  Text accuracy (of found)         : {s['text_accuracy_pct']}%")
    print(f"  Text accuracy (strict / all)     : {s['text_accuracy_strict_pct']}%")


# ── Main ──────────────────────────────────────────────────────────────────────
gold = load_tokens(GOLD_FILE)
print(f"Gold reference: {len(gold)} tokens  "
      f"(time range {gold[0]['start']}s – {gold[-1]['end']}s)")

all_scores = {}

for path in OUTPUT_FILES:
    label = Path(path).stem
    print(f"\nProcessing: {label}")

    candidate = load_tokens(path)

    offset       = detect_offset(gold, candidate)
    gold_shifted = apply_offset(gold, offset)
    results      = compare_tokens(gold_shifted, candidate, TIME_TOLERANCE)
    s            = score(results)

    all_scores[label] = {"offset": offset, "scores": s, "results": results}
    print_summary(label, offset, s)


# ── Mismatch Breakdown ────────────────────────────────────────────────────────
def print_mismatch_breakdown(label: str, results: list[dict], top_n: int = 10):
    from collections import Counter
    import string

    mismatches = [
        (r["gold_token"], r["cand_token"])
        for r in results
        if not r["missing"] and not r["text_match"]
    ]
    missing = [r["gold_token"] for r in results if r["missing"]]

    pair_counts = Counter(mismatches).most_common(top_n)

    punct = set(string.punctuation)
    punct_mismatches = [(g, c) for g, c in mismatches if all(ch in punct for ch in (g or "").strip())]
    word_mismatches  = [(g, c) for g, c in mismatches if not all(ch in punct for ch in (g or "").strip())]

    print(f"\n  {'─'*51}")
    print(f"  Mismatch Breakdown: {label}")
    print(f"  {'─'*51}")
    print(f"  Total mismatches    : {len(mismatches)}")
    print(f"  Punctuation-only    : {len(punct_mismatches)}  ({round(100*len(punct_mismatches)/len(mismatches),1) if mismatches else 0}%)")
    print(f"  Word mismatches     : {len(word_mismatches)}  ({round(100*len(word_mismatches)/len(mismatches),1) if mismatches else 0}%)")
    print(f"  Missing tokens      : {len(missing)}")
    print(f"\n  Top {top_n} mismatch pairs (gold → candidate):")
    for (g, c), count in pair_counts:
        print(f"    {count:>3}x  '{g}' → '{c}'")
    if missing:
        missing_counts = Counter(missing).most_common(5)
        print(f"\n  Most frequently missing gold tokens:")
        for token, count in missing_counts:
            print(f"    {count:>3}x  '{token}'")


for label, data in all_scores.items():
    print_mismatch_breakdown(label, data["results"])


# ── Ranking ───────────────────────────────────────────────────────────────────
print(f"\n{'═'*55}")
print("  RANKING  (by strict text accuracy)")
print(f"{'═'*55}")
ranked = sorted(all_scores.items(),
                key=lambda x: x[1]["scores"]["text_accuracy_strict_pct"], reverse=True)
for rank, (label, data) in enumerate(ranked, 1):
    pct = data["scores"]["text_accuracy_strict_pct"]
    print(f"  #{rank}  {label:35s}  {pct}%")

# ── Optional: dump full results to JSON for inspection ────────────────────────
# export = {k: {"offset": v["offset"], "scores": v["scores"]} for k, v in all_scores.items()}
# with open("comparison_results.json", "w") as f:
#     json.dump(export, f, indent=2)