import argparse
import json # Reads JSON
import re # Regex
import sys 
from pathlib import Path # Path for libararies 
# Import mods
# This is version 2. Version 1, with less comments, is found in my personal local drive. 
# ── Config ─────────────────────────────────────────────────────────────────────

BASE_DIR           = r"C:\Users\nathanjruhmann\diarscription\docs\reference\whisperx"
FALLBACK_TOLERANCE = 0.3  # Proximity window (seconds) used when no timestamp overlap is found
LCS_MIN_RUN        = 3    # Minimum consecutive matching tokens to confirm a valid sync point. We could increase or decrease this, but 3 seems to be the best value for this data. 

PROCESS_KEYS = [
    "Normal-Normal",
    "Normal-Parameters",
    "Normalized-Normal",
    "Normalized-Parameters",
]

# ── Token utilities ────────────────────────────────────────────────────────────

def load_tokens(path: Path) -> list[dict]:
    """
    Reads a JSON file and returns its contents as a list of token dictionaries.
    Each dictionary represents one word with its timestamp and metadata, e.g.:
        {"token": "Yesterday", "start": 0.3, "end": 1.04, ...}
    """
    with open(path) as f:
        return json.load(f)


def normalize_text(t) -> str:
    """
    Strips punctuation and lowercases a token string so comparisons are not
    affected by casing or punctuation. Returns an empty string if the input
    is None or empty, rather than crashing.

    Examples:
        "Kind."  -> "kind"
        "Kind"   -> "kind"
        "kind,"  -> "kind"
        None     -> ""

    The regex [^\\w\\s] matches any character that is NOT a word character
    (letters, digits, underscore) and NOT whitespace — i.e. punctuation.
    re.sub replaces all those matched characters with an empty string.
    """
    if not t:
        return ""
    return re.sub(r"[^\w\s]", "", t.lower()).strip()


def token_overlap(a: dict, b: dict) -> float:
    """
    Returns the number of seconds two token time intervals share.

    Overlap starts at the later of the two start times and ends at the
    earlier of the two end times. If the intervals don't touch at all,
    max(..., 0.0) clamps the result to zero rather than returning a negative.

    Example:
        Gold: 2.09–2.17   Candidate: 2.13–2.25
        min(2.17, 2.25) - max(2.09, 2.13) = 2.17 - 2.13 = 0.04s
    """
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def token_midpoint(t: dict) -> float:
    """
    Returns the center point of a token's time window.

    Example: a token spanning 2.09–2.17 has a midpoint of 2.13.

    Used as a fallback when two tokens don't overlap at all — instead of
    checking whether their intervals share time, we check whether their
    centers are close enough to each other (within FALLBACK_TOLERANCE seconds).
    """
    return (t["start"] + t["end"]) / 2


# ── Offset detection ───────────────────────────────────────────────────────────

def detect_offset(reference: list[dict], candidate: list[dict]) -> float:
    """
    Detects a timing offset between two token lists that transcribe the same audio.

    Two transcription engines can assign different starting timestamps to the same
    audio — e.g. gold starts at 0.3s but a candidate starts at 14.2s because it
    skipped leading silence. Without correcting for this, no tokens would overlap
    even though they represent the same words.

    Strategy:
    - If the first tokens of both lists start within 30 seconds of each other,
    assume they're already aligned and return 0.0 (no correction needed).
    - If the gap is larger, scan the reference for the first word of the candidate.
    The difference in their positions is the offset.
    - If no match is found, return 0.0 and proceed without correction.
    """
    ref_valid  = [t for t in reference if t.get("token")]
    cand_valid = [t for t in candidate  if t.get("token")]

    if not ref_valid or not cand_valid:
        return 0.0
    if abs(ref_valid[0]["start"] - cand_valid[0]["start"]) <= 30.0:
        return 0.0

    first = normalize_text(cand_valid[0].get("token"))
    for r in ref_valid:
        if normalize_text(r.get("token")) == first:
            return r["start"] - cand_valid[0]["start"]
    return 0.0


def apply_offset(tokens: list[dict], offset: float) -> list[dict]:
    """
    Shifts every token's start and end timestamps by subtracting the offset.

    This puts the candidate list into the same time coordinate space as the
    reference so overlap matching works correctly.

    Example: offset = 13.9s → a token at 14.2s becomes 0.3s.

    Uses dict unpacking {**t, ...} to produce a new dictionary per token
    rather than modifying the originals in place.
    round(..., 3) keeps timestamps to millisecond precision.
    """
    return [
        {**t, "start": round(t["start"] - offset, 3),
                "end":   round(t["end"]   - offset, 3)}
        for t in tokens
    ]


# ── Core token matching ────────────────────────────────────────────────────────

def compare_tokens(reference: list[dict], candidate: list[dict]) -> list[dict]:
    """
    For each token in the gold reference, finds the best matching token in
    the candidate list and records whether it was a correct text match.

    Returns one result dictionary per gold token containing:
        gold_token  : the original gold word
        gold_start  : gold token's start time
        cand_token  : the best candidate word found (or None if missing)
        cand_start  : candidate token's start time (or None)
        overlap     : shared time in seconds (None if fallback was used)
        fallback    : True if the match came from midpoint proximity, not overlap
        text_match  : True if the normalized candidate word equals the gold word
        missing     : True if no candidate was found at all

    Matching happens in two passes:
    Pass 1 — Overlap: collect all candidates whose time interval touches the
            gold token's interval. Pick the one with the greatest overlap,
            breaking ties by preferring text matches.
    Pass 2 — Fallback: if no overlap exists, collect candidates whose midpoint
            is within FALLBACK_TOLERANCE seconds of the gold midpoint. This
            handles slight timestamp drift between engines.
    If both passes fail, the token is recorded as missing.
    """
    results    = []
    cand_valid = [c for c in candidate if c.get("token") is not None]

    for g in reference:
        g_norm = normalize_text(g.get("token"))

        # Pass 1: overlap matching
        overlapping = [
            (token_overlap(g, c), c)
            for c in cand_valid
            if token_overlap(g, c) > 0
        ]

        if overlapping:
            # Sort by largest overlap first; text match wins ties
            overlapping.sort(key=lambda x: (
                -x[0],
                0 if normalize_text(x[1].get("token")) == g_norm else 1
            ))
            best_ov, best = overlapping[0]
            results.append({
                "gold_token": g.get("token"),
                "gold_start": g["start"],
                "cand_token": best.get("token"),
                "cand_start": best["start"],
                "overlap":    round(best_ov, 4),
                "fallback":   False,
                "text_match": normalize_text(best.get("token")) == g_norm,
                "missing":    False,
            })
            continue

        # Pass 2: midpoint proximity fallback
        g_mid  = token_midpoint(g)
        nearby = [
            c for c in cand_valid
            if abs(token_midpoint(c) - g_mid) <= FALLBACK_TOLERANCE
        ]

        if nearby:
            nearby.sort(key=lambda c: (
                abs(token_midpoint(c) - g_mid),
                0 if normalize_text(c.get("token")) == g_norm else 1
            ))
            best = nearby[0]
            results.append({
                "gold_token": g.get("token"),
                "gold_start": g["start"],
                "cand_token": best.get("token"),
                "cand_start": best["start"],
                "overlap":    None,
                "fallback":   True,
                "text_match": normalize_text(best.get("token")) == g_norm,
                "missing":    False,
            })
            continue

        # Both passes failed: token is missing
        results.append({
            "gold_token": g.get("token"),
            "gold_start": g["start"],
            "cand_token": None,
            "cand_start": None,
            "overlap":    None,
            "fallback":   False,
            "text_match": False,
            "missing":    True,
        })

    return results


def strict_accuracy(results: list[dict]) -> float:
    """
    Calculates accuracy as: correct matches / total gold tokens.

    The denominator is always the full gold token count, so missing tokens
    count against the score. Guards against empty input with 'if total else 0.0'.
    """
    total   = len(results)
    matched = sum(1 for r in results if r["text_match"])
    return round(matched / total, 4) if total else 0.0


# ── LCS alignment ──────────────────────────────────────────────────────────────

def lcs_align(a_tokens: list[dict], b_tokens: list[dict]) -> tuple[list[tuple], list[dict], list[dict]]:
    """
    Aligns two token lists using Longest Common Subsequence (LCS) and returns:
        matched_pairs  : list of (token_from_A, token_from_B) tuples
        a_unmatched    : tokens from A with no match in B
        b_unmatched    : tokens from B with no match in A

    LCS finds the longest sequence of words that appear in the same order in
    both lists, without requiring them to be adjacent. This is more robust than
    positional matching for transcripts that may have insertions or deletions.

    The algorithm runs in three phases:

    Phase 1 — Build the DP table:
        dp is a 2D grid of size (len(A)+1) × (len(B)+1).
        dp[i][j] = the length of the LCS between A's first i tokens and B's first j tokens.
        - If A[i] == B[j]: dp[i][j] = dp[i-1][j-1] + 1  (extend the diagonal match)
        - Otherwise:        dp[i][j] = max(dp[i-1][j], dp[i][j-1])  (carry forward best)

    Phase 2 — Traceback:
        Walk backwards from dp[la][lb] to recover which token pairs were matched.
        When A[i] == B[j], record the pair and move diagonally.
        Otherwise, move in the direction of the higher cell value.
        Reverse the collected pairs to restore forward order.

    Phase 3 — Run filter:
        Raw LCS matches isolated common words like "and" or "the" by coincidence.
        This phase discards any matched pair that is not part of a consecutive run
        of at least LCS_MIN_RUN matches in a row. A run of 3+ is treated as a
        genuine sync point; a lone match is treated as noise and discarded.
    """
    a_norms = [normalize_text(t.get("token")) for t in a_tokens]
    b_norms = [normalize_text(t.get("token")) for t in b_tokens]
    la, lb  = len(a_norms), len(b_norms)

    # Phase 1: build DP table
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            if a_norms[i - 1] == b_norms[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    # Phase 2: traceback
    raw_pairs = []
    i, j = la, lb
    while i > 0 and j > 0:
        if a_norms[i - 1] == b_norms[j - 1]:
            raw_pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    raw_pairs.reverse()

    # Phase 3: run filter — discard matches not part of a run >= LCS_MIN_RUN
    valid_indices = set()
    n = len(raw_pairs)
    for k in range(n):
        run = 1
        fwd = k + 1
        while fwd < n and raw_pairs[fwd][0] == raw_pairs[fwd - 1][0] + 1 \
                    and raw_pairs[fwd][1] == raw_pairs[fwd - 1][1] + 1:
            run += 1
            fwd += 1
        bwd = k - 1
        while bwd >= 0 and raw_pairs[bwd][0] == raw_pairs[bwd + 1][0] - 1 \
                    and raw_pairs[bwd][1] == raw_pairs[bwd + 1][1] - 1:
            run += 1
            bwd -= 1
        if run >= LCS_MIN_RUN:
            valid_indices.add(k)

    matched_a     = set()
    matched_b     = set()
    matched_pairs = []
    for k, (ai, bi) in enumerate(raw_pairs):
        if k in valid_indices:
            matched_pairs.append((a_tokens[ai], b_tokens[bi]))
            matched_a.add(ai)
            matched_b.add(bi)

    a_unmatched = [t for i, t in enumerate(a_tokens) if i not in matched_a]
    b_unmatched = [t for i, t in enumerate(b_tokens) if i not in matched_b]

    return matched_pairs, a_unmatched, b_unmatched


# ── Direct pairing ─────────────────────────────────────────────────────────────

def direct_pairwise(
    a_tokens: list[dict],
    b_tokens: list[dict],
    gold_tokens: list[dict],
) -> tuple[float, list[dict], list[dict]]:
    """
    Wraps lcs_align to produce a direct comparison between two rival processes.

    Accuracy = matched pairs / total gold tokens.
    Gold is always the denominator so scores remain comparable regardless of
    how long A or B's token lists are.

    Returns:
        accuracy      : float between 0.0 and 1.0
        a_unmatched   : A's tokens that had no match in B
        b_unmatched   : B's tokens that had no match in A
    """
    matched_pairs, a_unmatched, b_unmatched = lcs_align(a_tokens, b_tokens)
    accuracy = round(len(matched_pairs) / len(gold_tokens), 4) if gold_tokens else 0.0
    return accuracy, a_unmatched, b_unmatched


# ── Drop vs gold ───────────────────────────────────────────────────────────────

def drop_vs_gold(
    drop_tokens: list[dict],
    rival_tokens: list[dict],
    gold_tokens: list[dict],
) -> float:
    """
    Scores a rival's dropped tokens against the gold reference.

    'Drop tokens' are the tokens a rival failed to match in its direct pairings
    against the other rivals. This function asks: for those unmatched tokens,
    how many does the rival actually get right according to gold?

    The denominator is always the total gold token count, so this score is
    naturally lower than the direct accuracy — that is expected and correct.

    Matching uses the same two-pass strategy as compare_tokens:
    Pass 1 — timestamp overlap
    Pass 2 — midpoint proximity fallback (FALLBACK_TOLERANCE)
    """
    total = len(gold_tokens)
    if not drop_tokens or not total:
        return 0.0

    rival_offset  = detect_offset(gold_tokens, rival_tokens)
    rival_shifted = apply_offset(rival_tokens, rival_offset)

    matched = 0
    for g in drop_tokens:
        g_norm = normalize_text(g.get("token"))

        cands = [c for c in rival_shifted if token_overlap(g, c) > 0]
        if not cands:
            g_mid = token_midpoint(g)
            cands = [c for c in rival_shifted
                    if abs(token_midpoint(c) - g_mid) <= FALLBACK_TOLERANCE]
        if not cands:
            continue

        best = max(cands, key=lambda c: token_overlap(g, c))
        if normalize_text(best.get("token")) == g_norm:
            matched += 1

    return round(matched / total, 4)


# ── Loading ────────────────────────────────────────────────────────────────────

def load_all_tokens(output_dir: Path, output_name: str) -> tuple[list[dict], dict[str, list[dict]]]:
    """
    Loads the gold reference and all four process token files from disk.
    Exits immediately with a clear error message if any file is missing.

    Returns:
        gold_tokens     : token list from goldreference.json
        process_tokens  : dict mapping each process key to its token list
    """
    gold_path = output_dir / "goldreference.json"
    if not gold_path.exists():
        print(f"ERROR: Gold reference not found at {gold_path}")
        sys.exit(1)

    gold_tokens = load_tokens(gold_path)
    print(f"Loaded gold reference : {len(gold_tokens)} tokens")

    process_tokens: dict[str, list[dict]] = {}
    for key in PROCESS_KEYS:
        p = output_dir / f"{output_name}-{key}.json"
        if not p.exists():
            print(f"ERROR: Missing file: {p}")
            sys.exit(1)
        process_tokens[key] = load_tokens(p)
        print(f"Loaded {key:30s}: {len(process_tokens[key])} tokens")

    return gold_tokens, process_tokens


# ── Scoring ────────────────────────────────────────────────────────────────────

def build_all_results(
    gold_tokens: list[dict],
    process_tokens: dict[str, list[dict]],
) -> dict[str, list[dict]]:
    """
    Runs every process against gold upfront and stores the results.

    Each process's timestamps are aligned to gold's coordinate space first,
    then compared token-by-token. Storing all results in a dict keyed by
    process name means the main loop can access them without re-running comparisons.
    """
    all_results: dict[str, list[dict]] = {}
    for key in PROCESS_KEYS:
        offset           = detect_offset(gold_tokens, process_tokens[key])
        shifted          = apply_offset(process_tokens[key], offset)
        all_results[key] = compare_tokens(gold_tokens, shifted)
    return all_results


def build_compare_entry(
    chosen_key: str,
    all_results: dict[str, list[dict]],
    process_tokens: dict[str, list[dict]],
    gold_tokens: list[dict],
) -> dict:
    """
    Builds the full comparison block for one chosen process.

    For the chosen process:
    - Calculates its gold accuracy (hits / total gold tokens).
    - Identifies the three other processes as rivals.
    - Runs every rival against its two other rivals (direct pairings).
    - Collects each rival's unmatched tokens from those pairings into rival_drops.
    - Deduplicates each rival's drop set (a token can appear in two pairings).
    - Scores each rival's drop set against gold.

    Returns a dict in the format:
        {
            "process":  "normal-normal",
            "accuracy": 0.87,
            "direct":   [{"process": ..., "accuracy": ...}, ...],
            "drop":     [{"process": ..., "accuracy": ...}, ...]
        }
    """
    chosen_results  = all_results[chosen_key]
    chosen_accuracy = strict_accuracy(chosen_results)
    chosen_hits     = sum(1 for r in chosen_results if r["text_match"])
    chosen_misses   = len(chosen_results) - chosen_hits
    rivals          = [k for k in PROCESS_KEYS if k != chosen_key]

    print(f"\n── {chosen_key} vs Gold ──")
    print(f"  Accuracy : {chosen_accuracy}  ({chosen_hits} hits / {chosen_misses} misses / {len(chosen_results)} total)")

    # Accumulate each rival's unmatched tokens from all its direct pairings
    rival_drops: dict[str, list[dict]] = {r: [] for r in rivals}
    direct_list = []

    for rival_key in rivals:
        others           = [r for r in rivals if r != rival_key]
        rival_direct_acc = []

        for other_key in others:
            acc, rival_unmatched, other_unmatched = direct_pairwise(
                process_tokens[rival_key],
                process_tokens[other_key],
                gold_tokens,
            )
            rival_drops[rival_key].extend(rival_unmatched)
            rival_drops[other_key].extend(other_unmatched)
            rival_direct_acc.append(acc)
            print(f"  Direct  {rival_key:25s} vs {other_key:25s}: {acc}")

        avg_acc = round(sum(rival_direct_acc) / len(rival_direct_acc), 4)
        direct_list.append({"process": rival_key.lower(), "accuracy": avg_acc})

    # Deduplicate each rival's drop set, then score against gold
    drop_list = []
    for rival_key in rivals:
        seen   = set()
        unique = []
        for g in rival_drops[rival_key]:
            key_id = (g["start"], normalize_text(g.get("token")))
            if key_id not in seen:
                seen.add(key_id)
                unique.append(g)

        acc = drop_vs_gold(unique, process_tokens[rival_key], gold_tokens)
        print(f"  Drop    {rival_key:30s}: {acc}  ({len(unique)} dropped tokens)")
        drop_list.append({"process": rival_key.lower(), "accuracy": acc})

    return {
        "process":  chosen_key.lower(),
        "accuracy": chosen_accuracy,
        "direct":   direct_list,
        "drop":     drop_list,
    }


# ── Output ─────────────────────────────────────────────────────────────────────

def write_output(output_dir: Path, output_name: str, compare_list: list[dict]) -> None:
    """
    Writes the final comparison results to a JSON file.

    Output path: <output_dir>/results/<output_name>-compare.json
    Creates the results/ subdirectory if it doesn't exist (exist_ok=True
    prevents an error if the folder is already there).
    indent=4 makes the JSON human-readable.
    """
    output = {
        "audio":   output_name,
        "compare": compare_list,
    }
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    out_path = results_dir / f"{output_name}-compare.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=4)

    print(f"\n{'═' * 55}")
    print(f"  Written to: {out_path}")
    print(f"{'═' * 55}")


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """
    Parses command-line arguments using argparse.

    argparse automatically generates --help output and produces clean error
    messages if required arguments are missing, replacing the manual sys.argv check.

    Usage:
        python comparetest.py <sample>
    Example:
        python comparetest.py a
    """
    parser = argparse.ArgumentParser(
        description="Compare WhisperX transcription processes against a gold reference."
    )
    parser.add_argument(
        "sample",
        help="Name of the sample subfolder to process (e.g. 'a')",
    )
    return parser.parse_args()


def main() -> None:
    args       = parse_args()
    output_dir = Path(BASE_DIR) / args.sample

    gold_tokens, process_tokens = load_all_tokens(output_dir, args.sample)
    all_results                 = build_all_results(gold_tokens, process_tokens)

    compare_list = [
        build_compare_entry(key, all_results, process_tokens, gold_tokens)
        for key in PROCESS_KEYS
    ]

    write_output(output_dir, args.sample, compare_list)

if __name__ == "__main__":
    main()