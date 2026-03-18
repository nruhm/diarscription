# Whisperx Tests

The purpose of this document is to explain the process and results of the WhisperX tests that have been run on each audio sample. The goal of these tests is to take the bits and pieces that the models got right and combine them into one finished product that matches the gold reference more than any single result.

Reference:

"Normal" WhisperX command:

    whisperx (audiofile.m4a) --output_format json --diarize --hf_token YOUR_TOKEN_HERE --compute_type float32

"Modified" WhisperX command (with parameters):

    whisperx (audiofile.m4a) --model large-v2 --device cpu --compute_type float32 --language en --chunk_size 10 --vad_onset 0.4 --vad_offset 0.3 --initial_prompt "sprint, hardening sprint, testing, release, fidelity, Krishna, um, uh, like" --output_format json --diarize --hf_token YOUR_TOKEN_HERE

Please note that as of this version, HF_TOKEN may be removed since we are currently not counting for speaker identification.

Future versions will most likely implement a dictionary for --initial_prompt because there can be a large data set that the model can look for, such as everybody's names and common keywords used in the company.


## The Setup

Meeting recordings were run through WhisperX four different ways. These ways, at the time of writing this document, are the following:

- **Normal-Normal:** Normal baseline meeting file run through the normal WhisperX command listed in reference.
- **Normal-Parameters:** Normal baseline meeting file run through the WhisperX command with additional parameters.
- **Normalized-Normal:** Normalized version of the meeting file (increased volume, decreased background noise) run through normal WhisperX.
- **Normalized-Parameters:** Normalized version of the meeting file run through the WhisperX command with additional parameters.

The fifth file in each folder is the gold reference — what the other four files are being compared against. For every word in the gold transcript, the script finds what each of the four processes produced at the same moment in the audio. If the word matches, it is marked as correct. If not, it is marked wrong. Punctuation and capitalization are ignored using `lower()` and `strip()`, so words such as "Yeah", "yeah.", and "yeah" are all counted as the same word.


## How Token Matching Works

Before any scoring can happen, the script must find which token in each process corresponds to which token in the gold reference. This is done through timestamp-based matching in two passes:

**Pass 1 — Overlap:** For each gold token, the script collects all candidate tokens whose time interval overlaps with it. If multiple candidates overlap, the one with the greatest shared time wins. If two candidates tie on overlap, the one whose text matches the gold word is preferred.

**Pass 2 — Fallback:** If no overlap is found (due to slight timing drift between engines), the script falls back to midpoint proximity. It checks whether the center of a candidate's time window is within 0.3 seconds of the gold token's center. This handles cases where two engines transcribed the same word but stamped slightly different boundaries, so the intervals don't technically touch.

If both passes fail, the token is recorded as missing and counts against the accuracy score.

Two transcription engines can also assign different starting timestamps to the same audio — for example, gold starts at 0.3s but a candidate starts at 14.2s because it skipped leading silence. An offset detection step corrects for this before any matching occurs, so tokens are always compared in the same time coordinate space.


## How Direct and Drop Comparisons Work (LCS)

The direct and drop comparisons use a technique called **Longest Common Subsequence (LCS)** to align two token lists against each other — without needing timestamps.

### What LCS Does

LCS finds the longest sequence of words that appear in the same order in both lists, even if they are not adjacent. This is more robust than positional matching for transcripts that may have insertions or deletions at different points. The same algorithm is used by `git diff` to find what two files share.

Simple example:

    List A:  "and  then  we   will  go"
    List B:  "and  then  they will  go"
    LCS:     "and  then        will  go"   (4 words in common order, skipping the mismatch)

The algorithm runs in three phases:

**Phase 1 — Build the table:** A grid is constructed where each cell stores the length of the longest common sequence between the first X words of A and the first Y words of B. If two words match, the cell extends diagonally from the previous match. If they don't match, the cell carries forward the best result from either direction.

**Phase 2 — Traceback:** The completed grid is walked backwards from the bottom-right corner to recover which specific word pairs were matched. When two words match, the pair is recorded and the walk steps diagonally. When they don't match, the walk moves toward whichever neighbor had the higher value. The collected pairs are reversed to restore forward order.

**Phase 3 — Run filter:** Raw LCS will match isolated common words like "and" or "the" by coincidence. This phase discards any match that is not part of a consecutive run of at least 3 words in a row. So "and then we'll" is kept as a valid sync point, but a lone "and" is thrown out as noise.

What comes out of LCS:
- **Matched pairs** — tokens confirmed as the same word at the same point in the sequence
- **Unmatched tokens** — tokens from each list with no confirmed match in the other, which become the **drop sets** used in drop scoring


## The Four Scores

Each process is scored against the gold reference. Below is an example of process accuracy percentages:

| Process | Accuracy |
|---|---|
| Normal-Parameters | 68.88% |
| Normal-Normal | 65.14% |
| Normalized-Parameters | 56.80% |
| Normalized-Normal | 51.23% |

Normal-Parameters appears to be the most accurate across all samples, with Normalized-Normal being the least accurate. Both normalized processes also scored noticeably lower than their non-normalized counterparts. Audio normalization will either have to be further tested or tweaked with different parameters during audio creation.


## The Results and Comparisons

The script `comparetest.py` creates a JSON file. Below is an example of the format it produces:

```json
{
    "audio": "a",
    "compare": [
        {
            "process": "normal-normal",
            "accuracy": 0.75,
            "direct": [
                {
                    "process": "normal-parameters",
                    "accuracy": 0.7872
                },
                {
                    "process": "normalized-normal",
                    "accuracy": 0.7348
                },
                {
                    "process": "normalized-parameters",
                    "accuracy": 0.7854
                }
            ],
            "drop": [
                {
                    "process": "normal-parameters",
                    "accuracy": 0.1385
                },
                {
                    "process": "normalized-normal",
                    "accuracy": 0.152
                },
                {
                    "process": "normalized-parameters",
                    "accuracy": 0.152
                }
            ]
        }
    ]
}
```

The first process, labeled "normal-normal", is listed as having a 75% match to the gold token reference. Further in the JSON, direct and drop comparisons are shown — these are techniques used to grade each process against and alongside the others.


## Direct Comparison

**"Where Normal-Normal got it right, did the others?"**

Direct comparison uses LCS to align two rival processes against each other and find where they agree. The accuracy score is: matched pairs divided by total gold tokens, so gold is always the denominator and scores remain comparable regardless of how long any individual process's token list is.

Using Normal-Normal as the example (75% accuracy against gold), all three rivals scored in the mid-to-high 70s on direct comparison. This is a notably lower agreement than might be expected — it means the processes are more independent from each other than they are overlapping. Where Normal-Normal gets something right, the other processes are getting it right only about three quarters of the time. Normal-Parameters and Normalized-Parameters aligned most closely with Normal-Normal's successes, while Normalized-Normal agreed the least, suggesting the normalization step introduces enough acoustic difference to shift which words the model captures correctly.


## Drop Comparison

**"Where Normal-Normal got it wrong, did the others get it right?"**

Drop comparison takes the tokens that a process failed to match in its direct pairings against the other rivals — its "drop set" — and checks how many of those tokens the rivals actually got correct according to gold. A token can appear in multiple pairings, so the drop set is deduplicated before scoring (keyed on start time and normalized text) so no token is counted twice.

The score is: correct drop tokens found by the rival divided by total gold tokens. Because the numerator is limited to the drop set and the denominator is always the full gold list, drop scores are naturally lower than direct scores — this is expected and correct.

Using Normal-Normal's failures (the 25% of tokens it got wrong), all three rivals recovered roughly 13–15% of those dropped tokens. The scores are close together, meaning no single rival stands out as a strong recovery option. Normalized-Normal and Normalized-Parameters tied on drop recovery, with Normal-Parameters slightly behind. The low and tightly grouped drop scores suggest that Normal-Normal's failure set consists mostly of hard words that no configuration handles well consistently — when Normal-Normal gets something wrong, the other processes are getting it wrong too.