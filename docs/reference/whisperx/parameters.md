# Whisperx Tests

The purpose of this document is to compare the whisperx results to the original "gold" reference to see how they compare.

Reference:

"Normal" Whisperx command: 

    whisperx (audiofile.m4a) --output_format json --diarize --hf_token YOUR_TOKEN_HERE --compute_type float32

"Modified" Whisperx command (with parameters):

    whisperx (audiofile.m4a) --model large-v2 --device cpu --compute_type float32 --language en --chunk_size 10 --vad_onset 0.4 --vad_offset 0.3 --initial_prompt "sprint, hardening sprint, testing, release, fidelity, Krishna, um, uh, like" --output_format json --diarize --hf_token YOUR_TOKEN_HERE

---

## Sample A (~5-10 minutes, sourced from audio G)

### Normal audio & Normal Whisperx
Time: 4m 1.73s | Tokens: 731 | Ranked #3

Accuracy: 53.8% (strict)

Worst - drops certain words like Transamerica, collapses overlapping speakers, substitutes certain words such as dates -> things, and misses verbatim such as um and uh. 374 word-level mismatches, 13 missing tokens.

### Normal audio & Parameter Whisperx
Time: 9m 8.584s | Tokens: 761 | Ranked #1

Accuracy: 59.9% (strict)

Best overall - also drops Transamerica, hallucinates the word KMirror, but captures verbatim such as um and well. Fewest mismatches of any configuration at 320, with 16 missing tokens. Takes roughly twice as long as the normal command.

### Normalized audio & Normal Whisperx
Time: 3m 24.186s | Tokens: 742 | Ranked #4

Accuracy: 50.7% (strict)

Worst overall - drops certain words like Transamerica, mistakes 1095 for 9/26, and is more similar to the normal version. Most missing tokens of any configuration at 26, with 387 word-level mismatches. Fastest run time.

### Normalized audio & Parameter Whisperx
Time: 9m 29.42s | Tokens: 769 | Ranked #2

Accuracy: 54.4% (strict)

Mid - most accurate token count at 769, still hallucinates some words, but preserves sentence structure most faithfully. 367 mismatches and 15 missing tokens. Longest run time.

---

## Sample B (full audio F recording, ~22 minutes)

### Normal audio & Normal Whisperx
Tokens: 3013 found / 3287 gold | Ranked #2

Accuracy: 63.6% (strict) | Coverage: 91.7%

922 word-level mismatches, 274 missing tokens. Consistent drops of short affirmations like Yeah., Okay., and Mhm. Speaker boundary confusion causes think ↔ I swaps. Collapses going/gonna variations.

### Normal audio & Parameter Whisperx
Tokens: 3084 found / 3287 gold | Ranked #1

Accuracy: 67.2% (strict) | Coverage: 93.8%

Best overall - 876 mismatches and fewest missing tokens at 203. Best coverage of any configuration. Same think ↔ I boundary issues, but fewer overall substitutions.

### Normalized audio & Normal Whisperx
Tokens: 2966 found / 3287 gold | Ranked #4

Accuracy: 50.2% (strict) | Coverage: 90.2%

Worst overall - 1317 mismatches and 321 missing tokens. Notably hallucinates the word "firehands" (3x). Most missing tokens of any configuration.

### Normalized audio & Parameter Whisperx
Tokens: 3039 found / 3287 gold | Ranked #3

Accuracy: 55.5% (strict) | Coverage: 92.5%

1214 mismatches and 248 missing tokens. Consistent substitution of "to" for words like be, get, just, a. Better than normalized normal but still underperforms the non-normalized configurations.

---

## Cross-Sample Ranking

| Rank | Sample F (5 min) | Sample B (22 min) |
|---|---|---|
| #1 | Normal-Parameters 59.9% | Normal-Parameters 67.2% |
| #2 | Normalized-Parameters 54.4% | Normal-Normal 63.6% |
| #3 | Normal-Normal 53.8% | Normalized-Parameters 55.5% |
| #4 | Normalized-Normal 50.7% | Normalized-Normal 46.7% |

---

## Summary

Normal audio with custom parameters is the best performing configuration across both samples, ranking #1 in each. Normalized-Normal is the worst performing configuration in both samples. Audio normalization consistently hurt performance regardless of parameter configuration. Punctuation accounted for only ~1% of mismatches across all files once stripping was applied — the accuracy gap is driven entirely by word-level transcription differences. Short affirmations (Yeah., Okay., Mhm.) and speaker boundary words (I, think) are the most frequently missed or substituted tokens across both samples and all configurations. Proper nouns and specific terms like Transamerica, 9/26, and 1095 were consistently missed or substituted in Sample F.