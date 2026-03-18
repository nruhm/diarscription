import json
import sys
import subprocess
import tempfile
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
# Now accepts audio paths as command line arguments so PowerShell can loop over
# multiple files without changing the script each time.
#
# Usage:
#   python createtest.py <normal_audio> <normalized_audio> <output_name>
#
# Example:
#   python createtest.py "audio\sample-f.m4a" "normalized\sample-f_normalized.wav" "sample-f"

if len(sys.argv) < 4:
    print("Usage: python createtest.py <normal_audio> <normalized_audio> <output_name>")
    sys.exit(1)

NORMAL_AUDIO     = sys.argv[1]
NORMALIZED_AUDIO = sys.argv[2]
OUTPUT_NAME      = sys.argv[3]   # e.g. "sample-f" — used to prefix the output JSON files

OUTPUT_DIR       = rf"C:\Users\nathanjruhmann\Documents\DIARSCRIPTION\test_results\{OUTPUT_NAME}"
HF_TOKEN         = "HF_TOKEN"
INITIAL_PROMPT   = "sprint, hardening, sprint, testing, release, fidelity, Krishna, um, uh, like, checksmith"

VENV_ACTIVATE    = r"C:\Users\nathanjruhmann\Documents\DIARSCRIPTION\myenv\Scripts\Activate.ps1"
WHISPERX         = r"C:\Users\nathanjruhmann\Documents\DIARSCRIPTION\myenv\Scripts\whisperx.exe"
# ─────────────────────────────────────────────────────────────────────────────

CONFIGS = [
    {
        "name": f"{OUTPUT_NAME}-Normal-Normal",
        "audio": NORMAL_AUDIO,
        "command": [
            WHISPERX, "{audio}",
            "--output_format", "json",
            "--output_dir", "{tmp}",
            "--diarize",
            "--hf_token", HF_TOKEN,
            "--compute_type", "float32",
        ]
    },
    {
        "name": f"{OUTPUT_NAME}-Normal-Parameters",
        "audio": NORMAL_AUDIO,
        "command": [
            WHISPERX, "{audio}",
            "--model", "large-v2",
            "--device", "cpu",
            "--compute_type", "float32",
            "--language", "en",
            "--chunk_size", "10",
            "--vad_onset", "0.4",
            "--vad_offset", "0.3",
            "--initial_prompt", INITIAL_PROMPT,
            "--output_format", "json",
            "--output_dir", "{tmp}",
            "--diarize",
            "--hf_token", HF_TOKEN,
        ]
    },
    {
        "name": f"{OUTPUT_NAME}-Normalized-Normal",
        "audio": NORMALIZED_AUDIO,
        "command": [
            WHISPERX, "{audio}",
            "--output_format", "json",
            "--output_dir", "{tmp}",
            "--diarize",
            "--hf_token", HF_TOKEN,
            "--compute_type", "float32",
        ]
    },
    {
        "name": f"{OUTPUT_NAME}-Normalized-Parameters",
        "audio": NORMALIZED_AUDIO,
        "command": [
            WHISPERX, "{audio}",
            "--model", "large-v2",
            "--device", "cpu",
            "--compute_type", "float32",
            "--language", "en",
            "--chunk_size", "10",
            "--vad_onset", "0.4",
            "--vad_offset", "0.3",
            "--initial_prompt", INITIAL_PROMPT,
            "--output_format", "json",
            "--output_dir", "{tmp}",
            "--diarize",
            "--hf_token", HF_TOKEN,
        ]
    },
]


def convert_whisperx_json(raw_json: dict) -> list[dict]:
    """Convert raw WhisperX JSON output to token array format."""
    all_words = []
    for segment in raw_json.get("segments", []):
        for word_obj in segment.get("words", []):
            all_words.append(word_obj)

    tokens = []
    for i, item in enumerate(all_words):
        tokens.append({
            "token":   item.get("word", ""),
            "id":      i + 1,
            "speaker": item.get("speaker", ""),
            "start":   round(item.get("start", 0), 2),
            "end":     round(item.get("end", 0), 2),
        })
    return tokens


def run_config(config: dict, output_dir: str):
    name       = config["name"]
    audio_file = config["audio"]
    stem       = Path(audio_file).stem

    print(f"\n{'─'*55}")
    print(f"  Running: {name}")
    print(f"  Audio:   {audio_file}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        cmd = [
            c.replace("{audio}", audio_file).replace("{tmp}", tmp_dir)
            for c in config["command"]
        ]

        quoted_args = " ".join(f'"{c}"' for c in cmd)
        ps_cmd = f'& "{VENV_ACTIVATE}"; & {quoted_args}'
        result = subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True, text=True
        )

        if result.returncode != 0:
            print(f"  ERROR running whisperx:\n{result.stderr}")
            return

        raw_output = Path(tmp_dir) / f"{stem}.json"

        if not raw_output.exists():
            candidates = list(Path(tmp_dir).glob("*.json"))
            if not candidates:
                print(f"  ERROR: No JSON output found in {tmp_dir}")
                return
            raw_output = candidates[0]

        with open(raw_output) as f:
            raw_json = json.load(f)

    tokens = convert_whisperx_json(raw_json)
    print(f"  Converted {len(tokens)} tokens")

    out_path = Path(output_dir) / f"{name}.json"
    with open(out_path, "w") as f:
        json.dump(tokens, f, indent=4)

    print(f"  Saved → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

for config in CONFIGS:
    run_config(config, OUTPUT_DIR)

print(f"\n{'═'*55}")
print(f"  All done. Files written to: {OUTPUT_DIR}")
print(f"{'═'*55}")