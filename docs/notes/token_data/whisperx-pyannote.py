import json
import sys
import argparse
from typing import List, Dict, Any


def find_speaker_for_word(word_start: float, word_end: float, pyannote_segments: List[Dict]) -> str:
    word_midpoint = (word_start + word_end) / 2
    
    # Find the speaker segment that contains this word's midpoint
    for segment in pyannote_segments:
        if segment['start'] <= word_midpoint <= segment['end']:
            # Extract speaker number (e.g., "SPEAKER_00" -> 0)
            speaker_label = segment['speaker']
            speaker_num = int(speaker_label.split('_')[1])
            return speaker_num
    
    # If no exact match, find the closest segment
    closest_segment = min(pyannote_segments, key=lambda s: min(abs(s['start'] - word_midpoint), abs(s['end'] - word_midpoint)))
    speaker_label = closest_segment['speaker']
    return int(speaker_label.split('_')[1])


def combine_whisperx_pyannote(whisperx_path: str, pyannote_path: str, output_path: str = None):
    # Load WhisperX data
    with open(whisperx_path, 'r', encoding='utf-8') as f:
        whisperx_data = json.load(f)
    
    # Load Pyannote data
    with open(pyannote_path, 'r', encoding='utf-8') as f:
        pyannote_data = json.load(f)
    
    # Extract segments from Pyannote
    pyannote_segments = pyannote_data['segments']
    
    # Process WhisperX segments to extract words
    combined_output = []
    token_id = 0
    
    for segment in whisperx_data['segments']:
        if 'words' not in segment:
            continue
            
        for word_data in segment['words']:
            word = word_data['word']
            start = word_data['start']
            end = word_data['end']
            
            # Find the speaker for this word
            speaker = find_speaker_for_word(start, end, pyannote_segments)
            
            # Create token entry
            token_entry = {
                "token": word,
                "id": token_id,
                "speaker": speaker,
                "start": round(start, 2),
                "end": round(end, 2)
            }
            
            combined_output.append(token_entry)
            token_id += 1
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(combined_output, f, indent=4, ensure_ascii=False)
        print(f"Combined output saved to: {output_path}")
    
    return combined_output


def main():
    whisperx_path = r"C:\Users\nathanjruhmann\diarscription\docs\reference\audio\sample-b\newwhisper\diarscription-audio-sample-b.json"    
    pyannote_path = r"C:\Users\nathanjruhmann\diarscription\docs\reference\audio\sample-b\pyannote\diarscription-audio-sample-b.json"     
    output_path = r"C:\Users\nathanjruhmann\diarscription\docs\reference\audio\sample-b\newtoken.json"   
    
    try:
        result = combine_whisperx_pyannote(whisperx_path, pyannote_path, output_path)
        print(f"\nSuccessfully combined {len(result)} tokens")
        print(f"Speakers detected: {len(set(token['speaker'] for token in result))}")
        
        # Print first few tokens as preview
        print("\nFirst 5 tokens:")
        for token in result[:5]:
            print(f"  {token}")
            
    except FileNotFoundError as e:
        print(f"Error: Could not find file - {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()