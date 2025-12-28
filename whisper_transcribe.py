"""
Whisper Transcription Runner for Reachy Dance
Uses faster-whisper large-v3 for high-quality lyric timestamps.
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')


def download_audio(url: str, output_path: str) -> bool:
    """Download audio from YouTube URL."""
    import subprocess

    print(f"  [↓] Downloading audio...")
    print(f"      URL: {url}")

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-x", "--audio-format", "wav",
        "-o", output_path,
        "--no-playlist",
        url
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  [✗] Download failed: {result.stderr}")
        return False

    print(f"  [✓] Downloaded: {output_path}")
    return True


def transcribe_audio(audio_path: str, output_dir: str, name: str) -> dict:
    """Transcribe audio with faster-whisper large-v3."""
    from faster_whisper import WhisperModel

    print(f"\n  [→] Loading Whisper large-v3 model...")
    start_load = time.time()

    model = WhisperModel("large-v3", device="cpu", compute_type="int8")

    load_time = time.time() - start_load
    print(f"  [✓] Model loaded in {load_time:.1f}s")

    print(f"\n  [→] Transcribing: {audio_path}")
    print(f"      This may take a while...")

    start_transcribe = time.time()

    segments, info = model.transcribe(
        audio_path,
        word_timestamps=True,
        language="en"
    )

    # Collect all words with timestamps
    words = []
    segment_count = 0

    for segment in segments:
        segment_count += 1
        if segment_count % 10 == 0:
            print(f"      Processed {segment_count} segments...")

        for word in segment.words:
            words.append({
                'start': round(word.start, 2),
                'end': round(word.end, 2),
                'word': word.word.strip()
            })

    transcribe_time = time.time() - start_transcribe

    print(f"  [✓] Transcription complete: {len(words)} words in {transcribe_time:.1f}s")

    # Build result
    result = {
        'metadata': {
            'name': name,
            'audio_file': audio_path,
            'transcribed_at': datetime.now().isoformat(),
            'model': 'faster-whisper-large-v3',
            'language': info.language,
            'language_probability': round(info.language_probability, 3),
            'duration_sec': round(info.duration, 2),
            'word_count': len(words),
            'segment_count': segment_count,
            'load_time_sec': round(load_time, 1),
            'transcribe_time_sec': round(transcribe_time, 1)
        },
        'words': words
    }

    # Save outputs
    os.makedirs(output_dir, exist_ok=True)

    # Full JSON with all data
    json_path = os.path.join(output_dir, f"{name}_transcript.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  [✓] Saved: {json_path}")

    # Simple text transcript
    txt_path = os.path.join(output_dir, f"{name}_lyrics.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        current_line = []
        last_end = 0

        for w in words:
            # New line if gap > 1 second
            if w['start'] - last_end > 1.0 and current_line:
                f.write(' '.join(current_line) + '\n')
                current_line = []

            current_line.append(w['word'])
            last_end = w['end']

        if current_line:
            f.write(' '.join(current_line) + '\n')

    print(f"  [✓] Saved: {txt_path}")

    # Timestamped SRT-style output
    srt_path = os.path.join(output_dir, f"{name}_timed.txt")
    with open(srt_path, 'w', encoding='utf-8') as f:
        for w in words:
            f.write(f"[{w['start']:6.2f}s] {w['word']}\n")
    print(f"  [✓] Saved: {srt_path}")

    return result


def print_summary(result: dict):
    """Print transcription summary."""
    meta = result['metadata']
    words = result['words']

    print(f"\n{'─' * 50}")
    print(f"  TRANSCRIPTION SUMMARY")
    print(f"{'─' * 50}")
    print(f"  Name:     {meta['name']}")
    print(f"  Duration: {meta['duration_sec']:.1f}s")
    print(f"  Words:    {meta['word_count']}")
    print(f"  Language: {meta['language']} ({meta['language_probability']:.1%})")
    print(f"  Time:     {meta['transcribe_time_sec']:.1f}s")
    print(f"{'─' * 50}")

    # Show first 10 words as preview
    print(f"\n  Preview (first 10 words):")
    for w in words[:10]:
        print(f"    [{w['start']:6.2f}s] {w['word']}")
    print(f"    ...")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Transcribe audio with Whisper large-v3',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --url "https://youtube.com/watch?v=..." --name "song_name"
  %(prog)s --file audio.wav --name "song_name"
  %(prog)s --url "..." --name "song" --output-dir transcripts/
        """
    )

    parser.add_argument('--url', '-u', help='YouTube URL to download and transcribe')
    parser.add_argument('--file', '-f', help='Local audio file to transcribe')
    parser.add_argument('--name', '-n', required=True, help='Name for output files')
    parser.add_argument('--output-dir', '-o', default='transcripts', help='Output directory (default: transcripts/)')
    parser.add_argument('--keep-audio', action='store_true', help='Keep downloaded audio file')

    args = parser.parse_args()

    if not args.url and not args.file:
        parser.error("Either --url or --file is required")

    print()
    print("═" * 50)
    print("  WHISPER TRANSCRIPTION RUNNER")
    print("  Model: faster-whisper large-v3")
    print("═" * 50)
    print()
    print(f"  Name:       {args.name}")
    print(f"  Output dir: {args.output_dir}")

    audio_path = None
    temp_audio = False

    try:
        # Get audio file
        if args.url:
            print(f"  Source:     YouTube URL")
            audio_path = os.path.join(args.output_dir, f"{args.name}_audio.wav")
            os.makedirs(args.output_dir, exist_ok=True)

            if not download_audio(args.url, audio_path):
                return 1

            temp_audio = not args.keep_audio
        else:
            print(f"  Source:     Local file")
            audio_path = args.file

            if not os.path.exists(audio_path):
                print(f"  [✗] File not found: {audio_path}")
                return 1

        # Transcribe
        result = transcribe_audio(audio_path, args.output_dir, args.name)

        # Summary
        print_summary(result)

        # Cleanup temp audio
        if temp_audio and os.path.exists(audio_path):
            os.remove(audio_path)
            print(f"  [✓] Cleaned up temp audio")

        print(f"  [✓] Done!\n")
        return 0

    except KeyboardInterrupt:
        print(f"\n  [!] Interrupted by user")
        return 130
    except Exception as e:
        print(f"\n  [✗] Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
