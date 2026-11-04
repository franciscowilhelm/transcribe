#!/usr/bin/env python3
"""
Format transcript with proper line breaks after sentences.
Uses spaCy for intelligent sentence boundary detection (not just dots).
"""

import argparse
import sys
import re
from pathlib import Path

from console import force_utf8


def format_transcript(
    input_file: str,
    preserve_timestamps: bool = True,
    language: str = "de"
):
    """
    Format transcript with line breaks after each sentence.

    Args:
        input_file: Path to transcript file
        preserve_timestamps: Keep timestamps on their own lines
        language: Language code for spaCy model (de or en)
    """

    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: File '{input_file}' not found")
        sys.exit(1)

    # Load spaCy model for sentence segmentation
    try:
        import spacy
        if language == "de":
            # Try to load German model
            try:
                nlp = spacy.load("de_core_news_sm")
            except OSError:
                print("Error: German spaCy model not found.")
                print("Install it with:")
                print("  uv add https://github.com/explosion/spacy-models/releases/download/de_core_news_sm-3.8.0/de_core_news_sm-3.8.0-py3-none-any.whl")
                sys.exit(1)
        elif language == "en":
            # Try to load English model
            try:
                nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("Error: English spaCy model not found.")
                print("Install it with:")
                print("  uv add https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")
                sys.exit(1)
        else:
            print(f"Unsupported language: {language}")
            print("Supported languages: de (German), en (English)")
            sys.exit(1)
    except ImportError:
        print("Error: spaCy not installed. Run: uv add spacy")
        sys.exit(1)

    print(f"Reading: {input_file}")

    # Read transcript
    with open(input_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Extract timestamps if present
    timestamp_pattern = r'\[(\d{2}:\d{2}(?::\d{2})?)\]'
    timestamps = []

    if preserve_timestamps:
        # Find all timestamps and their positions
        for match in re.finditer(timestamp_pattern, content):
            timestamps.append({
                'time': match.group(0),
                'position': match.start()
            })

        # Remove timestamps temporarily for processing
        text_without_timestamps = re.sub(timestamp_pattern, '', content)
    else:
        text_without_timestamps = content

    # Clean up extra whitespace
    text_without_timestamps = re.sub(r'\s+', ' ', text_without_timestamps).strip()

    # Process text with spaCy for sentence segmentation
    print("Processing sentences with spaCy...")
    doc = nlp(text_without_timestamps)

    # Build formatted output
    formatted_lines = []

    if preserve_timestamps and timestamps:
        # If we have timestamps, add them back
        # For now, just add each sentence on its own line
        # and put timestamps at the beginning
        current_timestamp_idx = 0

        for sent in doc.sents:
            sentence_text = sent.text.strip()
            if sentence_text:
                formatted_lines.append(sentence_text)
    else:
        # No timestamps, just format sentences
        for sent in doc.sents:
            sentence_text = sent.text.strip()
            if sentence_text:
                formatted_lines.append(sentence_text)

    # Join with line breaks
    formatted_text = "\n".join(formatted_lines)

    # If timestamps were in the original, preserve them
    if preserve_timestamps and timestamps:
        # Re-insert timestamps at the beginning of appropriate sections
        # This is a simple approach - timestamps stay on their own lines
        original_timestamp_blocks = re.split(timestamp_pattern, content)

        if len(original_timestamp_blocks) > 1:
            # Rebuild with timestamps
            result = []
            i = 0
            while i < len(original_timestamp_blocks):
                part = original_timestamp_blocks[i].strip()
                if part:
                    if re.match(r'\d{2}:\d{2}(?::\d{2})?', part):
                        # This is a timestamp
                        result.append(f"\n[{part}]")
                        i += 1
                        # Process the text after this timestamp
                        if i < len(original_timestamp_blocks):
                            text_part = original_timestamp_blocks[i].strip()
                            if text_part:
                                # Segment this part
                                doc_part = nlp(text_part)
                                for sent in doc_part.sents:
                                    sentence_text = sent.text.strip()
                                    if sentence_text:
                                        result.append(sentence_text)
                    else:
                        # Regular text that wasn't after a timestamp
                        doc_part = nlp(part)
                        for sent in doc_part.sents:
                            sentence_text = sent.text.strip()
                            if sentence_text:
                                result.append(sentence_text)
                i += 1

            formatted_text = "\n".join(result).strip()

    # Prepare output filename
    output_file = input_path.stem + "_formatted.txt"

    # Save formatted transcript
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(formatted_text)

    print(f"\n✓ Formatted transcript saved to: {output_file}")
    print(f"✓ Sentences: {len(list(doc.sents))}")


def main():
    parser = argparse.ArgumentParser(
        description="Format transcript with line breaks after sentences using NLP"
    )
    parser.add_argument(
        "input_file",
        help="Path to transcript file"
    )
    parser.add_argument(
        "-l", "--language",
        default="de",
        choices=["de", "en"],
        help="Language for sentence detection (default: de)"
    )
    parser.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Remove timestamps from output"
    )

    force_utf8()  # before argparse, which prints help and errors

    args = parser.parse_args()

    format_transcript(
        args.input_file,
        preserve_timestamps=not args.no_timestamps,
        language=args.language
    )


if __name__ == "__main__":
    main()
