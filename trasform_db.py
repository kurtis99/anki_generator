#!/usr/bin/env python3
"""
lemmatize_known_words.py

Usage:
    python lemmatize_known_words.py [--input known_words.txt]

This script:
  • Loads words from the known_words.txt file
  • Processes them with spaCy to extract lemmas
  • Overwrites the file with the lemmatized versions (sorted and lowercase)
"""

import argparse
from pathlib import Path

import spacy
from lemmatize import normalize_and_lemmatize_tokens


def main():
    parser = argparse.ArgumentParser(description="Lemmatize known_words.txt with spaCy")
    parser.add_argument("--input", type=Path, default=Path("known_words.txt"),
                        help="Path to known words file (default: known_words.txt)")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"[ERROR] File {args.input} not found.")
        return

    original_words = {
        line.strip()
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    print(f"Loaded {len(original_words)} words from {args.input}")

    nlp = spacy.load("de_core_news_lg")
    lemmatized_words = set()
    for word in original_words:
        normalized_word = normalize_and_lemmatize_tokens(word, nlp)
        if len(normalized_word) == 0:
            print(f"Zero normalization {word}")
            continue

        if (len(normalized_word) > 1):
            print(normalized_word)
#        print(word, normalized_word)
        normalized_word = normalized_word.pop()
        lemmatized_words.add(normalized_word)

    changed = original_words - lemmatized_words

    print(f"Changed words {len(changed)}: {sorted(changed)}")

    args.input.write_text("\n".join(sorted(lemmatized_words)), encoding="utf-8")
    print(f"Saved {len(lemmatized_words)} lemmatized words back to {args.input}")


if __name__ == "__main__":
    main()

