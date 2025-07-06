#!/usr/bin/env python3

import re
import sys
from pathlib import Path

# ---------- Word handling helpers ------------------------------------------ #
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿäöüÄÖÜß']+")

def extract_words(text: str) -> set[str]:
    """Return a lowercase set of words found in *text*."""
    return {w for w in WORD_RE.findall(text)}

# ---------- Main ------------------------------------------------------------ #
def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python transcribe_youtube.py <YouTube_URL>")
        sys.exit(1)

    text = ""
    with open(sys.argv[-1], 'r') as fd:
        text = fd.read()

    extracted_words: set[str] = set()
    extracted_words |= extract_words(text)

    for w in sorted(extracted_words):
        print(f"{w}")


if __name__ == "__main__":
    main()
