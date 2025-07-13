#!/usr/bin/env python3
"""
ocr_new_words.py

Usage:
    python ocr_new_words.py /path/to/images --lang deu [--known words.txt]

The script will:
  • OCR every image in the directory (using selected language)
  • Collect a case-insensitive set of words
  • Print the words that weren’t in the known-words file
  • Append the new words to that file (creating it if needed)
"""

import argparse
import re
import sys
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps


def write_txt(img_path: Path, in_txt: str) -> None:
    img_path = img_path.with_suffix(".log")
    with open(img_path, "w") as fd:
        fd.write(in_txt)


# ---------- OCR helper ------------------------------------------------------ #
def ocr_image(img_path: Path, lang: str) -> str:
    """
    Run Tesseract on an image.
    We invert dark-background screenshots to improve accuracy.
    """
    img = Image.open(img_path)
    gray = ImageOps.grayscale(img)
    inverted = ImageOps.invert(gray)
    custom_cfg = f"--oem 3 --psm 6 -l {lang}"
    out_txt = pytesseract.image_to_string(inverted, config=custom_cfg)
    write_txt(img_path, out_txt)
    return out_txt


# ---------- Word handling helpers ------------------------------------------ #
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿäöüÄÖÜß']+")

def extract_words(text: str) -> set[str]:
    """Return a lowercase set of words found in *text*."""
    return {w.lower() for w in WORD_RE.findall(text)}


def load_known_words(path: Path) -> set[str]:
    """Load known words (one per line).  Return empty set if the file is absent."""
    if not path.exists():
        return set()
    return {line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def save_known_words(path: Path, words: set[str]) -> None:
    """Overwrite *path* with the sorted list of words."""
    path.write_text("\n".join(sorted(words)), encoding="utf-8")


# ---------- Main ------------------------------------------------------------ #
def main() -> None:
    parser = argparse.ArgumentParser(description="OCR images → list new words")
    parser.add_argument("imagedir", type=Path, help="Directory containing images")
    parser.add_argument("--known", type=Path, default=Path("known_words.txt"),
                        help="File that stores the persistent word list (default: known_words.txt)")
    parser.add_argument("--lang", type=str, default="eng",
                        help="Tesseract OCR language (e.g., 'deu' for German, 'eng' for English)")
    args = parser.parse_args()

    if not args.imagedir.is_dir():
        sys.exit(f"Error: {args.imagedir} is not a directory")

    nlp = spacy.load("de_core_news_sm")

    extracted_words: set[str] = set()
    for img_path in sorted(args.imagedir.iterdir()):
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}:
            continue  # skip non-image files
        try:
            text = ocr_image(img_path, args.lang)
            raw_words = extract_words(text)

            doc = nlp(" ".join(raw_words))
            lemmatized = {token.lemma_.lower() for token in doc if token.lemma_.isalpha()}
            extracted_words |= lemmatized
        except Exception as exc:
            print(f"[WARN] Skipping {img_path.name}: {exc}", file=sys.stderr)

    known_words = load_known_words(args.known)
    new_words = extracted_words - known_words

    if new_words:
        print("New words:")
        for w in sorted(new_words):
            print(" ", w)
        save_known_words(args.known, known_words | new_words)
    else:
        print("No new words found 👌")

if __name__ == "__main__":
    main()
