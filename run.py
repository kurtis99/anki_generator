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

import fitz
import spacy
import hunspell

import pytesseract
from PIL import Image, ImageOps

from lemmatize import normalize_and_lemmatize_tokens

HUNSPELL = hunspell.HunSpell('/usr/share/hunspell/de_DE.dic', '/usr/share/hunspell/de_DE.aff')


def write_txt(img_path: Path, in_txt: str) -> None:
    img_path = img_path.with_suffix(".log")
    with open(img_path, "w") as fd:
        fd.write(in_txt)

def normalize_text(text: str) -> str:
    # Fix "anzu-   sehen" → "anzusehen"
    text = re.sub(r'-\s+', '', text)

    # Replace all remaining newlines with space
    text = re.sub(r'\n+', ' ', text)

    # Optionally: Normalize multiple spaces to one
    text = re.sub(r'\s+', ' ', text).strip()

    return text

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
    return normalize_text(out_txt)

def pdf_to_text(file_path: str) -> str:
    doc = fitz.open(file_path)
    for page in doc:
        print(page.get_text())
#    print(normalize_text("\n".join(page.get_text() for page in doc)))
    return normalize_text("\n".join(page.get_text() for page in doc))

def txt_to_text(file_path: str) -> str:
    with open(file_path, "r") as fd:
        return normalize_text(fd.read())

def extract_valid_lemmas(nlp: spacy.Language, text: str) -> set[str]:
    doc = nlp(text)
    valid_words = set()

    for token in doc:
        lemma = token.lemma_.lower()

        if (
            lemma.isalpha()             # only alphabetic words
            and not token.is_stop       # exclude stopwords (e.g., "und", "ist")
            and (HUNSPELL.spell(lemma) or HUNSPELL.spell(lemma.capitalize()) or HUNSPELL.spell(lemma.lower()))
            and len(lemma) > 1
        ):
            valid_words.add(lemma)
        #is_stop = token.is_stop
        #is_alpha = lemma.isalpha()
        #is_hunspell = HUNSPELL.spell(lemma)
        #print("Valid word: {} is_stop:{} is_alpha:{} is_hunspell:{}".format(lemma, is_stop, is_alpha, is_hunspell))

    return valid_words

def load_known_words(path: Path) -> set[str]:
    """Load known words (one per line).  Return empty set if the file is absent."""
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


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

    nlp = spacy.load("de_core_news_lg")

    extracted_words: set[str] = set()
    for img_path in sorted(args.imagedir.iterdir()):
        file_suffix = img_path.suffix.lower()
        if file_suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp", ".pdf", ".txt"}:
            continue  # skip non-image files
        try:
            print(f"Processing {img_path}")

            if file_suffix == ".txt":
                text = txt_to_text(img_path)
            elif file_suffix == ".pdf":
                text = pdf_to_text(img_path)
            else:
                text = ocr_image(img_path, args.lang)
            lemmatized = normalize_and_lemmatize_tokens(text, nlp)
            extracted_words |= lemmatized

            known_words = load_known_words(args.known)
            new_words = extracted_words - known_words

            if new_words:
                print("New words:")
                for w in sorted(new_words):
                    print(" ", w)
                save_known_words(args.known, known_words | new_words)
            else:
                print("No new words found 👌")

        except Exception as exc:
            print(f"[WARN] Skipping {img_path.name}: {exc}", file=sys.stderr)



if __name__ == "__main__":
    main()
