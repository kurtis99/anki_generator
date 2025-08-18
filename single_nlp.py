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

import sys
import spacy

from lemmatize import normalize_and_lemmatize_tokens

def main():
    text = sys.argv[-1]
    nlp = spacy.load("de_core_news_lg")
    #nlp = spacy.load("de_core_news_md")

    valid_words = normalize_and_lemmatize_tokens(text, nlp, True)
    print(valid_words)


if __name__ == "__main__":
    main()
