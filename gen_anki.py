import csv
import os
import sys
from typing import List

import spacy
from openai import OpenAI

INPUT_FILE = "known_words.txt"
OUTPUT_FILE = "anki_cards.csv"
# INPUT_FILE = "test.txt"
# OUTPUT_FILE = "anki_test.csv"
BATCH_SIZE = 10

api_key = os.getenv("API_KEY")
if not api_key:
    print("❌ Error: API_KEY environment variable not set.")
    sys.exit(1)

client = OpenAI(api_key=api_key)

SUPPORTED_MODELS = ["gpt-4.1", "gpt-4o", "gpt-3.5-turbo"]


def select_model():
    print("Available models:")
    for i, model in enumerate(SUPPORTED_MODELS):
        print(f"{i + 1}) {model}")
    choice = input(f"Select model [1-{len(SUPPORTED_MODELS)}]: ").strip()
    try:
        return SUPPORTED_MODELS[int(choice) - 1]
    except Exception:
        print("❌ Invalid selection.")
        sys.exit(1)


def build_prompt(words: List[str]) -> str:
    prompt = (
        "For each of the following German words:\n"
        "1. Give 1–3 possible English translations\n"
        "2. Provide one German example sentence using the word\n"
        "3. Provide its English translation\n\n"
        "Format (one per line):\n"
        "Word;Translation(s);German sentence;English sentence\n\n"
    )
    prompt += "\n".join(words)
    return prompt


def parse_response(text: str) -> List[List[str]]:
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    rows = []
    for line in lines:
        parts = [p.strip() for p in line.split(";")]
        if len(parts) == 4:
            rows.append(parts)
        else:
            print(f"⚠️ Skipping malformed line: {line}")
    return rows


def load_existing_words() -> set:
    if not os.path.exists(OUTPUT_FILE):
        return set()

    articles = {"der", "die", "das"}

    with open(OUTPUT_FILE, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        next(reader, None)  # skip header
        words = set()
        for row in reader:
            if not row:
                continue
            word = row[0].strip()
            parts = word.split(maxsplit=1)
            if parts and parts[0].lower() in articles:
                word = parts[1] if len(parts) > 1 else ""
            if word:
                words.add(word)
        return words


def load_input_words() -> List[str]:
    with open(INPUT_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def add_article_if_noun(word: str, nlp: spacy.Language) -> str:
    doc = nlp(word)
    for token in doc:
        if token.pos_ == "NOUN":
            gender = token.morph.get("Gender")
            if "Masc" in gender:
                return f"der {word}"
            elif "Fem" in gender:
                return f"die {word}"
            elif "Neut" in gender:
                return f"das {word}"
    return word  # return unchanged if not a noun


def update_csv(all_new_rows, OUTPUT_FILE, nlp):
    data = []

    # 1. Read existing data (if file exists)
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, newline="", encoding="utf-8") as csvfile:
            reader = csv.reader(csvfile, delimiter=";")
            header = next(reader, None)  # skip header
            if header:
                data.extend(reader)

    # 2. Add new rows (with article if noun)
    for row in all_new_rows:
        word_with_article = add_article_if_noun(row[0], nlp)
        data.append([word_with_article] + row[1:])

    # 3. Deduplicate by German Word (first column)
    seen = set()
    unique_data = []
    for row in data:
        word = row[0].strip().lower()
        if word not in seen:
            seen.add(word)
            unique_data.append(row)

    # 4. Sort rows by the first column (German Word)
    unique_data.sort(key=lambda r: r[0].lower())

    # 5. Write everything back to file
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, delimiter=";")
        writer.writerow(["German Word", "English", "German Example", "English Example"])
        writer.writerows(unique_data)


def main():
    model = select_model()
    input_words = load_input_words()
    existing_words = load_existing_words()

    new_words = [w for w in input_words if w not in existing_words]
    if not new_words:
        print("✅ No new words to process.")
        return

    print(f"🆕 Found {len(new_words)} new word(s) to process.")
    all_new_rows = []

    for i in range(0, len(new_words), BATCH_SIZE):
        batch = new_words[i : i + BATCH_SIZE]
        print(f"🔄 Processing batch: {batch}")
        prompt = build_prompt(batch)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            content = response.choices[0].message.content
            new_rows = parse_response(content)
            all_new_rows.extend(new_rows)
        except Exception as e:
            print(f"❌ Error with batch {batch}: {e}")
            for word in batch:
                all_new_rows.append([word, "ERROR", "ERROR", "ERROR"])

    nlp = spacy.load("de_core_news_lg")

    update_csv(all_new_rows, OUTPUT_FILE, nlp)

    print(f"\n✅ Added {len(all_new_rows)} new word(s) to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
