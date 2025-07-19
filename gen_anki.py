import os
import csv
import sys
from openai import OpenAI
from typing import List

# CONFIG
INPUT_FILE = "test_words.txt"
OUTPUT_FILE = "anki_cards.csv"
BATCH_SIZE = 5  # Number of words per request

# Load API key and initialize client
api_key = os.getenv("API_KEY")
if not api_key:
    print("❌ Error: API_KEY environment variable not set.")
    sys.exit(1)
client = OpenAI(api_key=api_key)

# Supported models
SUPPORTED_MODELS = [
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-3.5-turbo"
]

# Ask user to select model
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

# Create prompt from a batch of words
def build_prompt(words: List[str]) -> str:
    prompt = (
        "For each of the following German words:\n"
        "1. Give 1–3 possible English translations (if multiple meanings exist, choose common ones)\n"
        "2. Provide one example sentence in German using the word\n"
        "3. Translate that sentence into English\n\n"
        "Output format (one per line):\n"
        "Word;Translation(s);German sentence;English sentence\n\n"
    )
    prompt += "\n".join(words)
    return prompt

# Parse the GPT response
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

def main():
    model = select_model()

    # Load input words
    with open(INPUT_FILE, encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]

    all_rows = []
    for i in range(0, len(words), BATCH_SIZE):
        batch = words[i:i+BATCH_SIZE]
        print(f"🔄 Processing batch: {batch}")

        prompt = build_prompt(batch)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            content = response.choices[0].message.content
            batch_rows = parse_response(content)
            all_rows.extend(batch_rows)
        except Exception as e:
            print(f"❌ Error in batch {batch}: {e}")
            for word in batch:
                all_rows.append([word, "ERROR", "ERROR", "ERROR"])

    # Write to CSV
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, delimiter=";")
        writer.writerow(["German Word", "English", "German Example", "English Example"])
        writer.writerows(all_rows)

    print(f"\n✅ Done! Output saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()

