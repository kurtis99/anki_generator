import os
import openai
import csv


# Load API key from environment variable
api_key = os.getenv("API_KEY")
if not api_key:
    print("❌ Error: API_KEY environment variable not set.")
    sys.exit(1)

openai.api_key = api_key

INPUT_FILE = "test_words.txt"
OUTPUT_FILE = "anki_cards.csv"

def get_translation_and_example(word: str) -> tuple[str, str, str]:
    prompt = (
        f"Please translate the German word '{word}' into English. "
        f"Then provide one example sentence in German using that word, "
        f"and an English translation of that sentence."
    )

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
    )

    content = response['choices'][0]['message']['content']

    # Try to parse 3 parts from response
    lines = content.strip().split('\n')
    translation = ""
    german_sentence = ""
    english_sentence = ""
    for line in lines:
        if line.lower().startswith("translation"):
            translation = line.split(":")[-1].strip()
        elif line.lower().startswith("example sentence") or line.lower().startswith("german sentence"):
            german_sentence = line.split(":")[-1].strip()
        elif "english translation" in line.lower():
            english_sentence = line.split(":")[-1].strip()

    return translation, german_sentence, english_sentence

def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, delimiter=";")
        writer.writerow(["German Word", "English", "German Example", "English Example"])

        for word in words:
            print(f"Processing '{word}'...")
            translation, g_sentence, e_sentence = get_translation_and_example(word)
            writer.writerow([word, translation, g_sentence, e_sentence])

    print(f"\n✅ Finished. Output saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()

