import spacy

nlp = spacy.load("de_core_news_sm")


known_words = set()
filtered = set()

with open("known_words.txt", "r") as fd:
    for line in fd.readlines():
        print(line)
        known_words.add(line.strip())
        doc = nlp(line)
        print(len(doc))
        filtered.add(doc[0].lemma_.strip())

diff_words = known_words - filtered
diff_words2 = filtered - known_words



print(sorted(diff_words))
print(sorted(diff_words2))
