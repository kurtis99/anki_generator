import spacy
import sys
import hunspell


HUNSPELL = hunspell.HunSpell('/usr/share/hunspell/de_DE.dic', '/usr/share/hunspell/de_DE.aff')

SEPARABLE_PREFIXES = {
    "ab", "an", "auf", "aus", "bei", "dar", "ein", "empor", "entgegen",
    "entlang", "entzwei", "fort", "gegenüber", "her", "hin", "hinter",
    "los", "mit", "nach", "nieder", "vor", "weg", "weiter", "wider",
    "zu", "zurück", "zusammen"
}

# Manual corrections for irregular or poorly lemmatized forms
MANUAL_LEMMAS = {
    "muss": "müssen",
    "musst": "müssen",
    "müssen": "müssen",
    "bin": "sein",
    "bist": "sein",
    "ist": "sein",
    "sind": "sein",
    "seid": "sein",
    "war": "sein",
    "warst": "sein",
    "waren": "sein",
    "habe": "haben",
    "hast": "haben",
    "hat": "haben",
    "habt": "haben",
    "wird": "werden",
    "werde": "werden",
    "wirst": "werden",
    "wollen": "wollen",
    "will": "wollen",
    "möchte": "mögen",
    "möchtest": "mögen",
    "möchten": "mögen",
    "mögt": "mögen",
    "mag": "mögen",
    # Add more as needed
}

import spacy
import hunspell

# Common separable prefixes in German
SEPARABLE_PREFIXES = {
    "ab", "an", "auf", "aus", "bei", "dar", "ein", "empor", "entgegen",
    "entlang", "entzwei", "fort", "gegenüber", "her", "hin", "hinter",
    "los", "mit", "nach", "nieder", "vor", "weg", "weiter", "wider",
    "zu", "zurück", "zusammen"
}

# Manual corrections for irregular verbs and auxiliaries
MANUAL_LEMMAS = {
    "muss": "müssen", "musst": "müssen", "müssen": "müssen",
    "bin": "sein", "bist": "sein", "ist": "sein", "sind": "sein", "seid": "sein",
    "war": "sein", "warst": "sein", "waren": "sein",
    "habe": "haben", "hast": "haben", "hat": "haben", "habt": "haben",
    "werde": "werden", "wird": "werden", "wirst": "werden",
    "will": "wollen", "wollen": "wollen",
    "möchte": "mögen", "möchtest": "mögen", "möchten": "mögen", "mögt": "mögen", "mag": "mögen",
}

# Initialize Hunspell with German dictionary
HUNSPELL = hunspell.HunSpell('/usr/share/hunspell/de_DE.dic', '/usr/share/hunspell/de_DE.aff')

def normalize_and_lemmatize_tokens(text: str, nlp: spacy.Language, debug_en: bool = False) -> set[str]:
    """
    Normalize German text by:
    - Reconstructing separable verbs (e.g., 'stehe ... auf' → 'aufstehen')
    - Lemmatizing all words
    - Correcting irregular verbs via manual mapping
    - Filtering out words not in Hunspell's dictionary
    """
    doc = nlp(text)

    output = set()
    skip_indices = set()

    for i, token in enumerate(doc):
        if i in skip_indices:
            continue
        if len(token.lemma_) <= 2:
            continue

        print(f"{token.text:<12} POS: {token.pos_:<6}  Tag: {token.tag_:<6}  Lemma: {token.lemma_:<12}  Morph: {token.morph}")

        word_lower = token.text.lower()
        lemma = None

        # 1. Finite verb + particle → reconstruct (e.g., aufstehen)
        if token.pos_ == "VERB" and token.morph.get("VerbForm") == ["Fin"]:
            for offset in range(1, 4):
                j = i + offset
                if j < len(doc):
                    part_token = doc[j]
                    if part_token.tag_ == "PTKVZ":
                        lemma = part_token.text + token.lemma_
                        skip_indices.add(j)
                        break
            if not lemma:
                lemma = MANUAL_LEMMAS.get(word_lower, token.lemma_)

        # 2. Infinitives or participles (joined separable verbs)
        elif token.pos_ == "VERB" and token.morph.get("VerbForm") in (["Inf"], ["Part"]):
            lemma = token.lemma_
            if not any(lemma.startswith(p) for p in SEPARABLE_PREFIXES):
                lemma = MANUAL_LEMMAS.get(word_lower, lemma)

        # 3. Regular word
        elif token.is_alpha:
            lemma = MANUAL_LEMMAS.get(word_lower, token.lemma_)

        elif token.is_stop:
            continue

        # 4. Non-alphabetic (punctuation, numbers)
        else:
            continue

        # Final check: only add if it's in dictionary or punctuation
        if lemma.isalpha():
            if token.pos_ == "NOUN":
                lemma = lemma.capitalize()
            if HUNSPELL.spell(lemma):
                output.add(lemma)
        else:
            continue

    return output


# Load the German model (can also use "de_core_news_md" or "lg" for better accuracy)
nlp = spacy.load("de_core_news_lg")

text = sys.argv[-1]

doc = normalize_and_lemmatize_tokens(text, nlp, True)
print(doc)

#for token in doc:
#    print(f"{token.text:<12} POS: {token.pos_:<6}  Tag: {token.tag_:<6}  Lemma: {token.lemma_:<12}  Morph: {token.morph}")

