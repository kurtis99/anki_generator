import spacy
import hunspell

try:
    from germalemma import GermaLemma
    _GERMALEMMA = GermaLemma()
except Exception:
    _GERMALEMMA = None

SEPARABLE_PREFIXES = {
    "ab", "an", "auf", "aus", "bei", "dar", "ein", "empor", "entgegen",
    "entlang", "entzwei", "fort", "gegenüber", "her", "hin", "hinter",
    "los", "mit", "nach", "nieder", "vor", "weg", "weiter", "wider",
    "zu", "zurück", "zusammen"
}

MANUAL_LEMMAS = {
    "muss": "müssen", "musst": "müssen", "müssen": "müssen",
    "bin": "sein", "bist": "sein", "ist": "sein", "sind": "sein", "seid": "sein",
    "war": "sein", "warst": "sein", "waren": "sein",
    "habe": "haben", "hast": "haben", "hat": "haben", "habt": "haben",
    "werde": "werden", "wird": "werden", "wirst": "werden",
    "will": "wollen", "wollen": "wollen",
    "möchte": "mögen", "möchtest": "mögen", "möchten": "mögen", "mögt": "mögen", "mag": "mögen",
}

HUNSPELL = hunspell.HunSpell('/usr/share/hunspell/de_DE.dic', '/usr/share/hunspell/de_DE.aff')

def _in_dict(word: str) -> bool:
    return (
        HUNSPELL.spell(word)
        or HUNSPELL.spell(word.lower())
        or HUNSPELL.spell(word.capitalize())
    )

def _suffix_try(word: str, suffixes: list[str]) -> str | None:
    w = word.lower()
    for suf in suffixes:
        if w.endswith(suf) and len(w) > len(suf) + 1:
            base = w[: -len(suf)]
            cand = base + "en"
            if _in_dict(cand):
                return cand
    return None

def _verb_lemma_fallback(token_text: str, spacy_lemma: str) -> str | None:
    if _GERMALEMMA is not None:
        cand = _GERMALEMMA.find_lemma(token_text, upos="VERB")
        if cand and _in_dict(cand):
            return cand

    # Common suffix patterns for German verbs
    patterns = [
        ["est"],  # arbeitest
        ["st"],   # gehst
        ["et"],   # arbeitet
        ["t"],    # geht
        ["e"],    # gehe
        ["test", "tet", "ten", "te"],  # weak preterite forms
    ]

    for group in patterns:
        got = _suffix_try(token_text, group)
        if got:
            return got

    if spacy_lemma and _in_dict(spacy_lemma):
        return spacy_lemma
    return None

def normalize_and_lemmatize_tokens(
    text: str,
    nlp: spacy.Language,
    *,
    debug_en: bool = False,
    exclude_person_names: bool = True,
    exclude_proper_nouns: bool = True,
    capitalize_nouns: bool = True,
    require_dict: bool = True,
) -> set[str]:
    doc = nlp(text)
    output: set[str] = set()
    skip_indices: set[int] = set()

    for i, token in enumerate(doc):
        if debug_en:
            print(f"{token.text:<12} POS: {token.pos_:<6}  Tag: {token.tag_:<6}  Lemma: {token.lemma_:<12}  Morph: {token.morph}")

        if i in skip_indices or not token.text.strip():
            continue

        if exclude_person_names and token.ent_type_ in {"PER", "PERSON"}:
            continue
        if exclude_proper_nouns and token.pos_ == "PROPN":
            continue

        if len(token.lemma_) <= 2 and not token.is_alpha:
            continue

        word_lower = token.text.lower()
        lemma: str | None = None

        if token.pos_ == "VERB" and token.morph.get("VerbForm") == ["Fin"]:
            for offset in range(1, 9):
                j = i + offset
                if j < len(doc) and doc[j].tag_ == "PTKVZ":
                    lemma = doc[j].text + token.lemma_
                    skip_indices.add(j)
                    break
            if not lemma:
                lemma = MANUAL_LEMMAS.get(word_lower, token.lemma_)

        elif token.pos_ == "VERB" and token.morph.get("VerbForm") in (["Inf"], ["Part"]):
            lemma = token.lemma_
            if not any(lemma.startswith(p) for p in SEPARABLE_PREFIXES):
                lemma = MANUAL_LEMMAS.get(word_lower, lemma)

        elif token.is_alpha:
            lemma = MANUAL_LEMMAS.get(word_lower, token.lemma_)
        else:
            continue

        if capitalize_nouns and token.pos_ == "NOUN" and lemma and lemma.isalpha():
            lemma = lemma.capitalize()

        if token.pos_ == "VERB":
            need_fallback = not lemma or lemma.lower() == token.text.lower() or (require_dict and lemma.isalpha() and not _in_dict(lemma))
            if need_fallback:
                fb = _verb_lemma_fallback(token.text, lemma or token.lemma_)
                if fb:
                    lemma = fb

        if require_dict and lemma and lemma.isalpha() and not _in_dict(lemma):
            continue

        if lemma:
            output.add(lemma)

    return output
