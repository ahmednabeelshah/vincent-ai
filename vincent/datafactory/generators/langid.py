"""Tiny dependency-free language identifier used by the multilingual checker.

Rule: (1) script majority over letters -- Han -> zh, Arabic -> ar, Cyrillic -> ru, Devanagari -> hi; (2) for Latin
script, score = number of tokens in each language's closed-class stop-word list (articles, prepositions, auxiliaries,
pronouns) plus diacritic cues; argmax wins, ties / zero evidence -> "unk". Closed-class words are the most frequent
and least topic-dependent tokens, which is why a few dozen per language separate the six Latin languages reliably on
sentence-length inputs. Not a general-purpose detector (no Dutch, Catalan, ...); it is a checker for our templates.
"""
from __future__ import annotations

import re
from collections import Counter

STOP = {
    "en": "the a an and of to is are has have for with each how many much does do in on at by that this it every more end total over".split(),
    "es": "el la los las un una y de del en por con cada cuánto cuántos tiene recibe es son al final más durante días paga".split(),
    "fr": "le la les un une et de des du en pour avec chaque combien a est il elle au fin plus pendant jours paie cela fait".split(),
    "de": "der die das ein eine und von mit für jeden wie viel viele hat ist sind am ende es insgesamt tage lang bekommt zwar".split(),
    "pt": "o a os as um uma e de do da em por com cada quanto quantos tem é são no final mais durante dias paga troco nesses".split(),
    "it": "il lo la i gli le un una e di del della in per con ogni quanto quanti ha è sono alla fine altri giorni paga resto".split(),
}
CUES = {"es": "ñ¿¡", "fr": "çêèàù", "de": "äöüß", "pt": "ãõç", "it": "òì"}


def detect(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unk"
    sc: Counter = Counter()
    for c in letters:
        o = ord(c)
        if 0x4E00 <= o <= 0x9FFF:
            sc["zh"] += 1
        elif 0x0600 <= o <= 0x06FF:
            sc["ar"] += 1
        elif 0x0400 <= o <= 0x04FF:
            sc["ru"] += 1
        elif 0x0900 <= o <= 0x097F:
            sc["hi"] += 1
        else:
            sc["latin"] += 1
    script, n = sc.most_common(1)[0]
    if script != "latin":
        return script
    toks = re.findall(r"[^\W\d_]+", text.lower())
    score = Counter({l: sum(t in set(ws) for t in toks) for l, ws in STOP.items()})
    for l, cs in CUES.items():
        score[l] += sum(text.lower().count(c) for c in cs) * 0.5
    best = score.most_common(2)
    if not best or best[0][1] == 0 or (len(best) > 1 and best[0][1] == best[1][1]):
        return "unk"
    return best[0][0]
