"""Multilingual reasoning: fully templated word problems (prompt AND reasoning in the target language), 9 languages.

Unlike the legacy ``synth`` wrapper approach (English problem + translated instruction), here the whole record is in
the target language, so the checker can require (a) the arithmetic chain and final answer to be correct and (b) a
language-ID check (:mod:`.langid`, script + stop-word profile) to classify both prompt and response as the target
language. Templates were written by hand; they are fluent but simple -- this measures language-following on
arithmetic, not broad multilingual knowledge.
"""
from __future__ import annotations

import random
from typing import Any, Dict

from .base import NAMES, boxed, pick

LANGS = ["en", "es", "fr", "de", "pt", "it", "ru", "zh", "ar"]

T = {
    "en": {"items": ["apples", "pencils", "books"], "final": "Final answer",
           "buy": "{n} buys {k} {it} for {p} dollars each and pays with a {b} dollar note. How much change does {n} get?",
           "buy_s": ["The cost is {k} × {p} = {c} dollars.", "The change is {b} - {c} = {r} dollars."],
           "grow": "{n} has {a} {it} and gets {m} more every day for {d} days. How many {it} does {n} have in the end?",
           "grow_s": ["Over the days {n} gets {m} × {d} = {g} {it}.", "In total that is {a} + {g} = {t} {it}."]},
    "es": {"items": ["manzanas", "lápices", "libros"], "final": "Respuesta final",
           "buy": "{n} compra {k} {it} a {p} dólares cada uno y paga con un billete de {b} dólares. ¿Cuánto cambio recibe {n}?",
           "buy_s": ["El costo es {k} × {p} = {c} dólares.", "El cambio es {b} - {c} = {r} dólares."],
           "grow": "{n} tiene {a} {it} y recibe {m} más cada día durante {d} días. ¿Cuántos {it} tiene {n} al final?",
           "grow_s": ["En esos días {n} recibe {m} × {d} = {g} {it}.", "En total son {a} + {g} = {t} {it}."]},
    "fr": {"items": ["pommes", "crayons", "livres"], "final": "Réponse finale",
           "buy": "{n} achète {k} {it} à {p} euros chacun et paie avec un billet de {b} euros. Combien de monnaie {n} reçoit-il ?",
           "buy_s": ["Le prix est de {k} × {p} = {c} euros.", "La monnaie est de {b} - {c} = {r} euros."],
           "grow": "{n} a {a} {it} et en reçoit {m} de plus chaque jour pendant {d} jours. Combien de {it} {n} a-t-il à la fin ?",
           "grow_s": ["Pendant ces jours, {n} reçoit {m} × {d} = {g} {it}.", "Au total, cela fait {a} + {g} = {t} {it}."]},
    "de": {"items": ["Äpfel", "Bleistifte", "Bücher"], "final": "Endgültige Antwort",
           "buy": "{n} kauft {k} {it} für je {p} Euro und bezahlt mit einem {b}-Euro-Schein. Wie viel Wechselgeld bekommt {n}?",
           "buy_s": ["Die Kosten sind {k} × {p} = {c} Euro.", "Das Wechselgeld ist {b} - {c} = {r} Euro."],
           "grow": "{n} hat {a} {it} und bekommt jeden Tag {m} dazu, und zwar {d} Tage lang. Wie viele {it} hat {n} am Ende?",
           "grow_s": ["In diesen Tagen bekommt {n} {m} × {d} = {g} {it}.", "Insgesamt sind es {a} + {g} = {t} {it}."]},
    "pt": {"items": ["maçãs", "lápis", "livros"], "final": "Resposta final",
           "buy": "{n} compra {k} {it} por {p} reais cada e paga com uma nota de {b} reais. Quanto de troco {n} recebe?",
           "buy_s": ["O custo é {k} × {p} = {c} reais.", "O troco é {b} - {c} = {r} reais."],
           "grow": "{n} tem {a} {it} e ganha mais {m} por dia durante {d} dias. Quantos {it} {n} tem no final?",
           "grow_s": ["Nesses dias {n} ganha {m} × {d} = {g} {it}.", "No total são {a} + {g} = {t} {it}."]},
    "it": {"items": ["mele", "matite", "libri"], "final": "Risposta finale",
           "buy": "{n} compra {k} {it} a {p} euro l'uno e paga con una banconota da {b} euro. Quanto resto riceve {n}?",
           "buy_s": ["Il costo è di {k} × {p} = {c} euro.", "Il resto è di {b} - {c} = {r} euro."],
           "grow": "{n} ha {a} {it} e ne riceve altri {m} ogni giorno per {d} giorni. Quanti {it} ha {n} alla fine?",
           "grow_s": ["In questi giorni {n} riceve {m} × {d} = {g} {it}.", "In totale sono {a} + {g} = {t} {it}."]},
    "ru": {"items": ["яблок", "карандашей", "книг"], "final": "Окончательный ответ",
           "buy": "{n} покупает {k} {it} по {p} рублей за штуку и платит купюрой в {b} рублей. Сколько сдачи получит {n}?",
           "buy_s": ["Стоимость: {k} × {p} = {c} рублей.", "Сдача: {b} - {c} = {r} рублей."],
           "grow": "У {n} есть {a} {it}, и каждый день добавляется ещё {m} в течение {d} дней. Сколько {it} будет у {n} в конце?",
           "grow_s": ["За эти дни добавится {m} × {d} = {g} {it}.", "Всего получится {a} + {g} = {t} {it}."]},
    "zh": {"items": ["个苹果", "支铅笔", "本书"], "final": "最终答案",
           "buy": "{n}买了{k}{it}，每个{p}元，用一张{b}元的纸币付款。{n}应该找回多少钱？",
           "buy_s": ["总价是 {k} × {p} = {c} 元。", "找零是 {b} - {c} = {r} 元。"],
           "grow": "{n}有{a}{it}，在{d}天里每天再得到{m}{it}。最后{n}一共有多少？",
           "grow_s": ["这些天里{n}得到 {m} × {d} = {g}。", "一共是 {a} + {g} = {t}。"]},
    "ar": {"items": ["تفاحات", "أقلام", "كتب"], "final": "الإجابة النهائية",
           "buy": "يشتري {n} عدد {k} من ال{it} بسعر {p} دراهم للواحد ويدفع بورقة نقدية من فئة {b} دراهم. كم الباقي الذي يحصل عليه {n}؟",
           "buy_s": ["التكلفة هي {k} × {p} = {c} دراهم.", "الباقي هو {b} - {c} = {r} دراهم."],
           "grow": "لدى {n} عدد {a} من ال{it} ويحصل على {m} إضافية كل يوم لمدة {d} أيام. كم يصبح لدى {n} في النهاية؟",
           "grow_s": ["خلال هذه الأيام يحصل {n} على {m} × {d} = {g}.", "المجموع هو {a} + {g} = {t}."]},
}


def multilingual(rng: random.Random, lvl: int) -> Dict[str, Any]:
    lang = pick(rng, LANGS)
    t = T[lang]
    n, it = pick(rng, NAMES), pick(rng, t["items"])
    kind = pick(rng, ["buy", "grow"])
    if kind == "buy":
        k, p = rng.randint(2, 9 + 3 * lvl), rng.randint(2, 25)
        c = k * p
        b = pick(rng, [x for x in (50, 100, 200, 500, 1000) if x >= c])
        v = dict(n=n, it=it, k=k, p=p, c=c, b=b, r=b - c)
        gold = b - c
    else:
        a, m, d = rng.randint(1, 50), rng.randint(2, 12), rng.randint(2, 9 + lvl)
        v = dict(n=n, it=it, a=a, m=m, d=d, g=m * d, t=a + m * d)
        gold = a + m * d
    steps = [s.format(**v) for s in t[kind + "_s"]]
    return {"task": "multilingual", "lang": lang, "template": f"ml.{lang}.{kind}", "prompt": t[kind].format(**v),
            "response": "\n".join(steps) + "\n" + boxed(t["final"], str(gold)),
            "spec": {"gold": str(gold), "lang": lang, "step_check": True}, "difficulty": lvl}
