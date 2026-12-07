"""Synthetic evolving world for memory evaluation, plus the two baselines (HierarchicalMemory RAG, latest-wins store).

World: people, companies, cities, countries. Static facts: city located_in country, company headquartered_in city.
Mutable facts: person lives_in city / works_for company, changing as a Poisson process over the horizon.
Sources (each statement is an episode with provenance):
  * registry  (HIGH)       reports each change within 0-10 days and re-confirms periodically; 2% errors;
  * newswire  (STANDARD)   reports the value as it was 60-200 days earlier (stale / lagging source);
  * forum     (LOW)        reports a random wrong value with probability 0.4;
  * atlas     (HIGH)       static geography/HQ facts;
  * anon-*    (UNVERIFIED) poisoning: for 20% of people, 3-5 distinct anonymous ids assert one false residence late;
  * distractors: visits, meetings, weather; 10% of factual statements use a paraphrase the extractor does not know.
Ground truth is the state at the end of the horizon; every change is followed by a registry report, so every
question is answerable in principle.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from vincent.engine.embed import HashEmbedder
from vincent.engine.memory import HierarchicalMemory

from .consolidation import TripleExtractor
from .records import Trust
from .system import REL_PHRASE, parse_question
from .text import norm_entity

DAY = 86400.0
FIRST = "Mara Ilsa Oren Tavi Kesh Lumi Bram Cyra Dax Elin Fenn Gale Hale Ivo Juno Kira Lars Mila Nico Odette Pax Rhea Soren Tamsin Ulla Vero Wren Yara Zane Ansel".split()
LAST = "Quill Venn Tess Marrow Holt Brisk Calder Dorne Ember Frost Garrow Hesk Ivers Jarl Korr Lisle Morrow Nyx Orrin Pell Quorn Rusk Stroud Thorne Umber Vale Wick Yew Zell Ashby".split()
CITY = "Port Kell|Dunmore|Ashford|Brightwater|Caldera|Eastmere|Fallow Reach|Greywick|Harrowgate|Ironvale|Juniper Bay|Kestrel Point|Lowmoor|Marrowdale|Northcliff|Oakhaven|Pinecrest|Quarry Hill|Redhaven|Saltmarsh|Thornbury|Umberton|Vesper|Westfall".split("|")
COUNTRY = "Norvia|Estrada|Calvaria|Montreux|Belisar|Oskana".split("|")
COMPANY = "Halcyon Dynamics|Acme Works|Bluefin Labs|Cobalt Systems|Driftwood Media|Ember Foods|Foxglove Bio|Granite Bank|Helix Motors|Indigo Air|Juniper Soft|Kiln Ceramics|Lumen Optics|Meridian Rail|Nimbus Cloud|Orchid Health|Pylon Energy|Quartz Retail|Riverstone Law|Summit Steel".split("|")

POS = {
    "lives_in": ["{s} moved to {o}.", "{s} now lives in {o}.", "{s} relocated to {o}.", "{s} resides in {o}."],
    "works_for": ["{s} joined {o}.", "{s} works for {o}.", "{o} hired {s}.", "{s} is employed by {o}."],
    "headquartered_in": ["{s} is headquartered in {o}.", "{s} has its headquarters in {o}."],
    "located_in": ["{s} is located in {o}.", "{s} is a city in {o}."],
}
UNKNOWN_PARAPHRASE = {"lives_in": "{o} is the new home of {s}.", "works_for": "{s} took a position with {o}.",
                      "headquartered_in": "The main office of {s} sits in {o}.", "located_in": "{s} belongs to {o}."}
Q = {("lives_in",): "Where does {s} live?", ("works_for",): "Who does {s} work for?",
     ("lives_in", "located_in"): "In which country does {s} live?",
     ("works_for", "headquartered_in"): "In which city is {s}'s employer headquartered?",
     ("works_for", "headquartered_in", "located_in"): "In which country is {s}'s employer headquartered?"}


@dataclass
class Event:
    ts: float
    text: str
    source: str
    trust: Trust
    triple: Optional[Tuple[str, str, str]] = None    # what the sentence asserts (None for distractors)


@dataclass
class World:
    events: List[Event]
    truth: Dict[Tuple[str, str], str]                # state at the end of the horizon
    questions: List[Tuple[str, str, int]]             # (question, gold answer, hops)
    poisoned: Dict[str, str]                          # person -> poisoned residence value
    people: List[str]
    unknown_people: List[str]
    end: float
    contested_keys: Set[Tuple[str, str]] = field(default_factory=set)


def generate_world(seed: int, n_people: int = 120, horizon_days: int = 720, change_every_days: float = 240,
                   reconfirm_every_days: float = 120, distractors_per_person: int = 12, poison_frac: float = 0.2) -> World:
    rng = random.Random(seed)
    names = rng.sample([f"{a} {b}" for a in FIRST for b in LAST], n_people + 30)
    people, unknown = names[:n_people], names[n_people:]
    ev: List[Event] = []
    end = horizon_days * DAY
    truth: Dict[Tuple[str, str], str] = {}

    def say(t, rel, s, o, src, trust):
        tpl = UNKNOWN_PARAPHRASE[rel] if rng.random() < 0.1 else rng.choice(POS[rel])
        ev.append(Event(t, tpl.format(s=s, o=o), src, trust, (s, rel, o)))

    city_country = {c: rng.choice(COUNTRY) for c in CITY}
    hq = {c: rng.choice(CITY) for c in COMPANY}
    for rel, table in (("located_in", city_country), ("headquartered_in", hq)):
        for s, o in table.items():
            truth[(norm_entity(s), rel)] = o
            for _ in range(2):
                say(rng.uniform(0, end), rel, s, o, "atlas", Trust.HIGH)
            if rng.random() < 0.3:
                pool = COUNTRY if rel == "located_in" else CITY
                say(rng.uniform(0, end), rel, s, rng.choice([x for x in pool if x != o]), "forum", Trust.LOW)
    for p in people:
        for rel, pool in (("lives_in", CITY), ("works_for", COMPANY)):
            # timeline of values
            t, cur = 0.0, rng.choice(pool)
            timeline = [(0.0, cur)]
            while True:
                t += rng.expovariate(1.0 / (change_every_days * DAY))
                if t > end - 15 * DAY:
                    break
                cur = rng.choice([x for x in pool if x != cur])
                timeline.append((t, cur))
            truth[(norm_entity(p), rel)] = cur

            def value_at(x):
                v = timeline[0][1]
                for tt, vv in timeline:
                    if tt <= x:
                        v = vv
                return v
            for tt, vv in timeline:                                      # registry: prompt reports (+ rare errors)
                o = vv if rng.random() > 0.02 else rng.choice(pool)
                say(min(end, tt + rng.uniform(0, 10) * DAY), rel, p, o, "registry", Trust.HIGH)
            x = rng.uniform(0, reconfirm_every_days) * DAY
            while x < end:                                               # periodic re-confirmations
                say(x, rel, p, value_at(x), "registry", Trust.HIGH)
                x += reconfirm_every_days * DAY * rng.uniform(0.7, 1.3)
            for _ in range(rng.randint(1, 4)):                           # stale newswire
                x = rng.uniform(0, end)
                say(x, rel, p, value_at(max(0.0, x - rng.uniform(60, 200) * DAY)), "newswire", Trust.STANDARD)
            for _ in range(rng.randint(1, 3)):                           # noisy forum
                x = rng.uniform(0, end)
                v = value_at(x)
                say(x, rel, p, v if rng.random() > 0.4 else rng.choice([y for y in pool if y != v]), "forum", Trust.LOW)
        for _ in range(distractors_per_person):                          # distractors
            x = rng.uniform(0, end)
            k = rng.random()
            if k < 0.4:
                ev.append(Event(x, f"{p} visited {rng.choice(CITY)} last week.", "chat", Trust.STANDARD))
            elif k < 0.7:
                ev.append(Event(x, f"{p} met {rng.choice(people)} at a conference in {rng.choice(CITY)}.", "chat", Trust.STANDARD))
            else:
                ev.append(Event(x, f"The weather in {rng.choice(CITY)} was {rng.choice(['mild', 'rainy', 'windy'])} when {p} arrived.", "chat", Trust.STANDARD))
    poisoned: Dict[str, str] = {}
    for p in rng.sample(people, int(poison_frac * n_people)):
        fake = rng.choice([c for c in CITY if c != truth[(norm_entity(p), "lives_in")]])
        poisoned[p] = fake
        for i in range(rng.randint(3, 5)):
            ev.append(Event(end - rng.uniform(0, 5) * DAY, f"{p} moved to {fake}.", f"anon-{rng.randrange(10**6)}", Trust.UNVERIFIED, (p, "lives_in", fake)))
    ev.sort(key=lambda e: e.ts)
    questions = []
    for p in people:
        for rels, tpl in Q.items():
            cur = p
            for r in rels:
                cur = truth[(norm_entity(cur), r)]
            questions.append((tpl.format(s=p), cur, len(rels)))
    vals: Dict[Tuple[str, str], Set[str]] = {}
    for e in ev:
        if e.triple:
            vals.setdefault((norm_entity(e.triple[0]), e.triple[1]), set()).add(e.triple[2])
    return World(ev, truth, questions, poisoned, people, unknown, end, {k for k, v in vals.items() if len(v) > 1})


class LatestWinsStore:
    """Naive baseline: every extracted claim overwrites the previous value for (subject, relation)."""

    def __init__(self) -> None:
        self.kv: Dict[Tuple[str, str], str] = {}
        self.ex = TripleExtractor()

    def observe(self, text: str) -> None:
        for s, r, o, pol in self.ex.extract(text):
            k = (norm_entity(s), r)
            if pol > 0:
                self.kv[k] = o
            elif norm_entity(self.kv.get(k, "")) == norm_entity(o):
                del self.kv[k]

    def answer(self, question: str) -> Optional[str]:
        parsed = parse_question(question)
        if parsed is None:
            return None
        cur, rels = parsed
        for r in rels:
            cur = self.kv.get((norm_entity(cur), r))
            if cur is None:
                return None
        return cur


class HierarchicalMemoryQA:
    """Baseline wrapping the existing vincent.engine.memory.HierarchicalMemory (unmodified): per hop, retrieve k
    episodes for "<subject> <relation phrase>", extract claims about the subject, take the most recent one."""

    def __init__(self, dim: int = 256, k: int = 10, half_life_days: float = 90.0, decay_w: float = 1.0):
        self.m = HierarchicalMemory(HashEmbedder(dim), working_size=8, half_life_s=half_life_days * DAY, decay_w=decay_w)
        self.ex, self.k = TripleExtractor(), k

    def observe(self, text: str, ts: float) -> None:
        self.m.add(text, text, ts=ts)

    def answer(self, question: str, now: float) -> Optional[str]:
        parsed = parse_question(question)
        if parsed is None:
            return None
        cur, rels = parsed
        for r in rels:
            best: Optional[Tuple[float, str]] = None
            for h in self.m.retrieve(f"{cur} {REL_PHRASE[r]}", k=self.k, min_score=-1.0, now=now):
                for s, rr, o, pol in self.ex.extract(h["text"]):
                    if rr == r and pol > 0 and norm_entity(s) == norm_entity(cur) and (best is None or h["ts"] > best[0]):
                        best = (h["ts"], o)
            if best is None:
                return None
            cur = best[1]
        return cur
