"""Structured problem solving: extract facts from text into JSON that must validate against a JSON Schema.

The schema is generated per record (random subset/order of typed fields: string, integer with bounds, number,
boolean, enum, array of strings with minItems, nested object), the text verbalises a random entity, and the response is
the JSON object. The checker parses the schema back out of the prompt, validates with ``jsonschema`` (Draft 2020-12)
and requires exact equality with the gold object (so a schema-valid but wrong extraction fails). Some records add a
derived field (e.g. ``total_price = unit_price * quantity``) to require a reasoning step, re-computed by the checker.
"""
from __future__ import annotations

import json
import random
from typing import Any, Dict

from .base import NAMES, pick, pseudo_word

CITIES = ["Lisbon", "Nairobi", "Osaka", "Lima", "Oslo", "Cairo", "Hanoi", "Quito", "Perth", "Dakar"]


def structured(rng: random.Random, lvl: int) -> Dict[str, Any]:
    kind = pick(rng, ["person", "product", "event"])
    if kind == "person":
        e = {"name": pick(rng, NAMES) + " " + pseudo_word(rng), "age": rng.randint(18, 90), "city": pick(rng, CITIES),
             "member": rng.random() < 0.5, "role": pick(rng, ["engineer", "teacher", "nurse", "chef", "pilot"]),
             "languages": rng.sample(["English", "Spanish", "Urdu", "Hindi", "French", "Swahili", "Japanese"], rng.randint(1, 3))}
        text = (f"{e['name']} is a {e['age']}-year-old {e['role']} based in {e['city']} who speaks {' and '.join(e['languages'])}. "
                f"{'They are' if e['member'] else 'They are not'} a registered member.")
        props = {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 130}, "city": {"type": "string"},
                 "member": {"type": "boolean"}, "role": {"type": "string", "enum": ["engineer", "teacher", "nurse", "chef", "pilot"]},
                 "languages": {"type": "array", "items": {"type": "string"}, "minItems": 1}}
    elif kind == "product":
        qty, unit = rng.randint(1, 20), rng.randint(1, 400) / pick(rng, [1, 2, 4])
        e = {"sku": f"{pseudo_word(rng).upper()[:4]}-{rng.randint(100, 999)}", "unit_price": unit, "quantity": qty,
             "in_stock": rng.random() < 0.7, "category": pick(rng, ["tools", "garden", "kitchen", "toys"]),
             "dimensions": {"width_cm": rng.randint(1, 100), "height_cm": rng.randint(1, 100)}}
        text = (f"Order line: {qty} units of item {e['sku']} from the {e['category']} category at {unit:g} each. "
                f"Each unit measures {e['dimensions']['width_cm']} cm wide by {e['dimensions']['height_cm']} cm high. "
                f"The item is {'currently in stock' if e['in_stock'] else 'out of stock'}.")
        props = {"sku": {"type": "string", "pattern": "^[A-Z]{2,4}-[0-9]{3}$"}, "unit_price": {"type": "number", "minimum": 0},
                 "quantity": {"type": "integer", "minimum": 1}, "in_stock": {"type": "boolean"},
                 "category": {"type": "string", "enum": ["tools", "garden", "kitchen", "toys"]},
                 "dimensions": {"type": "object", "properties": {"width_cm": {"type": "integer"}, "height_cm": {"type": "integer"}},
                                "required": ["width_cm", "height_cm"], "additionalProperties": False}}
        if rng.random() < 0.5:
            e["total_price"] = unit * qty
            props["total_price"] = {"type": "number", "description": "unit_price multiplied by quantity"}
    else:
        e = {"title": f"{pseudo_word(rng)} {pick(rng, ['Summit', 'Fair', 'Workshop', 'Concert'])}", "city": pick(rng, CITIES),
             "date": f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}", "capacity": rng.randint(20, 5000),
             "online": rng.random() < 0.3, "speakers": rng.sample(NAMES, rng.randint(1, 3))}
        text = (f"The {e['title']} takes place in {e['city']} on {e['date']} with room for {e['capacity']} attendees. "
                f"Speakers: {', '.join(e['speakers'])}. {'It is also streamed online.' if e['online'] else 'There is no online stream.'}")
        props = {"title": {"type": "string"}, "city": {"type": "string"}, "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                 "capacity": {"type": "integer", "minimum": 1}, "online": {"type": "boolean"},
                 "speakers": {"type": "array", "items": {"type": "string"}, "minItems": 1}}
    keys = list(props)
    rng.shuffle(keys)
    schema = {"type": "object", "properties": {k: props[k] for k in keys}, "required": sorted(keys), "additionalProperties": False}
    q = (f"Extract the information from the text into a JSON object that validates against the schema.\n"
         f"SCHEMA: {json.dumps(schema, sort_keys=True)}\nTEXT: {text}\nReturn only the JSON object.")
    return {"task": f"json_{kind}", "template": f"struct.{kind}.{'derived' if 'total_price' in e else 'plain'}", "prompt": q,
            "response": json.dumps(e, sort_keys=True), "spec": {"gold": e}, "difficulty": lvl}
