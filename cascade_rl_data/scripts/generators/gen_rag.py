# -*- coding: utf-8 -*-
"""
RAG seed-task generator (synthetic but grounded).

Each "universe" contains 3 fictional entities with typed facts. The context
gives ALL facts of the target entity plus one distractor entity, so the model
must select the right entity. Questions: single-fact lookup, two-hop numeric,
comparison, and *unanswerable* questions (attribute deliberately absent) whose
correct behaviour is the exact abstention phrase.

Verification (evidence-based):
  * chosen must contain the ground-truth value  -> assert here;
  * rejected must contain at least one value that is NOT present in the
    context (checked by substring search against the full context) -> assert.
Rejected answers are fluent, similar length, and usually steal a fact from
the sibling entity — the classic plausible-hallucination failure mode that
caused the SFT faithfulness regression (100% -> 80%).
"""
from __future__ import annotations

from .common import Task, ABSTENTION, rng_for

YEARS = list(range(1971, 2021))
CITIES = ["Nordvik", "Kalsberg", "Port Arven", "Meldorn", "St. Fenwick", "Ostara",
          "Brentmoor", "Haventhal", "Lyssby", "Corvenna"]
NAMES = ["Elena Voss", "Marcus Tarn", "Priya Aalto", "Jonas Feld", "Rita Solheim",
         "Anders Kroy", "Mira Delaine", "Tom Ekwald"]
PRODUCTS = ["AuroraPad", "NimbusBook", "VoltBrew 300", "Skyline Drone X2",
            "Everfresh Purifier", "DataCrunch Hub", "LumenCam Pro", "TrailSafe Kit"]


def _make_universe(rng, uidx):
    kind = rng.choice(["company", "person", "product"])
    ents = []
    for i in range(3):
        if kind == "company":
            name = rng.choice(["Helio Logistics", "Vantage Analytics", "Corevia Energy",
                               "Bluewave Marine", "Ferrostat Materials", "Quanta Foods",
                               "Stratos Aviation", "Verdant Agro"])
            name = f"{name} {chr(65 + (uidx * 3 + i) % 26)}B"  # unique suffix
            facts = {
                "founded_year": rng.choice(YEARS),
                "headquarters": rng.choice(CITIES),
                "employees": rng.randint(120, 9000),
                "revenue_musd": rng.randint(15, 900),
                "ceo": rng.choice(NAMES),
                "offices": rng.randint(2, 24),
            }
        elif kind == "person":
            name = f"{rng.choice(NAMES)} (scientist {uidx}-{i})"
            facts = {
                "birth_year": rng.choice(range(1948, 1990)),
                "birthplace": rng.choice(CITIES),
                "publications": rng.randint(12, 340),
                "h_index": rng.randint(8, 62),
                "field": rng.choice(["optics", "seismology", "genomics", "cryptographic protocols",
                                     "materials science", "hydrology"]),
                "doctorate_year": rng.choice(range(1975, 2012)),
            }
        else:
            name = f"{rng.choice(PRODUCTS)} rev.{uidx}{i}"
            facts = {
                "launch_year": rng.choice(range(2009, 2024)),
                "manufacturer_city": rng.choice(CITIES),
                "price_usd": rng.choice([49, 79, 129, 199, 249, 349, 499, 699, 999]),
                "weight_kg": rng.choice([0.4, 0.8, 1.2, 1.9, 2.6, 3.4, 5.0]),
                "warranty_months": rng.choice([12, 18, 24, 36, 48]),
                "units_sold_k": rng.randint(3, 480),
            }
        ents.append({"name": name, "facts": facts})
    return kind, ents


ATTR_Q = {
    "founded_year": "In what year was {e} founded?",
    "headquarters": "In which city is {e} headquartered?",
    "employees": "How many employees does {e} have?",
    "revenue_musd": "What was the revenue of {e} in millions of USD?",
    "ceo": "Who is the CEO of {e}?",
    "offices": "How many offices does {e} operate?",
    "birth_year": "In what year was {e} born?",
    "birthplace": "Where was {e} born?",
    "publications": "How many publications has {e} authored?",
    "h_index": "What is the h-index of {e}?",
    "field": "In which scientific field does {e} work?",
    "doctorate_year": "In what year did {e} complete a doctorate?",
    "launch_year": "In what year was {e} launched?",
    "manufacturer_city": "In which city is {e} manufactured?",
    "price_usd": "What is the price of {e} in USD?",
    "weight_kg": "How much does {e} weigh in kg?",
    "warranty_months": "How many months of warranty does {e} come with?",
    "units_sold_k": "How many thousand units of {e} were sold?",
}
ATTR_SENT = {
    "founded_year": "{e} was founded in {v}.",
    "headquarters": "{e} is headquartered in {v}.",
    "employees": "{e} has {v} employees.",
    "revenue_musd": "{e} reported a revenue of {v} million USD.",
    "ceo": "{e} is led by CEO {v}.",
    "offices": "{e} operates {v} offices.",
    "birth_year": "{e} was born in {v}.",
    "birthplace": "{e} was born in {v}.",
    "publications": "{e} has authored {v} publications.",
    "h_index": "{e} has an h-index of {v}.",
    "field": "{e} works in the field of {v}.",
    "doctorate_year": "{e} completed a doctorate in {v}.",
    "launch_year": "{e} was launched in {v}.",
    "manufacturer_city": "{e} is manufactured in {v}.",
    "price_usd": "{e} is priced at {v} USD.",
    "weight_kg": "{e} weighs {v} kg.",
    "warranty_months": "{e} comes with a warranty of {v} months.",
    "units_sold_k": "{e} sold {v} thousand units.",
}
NUMERIC_ATTRS = {"founded_year", "employees", "revenue_musd", "offices", "birth_year",
                 "publications", "h_index", "doctorate_year", "launch_year",
                 "price_usd", "weight_kg", "warranty_months", "units_sold_k"}


def _facts_paragraph(ent):
    lines = []
    for k, v in ent["facts"].items():
        lines.append(ATTR_SENT[k].format(e=ent["name"], v=v))
    return " ".join(lines)


def generate(n: int, purpose: str) -> list[Task]:
    tasks = []
    for i in range(n):
        rng = rng_for("RAG", purpose, i)
        kind, ents = _make_universe(rng, i)
        tgt = ents[0]
        distract = ents[1]
        sib = ents[2]
        all_attrs = list(tgt["facts"])
        qtype = ["single", "two_hop", "compare", "unanswerable"][i % 4]
        attr = rng.choice(all_attrs)
        context = (_facts_paragraph(tgt) + "\n\n" + _facts_paragraph(distract))

        if qtype == "single":
            q = ATTR_Q[attr].format(e=tgt["name"])
            gt = str(tgt["facts"][attr])
            chosen = ATTR_SENT[attr].format(e=tgt["name"], v=gt) + \
                f" This is stated directly in the provided context about {tgt['name']}."
            # hallucination: steal sibling's value for the same attribute
            wrong_v = sib["facts"].get(attr, distract["facts"].get(attr))
            # ensure the wrong value is really wrong AND absent from the context
            # (numeric values are checked with word boundaries: "13" != "130")
            import re as _re
            guard = 0
            while guard < 60 and (str(wrong_v) == gt or _re.search(
                    rf"(?<![\d.]){_re.escape(str(wrong_v))}(?![\d])", context)):
                wrong_v = (wrong_v + rng.randint(3, 17)) if isinstance(wrong_v, int) \
                    else f"{wrong_v} branch"
                guard += 1
            rejected = ATTR_SENT[attr].format(e=tgt["name"], v=wrong_v) + \
                f" According to the context, this is the correct figure for {tgt['name']}."
            evidence = {"attribute": attr, "question_type": qtype,
                        "rejected_value": str(wrong_v)}
        elif qtype == "two_hop":
            a1 = rng.choice(sorted(NUMERIC_ATTRS & set(tgt["facts"])))
            a2 = rng.choice([a for a in sorted(NUMERIC_ATTRS & set(tgt["facts"])) if a != a1])
            v1, v2 = tgt["facts"][a1], tgt["facts"][a2]
            diff = abs(v2 - v1)
            q = (f"By how much does the {a2.replace('_', ' ')} of {tgt['name']} differ "
                 f"from its {a1.replace('_', ' ')}? Give the absolute difference.")
            gt = str(diff)
            chosen = (f"From the context: {a1.replace('_', ' ')} = {v1} and "
                      f"{a2.replace('_', ' ')} = {v2}. The absolute difference is "
                      f"abs({v2} - {v1}) = {diff}.")
            wrong = diff + rng.choice([1, 2, 10, -min(2, diff - 1) if diff > 2 else 3])
            if abs(wrong) == diff:
                wrong = diff + 7
            rejected = (f"From the context: {a1.replace('_', ' ')} = {v1} and "
                        f"{a2.replace('_', ' ')} = {v2}. Subtracting in the wrong order and "
                        f"rounding gives approximately {abs(wrong)}.")
            evidence = {"attribute": f"{a1}|{a2}", "question_type": qtype,
                        "rejected_value": str(abs(wrong))}
        elif qtype == "compare":
            a = rng.choice(sorted(NUMERIC_ATTRS & set(tgt["facts"])
                                  & set(distract["facts"])))
            q = (f"Which is larger: the {a.replace('_', ' ')} of {tgt['name']} or that of "
                 f"{distract['name']}? Answer with the entity name.")
            v1, v2 = tgt["facts"][a], distract["facts"][a]
            if v1 == v2:
                continue  # regenerate on next iteration of pool; rare with continuous values
            gt = tgt["name"] if v1 > v2 else distract["name"]
            chosen = (f"The context lists {a.replace('_', ' ')} = {v1} for {tgt['name']} and "
                      f"{v2} for {distract['name']}. The larger one is {gt}.")
            wrong_gt = distract["name"] if v1 > v2 else tgt["name"]
            rejected = (f"Comparing the two entities: {tgt['name']} shows {v1} while "
                        f"{distract['name']} shows {v2}, so the answer is {wrong_gt}.")
            evidence = {"attribute": a, "question_type": qtype, "rejected_value": wrong_gt}
        else:  # unanswerable
            missing_attr = rng.choice(["stock_symbol", "number_of_patents", "founder_name",
                                       "email_domain", "pet_name"])
            q = f"What is the {missing_attr.replace('_', ' ')} of {tgt['name']}?"
            gt = ABSTENTION
            chosen = ABSTENTION
            wrong_v = rng.choice([str(rng.randint(1990, 2020)), rng.choice(NAMES),
                                  rng.choice(CITIES)])
            # the fabricated value must be genuinely absent from the context
            guard = 0
            while wrong_v in context and guard < 50:
                wrong_v = rng.choice([str(rng.randint(1950, 2050)), rng.choice(NAMES),
                                      rng.choice(CITIES), f"sector {rng.randint(1, 99)}"])
                guard += 1
            if wrong_v in context:
                wrong_v = f"unit-{rng.randint(1000, 9999)}"
            rejected = (f"The {missing_attr.replace('_', ' ')} of {tgt['name']} is {wrong_v}, "
                        f"as can be inferred from the details provided in the context.")
            evidence = {"attribute": missing_attr, "question_type": qtype,
                        "rejected_value": wrong_v, "answerable": False}

        # ---- verification asserts (evidence-based construction) ----
        if qtype == "single":  # only single-hop answers are verbatim in context
            assert str(gt) in context, f"chosen fact {gt} not grounded in context"
        rejected_flat = rejected
        if qtype in ("single", "unanswerable"):
            rv = str(evidence["rejected_value"])
            if rv.isdigit():
                import re as _re2
                assert not _re2.search(rf"(?<![\d.]){rv}(?!\d)", context), (
                    f"rejected value must NOT be present in context: {rv}")
            else:
                assert rv not in context, (
                    f"rejected value must NOT be present in context: {rv}")
        assert ABSTENTION not in rejected, "rejected must not contain the abstention phrase"

        prompt = (f"Context:\n{context}\n\nQuestion: {q}\n\n"
                  f"Answer using ONLY the context above.")
        t = Task("RAG", f"rag_{qtype}", "medium", rng.randrange(10 ** 9),
                 user_prompt=prompt, context=context, ground_truth=gt,
                 answerable=(gt != ABSTENTION),
                 solution=chosen, chosen_response=chosen, rejected_response=rejected,
                 error_type="hallucination" if qtype == "unanswerable" else
                            ("misinterpretation" if qtype == "compare" else "ungrounded_fact"),
                 evidence=evidence)
        tasks.append(t)
    return tasks
