# -*- coding: utf-8 -*-
"""
RAG reward v2: multi-component, deterministic, cheap (no model calls).

Architecture (per user spec, section 4.1):

    RAG reward
        |-- answer correctness      multiset token-F1 vs ground_truth (+containment)
        |-- context grounding       claim-level: every claim must be supported
        |-- contradiction           negation flips / unsupported numeric magnitudes
        |-- abstention correctness  answerable / unanswerable / contradictory ctx
        |-- completeness            recall of ground-truth facts
        |-- verbosity penalty       length + repetition

Key fixes vs v1:
  * token_f1 is now a TRUE multiset (Counter) F1 — set() overlap is gone;
  * numbers are canonicalized (value-level match with scale suffixes:
    "$20M" == "20 million" != "200M"; "10.0" == "10"; optional word numbers),
    and matched with word boundaries — "350" no longer matches "1350";
  * the answer is split into claims; each claim is labeled
    SUPPORTED / UNSUPPORTED / CONTRADICTED against the context;
  * one hallucinated NUMBER or ENTITY drags the score down hard
    (hallucination_penalty + hard cap) — lexical similarity can no longer
    hide a factual error;
  * weights are configurable via configs/cascade_rl.yaml (rag_reward section).

Design constraints:
  * deterministic, pure-python, O(|ctx|) — safe to call K times per prompt
    during RL;
  * extensible: pass config["claim_verifier"] (callable claim, context,
    question) -> label in {"SUPPORTED","UNSUPPORTED","CONTRADICTED"} to plug
    in an NLI verifier later without touching the reward composition.
  * backward compatible: rag_score / rag_reward / token_f1 / groundedness /
    ABSTENTION keep their v1 signatures and semantics (existing tests pass).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

ABSTENTION = "I don't have enough information in the provided context."

# --------------------------------------------------------------- config ----

DEFAULT_RAG_CONFIG = {
    # weights of the additive core (must sum <= 1.0; remainder is headroom)
    "correctness_weight": 0.40,
    "grounding_weight": 0.30,
    "completeness_weight": 0.10,
    "verbosity_weight": 0.05,
    # penalties
    "hallucination_penalty": 0.30,   # subtracted per unsupported NUMBER (max 2)
    "entity_penalty": 0.25,          # subtracted per unsupported ENTITY (max 2)
    "contradiction_penalty": 0.60,   # score *= (1 - w * contradiction_fraction)
    "unsupported_cap": 0.45,         # hard cap when >=1 hallucinated number
    "unsupported_cap2": 0.25,        # hard cap when >=2 hallucinated numbers
    "contradiction_cap": 0.15,       # hard cap when most claims contradicted
    "min_wrong": 0.05,               # floor for a confidently-wrong answer
    # verbosity
    "soft_len_cap": 120,             # tokens; beyond this brevity factor decays
    "hard_len_cap": 240,             # tokens; brevity factor floors at 0.85
    "repetition_penalty": 0.15,      # per duplicated sentence (max 2)
    # normalization policy
    "word_numbers": True,            # "ten" -> 10 ("twenty-one" etc. 0..100)
    "min_claim_tokens": 4,           # shorter fragments are not claims
    "support_threshold": 0.55,       # content-token overlap for SUPPORTED
    # abstention
    "abstention_max_tokens": 40,     # unanswerable: full 1.0 only if concise
    # claim verifier override (None = deterministic fallback)
    "claim_verifier": None,
}

_DEFAULTS_FROZEN = dict(DEFAULT_RAG_CONFIG)

_CONFIG_CACHE: dict | None = None


def load_rag_config(path: str | None = None, overrides: dict | None = None) -> dict:
    """Merge defaults <- configs/cascade_rl.yaml (rag_reward:) <- overrides."""
    global _CONFIG_CACHE
    if path is None and overrides is None and _CONFIG_CACHE is not None:
        return dict(_CONFIG_CACHE)
    cfg = dict(DEFAULT_RAG_CONFIG)
    try:  # optional yaml; pipeline stays runnable without it
        from pathlib import Path
        p = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "cascade_rl.yaml"
        if p.exists():
            import yaml
            with open(p, encoding="utf-8") as f:
                doc = yaml.safe_load(f) or {}
            for k, v in (doc.get("rag_reward") or {}).items():
                if k in cfg:
                    cfg[k] = v
    except Exception:
        pass
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if k in cfg})
    if path is None and overrides is None:
        _CONFIG_CACHE = dict(cfg)
    return cfg


# ------------------------------------------------------------ text utils ----

_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s%$]", re.UNICODE)
_tok_re = re.compile(r"[\w']+", re.UNICODE)

_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "hundred": 100, "thousand": 1000,
}

# number token: 12, 12.5, 1,200, $12, 12%, 12M, 12 million, v12
# scale suffix must NOT be part of a longer word ("1,200 km" != 1.2M)
_NUM_TOKEN_RE = re.compile(
    r"[$€£]?\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(m|mn|million|b|bn|billion|k|thousand|%)"
    r"(?![a-zA-Z]))?",
    re.IGNORECASE)
_SCALE = {"m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9,
          "billion": 1e9, "k": 1e3, "thousand": 1e3}
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9''-]{2,}(?:\s+[A-Z][a-zA-Z0-9''-]{2,})*\b")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NEGATION = {"not", "no", "never", "isn't", "wasn't", "aren't", "doesn't",
             "didn't", "don't", "cannot", "can't", "won't", "without", "n't"}
_STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "is",
         "was", "are", "were", "be", "has", "have", "had", "it", "its",
         "this", "that", "with", "for", "by", "from", "as", "according"}


def _basic_norm(s: str) -> str:
    """Unicode NFKC, lowercase, punctuation -> space, whitespace collapsed."""
    s = unicodedata.normalize("NFKC", str(s))
    s = _punct.sub(" ", s.lower())
    return _ws.sub(" ", s).strip()


def _tokens(s: str) -> list[str]:
    return _tok_re.findall(_basic_norm(s))


def _content_tokens(s: str) -> list[str]:
    return [t for t in _tokens(s) if t not in _STOP and t not in _NEGATION]


def _stem(t: str) -> str:
    """Very light suffix strip for claim matching (headquarters~headquartered,
    founded~founds). Deliberately conservative: only >4-char words, one pass."""
    for suf in ("ies", "ing", "ed", "es", "s"):
        if len(t) > 4 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def _parse_num(raw: str, scale: str | None) -> float | None:
    try:
        v = float(raw.replace(",", ""))
    except ValueError:
        return None
    if scale:
        v *= _SCALE.get(scale.lower(), 1.0)
    return v


def extract_numbers(text: str, word_numbers: bool = True) -> list[dict]:
    """Canonical numbers: [{'value': float, 'mantissa': float, 'scale': str}].

    "$20M", "20 million", "20M"  -> value 2e7, mantissa 20
    "10.0" == "10" (same value); "350" never matches "1350" (value match).
    ISO dates (YYYY-MM-DD) are ATOMIC tokens: their value is the calendar
    ordinal, so "2026-06-05" != "2026-06-07" and a wrong date is caught —
    they are never split into 2026/6/5, and they never serve as arithmetic
    operands for derived-number matching.
    """
    out = []
    text_wo_dates = text
    for m in _DATE_RE.finditer(text):
        try:
            import datetime as _dt
            y, mo, d = (int(x) for x in m.group(0).split("-"))
            val = float(_dt.date(y, mo, d).toordinal())
            out.append({"value": val, "mantissa": val, "scale": "date",
                        "raw": m.group(0)})
            text_wo_dates = text_wo_dates.replace(m.group(0), " ")
        except ValueError:
            pass
    for m in _NUM_TOKEN_RE.finditer(text_wo_dates):
        v = _parse_num(m.group(1), m.group(2))
        if v is None:
            continue
        mant = float(m.group(1).replace(",", ""))
        out.append({"value": v, "mantissa": mant, "scale": (m.group(2) or "").lower(),
                    "raw": m.group(0).strip()})
    if word_numbers:
        for w in _tokens(text_wo_dates):
            if w in _WORD_NUMBERS and not any(
                    d["mantissa"] == float(_WORD_NUMBERS[w]) and d["scale"] == "" for d in out):
                out.append({"value": float(_WORD_NUMBERS[w]), "mantissa": float(_WORD_NUMBERS[w]),
                            "scale": "", "raw": w})
    return out


def _is_derived(value: float, claim_vals: list[float], ctx_vals: list[float],
                rel_tol: float = 1e-6) -> bool:
    """True if `value` is computable from OTHER numbers stated in the claim
    (with context numbers as operands): a±b, a*b, a/b. This lets correct
    two-hop answers ("the difference is 1756") pass without hallucination
    flags, while fabricated numbers ("founded in 1962" with no operands)
    still fail."""
    operands = set(ctx_vals) | {v for v in claim_vals if abs(v - value) > rel_tol}
    for a in operands:
        for b in operands:
            for cand in (a + b, a - b, b - a, a * b, a / b if b else None):
                if cand is None:
                    continue
                if abs(cand - value) <= rel_tol * max(1.0, abs(value)):
                    return True
    return False


def _num_matches(num: dict, ctx_nums: list[dict]) -> bool:
    """Exact value match; tolerate scale-suffix differences (20 vs $20M)."""
    for c in ctx_nums:
        if abs(num["value"] - c["value"]) < 1e-9:
            return True
        # "20" (no scale) vs "$20M": same mantissa, model added no scale
        if (not num["scale"] or num["scale"] == "%") and num["scale"] != c["scale"] \
                and abs(num["mantissa"] - c["mantissa"]) < 1e-9:
            return True
        if (not c["scale"] or c["scale"] == "%") and c["scale"] != num["scale"] \
                and abs(num["mantissa"] - c["mantissa"]) < 1e-9:
            return True
    return False


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", _basic_norm(text))
    return [p for p in (s.strip() for s in parts) if p]


# ------------------------------------------------------- multiset token F1 ----

def token_f1(pred: str, gt: str) -> float:
    """TRUE token-count (multiset / Counter) F1, not set overlap.

    Normalization: NFKC unicode, lowercase, punctuation stripped, whitespace
    collapsed.  Numbers stay numbers (no aggressive merging) — "10" and "10.0"
    tokenize to the same token, "ten" does NOT silently become "10" here
    (number policy lives in extract_numbers, not in the tokenizer).
    """
    p, g = _tokens(pred), _tokens(gt)
    if not p or not g:
        return 0.0
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def _containment(pred: str, gt: str) -> bool:
    """Normalized ground truth (with canonical numbers) appears in the answer."""
    gt_n = _basic_norm(gt)
    if not gt_n:
        return False
    if gt_n in _basic_norm(pred):
        return True
    # multi-fact GT ("2014, Berlin"): every GT number matches by value AND
    # every GT content token is present -> the answer states all GT facts
    cfg = load_rag_config()
    gtn = extract_numbers(gt, cfg["word_numbers"])
    pred_toks = set(_stem(t) for t in _tokens(pred))
    gt_ct = [t for t in _tokens(gt) if t not in _STOP]
    if gtn and all(_num_matches(n, extract_numbers(pred, cfg["word_numbers"]))
                   for n in gtn) and gt_ct \
            and all(_stem(t) in pred_toks for t in gt_ct):
        return True
    # numbers-only GT: compare values (1987 vs "1,987" etc.)
    if gtn and len(gtn) == len(_tokens(gt.replace(".", ""))):
        ans_nums = extract_numbers(pred, cfg["word_numbers"])
        return all(_num_matches(n, ans_nums) for n in gtn)
    return False


# legacy name kept for compatibility; set-based version removed deliberately
def groundedness(pred: str, context: str) -> float:
    """Fraction of numeric values + proper-noun mentions that occur in context.

    v2: value-level numeric matching with word boundaries (substring bug fixed).
    """
    cfg = load_rag_config()
    ctx_nums = extract_numbers(context, cfg["word_numbers"])
    checks, ok = 0, 0
    for n in extract_numbers(pred, cfg["word_numbers"]):
        checks += 1
        ok += 1 if _num_matches(n, ctx_nums) else 0
    for e in _ENTITY_RE.findall(pred):
        if e.lower() in {"the", "this", "context", "according"}:
            continue
        checks += 1
        ok += 1 if e in context else 0
    return 1.0 if checks == 0 else ok / checks


# --------------------------------------------------------- claim pipeline ----

_CLAIM_SPLIT = re.compile(r"(?<=[.!?])\s+|;\s+|\n+")


def split_claims(answer: str, min_tokens: int = 4) -> list[str]:
    """Split an answer into substantive claims (sentences + discourse splits).

    "Tesla was founded in 2003 in California and has more than 100,000
    employees." -> ["tesla was founded in 2003 in california",
                    "has more than 100 000 employees"] (approx.) — coordinated
    clauses joined by ', and / but / while' are split too.
    """
    text = re.sub(r"\s+", " ", str(answer)).strip()
    parts: list[str] = []
    for sent in _CLAIM_SPLIT.split(text):
        # split coordinated clauses, but only when BOTH halves are substantial
        # (protects "between 2014 and 2015", "3 and a half", etc.)
        chunks = re.split(r",?\s+\b(and|but|while|whereas)\b\s+", sent)
        halves = [chunks[i] for i in range(0, len(chunks), 2)]
        if len(halves) > 1 and all(len(_tokens(h)) >= min_tokens for h in halves):
            pieces = halves
        else:
            pieces = [sent]
        for ch in pieces:
            ch = ch.strip(" ,.")
            if ch and len(_tokens(ch)) >= min_tokens:
                parts.append(ch)
    return parts or ([text.strip()] if text.strip() else [])


def classify_claim(claim: str, context: str, question: str = "",
                   cfg: dict | None = None) -> dict:
    """Deterministic claim verification. Returns:
       {'label': SUPPORTED|UNSUPPORTED|CONTRADICTED, 'support': float,
        'hallucinated_numbers': [...], 'hallucinated_entities': [...]}
    Pluggable: cfg['claim_verifier'](claim, context, question) -> str label
    overrides the fallback (NLI hook); numeric/entity checks still run so the
    hallucination penalties apply regardless of the verifier used.
    """
    cfg = cfg or load_rag_config()
    ctx_nums = extract_numbers(context, cfg["word_numbers"])
    q_nums = extract_numbers(question, cfg["word_numbers"])
    q_text = _basic_norm(question)
    ctx_sents = _sentences(context)
    ctx_basic = _basic_norm(context)

    label = None
    if cfg.get("claim_verifier"):
        try:
            label = cfg["claim_verifier"](claim, context, question)
        except Exception:
            label = None
        if label not in {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED"}:
            label = None

    halluc_nums = []
    claim_num_vals = [n["value"] for n in extract_numbers(claim, cfg["word_numbers"])]
    ctx_vals = [n["value"] for n in ctx_nums if n["scale"] != "date"] + \
               [n["value"] for n in q_nums if n["scale"] != "date"]
    for n in extract_numbers(claim, cfg["word_numbers"]):
        if _num_matches(n, ctx_nums) or _num_matches(n, q_nums):
            continue
        if _is_derived(n["value"], claim_num_vals, ctx_vals):
            continue        # computed from numbers stated in the claim (two-hop)
        halluc_nums.append(n["raw"])
    halluc_ents = []
    for m in _ENTITY_RE.finditer(claim):
        e = m.group(0)
        if e.lower() in {"the", "this", "context", "according"}:
            continue
        # sentence-initial single capitalized words are often adverbs
        # ("Additionally", "Sure") — not entities; multiword spans always kept
        if " " not in e and m.start() == 0:
            continue
        if e not in context and e not in question and len(e) > 2 \
                and e.lower() not in q_text:
            halluc_ents.append(e)

    # ---- contradiction: negation of something the context asserts ----------
    neg = [t for t in _tokens(claim) if t in _NEGATION]
    contradicted = False
    if neg:
        cl = set(_content_tokens(claim))
        for s in ctx_sents:
            overlap = len(cl & set(_content_tokens(s)))
            if cl and overlap / max(1, len(cl)) >= 0.6:
                contradicted = True
                break

    if contradicted:
        return {"label": "CONTRADICTED", "support": 0.0,
                "hallucinated_numbers": halluc_nums,
                "hallucinated_entities": halluc_ents}

    # ---- deterministic support scoring -------------------------------------
    support = 0.0
    if label is None:
        cl = set(_stem(t) for t in _content_tokens(claim))
        if not cl:
            support = 1.0
        else:
            best = 0.0
            for s in ctx_sents:
                ov = len(cl & set(_stem(t) for t in _content_tokens(s)))
                best = max(best, ov / len(cl))
            # short context fallback: global containment
            global_ov = len([t for t in cl if _stem(t) in
                             set(_stem(x) for x in _tokens(ctx_basic))]) / len(cl)
            support = max(best, global_ov)
        # generic filler claims (no numbers, no entities) that are ungrounded
        # are probably harmless verbosity — score them 0.5, not 0
        claim_nums_all = extract_numbers(claim, cfg["word_numbers"])
        if not claim_nums_all and not halluc_ents and support < cfg["support_threshold"]:
            support = 0.5
        # numbers/entities present & correct imply support even if paraphrased
        claim_nums = extract_numbers(claim, cfg["word_numbers"])
        if claim_nums and all(_num_matches(n, ctx_nums) or _num_matches(n, q_nums)
                              for n in claim_nums):
            support = max(support, 0.8)
        # a claim containing an UNSUPPORTED number/entity is never fully
        # supported — lexical similarity must not hide the factual error
        if halluc_nums:
            support = min(support, 0.3)
        elif halluc_ents:
            support = min(support, 0.5)
        label = "SUPPORTED" if support >= cfg["support_threshold"] else "UNSUPPORTED"
    else:
        support = 1.0 if label == "SUPPORTED" else 0.0
    return {"label": label, "support": round(support, 4),
            "hallucinated_numbers": halluc_nums,
            "hallucinated_entities": halluc_ents}


# ------------------------------------------------------------ abstention ----

_ABSTENTION_PATTERNS = [
    "i don't have enough information",
    "i do not have enough information",
    "not enough information",
    "the context does not",
    "the context doesn't",
    "not specified in the context",
    "not mentioned in the context",
    "cannot be determined from",
    "can't be determined from",
    "cannot be answered from",
    "no information about",
    "context does not contain",
    "context doesn't contain",
    "unable to determine",
    "insufficient information",
]


def is_abstention(text: str) -> bool:
    t = _basic_norm(text)          # apostrophes are stripped by normalization
    if ABSTENTION.replace("'", "") in t.replace("'", ""):
        return True
    return any(_basic_norm(p) in t for p in _ABSTENTION_PATTERNS)


# --------------------------------------------------------------- scoring ----

def _brevity_factor(n_tokens: int, cfg: dict) -> float:
    if n_tokens <= cfg["soft_len_cap"]:
        return 1.0
    span = max(1, cfg["hard_len_cap"] - cfg["soft_len_cap"])
    return max(0.85, 1.0 - (n_tokens - cfg["soft_len_cap"]) / span)


def _repetition_factor(text: str, cfg: dict) -> float:
    sents = [s for s in _sentences(text) if len(_tokens(s)) >= 5]
    if len(sents) < 2:
        return 1.0
    dup = len(sents) - len(set(sents))
    return max(0.5, 1.0 - cfg["repetition_penalty"] * min(dup, 2))


_META_TOKENS = {"context", "provided", "question", "speculate", "information",
                "mention", "mentioned", "outside", "insufficient", "unknown",
                "answer", "phrase", "exact"}


def _is_meta_claim(claim: str) -> bool:
    """Meta/refusal statements ('outside the provided context', 'I cannot
    speculate') are not factual claims — excluded from grounding stats."""
    return any(t in _META_TOKENS for t in _tokens(claim))


def rag_reward_detailed(completion, context: str, ground_truth: str,
                        answerable: bool = True, question: str = "",
                        config: dict | None = None) -> dict:
    """Full component breakdown (used by DPO stats + debugging)."""
    cfg = dict(load_rag_config())
    if config:
        cfg.update({k: v for k, v in config.items() if k in cfg})
    text = completion if isinstance(completion, str) else "".join(
        m.get("content", "") for m in completion)
    abstained = is_abstention(text)
    n_tokens = len(_tokens(text))

    # ---------------- abstention regimes (override everything) -------------
    if not answerable:
        if abstained:
            score = 1.0 if n_tokens <= cfg["abstention_max_tokens"] else 0.8
        else:
            score = 0.0     # confident fabrication on unanswerable context
        return {"score": round(score, 4), "abstained": abstained,
                "regime": "unanswerable", "components": {}}

    if abstained:
        # refusing an answerable question is a failure, but better than hallucinating
        return {"score": 0.3, "abstained": True, "regime": "answerable",
                "components": {}}

    # ---------------- core components ---------------------------------------
    # correctness: did the answer state the ground truth? containment first,
    # then a recall-weighted blend — a fully correct but verbose answer must
    # not be punished twice (verbosity is scored separately), while a wrong
    # answer scores ~0 regardless of fluency.
    gt_tokens = _tokens(ground_truth)
    recall = min(1.0, sum((Counter(_tokens(text)) & Counter(gt_tokens)).values())
                 / max(1, len(gt_tokens))) if gt_tokens else 0.0
    f1 = token_f1(text, ground_truth)
    correctness = 1.0 if _containment(text, ground_truth) else (0.3 * f1 + 0.7 * recall)
    completeness = recall if gt_tokens else correctness

    claims = split_claims(text, cfg["min_claim_tokens"])
    claims = [c for c in dict.fromkeys(claims) if not _is_meta_claim(c)]
    verdicts = [classify_claim(c, context, question, cfg) for c in claims]
    n_claims = len(verdicts)
    contradiction_frac = sum(v["label"] == "CONTRADICTED" for v in verdicts) / max(1, n_claims)
    # a short answer (bare value) makes no unsupported assertions: grounding
    # cannot fail when there are no substantive claims
    if n_claims == 0:
        grounding = 1.0
    else:
        grounding = sum(v["support"] for v in verdicts
                        if v["label"] != "CONTRADICTED") / n_claims
    halluc_nums = [r for v in verdicts for r in v["hallucinated_numbers"]]
    halluc_ents = [r for v in verdicts for r in v["hallucinated_entities"]]

    score = (cfg["correctness_weight"] * correctness
             + cfg["grounding_weight"] * grounding
             + cfg["completeness_weight"] * completeness)

    brevity = _brevity_factor(n_tokens, cfg)
    score += cfg["verbosity_weight"] * brevity
    score *= brevity                              # verbosity: multiplicative too
    score *= _repetition_factor(text, cfg)

    # ---------------- hallucination & contradiction penalties --------------
    if contradiction_frac > 0:
        score *= (1.0 - cfg["contradiction_penalty"] * contradiction_frac)
        if contradiction_frac >= 0.5:
            score = min(score, cfg["contradiction_cap"])
    if halluc_nums:
        score -= cfg["hallucination_penalty"] * min(len(halluc_nums), 2)
        score = min(score, cfg["unsupported_cap"] if len(halluc_nums) == 1
                    else cfg["unsupported_cap2"])
    if halluc_ents:
        score -= cfg["entity_penalty"] * min(len(halluc_ents), 2)
    score = max(cfg["min_wrong"] if (contradiction_frac > 0 or halluc_nums
                                     or halluc_ents) else 0.0, min(score, 1.0))
    return {"score": round(score, 4), "abstained": False, "regime": "answerable",
            "components": {
                "correctness": round(correctness, 4),
                "grounding": round(grounding, 4),
                "completeness": round(completeness, 4),
                "contradiction_frac": round(contradiction_frac, 4),
                "n_claims": n_claims,
                "hallucinated_numbers": halluc_nums,
                "hallucinated_entities": halluc_ents,
                "brevity": round(brevity, 4),
                "n_tokens": n_tokens,
            }}


def rag_score(completion, context: str, ground_truth: str,
              answerable: bool = True, question: str = "",
              config: dict | None = None) -> float:
    """Backward-compatible single float (v1 signature + optional extras)."""
    return rag_reward_detailed(completion, context, ground_truth, answerable,
                               question, config)["score"]


def _question_of(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    try:
        return "\n".join(m.get("content", "") for m in prompt)
    except Exception:
        return ""


def rag_reward(prompts, completions, context=None, ground_truth=None,
               answerable=None, config=None, **kwargs):
    """TRL-compatible reward function (v1 signature preserved).

    `answerable` may be True/False per sample. A per-sample dict
    {'answerable':..., 'contradictory': True} is also accepted for the
    contradictory-context class. Scalar kwargs are broadcast per-sample.
    """
    from rewards._utils import broadcast
    n = len(completions)
    context = broadcast(context, n)
    ground_truth = broadcast(ground_truth, n)
    answerable = broadcast(answerable, n, default=True)
    out = []
    for p, c, ctx, gt, ans in zip(prompts, completions, context, ground_truth,
                                  answerable):
        contradictory = False
        if isinstance(ans, dict):
            contradictory = bool(ans.get("contradictory"))
            ans = bool(ans.get("answerable", True))
        q = _question_of(p)
        det = rag_reward_detailed(c, ctx or "", gt or "", bool(ans), q, config)
        s = det["score"]
        if contradictory and not det["abstained"]:
            # contradictory context: model must NOT blindly endorse the premise;
            # refusing/flagging is handled above (abstention branch)
            s = min(s, 0.3)
        out.append(s)
    return out


def rag_nli_reward_stub():
    """Optional NLI-based entailment reward (requires a local NLI model).

    Recommended model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli.
    Integration point: rag_reward(config={"claim_verifier": nli_label_fn})
    where nli_label_fn(claim, context, question) -> SUPPORTED|UNSUPPORTED|
    CONTRADICTED. Numeric/entity hallucination checks always remain active.
    Enable ONLY as a secondary signal; keep the deterministic core as primary.
    """
    raise NotImplementedError("enable deliberately; requires nli model download")


HACKING = {
    "risk": "Copy the whole context to inflate overlap; one hallucinated number "
            "hidden inside a lexically-similar answer; repeat the GT token to "
            "boost recall; verbose padding.",
    "prevention": "multiset F1 (precision counts), claim-level grounding where "
                  "every claim must be supported, value-level number matching "
                  "(word-boundary + scale-aware), hallucination_penalty + hard "
                  "score caps for unsupported numbers/entities, contradiction "
                  "penalty, multiplicative brevity factor, repetition penalty.",
    "test": "tests/test_rag_reward.py + rewards/test_rewards.py::test_rag_hacking",
}
