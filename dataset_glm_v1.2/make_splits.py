#!/usr/bin/env python3
"""Rebuild SFT split files (train/validation/test.jsonl) from the domain corpus
files + split_assignments.json. Deterministic; produces byte-identical output
to the released splits (same converter as scripts/v12_assemble.py in the
pipeline sandbox).

Usage:  python3 make_splits.py [dataset_dir]
Expects ALGO/CODING/PLAN/RAG/TOOL-0001.jsonl and split_assignments.json in the
dataset dir; writes train.jsonl, validation.jsonl, test.jsonl there.
"""
import json, os, sys

DOMS = ["ALGO", "CODING", "PLAN", "RAG", "TOOL"]
CAT = {"ALGO": "algorithms", "CODING": "coding", "PLAN": "planning", "RAG": "rag", "TOOL": "tool_use"}

CONSUMED = {
    "ALGO": ["problem", "constraints", "reasoning", "solution", "complexity"],
    "CODING": ["task", "solution", "explanation", "edge_cases", "buggy_code"],
    "PLAN": ["goal", "constraints", "plan", "verification", "result"],
    "RAG": ["documents", "question", "answer", "citations"],
    "TOOL": ["user_request", "trajectory", "final_answer"],
}

def as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]

def md_messages(dom, r):
    m = []
    if dom == "ALGO":
        cx = r.get("complexity") or {}
        m.append({"role": "user", "content":
                  f"## Problem\n{r['problem']}\n\n## Constraints\n{r['constraints']}"})
        m.append({"role": "assistant", "content":
                  f"## Reasoning\n{r['reasoning']}\n\n## Solution\n```python\n{r['solution']}\n```\n\n"
                  f"## Complexity\n- Time: {cx.get('time', 'n/a')}\n- Space: {cx.get('space', 'n/a')}"})
    elif dom == "CODING":
        u = str(r["task"])
        if r.get("buggy_code"):
            u += "\n\n## Buggy implementation\n```python\n" + r["buggy_code"] + "\n```"
        m.append({"role": "user", "content": u})
        ec = as_list(r.get("edge_cases"))
        ec_txt = "\n".join("- " + str(x) for x in ec)
        m.append({"role": "assistant", "content":
                  f"## Solution\n```python\n{r['solution']}\n```\n\n## Explanation\n{r['explanation']}"
                  + (f"\n\n## Edge cases\n{ec_txt}" if ec else "")})
    elif dom == "PLAN":
        cons_txt = "\n".join("- " + str(x) for x in as_list(r["constraints"]))
        m.append({"role": "user", "content": f"## Goal\n{r['goal']}\n\n## Constraints\n{cons_txt}"})
        parts = []
        plan = r.get("plan") or []
        if plan:
            lines = []
            for st in plan:
                if isinstance(st, str):
                    lines.append("- " + st)
                    continue
                dep = st.get("depends_on") or []
                lines.append(f"{st.get('step')}. {st.get('action')} "
                             f"[depends: {', '.join(map(str, dep)) if dep else 'none'}] "
                             f"[resources: {st.get('resources', 'n/a')}] [duration: {st.get('duration', 'n/a')}]")
            parts.append("## Plan\n" + "\n".join(lines))
        ver = as_list(r.get("verification"))
        if ver:
            parts.append("## Verification\n" + "\n".join("- " + str(x) for x in ver))
        parts.append(f"## Result\n{r['result']}")
        m.append({"role": "assistant", "content": "\n\n".join(parts)})
    elif dom == "RAG":
        doc_blocks = []
        for d in r["documents"]:
            head = f"[{d.get('id', 'doc')}] {d.get('title', '')}" + (f" ({d['date']})" if d.get("date") else "")
            doc_blocks.append(head + "\n" + str(d.get("content", "")))
        m.append({"role": "user", "content":
                  "Answer the question using ONLY the provided documents. If the documents do not "
                  "contain the answer, state that explicitly.\n\n## Documents\n" +
                  "\n\n".join(doc_blocks) + f"\n\n## Question\n{r['question']}"})
        a = r["answer"]
        if r.get("citations"):
            a += "\n\nCitations: " + ", ".join(r["citations"])
        m.append({"role": "assistant", "content": a})
    elif dom == "TOOL":
        if r.get("tools"):
            m.append({"role": "system", "content":
                      "You can call the following tools when needed:\n\n" +
                      json.dumps(r["tools"], ensure_ascii=False, indent=2)})
        m.append({"role": "user", "content": r["user_request"]})
        for s in r["trajectory"]:
            st = s.get("type")
            if st == "assistant":
                m.append({"role": "assistant", "content": s.get("content")})
            elif st == "user":
                m.append({"role": "user", "content": s.get("content")})
            elif st == "tool_call":
                m.append({"role": "assistant", "content": None,
                          "tool_calls": [{"id": s["call_id"], "type": "function",
                                          "function": {"name": s["name"],
                                                       "arguments": json.dumps(s.get("arguments", {}), ensure_ascii=False)}}]})
            elif st == "tool_result":
                m.append({"role": "tool", "tool_call_id": s["call_id"],
                          "content": json.dumps(s.get("result"), ensure_ascii=False)})
            else:
                raise SystemExit(f"unknown trajectory step type {st!r} in {r['id']}")
        m.append({"role": "assistant", "content": r["final_answer"]})
    return m

def to_sft(dom, r):
    msgs = md_messages(dom, r)
    meta = {k: v for k, v in r.items()
            if k not in CONSUMED[dom] and k != "split" and not k.startswith("_")}
    meta["id"] = r["id"]
    meta["category"] = CAT[dom]
    meta["split"] = r["split"]
    meta["origin"] = r.get("origin")
    meta["source_slice"] = r.get("_slice")
    return {"messages": msgs, "metadata": meta}

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    assign = json.load(open(os.path.join(d, "split_assignments.json"), encoding="utf-8"))
    by_id = {}
    for dom in DOMS:
        for line in open(os.path.join(d, f"{dom}-0001.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            r["split"] = assign[r["id"]]
            by_id[r["id"]] = (dom, r)
    counts = {"train": 0, "val": 0, "test": 0}
    files = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}
    ids = sorted(assign)
    # rebuild cluster-blocked split assignment: the shipped assignment IS the
    # deterministic seed-1234 result; simply group ids by split
    buckets = {"train": [], "val": [], "test": []}
    for iid in ids:
        buckets[assign[iid]].append(iid)
    for sp, ids_ in buckets.items():
        with open(os.path.join(d, files[sp]), "w", encoding="utf-8") as f:
            for iid in ids_:
                dom, r = by_id[iid]
                f.write(json.dumps(to_sft(dom, r), ensure_ascii=False) + "\n")
                counts[sp] += 1
    print("rebuilt:", counts)
    assert sum(counts.values()) == len(assign), "split coverage mismatch"

if __name__ == "__main__":
    main()
