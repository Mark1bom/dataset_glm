#!/usr/bin/env python3
"""Reassemble original .jsonl/.json deliverables from their .gz.b64 push artifacts.

The GitHub MCP push channel for this repository cannot carry multi-hundred-KB text
files verbatim, so large files ship as gzip+base64 artifacts pinned by SHA-256.
This script restores them byte-exactly:

    python3 reassemble.py [dataset_dir]     # default: script's own directory

For every entry in PUSH_MANIFEST.json it decodes <file>.gz.b64, gunzips it,
verifies SHA-256 against the manifest, and writes the original file.
Entries whose artifact has not been pushed yet are skipped with a notice;
exits non-zero on any checksum mismatch. Verified files are never clobbered
unless --force is given.
"""
import sys, os, json, base64, gzip, hashlib

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    force = "--force" in sys.argv
    man = json.load(open(os.path.join(d, "PUSH_MANIFEST.json"), encoding="utf-8"))
    ok, restored, skipped = True, 0, 0
    for entry in man["artifacts"]:
        name, b64name, want = entry["file"], entry["b64_file"], entry["raw_sha256"]
        dst = os.path.join(d, name)
        b64path = os.path.join(d, b64name)
        if not os.path.exists(b64path):
            print(f"SKIP {name}: artifact {b64name} not pushed yet")
            skipped += 1
            continue
        if os.path.exists(dst) and not force:
            got = hashlib.sha256(open(dst, "rb").read()).hexdigest()
            if got == want:
                print(f"OK (already present) {name}")
                continue
            print(f"CHECKSUM MISMATCH for existing {name}; re-deriving from artifact")
        b64 = "".join(line.strip() for line in open(b64path) if line.strip())
        raw = gzip.decompress(base64.b64decode(b64))
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            print(f"FAIL {name}: sha256 {got} != {want}")
            ok = False
            continue
        with open(dst, "wb") as f:
            f.write(raw)
        restored += 1
        print(f"RESTORED {name} ({len(raw)} bytes, sha256 verified)")
    print(f"done: {restored} restored, {skipped} pending artifacts")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
