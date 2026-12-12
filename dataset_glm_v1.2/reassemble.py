#!/usr/bin/env python3
"""Reassemble the original .jsonl deliverables from their .gz.b64 push artifacts.

The GitHub MCP push channel available for this repository cannot carry multi-hundred-KB
text files verbatim, so large JSONL files are shipped as gzip+base64 artifacts with
per-file SHA-256 pinning. This script restores them byte-exactly:

    python3 reassemble.py [dataset_dir]     # default: script's own directory

For every entry in PUSH_MANIFEST.json it decodes <file>.gz.b64, gunzips it, verifies
the SHA-256 of the result against the manifest, and writes the original file.
Refuses to overwrite an existing verified file unless --force is given; exits non-zero
on any checksum mismatch.
"""
import sys, os, json, base64, gzip, hashlib

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    force = "--force" in sys.argv
    man = json.load(open(os.path.join(d, "PUSH_MANIFEST.json"), encoding="utf-8"))
    ok = True
    for entry in man:
        name, b64name, want = entry["file"], entry["b64_file"], entry["raw_sha256"]
        dst = os.path.join(d, name)
        if os.path.exists(dst) and not force:
            got = hashlib.sha256(open(dst, "rb").read()).hexdigest()
            if got == want:
                print(f"OK (already present) {name}")
                continue
            print(f"CHECKSUM MISMATCH for existing {name}; re-deriving from artifact")
        b64 = "".join(line.strip() for line in open(os.path.join(d, b64name)) if line.strip())
        raw = gzip.decompress(base64.b64decode(b64))
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            print(f"FAIL {name}: sha256 {got} != {want}")
            ok = False
            continue
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"RESTORED {name} ({len(raw)} bytes, sha256 verified)")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
