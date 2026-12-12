#!/usr/bin/env python3
"""Reassemble original .jsonl/.json deliverables from their push artifacts.

The GitHub MCP push channel for this repository cannot carry multi-hundred-KB
text files verbatim, so large files ship as compressed+base64 artifacts pinned
by SHA-256. Supported codecs (auto-detected by magic bytes, 'codec' field in
the manifest is advisory): gzip (1f 8b) and xz (fd 37 7a 58 5a 00). An
artifact may be split across ordered part files (.part1, .part2, ...); parts
are concatenated line-wise before decoding.

    python3 reassemble.py [dataset_dir]     # default: script's own directory

For every entry in PUSH_MANIFEST.json it decodes <file>.<codec>.b64 (or the
ordered list of part files), decodes it, verifies SHA-256 against the manifest,
and writes the original file. Entries whose artifact has not been pushed yet
are skipped with a notice; exits non-zero on any checksum mismatch. Verified
files are never clobbered unless --force is given.

train.jsonl is intentionally not shipped: rebuild it with make_splits.py from
the five domain files + split_assignments.json (byte-identical output).
"""
import sys, os, json, base64, gzip, hashlib, lzma

MAGICS = [(b"\x1f\x8b", "gzip"), (b"\xfd7zXZ\x00", "xz")]

def decode(blob):
    for magic, name in MAGICS:
        if blob.startswith(magic):
            raw = gzip.decompress(blob) if name == "gzip" else lzma.decompress(blob)
            return raw, name
    raise ValueError("unknown compression magic: %r" % blob[:6])

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    force = "--force" in sys.argv
    man = json.load(open(os.path.join(d, "PUSH_MANIFEST.json"), encoding="utf-8"))
    ok, restored, skipped = True, 0, 0
    for entry in man["artifacts"]:
        name, want = entry["file"], entry["raw_sha256"]
        parts = entry["b64_file"] if isinstance(entry["b64_file"], list) else [entry["b64_file"]]
        dst = os.path.join(d, name)
        missing = [p for p in parts if not os.path.exists(os.path.join(d, p))]
        if missing:
            print(f"SKIP {name}: artifact not pushed yet ({', '.join(missing)})")
            skipped += 1
            continue
        if os.path.exists(dst) and not force:
            got = hashlib.sha256(open(dst, "rb").read()).hexdigest()
            if got == want:
                print(f"OK (already present) {name}")
                continue
            print(f"CHECKSUM MISMATCH for existing {name}; re-deriving from artifact")
        blob = b""
        for p in parts:
            blob += b"".join(l.strip() for l in open(os.path.join(d, p), "rb").read().splitlines())
        try:
            raw, codec = decode(base64.b64decode(blob))
        except Exception as e:
            print(f"FAIL {name}: decode error ({e})")
            ok = False
            continue
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            print(f"FAIL {name}: sha256 {got} != {want}")
            ok = False
            continue
        with open(dst, "wb") as f:
            f.write(raw)
        restored += 1
        print(f"RESTORED {name} ({len(raw)} bytes, {codec}, sha256 verified)")
    print(f"done: {restored} restored, {skipped} pending artifacts")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
