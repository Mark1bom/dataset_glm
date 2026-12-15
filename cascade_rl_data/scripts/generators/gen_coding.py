# -*- coding: utf-8 -*-
"""
CODING seed-task generator.

Every problem template has:
  * a randomized description + starter code (fixed signature),
  * a hand-written REFERENCE solution,
  * 2-3 hand-written BUGGY variants (subtle: off-by-one, wrong comparison,
     mutation of input, wrong edge case) — NOT garbage code,
  * a test generator: visible tests (shown to reward) + hidden tests
     (drawn from a different parameter region, used only for reward).

The build script EXECUTES reference + buggy code against the tests, so every
DPO pair ships with evidence `tests_passed` for both candidates.
"""
from __future__ import annotations

import json
from .common import Task, rng_for


def _t(fn, args, expected, kwargs=None):
    return {"fn": fn, "args": args, "kwargs": kwargs or {}, "expected": expected}


# ------------------------------------------------------------------ templates
def p_rotate(rng):
    n = rng.randint(5, 10)
    k = rng.randint(1, n - 1)
    nums = [rng.randint(0, 99) for _ in range(n)]
    exp = nums[-k:] + nums[:-k]
    starter = "def solve(nums: list[int], k: int) -> list[int]:\n"
    desc = (f"Implement `solve(nums, k)` that returns the list `nums` rotated to the "
            f"right by exactly {k} positions (elements fall off the end and re-enter "
            f"at the front). Do not modify the input list.")
    ref = ("def solve(nums, k):\n"
           "    k = k % len(nums)\n"
           "    return nums[-k:] + nums[:-k]\n")
    bugs = [
        ("off_by_one", "def solve(nums, k):\n    k = k % len(nums)\n    return nums[-(k - 1):] + nums[:-(k - 1)]\n"),
        ("mutates_input", "def solve(nums, k):\n    for _ in range(k):\n        nums.insert(0, nums.pop())\n    return nums\n"),
        ("wrong_direction", "def solve(nums, k):\n    k = k % len(nums)\n    return nums[k:] + nums[:k]\n"),
    ]
    tests = [_t("solve", [nums.copy(), k], exp),
             _t("solve", [[1, 2, 3], 1], [3, 1, 2]),
             _t("solve", [[1, 2, 3, 4], 4], [1, 2, 3, 4])]
    hidden = [_t("solve", [[7, 7, 7], 2], [7, 7, 7]),
              _t("solve", [list(range(10)), 3], [7, 8, 9, 0, 1, 2, 3, 4, 5, 6])]
    return desc, starter, ref, bugs, tests, hidden


def p_even_index_sum(rng):
    n = rng.randint(5, 9)
    nums = [rng.randint(1, 99) for _ in range(n)]
    exp = sum(nums[0::2])
    starter = "def solve(nums: list[int]) -> int:\n"
    desc = "Implement `solve(nums)` that returns the sum of elements at even indices (0, 2, 4, ...)."
    ref = "def solve(nums):\n    return sum(nums[::2])\n"
    bugs = [
        ("off_by_one", "def solve(nums):\n    return sum(nums[1::2])\n"),
        ("edge_case", "def solve(nums):\n    return sum(nums[2::2])\n"),
    ]
    tests = [_t("solve", [nums.copy()], exp),
             _t("solve", [[10]], 10),
             _t("solve", [[5, 5, 5, 5]], 10)]
    hidden = [_t("solve", [[1, 2, 3, 4, 5, 6]], 9),
              _t("solve", [[100, 1]], 100)]
    return desc, starter, ref, bugs, tests, hidden


def p_count_vowels(rng):
    words = ["algorithm", "training", "preference", "reliable", "reward", "cascade",
             "optimizer", "gradient", "checkpoint", "evaluation", "constraint",
             "sandbox", "verbosity", "faithfulness", "hallucination", "dedup",
             "quantization", "gradient", "rollout", "abstention", "grounding",
             "tokenizer", "inference", "lambda", "kappa", "zephyr", "quorum",
             "widget", "manifest", "pipeline", "baseline", "regression"]
    w = rng.choice(words)
    exp = sum(c in "aeiou" for c in w.lower())
    starter = "def solve(s: str) -> int:\n"
    desc = "Implement `solve(s)` that returns the number of vowels (a, e, i, o, u) in `s`, case-insensitive."
    ref = ("def solve(s):\n"
           "    return sum(1 for c in s.lower() if c in 'aeiou')\n")
    bugs = [
        ("edge_case", "def solve(s):\n    return sum(1 for c in s.lower() if c in 'aeiouy')\n"),
        ("off_by_one", "def solve(s):\n    return sum(1 for c in s[1:].lower() if c in 'aeiou')\n"),
    ]
    tests = [_t("solve", [w], exp),
             _t("solve", ["BCDFG"], 0),
             _t("solve", ["AeIoU"], 5)]
    hidden = [_t("solve", ["Queueing"], 6),
              _t("solve", [""], 0)]
    return desc, starter, ref, bugs, tests, hidden


def p_bisect_count(rng):
    n = rng.randint(6, 10)
    arr = sorted({rng.randint(1, 50) for _ in range(n)})
    x = rng.randint(10, 40)
    exp = sum(1 for v in arr if v < x)
    starter = "def solve(arr: list[int], x: int) -> int:\n"
    desc = (f"Implement `solve(arr, x)` for a sorted list `arr`: return how many elements "
            f"are strictly less than `x`. Aim for O(log n) using binary search.")
    ref = ("def solve(arr, x):\n"
           "    lo, hi = 0, len(arr)\n"
           "    while lo < hi:\n"
           "        mid = (lo + hi) // 2\n"
           "        if arr[mid] < x:\n"
           "            lo = mid + 1\n"
           "        else:\n"
           "            hi = mid\n"
           "    return lo\n")
    bugs = [
        ("edge_case", "def solve(arr, x):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n"
                      "        mid = (lo + hi) // 2\n"
                      "        if arr[mid] <= x:\n            lo = mid + 1\n"
                      "        else:\n            hi = mid\n    return lo\n"),
        ("off_by_one", "def solve(arr, x):\n    lo, hi = 0, len(arr) - 1\n"
                       "    while lo < hi:\n        mid = (lo + hi) // 2\n"
                       "        if arr[mid] < x:\n            lo = mid + 1\n"
                       "        else:\n            hi = mid\n    return lo\n"),
    ]
    tests = [_t("solve", [arr.copy(), x], exp),
             _t("solve", [[1, 3, 3, 7], 3], 1),
             _t("solve", [[2, 4, 6], 10], 3)]
    hidden = [_t("solve", [[1, 2, 2, 2, 9], 2], 1),
              _t("solve", [[5], 5], 0),
              _t("solve", [[1, 2, 3], 0], 0)]
    return desc, starter, ref, bugs, tests, hidden


def p_merge_intervals(rng):
    n = rng.randint(3, 5)
    spans, start = [], rng.randint(1, 5)
    for _ in range(n):
        s = start + rng.randint(0, 8)
        e = s + rng.randint(1, 9)
        spans.append([s, e])
        start = e + rng.randint(0, 6)
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    exp = [tuple(m) for m in merged]
    starter = "def solve(intervals: list[list[int]]) -> list[tuple[int, int]]:\n"
    desc = ("Implement `solve(intervals)` that merges overlapping or touching intervals "
            "and returns a list of (start, end) tuples sorted by start. "
            "Input intervals are unsorted.")
    ref = ("def solve(intervals):\n"
           "    out = []\n"
           "    for s, e in sorted(intervals):\n"
           "        if out and s <= out[-1][1]:\n"
           "            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
           "        else:\n"
           "            out.append((s, e))\n"
           "    return out\n")
    bugs = [
        ("edge_case", "def solve(intervals):\n    out = []\n    for s, e in sorted(intervals):\n"
                      "        if out and s < out[-1][1]:\n"
                      "            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
                      "        else:\n            out.append((s, e))\n    return out\n"),
        ("off_by_one", "def solve(intervals):\n    out = []\n    for s, e in sorted(intervals):\n"
                       "        if out and s <= out[-1][0]:\n"
                       "            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
                       "        else:\n            out.append((s, e))\n    return out\n"),
    ]
    tests = [_t("solve", [[list(i) for i in spans]], exp),
             _t("solve", [[[1, 3], [3, 5]], ], [(1, 5)]),
             _t("solve", [[[5, 6], [1, 2]], ], [(1, 2), (5, 6)])]
    hidden = [_t("solve", [[[1, 10], [2, 3], [4, 5]]], [(1, 10)]),
              _t("solve", [[[1, 2]], ], [(1, 2)])]
    return desc, starter, ref, bugs, tests, hidden


def p_reverse_words(rng):
    pool = ["alpha", "bravo", "charlie", "delta", "echo", "fox", "golf", "hotel",
            "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa"]
    s = " ".join(rng.sample(pool, rng.randint(3, len(pool))))
    exp = " ".join(reversed(s.split()))
    starter = "def solve(s: str) -> str:\n"
    desc = "Implement `solve(s)` that reverses the order of words in `s` (single spaces, no trailing spaces)."
    ref = "def solve(s):\n    return ' '.join(reversed(s.split()))\n"
    bugs = [
        ("off_by_one", "def solve(s):\n    return ' '.join(s.split()[::-1][1:])\n"),
        ("wrong_direction", "def solve(s):\n    return ' '.join(sorted(s.split()))\n"),
    ]
    tests = [_t("solve", [s], exp),
             _t("solve", ["hello"], "hello"),
             _t("solve", ["a b"], "b a")]
    hidden = [_t("solve", ["x y z w"], "w z y x"),
              _t("solve", ["alpha"], "alpha")]
    return desc, starter, ref, bugs, tests, hidden


def p_palindrome(rng):
    import string
    core = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 6)))
    raw = core + core[::-1]
    if rng.random() < 0.5:
        raw = raw.capitalize()
    if rng.random() < 0.4:
        raw = raw + rng.choice(["!", "??", "…"])
    base = raw
    exp = True
    starter = "def solve(s: str) -> bool:\n"
    desc = ("Implement `solve(s)` that returns True if `s` is a palindrome considering only "
            "alphanumeric characters and ignoring case, else False.")
    ref = ("def solve(s):\n"
           "    t = [c.lower() for c in s if c.isalnum()]\n"
           "    return t == t[::-1]\n")
    bugs = [
        ("edge_case", "def solve(s):\n    t = [c for c in s if c.isalnum()]\n"
                      "    return t == t[::-1]\n"),
        ("off_by_one", "def solve(s):\n    t = [c.lower() for c in s if c.isalnum()]\n"
                       "    return t == t[::-1][1:]\n"),
    ]
    tests = [_t("solve", [base], exp),
             _t("solve", ["hello"], False),
             _t("solve", ["Aa"], True)]
    hidden = [_t("solve", ["0P"], False),
              _t("solve", ["Madam, I'm Adam"], True)]
    return desc, starter, ref, bugs, tests, hidden


def p_moving_average(rng):
    n = rng.randint(6, 10)
    nums = [rng.randint(1, 50) for _ in range(n)]
    k = rng.randint(2, 3)
    exp = [round(sum(nums[i:i + k]) / k, 2) for i in range(n - k + 1)]
    starter = "def solve(nums: list[int], k: int) -> list[float]:\n"
    desc = ("Implement `solve(nums, k)` returning the moving average of every contiguous "
            f"window of size {k}, rounded to 2 decimal places. Windows slide by 1.")
    ref = ("def solve(nums, k):\n"
           "    return [round(sum(nums[i:i + k]) / k, 2) for i in range(len(nums) - k + 1)]\n")
    bugs = [
        ("off_by_one", "def solve(nums, k):\n    return [round(sum(nums[i:i + k]) / k, 2) "
                       "for i in range(len(nums) - k)]\n"),
        ("edge_case", "def solve(nums, k):\n    return [round(sum(nums[i:i + k]) / len(nums[i:i + k]), 2) "
                      "for i in range(len(nums))]\n"),
    ]
    tests = [_t("solve", [nums.copy(), k], exp),
             _t("solve", [[1, 2, 3, 4], 2], [1.5, 2.5, 3.5]),
             _t("solve", [[5, 5], 2], [5.0])]
    hidden = [_t("solve", [[10, 20, 30], 3], [20.0]),
              _t("solve", [[1, 2], 1], [1.0, 2.0])]
    return desc, starter, ref, bugs, tests, hidden


def p_second_largest(rng):
    n = rng.randint(5, 8)
    nums = [rng.randint(1, 99) for _ in range(n)]
    uniq = sorted(set(nums))
    exp = uniq[-2]
    starter = "def solve(nums: list[int]) -> int:\n"
    desc = ("Implement `solve(nums)` that returns the SECOND largest distinct value in `nums`. "
            "It is guaranteed that at least two distinct values exist.")
    ref = ("def solve(nums):\n"
           "    uniq = sorted(set(nums))\n"
           "    return uniq[-2]\n")
    bugs = [
        ("edge_case", "def solve(nums):\n    s = sorted(nums)\n    return s[-2]\n"),
        ("off_by_one", "def solve(nums):\n    uniq = sorted(set(nums))\n    return uniq[-3] if len(uniq) > 2 else uniq[-2]\n"),
    ]
    tests = [_t("solve", [nums.copy()], exp),
             _t("solve", [[1, 2]], 1),
             _t("solve", [[3, 3, 3, 1]], 1)]
    hidden = [_t("solve", [[10, 20, 20, 30], ], 20),
              _t("solve", [[7, 7, 1, 1, 5], ], 5)]
    return desc, starter, ref, bugs, tests, hidden


def p_chunk(rng):
    n = rng.randint(6, 30)
    k = rng.randint(2, 7)
    items = [f"i{x}" for x in range(n)]
    exp = [items[i:i + k] for i in range(0, n, k)]
    starter = "def solve(items: list[str], k: int) -> list[list[str]]:\n"
    desc = ("Implement `solve(items, k)` that splits `items` into consecutive chunks of "
            "size `k`; the last chunk may be smaller. Preserve order.")
    ref = ("def solve(items, k):\n"
           "    return [items[i:i + k] for i in range(0, len(items), k)]\n")
    bugs = [
        ("off_by_one", "def solve(items, k):\n    return [items[i:i + k] for i in range(1, len(items), k)]\n"),
        ("edge_case", "def solve(items, k):\n    out = []\n    i = 0\n"
                      "    while i < len(items):\n        out.append(items[i:i + k])\n"
                      "        i += k\n    return out\n"),
    ]
    # note: second bug is actually correct; replace with a real subtle bug
    bugs[1] = ("off_by_one_2", "def solve(items, k):\n"
               "    return [items[i:i + k] for i in range(0, len(items) - 1, k)]\n")
    tests = [_t("solve", [items.copy(), k], exp),
             _t("solve", [["a", "b", "c"], 2], [["a", "b"], ["c"]]),
             _t("solve", [[], 3], [])]
    hidden = [_t("solve", [["x", "y"], 2], [["x", "y"]]),
              _t("solve", [["a", "b", "c", "d"], 3], [["a", "b", "c"], ["d"]])]
    return desc, starter, ref, bugs, tests, hidden


def p_unique_order(rng):
    n = rng.randint(6, 10)
    items = [rng.choice("abcde") for _ in range(n)]
    exp = list(dict.fromkeys(items))
    starter = "def solve(items: list[str]) -> list[str]:\n"
    desc = "Implement `solve(items)` that removes duplicates while preserving the first-occurrence order."
    ref = "def solve(items):\n    return list(dict.fromkeys(items))\n"
    bugs = [
        ("order_bug", "def solve(items):\n    return sorted(set(items))\n"),
        ("edge_case", "def solve(items):\n    out = []\n    seen = set()\n"
                      "    for x in items[1:]:\n        if x not in seen:\n"
                      "            seen.add(x)\n            out.append(x)\n    return out\n"),
    ]
    tests = [_t("solve", [items.copy()], exp),
             _t("solve", [["b", "b", "a"]], ["b", "a"]),
             _t("solve", [[]], [])]
    hidden = [_t("solve", [["c", "a", "c", "a", "b"]], ["c", "a", "b"]),
              _t("solve", [["z"]], ["z"])]
    return desc, starter, ref, bugs, tests, hidden


def p_word_freq(rng):
    nouns = rng.sample(["red", "blue", "green", "gold", "amber", "pearl",
                        "coral", "jade", "onyx", "slate", "ember", "frost"], 4)
    text = " ".join(rng.choice(nouns) for _ in range(rng.randint(6, 12)))
    k = rng.randint(2, 3)
    freq = {}
    for w in text.split():
        freq[w] = freq.get(w, 0) + 1
    # deterministic top-k: count desc, then alphabetical asc
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    exp = ranked[:k]
    starter = "def solve(text: str, k: int) -> list[tuple[str, int]]:\n"
    desc = ("Implement `solve(text, k)` that returns the top-`k` most frequent words as "
            "(word, count) tuples. Ties are broken alphabetically (ascending). "
            "Words are lowercase, space-separated.")
    ref = ("def solve(text, k):\n"
           "    freq = {}\n"
           "    for w in text.split():\n"
           "        freq[w] = freq.get(w, 0) + 1\n"
           "    return sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:k]\n")
    bugs = [
        ("tie_break", "def solve(text, k):\n    freq = {}\n    for w in text.split():\n"
                      "        freq[w] = freq.get(w, 0) + 1\n"
                      "    return sorted(freq.items(), key=lambda kv: (-kv[1], -kv[0]))[:k]\n"),
        ("off_by_one", "def solve(text, k):\n    freq = {}\n    for w in text.split():\n"
                       "        freq[w] = freq.get(w, 0) + 1\n"
                       "    return sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:k - 1]\n"),
    ]
    tests = [_t("solve", [text, k], exp),
             _t("solve", ["a b b a c", 2], [("a", 2), ("b", 2)]),
             _t("solve", ["z"], 1)]
    hidden = [("p q r p q p", 2), ("m m m", 2)]
    def ref_impl(text, k):
        freq = {}
        for w in text.split():
            freq[w] = freq.get(w, 0) + 1
        return sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    hidden = [_t("solve", [t, k], ref_impl(t, k)) for t, k in hidden]
    return desc, starter, ref, bugs, tests, hidden


def p_clamp(rng):
    lo, hi = rng.randint(0, 20), rng.randint(60, 90)
    n = rng.randint(4, 7)
    nums = [rng.randint(-20, 110) for _ in range(n)]
    exp = [max(lo, min(hi, x)) for x in nums]
    starter = "def solve(nums: list[int], lo: int, hi: int) -> list[int]:\n"
    desc = (f"Implement `solve(nums, lo, hi)` that clamps every value in `nums` into the "
            f"inclusive range [lo, hi].")
    ref = ("def solve(nums, lo, hi):\n"
           "    return [max(lo, min(hi, x)) for x in nums]\n")
    bugs = [
        ("boundary", "def solve(nums, lo, hi):\n    return [max(lo, min(hi - 1, x)) for x in nums]\n"),
        ("swap_bounds", "def solve(nums, lo, hi):\n    return [max(lo, min(hi, x)) for x in nums if lo <= x <= hi] or [lo]\n"),
    ]
    tests = [_t("solve", [nums.copy(), lo, hi], exp),
             _t("solve", [[5, 15], 10, 20], [10, 15]),
             _t("solve", [[30], 0, 100], [30])]
    hidden = [_t("solve", [[-5, 25, 55], 0, 50], [0, 25, 50]),
              _t("solve", [[7], 7, 7], [7])]
    return desc, starter, ref, bugs, tests, hidden


def p_fib(rng):
    n = rng.randint(3, 90)
    fib = [0, 1]
    for i in range(2, n + 1):
        fib.append(fib[-1] + fib[-2])
    exp = fib[n]
    starter = "def solve(n: int) -> int:\n"
    desc = ("Implement `solve(n)` returning the n-th Fibonacci number with "
            "f(0) = 0, f(1) = 1. Use an iterative approach (no naive recursion).")
    ref = ("def solve(n):\n"
           "    a, b = 0, 1\n"
           "    for _ in range(n):\n"
           "        a, b = b, a + b\n"
           "    return a\n")
    bugs = [
        ("off_by_one", "def solve(n):\n    a, b = 0, 1\n    for _ in range(n - 1):\n"
                       "        a, b = b, a + b\n    return a\n"),
        ("init", "def solve(n):\n    a, b = 1, 1\n    for _ in range(n):\n"
                 "        a, b = b, a + b\n    return a\n"),
    ]
    tests = [_t("solve", [n], exp),
             _t("solve", [0], 0),
             _t("solve", [10], 55)]
    hidden = [_t("solve", [20], 6765),
              _t("solve", [1], 1),
              _t("solve", [2], 1)]
    return desc, starter, ref, bugs, tests, hidden


def p_matrix_diag(rng):
    n = rng.randint(3, 5)
    m = [[rng.randint(1, 20) for _ in range(n)] for _ in range(n)]
    exp = sum(m[i][i] for i in range(n))
    starter = "def solve(mat: list[list[int]]) -> int:\n"
    desc = ("Implement `solve(mat)` for a square matrix: return the sum of the main "
            "diagonal elements (mat[i][i]).")
    ref = ("def solve(mat):\n"
           "    return sum(mat[i][i] for i in range(len(mat)))\n")
    bugs = [
        ("off_by_one", "def solve(mat):\n    return sum(mat[i][i] for i in range(len(mat) - 1))\n"),
        ("wrong_diagonal", "def solve(mat):\n    n = len(mat)\n    return sum(mat[i][n - 1 - i] for i in range(n))\n"),
    ]
    tests = [_t("solve", [[row.copy() for row in m]], exp),
             _t("solve", [[[1, 2], [3, 4]]], 5),
             _t("solve", [[[9]]], 9)]
    hidden = [_t("solve", [[[1, 0, 0], [0, 2, 0], [0, 0, 3]]], 6),
              _t("solve", [[[4, 1], [1, 4]]], 8)]
    return desc, starter, ref, bugs, tests, hidden


TEMPLATES = [p_rotate, p_even_index_sum, p_count_vowels, p_bisect_count,
             p_merge_intervals, p_reverse_words, p_palindrome, p_moving_average,
             p_second_largest, p_chunk, p_unique_order, p_word_freq, p_clamp,
             p_fib, p_matrix_diag]


def generate(n: int, purpose: str) -> list[Task]:
    tasks = []
    for i in range(n):
        rng = rng_for("CODING", purpose, i)
        mk = TEMPLATES[i % len(TEMPLATES)]
        desc, starter, ref, bugs, tests, hidden = mk(rng)
        fn = starter.split("(")[0].split()[-1]
        # pick one bug for DPO rejected (cycled deterministically)
        bug_name, bug_code = bugs[i % len(bugs)]
        chosen = (f"Approach: iterate over the input applying the described rule; "
                  f"the straightforward implementation below is O(len(input)) unless the "
                  f"description demands binary search, which the code follows.\n\n"
                  f"```python\n{ref}```\n\nThis passes the given examples and respects the "
                  f"required signature.")
        rejected = (f"Approach: iterate over the input applying the described rule; "
                    f"the straightforward implementation below is O(len(input)) unless the "
                    f"description demands binary search, which the code follows.\n\n"
                    f"```python\n{bug_code}```\n\nThis follows the specification for the "
                    f"required signature.")
        # concrete examples make every instance unique AND specify the exact
        # input/output contract the tests will check
        ex_lines = []
        for t_ in tests[:2]:
            a = ", ".join(repr(x) for x in t_["args"])
            ex_lines.append(f"solve({a}) == {t_['expected']!r}")
        examples = "\n".join(f"Example: {l}" for l in ex_lines)
        t = Task("CODING", mk.__name__, "easy", rng.randrange(10 ** 9),
                 user_prompt=(f"{desc}\n\n{examples}\n\n"
                              f"Starter code:\n```python\n{starter}```"),
                 fn_name=fn, starter_code=starter, tests=tests, hidden_tests=hidden,
                 solution=ref, chosen_response=chosen, rejected_response=rejected,
                 error_type=bug_name,
                 evidence={"bug": bug_name,
                           "buggy_code": bug_code,
                           "reference_code": ref})
        tasks.append(t)
    return tasks
