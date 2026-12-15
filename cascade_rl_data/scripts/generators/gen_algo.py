# -*- coding: utf-8 -*-
"""
ALGO seed-task generator.

Every task type:
  1. draws parameters from a seeded RNG,
  2. computes the ground-truth answer in code (never in "head"),
  3. builds a correct step-by-step `chosen` response ending in \\boxed{},
  4. injects ONE documented, verified error (off-by-one, wrong operator,
     ignored edge case, ...) and recomputes the wrong final answer to build a
     *plausible* `rejected` response of similar length.

The rejected answer is guaranteed != ground truth (verified numerically here),
so every preference pair is evidence-based, not aesthetic.
"""
from __future__ import annotations

import math
from itertools import combinations
from .common import Task, rng_for

BUGS = ["off_by_one", "wrong_operator", "edge_case", "order_swap",
        "remainder_drop", "unit_error"]

BUG_SENTENCE = {
    "off_by_one":    "Note: I'll treat the range as exclusive at the upper end to avoid double counting.",
    "wrong_operator": "Since the quantities are proportional, I can just multiply through directly.",
    "edge_case":     "The boundary element is negligible, so I won't count it separately.",
    "order_swap":    "It is easier to apply the change to the final total rather than each step.",
    "remainder_drop":"Since we only care about the magnitude, the remainder term can be dropped.",
    "unit_error":    "Converting units as I go to keep things simple.",
}


def _finish(t: Task, steps: list[str], ans, bug: str, wrong_ans) -> Task:
    t.ground_truth = str(ans)
    t.solution = "\n".join(steps)
    t.chosen_response = "\n".join(steps) + f"\n\n**Final answer:** \\boxed{{{ans}}}"
    t.error_type = bug
    t.evidence = {"wrong_final_answer": str(wrong_ans), "bug": bug}
    # rejected keeps the same reasoning skeleton, but the final step is replaced
    # by a plausible justification of the injected error + wrong final answer.
    t.rejected_response = (
        "\n".join(steps[:-1] + [BUG_SENTENCE[bug]])
        + f"\n\n**Final answer:** \\boxed{{{wrong_ans}}}"
    )
    if str(ans) == str(wrong_ans):
        raise ValueError(f"bug {bug} produced same answer for task {t.task_type}")
    return t


# ------------------------------------------------------------------ task types
def t_growth_rate(rng):
    n = rng.randint(120, 480)
    a = rng.randint(8, 40)
    b = rng.randint(1, a - 2)
    days = rng.randint(5, 14)
    ans = n + (a - b) * days
    wrong = n + (a - b) * (days - 1)                     # off_by_one
    steps = [
        f"Net daily change is {a} - {b} = {a - b} units.",
        f"Over {days} days the net change is {a - b} * {days} = {(a - b) * days} units.",
        f"Final stock is {n} + {(a - b) * days} = {ans} units.",
    ]
    t = Task("ALGO", "net_accumulation", "easy",
             rng.randrange(10 ** 9),
             f"A warehouse holds {n} units. Each day production adds {a} units and shipping "
             f"removes {b} units. How many units are in the warehouse after {days} full days?")
    return _finish(t, steps, ans, "off_by_one", wrong)


def t_gcd_lcm(rng):
    a = rng.randint(12, 360)
    b = rng.randint(12, 360)
    g = math.gcd(a, b)
    l = a * b // g
    which = rng.choice(["gcd", "lcm"])
    ans = g if which == "gcd" else l
    steps = [f"Prime factor approach: gcd({a}, {b}) = {g}." if which == "gcd"
             else f"gcd({a}, {b}) = {g}, so lcm = {a} * {b} / {g} = {l}."]
    t = Task("ALGO", "gcd_lcm", "easy", rng.randrange(10 ** 9),
             f"Compute the {which.upper()} of {a} and {b}.")
    if which == "gcd":
        wrong = math.gcd(a - 1, b)                       # plausible near-miss
        if wrong == ans or wrong == 1:
            wrong = g if g > 1 else 2
            while math.gcd(a, b) == wrong:
                wrong += 1
        steps.append(f"Therefore gcd({a}, {b}) = {ans}.")
        bug = "off_by_one"
    else:
        wrong = a * b // math.gcd(a - 1, b) if math.gcd(a - 1, b) else l
        if wrong == ans:
            wrong = l * 2
        steps.append(f"Therefore lcm({a}, {b}) = {ans}.")
        bug = "wrong_operator"
    return _finish(t, steps, ans, bug, wrong)


def t_modular_pow(rng):
    a = rng.randint(2, 200)
    b = rng.randint(5, 64)
    m = rng.choice([97, 101, 103, 997, 1009])
    ans = pow(a, b, m)
    cur, steps = 1, []
    x = a
    e = b
    while e:
        if e & 1:
            cur = cur * x % m
            steps.append(f"bit set: running product = {cur} (mod {m})")
        x = x * x % m
        e >>= 1
    steps.append(f"Final result: {ans} mod {m}.")
    t = Task("ALGO", "modular_pow", "medium", rng.randrange(10 ** 9),
             f"Compute {a}^{b} mod {m}. Show the fast exponentiation steps.")
    wrong = (ans + 1) % m if (ans + 1) % m != ans else (ans - 1) % m  # remainder_drop variant
    # make it plausible: drop the last squaring reduction
    wrong = (ans + m // 2) % m
    return _finish(t, steps, ans, "remainder_drop", wrong)


def t_series_sum(rng):
    a1 = rng.randint(3, 40)
    d = rng.randint(2, 9)
    n = rng.randint(10, 60)
    ans = n * (2 * a1 + (n - 1) * d) // 2
    steps = [f"Arithmetic series: first term {a1}, difference {d}, {n} terms.",
             f"Sum = n/2 * (2*{a1} + ({n}-1)*{d}) = {n}/2 * {2 * a1 + (n - 1) * d} = {ans}."]
    t = Task("ALGO", "arith_series", "easy", rng.randrange(10 ** 9),
             f"Find the sum of the arithmetic sequence starting at {a1} with common "
             f"difference {d}, for exactly {n} terms.")
    wrong = (n - 1) * (2 * a1 + (n - 1) * d) // 2        # off_by_one: n-1 terms
    return _finish(t, steps, ans, "off_by_one", wrong)


def t_combinatorics(rng):
    n = rng.randint(6, 500)
    k = rng.randint(2, max(2, min(10, n // 2)))   # k <= n/2 keeps C(n,k) strictly growing
    ans = math.comb(n, k)
    steps = [f"Choose {k} out of {n}: C({n},{k}) = {n}!/({k}!·{n - k}!).",
             f"= {ans}."]
    t = Task("ALGO", "combinations", "easy", rng.randrange(10 ** 9),
             f"How many distinct committees of exactly {k} people can be formed "
             f"from a group of {n} people?")
    wrong = math.comb(n, k - 1)
    if wrong == ans:
        wrong = math.comb(n + 1, k)
    if wrong == ans:
        wrong = ans + 1
    return _finish(t, steps, ans, "off_by_one", wrong)


def t_probability(rng):
    red, blue = rng.randint(3, 100), rng.randint(2, 100)
    draw = 2
    tot = red + blue
    num = red * (red - 1)
    den = tot * (tot - 1)
    g = math.gcd(num, den)
    ans = f"{num // g}/{den // g}"
    steps = [f"P(two red) = C({red},2)/C({tot},2) = ({red}*{red - 1})/({tot}*{tot - 1}) "
             f"= {num}/{den} = {num // g}/{den // g}."]
    t = Task("ALGO", "probability", "medium", rng.randrange(10 ** 9),
             f"An urn contains {red} red and {blue} blue balls. Two balls are drawn at "
             f"random without replacement. What is the probability both are red? "
             f"Give the answer as an exact reduced fraction a/b.")
    wrong_num = red * red
    wrong_den = tot * tot
    g2 = math.gcd(wrong_num, wrong_den)
    wrong = f"{wrong_num // g2}/{wrong_den // g2}"       # edge_case: ignored replacement
    if wrong == ans:
        wrong = f"{num + 1}/{den}"
    return _finish(t, steps, ans, "edge_case", wrong)


def t_divisors(rng):
    n = rng.randint(36, 500)
    mode = rng.choice(["count", "digit_sum"])
    if mode == "count":
        ans = sum(1 for i in range(1, n + 1) if n % i == 0)
        steps = [f"Divisors of {n} come in pairs (d, {n}//d); counting d <= sqrt({n}).",
                 f"Total number of divisors: {ans}."]
        wrong = ans - 2
        bug = "off_by_one"
        prompt = f"How many positive divisors does {n} have?"
    else:
        ans = sum(int(c) for c in str(n))
        steps = [f"Digits of {n}: {', '.join(str(c))}." if False else
                 f"Digits of {n}: {' + '.join(str(c) for c in str(n))}.",
                 f"Digit sum = {ans}."]
        wrong = ans + 9 if str(n)[-1] != '0' else ans + 1
        bug = "edge_case"
        prompt = f"Compute the digit sum of {n}."
    t = Task("ALGO", mode, "easy", rng.randrange(10 ** 9), prompt)
    return _finish(t, steps, ans, bug, wrong)


def t_sliding_window(rng):
    n = rng.randint(8, 12)
    arr = [rng.randint(1, 50) for _ in range(n)]
    k = rng.randint(3, 5)
    best = max(sum(arr[i:i + k]) for i in range(n - k + 1))
    windows = [f"sum(arr[{i}:{i + k}]) = {sum(arr[i:i + k])}" for i in range(n - k + 1)]
    steps = [f"Array: {arr}. Window size k = {k}.",
             "; ".join(windows) + ".",
             f"Maximum window sum = {best}."]
    t = Task("ALGO", "sliding_window", "medium", rng.randrange(10 ** 9),
             f"Given the array {arr}, find the maximum sum of any contiguous window of "
             f"exactly {k} elements.")
    wrong = max(sum(arr[i:i + k]) for i in range(n - k))   # off_by_one: misses last window
    if wrong == best:
        wrong = best - min(arr)
    return _finish(t, steps, best, "off_by_one", wrong)


def t_bfs_shortest(rng):
    nodes = ["A", "B", "C", "D", "E", "F", "G"]
    m = rng.randint(6, 8)
    edges = set()
    for i in range(1, len(nodes)):
        edges.add((nodes[rng.randint(0, i - 1)], nodes[i]))
    while len(edges) < m:
        u, v = rng.sample(nodes, 2)
        if u != v:
            edges.add((min(u, v), max(u, v)))
    adj = {x: [] for x in nodes}
    for u, v in sorted(edges):
        adj[u].append(v); adj[v].append(u)
    src, dst = rng.sample(nodes, 2)
    # BFS
    from collections import deque
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)
    ans = dist.get(dst, "unreachable")
    elist = ", ".join(f"{u}-{v}" for u, v in sorted(edges))
    prompt = (f"Graph with vertices A–G and undirected edges: {elist}. "
              f"What is the length of the shortest path from {src} to {dst} "
              f"(number of edges)? If unreachable, answer 'unreachable'.")
    steps = [f"Edges: {elist}.",
             f"BFS from {src}: distances {dict(sorted(dist.items()))}.",
             f"Shortest path {src} to {dst} has length {ans}."]
    t = Task("ALGO", "bfs_shortest_path", "medium", rng.randrange(10 ** 9), prompt)
    if ans == "unreachable":
        wrong = rng.randint(2, 4)
        bug = "edge_case"
    else:
        wrong = ans + 1                                   # counts a phantom edge
        bug = "off_by_one"
    return _finish(t, steps, ans, bug, wrong)


def t_tiles_ways(rng):
    n = rng.randint(6, 1000)
    m = rng.choice([1000000007, 998244353, 754974721, 167772161])
    ways = [1, 1]
    for i in range(2, n + 1):
        ways.append((ways[-1] + ways[-2]) % m)
    ans = ways[n]
    steps = [f"Tiling 2x{n} with 2x1 dominoes follows the Fibonacci recurrence f(i)=f(i-1)+f(i-2).",
             f"f(1)=1, f(2)=2, ..., f({n}) = {ans} (mod {m})."]
    t = Task("ALGO", "dp_tiling", "medium", rng.randrange(10 ** 9),
             f"In how many ways can a 2x{n} board be tiled with 2x1 dominoes? "
             f"Give the answer modulo {m}.")
    wrong = (ways[n - 1]) % m                             # off_by_one
    if wrong == ans:
        wrong = (ans + 1) % m
    return _finish(t, steps, ans, "off_by_one", wrong)


def t_two_array_stats(rng):
    n = rng.randint(6, 10)
    arr = [rng.randint(10, 99) for _ in range(n)]
    mode = rng.choice(["max_diff", "prefix_sum_at"])
    if mode == "max_diff":
        ans = max(arr) - min(arr)
        steps = [f"Array: {arr}.", f"max = {max(arr)}, min = {min(arr)}.",
                 f"max - min = {ans}."]
        prompt = f"For the array {arr}, compute max(arr) - min(arr)."
        wrong = max(arr) - sorted(arr)[1]                  # edge_case: ignores true min
        if wrong == ans:
            wrong = ans - 1
        bug = "edge_case"
    else:
        idx = rng.randint(2, n - 1)
        ans = sum(arr[:idx])
        steps = [f"Array: {arr}.", f"Prefix sum up to (but excluding) index {idx} = {ans}."]
        prompt = (f"For the array {arr}, compute the prefix sum of the first {idx} "
                  f"elements (indices 0..{idx - 1}).")
        wrong = sum(arr[:idx + 1])                         # off_by_one
        bug = "off_by_one"
    t = Task("ALGO", mode, "easy", rng.randrange(10 ** 9), prompt)
    return _finish(t, steps, ans, bug, wrong)


TYPES = [t_growth_rate, t_gcd_lcm, t_modular_pow, t_series_sum, t_combinatorics,
         t_probability, t_divisors, t_sliding_window, t_bfs_shortest, t_tiles_ways,
         t_two_array_stats]

DIFFICULTY = {"easy": ["gcd_lcm", "arith_series", "combinations", "count", "digit_sum",
                       "max_diff", "prefix_sum_at", "net_accumulation"],
              "medium": ["modular_pow", "probability", "sliding_window",
                         "bfs_shortest_path", "dp_tiling"]}


def generate(n: int, purpose: str) -> list[Task]:
    """Generate n ALGO tasks, balanced across types, seeded per index."""
    tasks = []
    for i in range(n):
        rng = rng_for("ALGO", purpose, i)
        fn = TYPES[i % len(TYPES)]
        for attempt in range(16):
            try:
                t = fn(rng)
            except ValueError:
                continue  # re-draw with the same stream
            t.seed = rng.randrange(10 ** 9)
            break
        tasks.append(t)
    # difficulty from task_type
    for t in tasks:
        t.difficulty = "medium" if t.task_type in DIFFICULTY["medium"] else "easy"
    return tasks
