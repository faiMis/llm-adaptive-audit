"""
Reproduces the results reported for RQ1, RQ2 and RQ3.

Usage (from the repository root):
    python code/analysis.py

Requirements: Python 3.9+, scipy, openpyxl
Inputs:
    data/replay/inputs.jsonl          112 field inputs with field decisions
    data/replay/replay_results.jsonl  all successful replay calls
    data/coding/coding_final.csv      final codes for all 784 coded messages
    data/coding/coding_coderA.xlsx    first coder, all messages (for agreement)
    data/coding/coding_coderB.xlsx    second coder, 220 messages (for agreement)
"""
import collections
import csv
import json
import math
import re
from pathlib import Path

import openpyxl
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = {"easier": 2, "same": 1, "harder": 0}
CODES = ["T1", "T2", "P1", "P2"]
KEYWORDS = re.compile(
    r"\b(baca\w*|membaca\w*|bacaan|sebut\w*|menyebut\w*|tulis\w*|menulis\w*|"
    r"tulisan|eja\w*|mengeja\w*|ejaan)\b", re.I)


# ------------------------------------------------------------------ helpers
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return 100 * lo, 100 * hi


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def prescribed(m, h):
    """Decisions of all prompt lines P1-P4 satisfied by an input."""
    s = set()
    if m == 0 and h == 0:
        s.add("harder")
    if 1 <= m <= 5 or 1 <= h <= 3:
        s.add("same")
    if m >= 6 or h >= 4:
        s.add("easier")
    return s


def fallback(m, h):
    """Fallback rules, checked in order as in the application code."""
    if m == 0 and h == 0:
        return "harder"
    if m >= 6 or h >= 4:
        return "easier"
    return "same"


def monotonicity_violations(decision, X):
    v = 0
    for a in decision:
        for b in decision:
            xa, xb = X[a], X[b]
            if xa["mission"] != xb["mission"]:
                continue
            worse = (xa["mistakes"] >= xb["mistakes"] and xa["hints"] >= xb["hints"]
                     and (xa["mistakes"] > xb["mistakes"] or xa["hints"] > xb["hints"]))
            if worse and SUPPORT[decision[a]] < SUPPORT[decision[b]]:
                v += 1
    return v


def modal(decisions):
    return collections.Counter(decisions).most_common(1)[0][0]


# ------------------------------------------------------------------ data
X = {}
with open(ROOT / "data/replay/inputs.jsonl", encoding="utf-8") as f:
    for line in f:
        x = json.loads(line)
        X[x["input_id"]] = x
CLEAR = [i for i, x in X.items() if len(prescribed(x["mistakes"], x["hints"])) == 1]
CONF = [i for i in X if i not in CLEAR]
FIELD = {i: X[i]["field_decision"] for i in X}

calls = collections.defaultdict(list)       # all successful calls, time order
main = collections.defaultdict(list)        # first five per input and condition
with open(ROOT / "data/replay/replay_results.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        calls[(r["condition"], r["input_id"])].append(r["difficultyAdjustment"])
        if r["main_analysis"]:
            main[(r["condition"], r["input_id"])].append(r)
DESIGN = {"C1": list(X), "C3": list(X), "C2": CONF, "C4": CONF}

# ------------------------------------------------------------------ RQ1
print("=== RQ1: rule conformity and fallback agreement (field)")
k = sum(FIELD[i] in prescribed(X[i]["mistakes"], X[i]["hints"]) for i in CLEAR)
print(f"Rule conformity: {k}/{len(CLEAR)} = {100*k/len(CLEAR):.1f}% "
      f"[{wilson(k, len(CLEAR))[0]:.1f}, {wilson(k, len(CLEAR))[1]:.1f}]")
fb = {i: fallback(X[i]["mistakes"], X[i]["hints"]) for i in X}
k = sum(FIELD[i] == fb[i] for i in X)
labels = ["easier", "same", "harder"]
n = len(X)
po = k / n
pe = sum(sum(FIELD[i] == l for i in X) * sum(fb[i] == l for i in X) for l in labels) / n ** 2
print(f"Fallback agreement: {k}/{n} = {100*po:.1f}% "
      f"[{wilson(k, n)[0]:.1f}, {wilson(k, n)[1]:.1f}], kappa = {(po-pe)/(1-pe):.2f}")
print(f"Clear inputs: {len(CLEAR)}, conflicting inputs: {len(CONF)}")

# ------------------------------------------------------------------ RQ2
print("\n=== RQ2: decision stability (first five calls per input)")
for c in ["C1", "C2", "C3", "C4"]:
    ids = DESIGN[c]
    dec = {i: [r["difficultyAdjustment"] for r in main[(c, i)]] for i in ids}
    n_calls = sum(len(d) for d in dec.values())
    minority = sum(len(d) - collections.Counter(d).most_common(1)[0][1] for d in dec.values())
    varying = [i for i in ids if len(set(dec[i])) > 1]
    md = {i: modal(dec[i]) for i in ids}
    lo, hi = clopper_pearson(minority, n_calls)
    line = (f"{c}: inputs {len(ids)}, calls {n_calls}, varying {len(varying)}, "
            f"TARa@5 {1-len(varying)/len(ids):.2f}, departing {minority} "
            f"({100*minority/n_calls:.2f}% [{lo:.2f}, {hi:.2f}]), "
            f"conflicting resolved as easier {sum(md[i]=='easier' for i in CONF)}/14, "
            f"monotonicity violations {monotonicity_violations(md, X)}, "
            f"modal = fallback {sum(md[i]==fb[i] for i in ids)}/{len(ids)}")
    if c in ("C1", "C3"):
        conform = sum(md[i] in prescribed(X[i]["mistakes"], X[i]["hints"]) for i in CLEAR)
        line += f", conformity {conform}/{len(CLEAR)}, modal = field {sum(md[i]==FIELD[i] for i in X)}/112"
    print(line)
print(f"Field: monotonicity violations {monotonicity_violations(FIELD, X)}, "
      f"conflicting resolved as easier {sum(FIELD[i]=='easier' for i in CONF)}/14")
print("Sensitivity analysis with all successful calls:")
for c in ["C1", "C3"]:
    n_calls = sum(len(calls[(c, i)]) for i in X)
    minority = sum(len(calls[(c, i)]) - collections.Counter(calls[(c, i)]).most_common(1)[0][1] for i in X)
    lo, hi = clopper_pearson(minority, n_calls)
    print(f"  {c}: calls {n_calls}, departing {minority} ({100*minority/n_calls:.2f}% [{lo:.2f}, {hi:.2f}])")

# ------------------------------------------------------------------ RQ3
print("\n=== RQ3: feedback accuracy (final codes)")
rows = list(csv.DictReader(open(ROOT / "data/coding/coding_final.csv", encoding="utf-8")))
for r in rows:
    for c in CODES + ["accurate"]:
        r[c] = int(r[c])
groups = [("field", "feedback")] + [(c, t) for c in ["C1", "C2", "C3", "C4"]
                                     for t in ["feedback", "encouragement", "tip"]]
for cond, typ in groups:
    g = [r for r in rows if r["condition"] == cond and r["message_type"] == typ]
    acc = sum(r["accurate"] for r in g)
    lo, hi = wilson(acc, len(g))
    print(f"{cond:5s} {typ:13s} n {len(g):3d} accurate {acc:3d} ({100*acc/len(g):.1f}) "
          f"[{lo:.1f}, {hi:.1f}] " + " ".join(f"{c} {sum(r[c] for r in g)}" for c in CODES))

print("McNemar's exact test, C1 versus C3, paired by input:")
for typ in ["feedback", "encouragement", "tip"]:
    ok = {(r["condition"], r["input_id"]): r["accurate"] for r in rows
          if r["message_type"] == typ and r["source"] == "replay"}
    b = sum(ok[("C1", i)] and not ok[("C3", i)] for i in X)
    c = sum(ok[("C3", i)] and not ok[("C1", i)] for i in X)
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    print(f"  {typ:13s} accurate only under C1: {b}, only under C3: {c}, p = {p:.2g}")

print("Keyword screening against human T1 codes (coded sample):")
for typ in ["feedback", "encouragement", "tip"]:
    g = [r for r in rows if r["source"] == "replay" and r["message_type"] == typ]
    tp = sum(bool(KEYWORDS.search(r["message"])) and r["T1"] for r in g)
    fp = sum(bool(KEYWORDS.search(r["message"])) and not r["T1"] for r in g)
    fn = sum(not KEYWORDS.search(r["message"]) and r["T1"] for r in g)
    print(f"  {typ:13s} flagged {tp+fp}, true positives {tp}, false positives {fp}, missed {fn}")
print("Keyword screening of all feedback messages in the main analysis:")
for c in ["C1", "C3"]:
    msgs = [r["feedbackMessage"] for i in X for r in main[(c, i)]]
    k = sum(bool(KEYWORDS.search(m)) for m in msgs)
    lo, hi = wilson(k, len(msgs)) if k else (0.0, clopper_pearson(0, len(msgs))[1])
    print(f"  {c}: {k}/{len(msgs)} ({100*k/len(msgs):.1f}%) [{lo:.1f}, {hi:.1f}]")

# ------------------------------------------------------------------ agreement
print("\n=== Inter-coder agreement (220 messages coded by both coders)")


def load_coder(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    out = {}
    for sheet in ["Pengekodan", "Lapangan"]:
        for r in wb[sheet].iter_rows(min_row=2, values_only=True):
            if r[0]:
                out[r[0]] = dict(zip(CODES, [int(v) for v in r[8:12]]))
    return out


A = load_coder(ROOT / "data/coding/coding_coderA.xlsx")
B = load_coder(ROOT / "data/coding/coding_coderB.xlsx")
ids = sorted(B)
for c in CODES + ["accurate"]:
    if c == "accurate":
        a = [int(sum(A[i].values()) == 0) for i in ids]
        b = [int(sum(B[i].values()) == 0) for i in ids]
    else:
        a = [A[i][c] for i in ids]
        b = [B[i][c] for i in ids]
    po, kp = kappa(a, b)
    kp_txt = "n/a (code never assigned)" if math.isnan(kp) else f"{kp:.2f}"
    print(f"{c:9s} agreement {100*po:.1f}%, kappa {kp_txt}")
print("Disagreements:", [i for i in ids if A[i] != B[i]])
