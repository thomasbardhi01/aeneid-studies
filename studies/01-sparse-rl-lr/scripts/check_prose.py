#!/usr/bin/env python3
"""Fills README.md, METHODS.md and claim_ledger.md from their source texts, and checks them.

The three texts are written in src/*.src.md. A result number is never typed there. It is written as a placeholder,
{{name|format}}, and this script puts in the value that the audit scripts computed under that name. The names and
values are printed in results/report_audit_out.txt (section S11) and results/preflight_audit_out.txt (NAMED VALUES),
and stored in the two tables files under the key "n". So a number in the text is tied to one named quantity, not
only to "some number that an audit printed".

Checks, in order:
  1. every placeholder names a value that exists;
  2. every numeral typed in a source text outside a placeholder is on the short list scripts/prose_numbers.allow,
     which holds design constants and figures quoted from other papers, each with its reason;
  3. the filled README.md and METHODS.md contain none of the phrases in BLOCK below;
  4. the filled text is the same as the committed file (or, with --write, the committed file is written).

What this does NOT check: that the sentence around a placeholder says the right thing about that value; that a
number typed as a word ("three") is right; and numbers inside a code span that also holds a letter, or inside a
label such as "section 6", "update 12", "mean@4", "random 1%" or a date, which are read as names and skipped.
An allowed numeral is allowed everywhere in the text, not only in the sentence its reason describes.

Usage: check_prose.py <study root> <report_tables.json> <preflight_tables.json> [--write]
Format: a Python format spec ({{w1.c.a2-a3.g1.d|+.2f}}), or "r" for a learning rate (5e-7), or "s" for text.
"""
import json, os, re, sys

ROOT = sys.argv[1]
NV = dict(json.load(open(sys.argv[2]))["n"])
NV.update(json.load(open(sys.argv[3]))["n"])
WRITE = "--write" in sys.argv
FILES = ("README.md", "METHODS.md", "claim_ledger.md")
BLOCK_IN = ("README.md", "METHODS.md")
# The owner's list of phrases that claim more than this study tested. "explained" was added to it by the author.
BLOCK = (r"\bexplains\b", r"\bexplained\b", r"\bcauses\b", r"\baccounts for\b", r"\bmatches full\b", r"\bidentical\b",
         r"\bvalidated\b", r"\bmasked weights?\b", r"\bends at the base score\b")
PH = re.compile(r"\{\{([^{}|]+)\|([^{}]*)\}\}")
# Labels: a numeral that is part of a name, not a quantity.
LABELS = (
    r"```.*?```",                                                    # fenced code
    r"`[^`\n]*[A-Za-z_/][^`\n]*`",                                   # a code span that holds a letter: a file, a key, code
    r"!?\[[^\]]*\]\([^)]*\)",                                        # links and images
    r"\d{4}-\d{2}-\d{2}(T[\d:]+Z?)?",                                # dates and timestamps
    r"(?i)Qwen3-1\.7B(-Base)?|MATH-500|mean@4|pass@1|\b1\.7B\b|SHA-256",
    r"(?i)\b(sections?|items?|checks?|gates?|results?|figures?|tables?|rows?|readings?|addend(?:um|a)|appendix|"
    r"conditions?|definitions?|batch|seeds?|updates?|slots?)\s+\d+[ab]?(\s*(,|and|to|or)\s*\d+[ab]?)*",
    r"\bv\d+\.\d+\b",                                                # card v2.2, proposal v0.3
    r"(?<![\d.])(0\.1|0\.3|0\.5|1|2|3)%",                            # mask densities used as names: "random 1%"
    r"(?m)^#+\s*\d+\.",                                              # numbered headings
    r"(?m)^\s*\d+\.\s",                                              # numbered list items
    r"(?m)^\|\s*\d+\s*\|",                                           # row numbers of the ledger
)
NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:e-?\d+)?(?![\w])")


def fill(m):
    key, fmt = m.group(1).strip(), m.group(2).strip()
    v = NV[key]
    if fmt == "r":                                                   # a learning rate: 5e-07 and 0.0001 are written 5e-7 and 1e-4
        m, e = ("%e" % v).split("e")
        return "%se%d" % (m.rstrip("0").rstrip("."), int(e))
    if fmt in ("", "s"):
        return str(v)
    if fmt.endswith("d") and isinstance(v, float) and v.is_integer():
        v = int(v)
    return format(v, fmt)


allow = {}
for line in open(os.path.join(ROOT, "scripts", "prose_numbers.allow")):
    line = line.strip()
    if line and not line.startswith("#"):
        allow[line.split()[0]] = 0
bad = []
total = 0
for name in FILES:
    src = open(os.path.join(ROOT, "src", name.replace(".md", ".src.md"))).read()
    missing = sorted({m.group(1).strip() for m in PH.finditer(src) if m.group(1).strip() not in NV})
    for k in missing:
        bad.append("%s: no named value '%s'" % (name, k))
    if missing:
        continue
    n = len(PH.findall(src))
    total += n
    # 2. numerals typed outside placeholders
    t = PH.sub(" ", src)
    for pat in LABELS:
        t = re.sub(pat, " ", t, flags=re.S if pat.startswith("```") else 0)
    t = re.sub(r"(\d)x\b", r"\1 ", t)                                # "100x" is the number 100
    typed = set()
    for tok in NUM.findall(t):
        c = tok.replace(",", "")
        if c in allow:
            allow[c] += 1
        else:
            typed.add(tok)
    for tok in sorted(typed):
        bad.append("%s: the numeral %s is typed in the source and is not on the allow list" % (name, tok))
    out = PH.sub(fill, src)
    if "{{" in out or "}}" in out:
        bad.append("%s: a placeholder is malformed" % name)
    # 3. phrases
    if name in BLOCK_IN:
        for pat in BLOCK:
            for m in re.finditer(pat, out, flags=re.I):
                bad.append("%s: blocked phrase '%s' near: ...%s..." % (name, m.group(0), out[max(0, m.start() - 50):m.end() + 30].replace("\n", " ")))
    # 4. the committed file
    p = os.path.join(ROOT, name)
    if WRITE:
        open(p, "w").write(out)
        state = "written"
    elif not os.path.exists(p):
        bad.append("%s is missing" % name)
        state = "MISSING"
    elif open(p).read() != out:
        bad.append("%s is not what its source and the audit values give; it was edited by hand, or the values changed" % name)
        state = "DIFFERENT"
    else:
        state = "same"
    words = len(re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", out).split())
    print("  %-16s %4d values filled in by name, %5d words, %s" % (name, n, words, state))
unused = sorted(k for k, c in allow.items() if c == 0)
if unused:
    bad.append("allow list entries that no text uses (remove them): " + " ".join(unused))
for b in bad:
    print("  !! " + b)
print("text check: %d values filled in by name across %d files; %d problems. This ties each number to a named audit value; "
      "it does not test that the sentence around it is right." % (total, len(FILES), len(bad)))
sys.exit(1 if bad else 0)
