"""Mandatory denylist / identifier scan gate for any copy that leaves the machine (study tooling; development stage).

The code holds no patterns. Patterns live in a local JSON file that is never committed:
    {"rules": [["kind", "regex"], ...], "deny": ["regex", ...]}
"rules" are identifier patterns (paths, ids, hostnames ...); "deny" are hard denials (home paths, keys ...).
Load order: the path given to load_patterns(), else $SCAN_GATE_PATTERNS. A missing or empty pattern file refuses.

write_outside_copy(path, text) is the only way a copy is written: it scans exactly `text` and raises
OutsideCopyRefused, writing nothing, on any hit. Exempt hashes are only those the caller itself printed."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path


class OutsideCopyRefused(Exception):
    pass


PUBLIC_OPEN, PUBLIC_CLOSE = "<<<PUBLIC-SOURCE-TEXT", "PUBLIC-SOURCE-TEXT>>>"


@dataclass(frozen=True)
class Patterns:
    compiled: tuple
    kinds: tuple = ()

    @property
    def count(self) -> int:
        return len(self.compiled)


def load_patterns(path: str | os.PathLike | None = None) -> Patterns:
    p = path or os.environ.get("SCAN_GATE_PATTERNS")
    if not p:
        raise OutsideCopyRefused("no pattern file given (argument or $SCAN_GATE_PATTERNS): refusing")
    data = json.loads(Path(p).read_text())
    rules = [tuple(r) for r in data.get("rules", [])] + [("deny", x) for x in data.get("deny", [])]
    if not rules:
        raise OutsideCopyRefused("pattern file is empty: refusing")
    return Patterns(tuple(re.compile(rx) for _, rx in rules), tuple(k for k, _ in rules))


def _split_public(text: str):
    """(text outside the public blocks, text inside them). An unbalanced marker makes everything 'outside'."""
    if text.count(PUBLIC_OPEN) != text.count(PUBLIC_CLOSE):
        return text, ""
    out, inside, rest = [], [], text
    while PUBLIC_OPEN in rest:
        a, rest = rest.split(PUBLIC_OPEN, 1)
        b, rest = rest.split(PUBLIC_CLOSE, 1)
        out.append(a)
        inside.append(b)
    out.append(rest)
    return "\n".join(out), "\n".join(inside)


def leak_scan(text: str, patterns: Patterns, printed_hashes=frozenset(), public_exempt_kinds=frozenset()) -> str | None:
    """First hit as 'match (kind, pattern #i)', or None. Only 64-hex values in printed_hashes are exempt.
    public_exempt_kinds: pattern kinds NOT applied inside PUBLIC-SOURCE-TEXT blocks (verbatim public text); every
    other kind applies there, and every kind applies to the rest of the text. Default: none exempt (strict)."""
    outside, inside = _split_public(text)
    for part, skip in ((outside, frozenset()), (inside, frozenset(public_exempt_kinds))):
        scan = re.sub(r"[0-9a-f]{64}", lambda m: "" if m.group(0) in printed_hashes else m.group(0), part)
        for i, c in enumerate(patterns.compiled):
            if patterns.kinds and patterns.kinds[i] in skip:
                continue
            m = c.search(scan)
            if m:
                kind = patterns.kinds[i] if patterns.kinds else "?"
                return f"{m.group(0)!r} ({kind}, pattern #{i})"
    return None


def write_outside_copy(path: str | os.PathLike, text: str, patterns: Patterns, printed_hashes=frozenset(),
                       public_exempt_kinds=frozenset()) -> str:
    """Scan exactly `text`; write it only if clean. Returns the sha256 of what was written."""
    import hashlib
    hit = leak_scan(text, patterns, printed_hashes, public_exempt_kinds)
    if hit:
        raise OutsideCopyRefused(f"{Path(path).name}: {hit}; nothing written")
    Path(path).write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()
