#!/usr/bin/env python3
"""One command for the whole study. From the study folder:

    python3 scripts/reproduce.py

It does five things, in order. The run stops at once when a raw file does not match its hash, or when an audit
script or the figure script crashes, because nothing after that would mean anything. Every other failure, a failed
section inside an audit included, is collected and reported at the end, so one run names all of them:
  1. verifies the SHA-256 of every file in data/ against data/MANIFEST.sha256 (no extra, no missing file);
  2. runs the two audit scripts, which read only data/ and print every number used in the note;
  3. regenerates both figures from the audit tables (a figure cannot disagree with the note);
  4. compares the new audit output and the new figure values with the copies committed in this repo, and checks the
     two committed figure PNG files against the hashes in figures/FIGURES.sha256;
  5. fills README.md, METHODS.md and claim_ledger.md from their source texts in src/, where every result number is a
     named placeholder, with the values the audits just computed; checks the source texts for typed numbers and the
     filled texts for blocked phrases; and compares the filled texts with the committed ones (scripts/check_prose.py).

Exit code 0 means every file matched and every number came out the same. Needs Python 3.9+ and matplotlib.
What a PASS does NOT cover: the figures are compared by their plotted values and by the hash of the committed PNG
files, not by re-rendering them, because a PNG depends on the renderer and the fonts; and the text check ties each
number in the text to one named audit value, but cannot test that the sentence around it says the right thing.

--write rebuilds data/MANIFEST.sha256 only when it is absent, so a quietly changed raw file cannot be blessed by
re-running --write. To rebuild it on purpose, delete it first and say so in the study's methods.

Run it once with --write on the machine that will commit the study: that creates the committed copies, the figure
hashes and the three filled texts from this machine's own output, and verifies nothing. Every run after that verifies.

Nothing committed in this repository is overwritten unless you pass --write: the new output goes to a temporary
folder and is compared from there, so a comparison can actually fail. The committed figure PNG files ARE checked,
against the hashes in figures/FIGURES.sha256, which --write wrote from the reviewed renders. The freshly rendered
PNG files are NOT compared with them, because a PNG depends on the renderer and the fonts; what carries across
machines is figures/figure_data.json, which holds every plotted value and IS compared.
"""
import hashlib, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA, RES, FIG = os.path.join(ROOT, "data"), os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
MAN = os.path.join(DATA, "MANIFEST.sha256")
WRITE = "--write" in sys.argv          # first run only: create the committed copies instead of comparing
fail = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def walk(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            rel = os.path.relpath(p, d).replace(os.sep, "/")
            if rel != "MANIFEST.sha256":
                out[rel] = p
    return out


print("=" * 100)
print("1. RAW FILES: SHA-256 against data/MANIFEST.sha256")
found = walk(DATA)
if WRITE and not os.path.exists(MAN):
    with open(MAN, "w") as f:
        for rel in sorted(found):
            f.write("%s  %s\n" % (sha(found[rel]), rel))
    print("   manifest written: %d files" % len(found))
elif WRITE:
    print("   manifest kept as it is: --write never rebuilds it over an existing one")
want = {}
for line in open(MAN):
    if line.strip():
        h, rel = line.split(None, 1)
        want[rel.strip()] = h
bad = [r for r in sorted(want) if r in found and sha(found[r]) != want[r]]
miss = sorted(set(want) - set(found))
extra = sorted(set(found) - set(want))
for r in bad:
    fail.append("changed file: data/" + r)
for r in miss:
    fail.append("missing file: data/" + r)
for r in extra:
    fail.append("file not in the manifest: data/" + r)
print("   %d files listed, %d verified, %d changed, %d missing, %d unlisted" % (len(want), len(want) - len(bad) - len(miss), len(bad), len(miss), len(extra)))
for r in bad + miss + extra:
    print("   !! " + r)
if fail:
    print("\nSTOPPED: the raw files are not the ones this study was written from.")
    sys.exit(1)
print("   scripts: " + " ".join("%s %s" % (n, sha(os.path.join(HERE, n))[:16]) for n in ("report_audit.py", "preflight_audit.py", "make_figures.py", "check_prose.py", "reproduce.py")))

TMP = tempfile.mkdtemp(prefix="reproduce-")      # new output lands here, never on top of what is being compared
print("\n2. AUDITS: every number in the note, printed from data/ alone")
new = {}
for script, out, tab in (("report_audit.py", "report_audit_out.txt", "report_tables.json"),
                         ("preflight_audit.py", "preflight_audit_out.txt", "preflight_tables.json")):
    t = os.path.join(TMP, tab)
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, script), DATA, t], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:] + r.stderr[-2000:])
        print("\nSTOPPED: %s failed." % script)
        sys.exit(1)
    if "SECTION" in r.stdout and "FAILED" in r.stdout:
        fail.append("%s reported a failed section" % script)
    new[out] = r.stdout
    new[tab] = open(t).read()
    print("   %s ran: %d lines" % (script, r.stdout.count("\n")))

print("\n3. FIGURES: regenerated from the audit tables, into a temporary folder")
r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_figures.py"),
                    os.path.join(TMP, "report_tables.json"), os.path.join(TMP, "preflight_tables.json"), TMP],
                   capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-2000:] + r.stderr[-2000:])
    print("\nSTOPPED: make_figures.py failed.")
    sys.exit(1)
print("   figure1.png, figure2.png, figure_data.json written to the temporary folder")
new["figure_data.json"] = open(os.path.join(TMP, "figure_data.json")).read()

print("\n4. COMPARISON with the copies committed in this repo (byte for byte)")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
for name, text, d in (("report_audit_out.txt", new["report_audit_out.txt"], RES),
                      ("preflight_audit_out.txt", new["preflight_audit_out.txt"], RES),
                      ("report_tables.json", new["report_tables.json"], RES),
                      ("preflight_tables.json", new["preflight_tables.json"], RES),
                      ("figure_data.json", new["figure_data.json"], FIG)):
    p = os.path.join(d, name)
    if WRITE:
        open(p, "w").write(text)
        print("   %-26s written (%d bytes)" % (name, len(text)))
        continue
    if not os.path.exists(p):                      # a missing committed copy is a failure, never a silent write
        fail.append("%s is missing from this repository, so there is nothing to compare against" % name)
        print("   %-26s MISSING" % name)
        continue
    old = open(p, "rb").read()                 # bytes, so a line-ending change is a difference
    same = old == text.encode()
    print("   %-26s %s  sha256 %s" % (name, "same" if same else "DIFFERENT", sha(p)[:16]))
    if not same:
        old = old.decode(errors="replace")
        fail.append("%s differs from the committed copy" % name)
        a, b = old.split("\n"), text.split("\n")
        for i in range(max(len(a), len(b))):
            if (a[i:i + 1] or [""])[0] != (b[i:i + 1] or [""])[0]:
                print("      first difference, line %d\n      committed: %s\n      now:       %s" % (i + 1, (a[i:i + 1] or [""])[0][:150], (b[i:i + 1] or [""])[0][:150]))
                break

FSUM = os.path.join(FIG, "FIGURES.sha256")
if WRITE:
    for n in ("figure1.png", "figure2.png"):
        shutil.copyfile(os.path.join(TMP, n), os.path.join(FIG, n))
        print("   %-26s written" % n)
    with open(FSUM, "w") as f:
        for n in ("figure1.png", "figure2.png"):
            f.write("%s  %s\n" % (sha(os.path.join(FIG, n)), n))
    print("   %-26s written" % "FIGURES.sha256")
else:
    listed = [l.split(None, 1)[1].strip() for l in open(FSUM) if l.strip()]
    if sorted(listed) != ["figure1.png", "figure2.png"]:
        fail.append("figures/FIGURES.sha256 must list exactly figure1.png and figure2.png; it lists %s" % (listed or "nothing"))
        print("   %-26s lists %s" % ("FIGURES.sha256", listed or "nothing"))
    for line in open(FSUM):
        h, n = line.split(None, 1)
        n, p = n.strip(), os.path.join(FIG, n.strip())
        if not os.path.exists(p):
            fail.append("%s is missing from this repository" % n)
            print("   %-26s MISSING" % n)
        elif sha(p) != h:
            fail.append("%s is not the reviewed figure (hash in figures/FIGURES.sha256)" % n)
            print("   %-26s DIFFERENT from figures/FIGURES.sha256" % n)
        else:
            print("   %-26s same as the reviewed figure  sha256 %s" % (n, h[:16]))
    print("   (both PNG files were also re-rendered in a temporary folder; that rendering is not compared, because")
    print("    a PNG depends on the renderer and the fonts, and it is kept only if this check fails.)")

print("\n5. TEXT: README.md, METHODS.md and claim_ledger.md, filled in by name from the audit values and checked")
r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "check_prose.py"), ROOT,
                    os.path.join(TMP, "report_tables.json"), os.path.join(TMP, "preflight_tables.json")] + (["--write"] if WRITE else []),
                   capture_output=True, text=True)
print("   " + (r.stdout + r.stderr[-2000:]).strip().replace("\n", "\n   "))
if r.returncode != 0:
    fail.append("the text check failed (see step 5)")
print("\n" + "=" * 100)
if WRITE:
    shutil.rmtree(TMP, ignore_errors=True)
    if fail:
        print("WRITTEN, AND A CHECK FAILED:")
        for f in fail:
            print("  - " + f)
        sys.exit(1)
    print("WRITTEN, NOT VERIFIED. --write replaced the committed copies with this machine's output and compared")
    print("nothing. Run the command again without --write to verify.")
    sys.exit(0)
if fail:
    print("FAILED:")
    for f in fail:
        print("  - " + f)
    print("\nThis run's output is kept for comparison in: " + TMP)
    sys.exit(1)
shutil.rmtree(TMP, ignore_errors=True)
print("PASS. Every raw file matched its hash, both audits ran with no failed section, every audit table and plotted")
print("value is the same as the committed copy, both committed figures match their reviewed hash, and README.md,")
print("METHODS.md and claim_ledger.md are what their source texts and the audit values give.")
