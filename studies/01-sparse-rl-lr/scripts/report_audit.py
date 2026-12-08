#!/usr/bin/env python3
"""Deterministic audit for the W1/W2 technical note. Reads ONLY raw result files and prints every number for the
report and the Methods Appendix. No number in the report may come from anywhere else.

Usage: report_audit.py <root> [tables.json]
<root> holds w1/, w2/ and prereg/ (the data/ folder of this study). The optional second argument receives the
same numbers in machine-readable form; the figure script reads only that file.
Units: 'KL factor' = error on the one-step sequence KL (K). 'rate factor' = sqrt(KL factor) (K ~ rate^2).
'pts' = percentage points. Counts are out of 500 problems unless stated.
"""
import glob, hashlib, itertools, json, math, os, statistics, sys

R = sys.argv[1]
USED = []
CK = {}         # values one section hands to a later one
NV = {}         # named values: every result number in README.md and METHODS.md is filled in from here, by name


def N(key, value):
    """Register one named value for the text. A key can be set once; S11 prints them all and the tables file carries them."""
    assert key not in NV, key
    NV[key] = value
    return value
T = {}          # machine-readable copy of the printed tables (for the figures)


def P(*a):
    print(*a)


def path(*p):
    return os.path.join(R, *p)


def jl(*p):
    f = path(*p)
    USED.append(f)
    return [json.loads(l) for l in open(f) if l.strip()]


def jd(*p):
    f = path(*p)
    USED.append(f)
    return json.load(open(f))


med = statistics.median
mean = lambda x: sum(x) / len(x)


def minfac(lg):
    """The smallest median |x - c| over every constant c, returned as a factor. lg holds log2 ratios.
    The optimum is a data point or the midpoint of two, so the candidates are enumerated exactly.
    A median of logs minimises the MEAN absolute error, not the median one, which is why this search is needed."""
    return 2 ** min(med([abs(x - (a + b) / 2) for x in lg])
                    for a, b in itertools.combinations_with_replacement(lg, 2))


def wilson(k, n, z=1.959964):
    p = k / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return 100 * (c - h) / d, 100 * (c + h) / d


# ---------------------------------------------------------------- S1
def s1_p3():
    P("\n==== S1. W2 Stage B: the Fisher-mass rule (P3 = 0.5 * rate^2 * sum of Fisher in the mask), three error definitions")
    rows = jl("w2", "full", "stageB_branches.jsonl")
    main = [r for r in rows if r["mask"] != "M6"]
    small = [r for r in main if 1e-6 <= r["K_fp32"] <= 0.05]
    P("rows %d; main (M0..M5) %d; small-step (1e-6 <= K_fp32 <= 0.05) %d; gradient batches %d" % (len(rows), len(main), len(small), len({r["batch"] for r in rows})))
    P("formula check K_pred_P3 / (0.5*lr^2*sumF_B): %.4f" % (rows[0]["K_pred_P3"] / (0.5 * rows[0]["lr"] ** 2 * rows[0]["sumF_B"])))
    masks = sorted({r["mask"] for r in main})
    # slope check
    sl = []
    for m in masks:
        for b in sorted({r["batch"] for r in main}):
            rr = sorted([r for r in small if r["mask"] == m and r["batch"] == b], key=lambda r: r["lr"])
            if len(rr) >= 2:
                x = [math.log(r["lr"]) for r in rr]
                y = [math.log(r["K_fp32"]) for r in rr]
                mx, my = mean(x), mean(y)
                sl.append(sum((a - mx) * (b_ - my) for a, b_ in zip(x, y)) / sum((a - mx) ** 2 for a in x))
    P("slope of log K against log rate, per mask and batch, small-step: min %.3f max %.3f (n=%d)" % (min(sl), max(sl), len(sl)))
    N("w2.slope.min", min(sl)), N("w2.slope.max", max(sl)), N("w2.slope.n", len(sl))
    N("w2.branches.all", len(rows)), N("w2.branches.main", len(main)), N("w2.branches.small", len(small)), N("w2.batches", len({r["batch"] for r in rows}))
    P("DEF A (absolute, no fitted constant; observed K / P3; >1 = rule under-predicts movement)")
    for name, rs in (("all main branches [pre-registered H1 set]", main), ("small-step branches", small)):
        e = [math.log2(r["K_fp32"] / r["K_pred_P3"]) for r in rs]
        a = med([abs(x) for x in e])
        P("  %s: n=%d median KL factor %.1f (rate factor %.1f); min %.1f max %.0f; share observed>predicted %.2f"
          % (name, len(e), 2 ** a, 2 ** (a / 2), 2 ** min(e), 2 ** max(e), mean([x > 0 for x in e])))
        k_ = "w2.h1.%s." % ("all" if rs is main else "small")
        N(k_ + "n", len(e)), N(k_ + "kl", 2 ** a), N(k_ + "rate", 2 ** (a / 2)), N(k_ + "min", 2 ** min(e)), N(k_ + "max", 2 ** max(e)), N(k_ + "under_pct", 100 * mean([x > 0 for x in e]))
    A = {m: med([r["K_fp32"] / r["K_pred_P3"] for r in small if r["mask"] == m]) for m in masks}
    C = {m: med([2 * r["K_fp32"] / r["lr"] ** 2 for r in small if r["mask"] == m]) for m in masks}
    info = {r["mask"]: r for r in rows if r["batch"] == 0 and r["rate_index"] == 0}
    P("DEF B (relative to full: rule says C(M)/C(full) = Fisher share phi) and per-mask table")
    P("  mask density phi C_ratio_observed equal-KL_rate_multiplier_observed rule_multiplier  A_KL_factor  B_KL_factor B_rate_factor")
    fb = []
    for m in masks:
        phi = info[m]["sumF_B"] / info["M0"]["sumF_B"]
        cr = C[m] / C["M0"]
        f = phi / cr
        if m != "M0":
            fb.append(f ** 0.5)
        P("  %s %.4g %.5g %.4g %.1f %.2f %.1f %.1f %.2f" % (m, info[m]["density"], phi, cr, cr ** -0.5, phi ** -0.5, A[m], f, f ** 0.5))
        T.setdefault("s1_masks", {})[m] = {"density": info[m]["density"], "phi": phi, "c_ratio": cr, "observed_multiplier": cr ** -0.5, "fisher_mass_multiplier": phi ** -0.5}
        N("w2.mask.%s.count" % m, info[m]["count"]), N("w2.mask.%s.density_pct" % m, 100 * info[m]["density"]), N("w2.mask.%s.density" % m, info[m]["density"]), N("w2.mask.%s.phi" % m, phi)
        N("w2.pool.%s.c_ratio" % m, cr), N("w2.pool.%s.mult" % m, cr ** -0.5), N("w2.pool.%s.rule_mult" % m, phi ** -0.5), N("w2.pool.%s.A" % m, A[m]), N("w2.pool.%s.B_kl" % m, f), N("w2.pool.%s.B_rate" % m, f ** 0.5)
    P("  B rate factor over 5 masks: min %.1f median %.1f max %.1f; identity B = A(full)/A(mask) max rel. error %.2e"
      % (min(fb), med(fb), max(fb), max(abs((A["M0"] / A[m]) / ((info[m]["sumF_B"] / info["M0"]["sumF_B"]) / (C[m] / C["M0"])) - 1) for m in masks)))
    N("w2.defB.rate.min", min(fb)), N("w2.defB.rate.med", med(fb)), N("w2.defB.rate.max", max(fb))
    for m in masks:
        by = [med([2 * r["K_fp32"] / r["lr"] ** 2 for r in small if r["mask"] == m and r["batch"] == b]) for b in sorted({r["batch"] for r in main})]
        by0 = [med([2 * r["K_fp32"] / r["lr"] ** 2 for r in small if r["mask"] == "M0" and r["batch"] == b]) for b in sorted({r["batch"] for r in main})]
        P("  %s C ratio by batch: %s ; C(M) max/min over batches %.2f" % (m, " ".join("%.4g" % (x / y) for x, y in zip(by, by0)), max(by) / min(by)))
    e = [math.log2(r["K_fp32"] / r["K_pred_P3"]) for r in small]
    m0 = med(e)
    d = [abs(x - m0) for x in e]
    i = d.index(max(d))
    P("H2 (pre-registered, W2 proposal v0.3 section 6): on masks of the SAME density, does Fisher mass (P3) predict one-step KL better than density (P1 = 0.5*lr^2*Tr(F)*p)? Measured as H1 is measured, median |log2(observed/predicted)|, reported as an error factor. The locked text does not fix this choice; see the note under the table.")

    def p1pred(r):
        return 0.5 * r["lr"] ** 2 * r["trace_B"] * r["density"]

    def efac(rs, f):
        return 2 ** med([abs(math.log2(r["K_fp32"] / f(r))) for r in rs])

    def p3pred(r):
        return r["K_pred_P3"]

    for label, ms in (("1% set (M1 uniform, M2 top-Fisher, M3 tensor-matched)", ("M1", "M2", "M3")),
                      ("0.1% set (M4 uniform, M5 top-Fisher)", ("M4", "M5")),
                      ("both sets pooled", ("M1", "M2", "M3", "M4", "M5"))):
        for sub, sname in ((main, "all branches"), (small, "small-step")):
            rs = [r for r in sub if r["mask"] in ms]
            ea, eb = efac(rs, p3pred), efac(rs, p1pred)
            P("  %s | %s | n=%d | P3 error factor %.1fx | P1 error factor %.1fx | %s"
              % (label, sname, len(rs), ea, eb, "P3 better (the H2 direction)" if ea < eb else "P1 better"))
            T.setdefault("h2", {})["%s|%s" % (label, sname)] = {"n": len(rs), "p3_error_factor": ea, "p1_error_factor": eb, "p3_better": ea < eb}
            k_ = "w2.h2.%s.%s." % ({"1": "one", "0": "tenth", "b": "pool"}[label[0]], "all" if sub is main else "small")
            N(k_ + "n", len(rs)), N(k_ + "p3", ea), N(k_ + "p1", eb)
    P("  per mask, all branches: " + "; ".join("%s P3 %.1fx P1 %.1fx"
      % (m, efac([r for r in main if r["mask"] == m], p3pred), efac([r for r in main if r["mask"] == m], p1pred))
      for m in ("M1", "M2", "M3", "M4", "M5")))
    EQ = ("M1", "M2", "M3", "M4", "M5")
    PHI = {m: info[m]["sumF_B"] / info["M0"]["sumF_B"] for m in ("M0",) + EQ}
    CA = {m: med([2 * r["K_fp32"] / r["lr"] ** 2 for r in main if r["mask"] == m]) for m in ("M0",) + EQ}

    def two(x, y):
        return max(x / y, y / x)

    P("  The locked text does not fix H2's error measure: section 6 says only that P3 has 'a lower prediction error' than P1, and section 5 gives P1 as 'density p', so the scale 0.5*lr^2*Tr(F)*p above is this script's choice. We read the measure as H1's, which is the DEF A line above, and print two other readings beside it. Nothing here is a second pre-registered test.")
    P("  READING 2, DEF B: predict C(M)/C(full) instead of the absolute KL, which measures each mask against full training, so full training's own error enters every ratio. There is no factor common to every branch: observed/P3 is %.0f for full training and %.0f to %.0f over the five masks, and a mask's DEF B error is the first divided by the second. P3 says the Fisher share phi, P1 says the density p. Two-sided error factor, because P3 over-predicts the ratio on every mask while P1 over-predicts on some masks and under-predicts on others. C ratios from the small-step branches:"
      % (A["M0"], min(A[m] for m in EQ), max(A[m] for m in EQ)))
    nb1 = nb1a = 0
    for m in EQ:
        cr, cra = C[m] / C["M0"], CA[m] / CA["M0"]
        e3, e1 = two(PHI[m], cr), two(info[m]["density"], cr)
        nb1 += int(e1 < e3)
        nb1a += int(two(info[m]["density"], cra) < two(PHI[m], cra))
        P("      %s | observed C ratio %.4g | P3 predicts phi %.5g, error %.1fx (%s) | P1 predicts p %.4g, error %.1fx (%s) | closer: %s"
          % (m, cr, PHI[m], e3, "over" if PHI[m] > cr else "under", info[m]["density"], e1,
             "over" if info[m]["density"] > cr else "under", "P3 (Fisher mass)" if e3 < e1 else "P1 (density)"))
        T.setdefault("h2_defB", {})[m] = {"c_ratio": cr, "phi": PHI[m], "p": info[m]["density"], "p3_error": e3, "p1_error": e1, "p3_closer": e3 < e1}
    P("      DEF B VERDICT: P1 (density) is closer on %d of the %d equal-density masks, which REVERSES the DEF A verdict above. On all branches rather than the small-step ones it is %d of %d, the same way." % (nb1, len(EQ), nb1a, len(EQ)))

    # Why the two readings disagree, and the free-constant demonstration the owner's reviewer asked for.
    eqb = [r for r in main if r["mask"] in EQ]
    u3 = sum(1 for r in eqb if r["K_fp32"] > p3pred(r))
    u1 = sum(1 for r in eqb if r["K_fp32"] > p1pred(r))
    f5 = efac(eqb, lambda r: 5 * p1pred(r))
    def fit_med(rs, f):
        """One constant per rule, set to the median of observed/predicted, which is what S9 does."""
        rat = [r["K_fp32"] / f(r) for r in rs]
        c = med(rat)
        return 2 ** med([abs(math.log2(x / c)) for x in rat])

    def fit_best(rs, f):
        """The constant that MINIMISES the median error, found by the exact search in minfac."""
        return minfac([math.log2(r["K_fp32"] / f(r)) for r in rs])

    P("      WHY THEY DISAGREE: both rules under-predict every equal-density branch (P3 on %d of %d, P1 on %d of %d), so DEF A rewards whichever prediction is larger and compares levels, not shapes. A free constant shows it: multiply P1 by 5 and change nothing else, and P1 wins DEF A, %.0fx against %.0fx pooled."
      % (u3, len(eqb), u1, len(eqb), f5, efac(eqb, p3pred)))
    P("      Fitting one constant per rule IS a comparison of shapes, and P3 wins it, but the margin depends on how the constant is set. Constant = median observed/predicted, as S9 does: P3 %.2fx against P1 %.2fx pooled. Constant chosen to minimise each rule's own median error: P3 %.2fx against P1 %.2fx."
      % (fit_med(eqb, p3pred), fit_med(eqb, p1pred), fit_best(eqb, p3pred), fit_best(eqb, p1pred)))
    T["h2_free_constant"] = {"p1_times_5_error": f5, "p3_error": efac(eqb, p3pred), "p3_underpredicts": u3, "p1_underpredicts": u1, "n": len(eqb),
                             "fitted_median_ratio": [fit_med(eqb, p3pred), fit_med(eqb, p1pred)],
                             "fitted_minimising": [fit_best(eqb, p3pred), fit_best(eqb, p1pred)]}

    # Reading 3: equal-density masks against each other. Chosen after the data.
    P("  READING 3, CHOSEN AFTER THE DATA: equal-density masks against each other, which needs neither an overall scale nor full training. Density predicts no difference at all inside a set, so its prediction is 1:")
    ordp = ordok = 0
    pe = []
    for ms in (("M2", "M1"), ("M3", "M1"), ("M2", "M3"), ("M5", "M4")):
        a_, b_ = ms
        obs, pr = C[a_] / C[b_], PHI[a_] / PHI[b_]
        P("      %s / %s | observed %.4g | phi predicts %.4g, error %.1fx | density predicts 1, error %.4gx"
          % (a_, b_, obs, pr, two(pr, obs), two(1.0, obs)))
        pe.append(two(pr, obs))
    for ms in (("M1", "M2", "M3"), ("M4", "M5")):
        for x in range(len(ms)):
            for y in range(x + 1, len(ms)):
                a_, b_ = ms[x], ms[y]
                ordp += 1
                ordok += int((PHI[a_] > PHI[b_]) == ((C[a_] / C["M0"]) > (C[b_] / C["M0"])))
    P("      phi orders %d of %d within-set pairs correctly and its ratios are out by %.1fx to %.1fx, where density predicts no difference. The ordering does not depend on the normalisation; the comparison of sizes belongs to this reading, which was chosen after the data." % (ordok, ordp, min(pe), max(pe)))
    T["h2_pairwise"] = {"pairs": ordp, "correct_order": ordok, "phi_error_min": min(pe), "phi_error_max": max(pe)}

    # Sign test over the gradient batches, which is what three batches can support.
    nbat = sorted({r["batch"] for r in main})
    wins = 0
    for b in nbat:
        rs = [r for r in main if r["mask"] in EQ and r["batch"] == b]
        wins += int(efac(rs, p3pred) < efac(rs, p1pred))
    kk = max(wins, len(nbat) - wins)
    pv = min(1.0, 2 * sum(math.comb(len(nbat), z) for z in range(kk, len(nbat) + 1)) / 2 ** len(nbat))
    P("  SIGN TEST over the gradient batches, pooled equal-density sets, DEF A: P3 is the better of the two on %d of %d batches. Two-sided sign test p = %.2f, which is the smallest p that %d batches can give, so this is a direction check and not an interval."
      % (wins, len(nbat), pv, len(nbat)))
    T["h2_sign_test"] = {"batches": len(nbat), "p3_wins": wins, "two_sided_p": pv}
    # Bootstrap over gradient batches. The proposal's analysis plan (line 150) asks for one for H1 and H2; it was
    # not computed at the pre-registered time. With 3 batches all 3**3 resamples with replacement are enumerated,
    # so this is exact, not sampled, and it reproduces byte for byte.
    def ffac(rs, f):
        rat = [r["K_fp32"] / f(r) for r in rs]
        c = med(rat)
        return 2 ** med([abs(math.log2(x / c)) for x in rat])

    bats = sorted({r["batch"] for r in main})
    draws = list(itertools.product(bats, repeat=len(bats)))
    P("  H2 bootstrap over gradient batches (proposal v0.3 line 150; COMPUTED AFTER THE FACT, not at the pre-registered time). All %d resamples of the %d real batches with replacement, enumerated rather than sampled. 27 resamples recombine the same 3 batches: read the ranges as a spread, not as an interval."
      % (len(draws), len(bats)))
    for label, ms in (("1% set (M1, M2, M3)", ("M1", "M2", "M3")), ("0.1% set (M4, M5)", ("M4", "M5")),
                      ("both sets pooled", ("M1", "M2", "M3", "M4", "M5"))):
        base = [r for r in main if r["mask"] in ms]
        pooled = len(ms) == 5
        ru, rf, rm, w = [], [], [], 0
        for dr in draws:
            rs = [r for b in dr for r in base if r["batch"] == b]
            u3, u1, f3, f1 = efac(rs, p3pred), efac(rs, p1pred), ffac(rs, p3pred), ffac(rs, p1pred)
            ru.append(u1 / u3)
            rf.append(f1 / f3)
            w += int(u3 < u1 and f3 < f1)
            if pooled:
                rm.append(minfac([math.log2(r["K_fp32"] / p1pred(r)) for r in rs])
                          / minfac([math.log2(r["K_fp32"] / p3pred(r)) for r in rs]))
        P("      %s | P1 error divided by P3 error: no constant %.2f to %.2f ; median-ratio constant fitted inside each resample %.1f to %.1f%s | P3 the better in every form shown, in %d of %d resamples, which recombine the same 3 batches"
          % (label, min(ru), max(ru), min(rf), max(rf),
             (" ; minimising constant %.2f to %.2f" % (min(rm), max(rm))) if pooled else "", w, len(draws)))
        T.setdefault("h2_boot", {})[label] = {"ratio_no_constant": [min(ru), max(ru)], "ratio_median_constant": [min(rf), max(rf)],
                                              "ratio_minimising_constant": [min(rm), max(rm)] if pooled else None,
                                              "p3_better_both_forms": w, "resamples": len(draws)}
    h1c, h1r, h1m = [], [], []
    for dr in draws:
        rs = [r for b in dr for r in main if r["batch"] == b]
        lg = [math.log2(r["K_fp32"] / p3pred(r)) for r in rs]
        c = med(lg)
        h1c.append(2 ** c)
        h1r.append(2 ** med([abs(x - c) for x in lg]))
        h1m.append(minfac(lg))
    P("      H1 over all %d main branches, same resamples: its median error with no fitted constant runs %.0f to %.0f as a KL factor, far outside its factor-of-2 bar, so H1 fails in every resample. Every branch under-predicts, so that figure is also the median observed/predicted ratio; with that constant fitted the median residual runs %.2f to %.2f, and with the minimising constant %.2f to %.2f. Both dip below 2 in some resamples, so the verdict rests on the unfitted figure and not on these."
      % (len(main), min(h1c), max(h1c), min(h1r), max(h1r), min(h1m), max(h1m)))
    T["h1_boot"] = {"median_ratio": [min(h1c), max(h1c)], "residual_median_constant": [min(h1r), max(h1r)],
                    "residual_minimising_constant": [min(h1m), max(h1m)], "resamples": len(draws)}
    P("DEF C (one fitted global constant, small-step): constant = KL factor %.1f; median residual KL factor %.2f (rate %.2f); worst %.0f (rate %.1f) at mask %s batch %d rate_index %d"
      % (2 ** m0, 2 ** med(d), 2 ** (med(d) / 2), 2 ** max(d), 2 ** (max(d) / 2), small[i]["mask"], small[i]["batch"], small[i]["rate_index"]))
    N("w2.defC.small.const", 2 ** m0), N("w2.defC.small.resid_kl", 2 ** med(d)), N("w2.defC.small.resid_rate", 2 ** (med(d) / 2)), N("w2.defC.small.worst_kl", 2 ** max(d))
    return C


# ---------------------------------------------------------------- S2
def s2_prospective():
    P("\n==== S2. W2 checks: prospective test of the post hoc rule P9 = (sum over mask of sqrt(Fisher))^2 on 4 new masks")
    pred = jd("w2", "checks", "checks_predictions.json")
    rows = jl("w2", "checks", "checks_branches.jsonl")
    P("predictions written (UTC): %s ; pass rule: measured rate multiplier within a factor 1.5 of the prediction, for at least 3 of 4 new masks" % pred["written_before_measurement"])
    batches = sorted({(r["batch"], r["kind"]) for r in rows})
    P("gradient batches: %s" % batches)
    res = {}
    for b, kind in batches:
        c0 = med([r["C"] for r in rows if r["batch"] == b and r["mask"] == "M0"])
        for m in sorted({r["mask"] for r in rows if r["batch"] == b}):
            cm = med([r["C"] for r in rows if r["batch"] == b and r["mask"] == m])
            res.setdefault(m, []).append((b, kind, cm / c0, (c0 / cm) ** 0.5))
    P("  mask definitions. 'plan' = the sentence in prereg/ADDENDUM_3_checks_before_data.md (written before the data); 'code' = the line in w2/w2_checks.py that built the mask; count and density from checks_predictions.json. FA = diagonal Fisher on half A; t[f] = threshold of the top fraction f of all weights by FA.")
    plan = {}
    fa = path("prereg", "ADDENDUM_3_checks_before_data.md")
    USED.append(fa)
    for l in open(fa):
        for m in ("N1", "N2", "N3", "N4"):
            if l.startswith("- %s:" % m):
                plan[m] = l.strip()[2:]
    code = {}
    fc = path("w2", "w2_checks.py")
    USED.append(fc)
    for l in open(fc):
        l = l.strip()
        if l.startswith('masks["') and l[7:9] in ("M1", "M2", "N1", "N2", "N3", "N4"):
            code[l[7:9]] = l
    for m in ("M1", "M2", "N1", "N2", "N3", "N4"):
        P("  %s | count %d | density %.6f | plan: %s | code: %s" % (m, pred["pred"][m]["count"], pred["pred"][m]["density"], plan.get(m, "(control mask of Stage B, repeated)"), code[m]))
    P("  mask kind  P9_predicted_rate_multiplier  observed_by_batch  median_observed  pred/obs  within_1.5  Fisher-mass(P3)_predicted_multiplier")
    npass = 0
    for m in ("M1", "M2", "N1", "N2", "N3", "N4"):
        pr = pred["pred"][m]["P9_rate_multiplier"]
        real = [x[3] for x in res[m] if x[1] == "real"]
        o = med(real)
        f = pr / o
        ok = max(f, 1 / f) <= 1.5
        if m.startswith("N") and ok:
            npass += 1
        p3 = pred["pred"][m]["P3_C_ratio"] ** -0.5
        P("  %s %s %.2f [%s] %.2f %.3f %s %.2f" % (m, "new" if m.startswith("N") else "fitted-on", pr, " ".join("%.2f" % x for x in real), o, f, "PASS" if ok else "FAIL", p3))
        T.setdefault("s2", {})[m] = {"kind": "new" if m.startswith("N") else "fitted-on", "p9_multiplier": pr, "fisher_mass_multiplier": p3, "observed_by_batch": real, "observed_median": o,
                                     "pred_over_obs": f, "density": pred["pred"][m]["density"]}
    P("  new masks passing: %d of 4 -> rule %s" % (npass, "PASSED" if npass >= 3 else "FAILED"))
    ONE = [m for m in ("M1", "M2", "N3", "N4") if 0.009 <= pred["pred"][m]["density"] <= 0.011]
    P("  Reading 3 of the H2 block in S1, carried over to every mask here at about 1%% density (%s). Observed C ratio is the median over the real batches; phi is the Fisher share in checks_predictions.json:"
      % "; ".join("%s density %.6f" % (m, pred["pred"][m]["density"]) for m in ONE))
    oc = {m: med([x[2] for x in res[m] if x[1] == "real"]) for m in ONE}
    ph = {m: pred["pred"][m]["P3_C_ratio"] for m in ONE}
    ok_order, n_pair, errs, worse = 0, 0, [], 0
    for x in range(len(ONE)):
        for y in range(x + 1, len(ONE)):
            hi, lo = (ONE[x], ONE[y]) if oc[ONE[x]] > oc[ONE[y]] else (ONE[y], ONE[x])
            obs, prd = oc[hi] / oc[lo], ph[hi] / ph[lo]
            e = max(obs / prd, prd / obs)
            n_pair += 1
            errs.append(e)
            worse += int(e > obs)
            ok_order += int((ph[hi] > ph[lo]) == (oc[hi] > oc[lo]))
            P("      %s / %s | observed %.4g | phi predicts %.4g, error %.1fx | density predicts 1, error %.4gx"
              % (hi, lo, obs, prd, e, obs))
    P("      phi orders %d of %d pairs correctly here too, but its errors run %.1fx to %.1fx, and on %d of the %d pairs it is FURTHER off than predicting no difference at all. The closeness seen on the Stage B masks in S1 does not carry over to these."
      % (ok_order, n_pair, min(errs), max(errs), worse, n_pair))
    T.setdefault("s2", {})["one_pct_pairs"] = {"masks": ONE, "pairs": n_pair, "correct_order": ok_order,
                                               "phi_error_min": min(errs), "phi_error_max": max(errs), "phi_worse_than_no_difference": worse}
    P("  no-reward (coin-flip) batch, C ratio to full: " + "; ".join("%s %.4g" % (m, x[2]) for m in ("M1", "M2") for x in res[m] if x[1] == "null")
      + " | real batches: " + "; ".join("%s %s" % (m, " ".join("%.4g" % x[2] for x in res[m] if x[1] == "real")) for m in ("M1", "M2")))
    c0s = [med([r["C"] for r in rows if r["batch"] == b and r["mask"] == "M0"]) for b, _ in batches]
    P("  C(full) by batch: %s ; max/min %.1f (rate factor %.1f)" % (" ".join("%.3g" % x for x in c0s), max(c0s) / min(c0s), (max(c0s) / min(c0s)) ** 0.5))


# ---------------------------------------------------------------- S3
def s3_sweep():
    P("\n==== S3. W1 learning-rate sweep (dev set, 120 updates, seed 100, greedy batch scoring) and the reject rule")
    P("reject rule (W1 card v2.2): over the LAST 12 updates against the FIRST 10 updates: (i) mean response length >= 2.0x, or (ii) >= 50% of responses hit the token cap, or (iii) mean token entropy < 0.25x. Choice: highest dev among not rejected; ties to the lower rate.")
    fam = {}
    for d in sorted(glob.glob(path("w1", "runs", "sw_*"))):
        rf, lf = os.path.join(d, "result.json"), os.path.join(d, "log.jsonl")
        if not os.path.exists(lf):
            continue
        USED.append(lf)
        log = [json.loads(l) for l in open(lf) if l.strip()]
        res = None
        if os.path.exists(rf):
            USED.append(rf)
            res = json.load(open(rf))
        name = os.path.basename(d)
        f, lr = name.split("_")[1], float(name.split("_")[2])
        first, last = log[:10], log[-12:]
        nresp = 32
        lr_ = mean([x["mean_len"] for x in last]) / mean([x["mean_len"] for x in first])
        er = mean([x["entropy"] for x in last]) / mean([x["entropy"] for x in first])
        cap = sum(x["hit_max"] for x in last) / (nresp * len(last))
        flags = [lr_ >= 2.0, cap >= 0.5, er < 0.25]
        fam.setdefault(f, []).append({"lr": lr, "dev": res["dev"]["correct"] if res else None, "updates_logged": len(log), "len_ratio": lr_,
                                      "entropy_ratio": er, "cap_frac": cap, "rejected": any(flags), "why": "".join(c for c, x in zip("LCE", flags) if x)})
    P("  family rate dev_correct/500 length_ratio entropy_ratio cap_fraction rejected(L=length C=cap E=entropy) updates_logged")
    for f in sorted(fam):
        rs = sorted(fam[f], key=lambda r: r["lr"])
        for r in rs:
            P("  %s %.3g %s %.2f %.3f %.3f %s %d" % (f, r["lr"], r["dev"], r["len_ratio"], r["entropy_ratio"], r["cap_frac"], ("yes:" + r["why"]) if r["rejected"] else "no", r["updates_logged"]))
        for r in rs:
            k_ = "w1.sweep.%s.%g." % (f, r["lr"])
            N(k_ + "ent", r["entropy_ratio"]), N(k_ + "margin", r["entropy_ratio"] - 0.25), N(k_ + "updates", r["updates_logged"])
            if r["dev"] is not None:
                N(k_ + "dev", r["dev"])
        ok = [r for r in rs if not r["rejected"] and r["dev"] is not None]
        sc = [r for r in rs if r["dev"] is not None]
        win = sorted(ok, key=lambda r: (-r["dev"], r["lr"]))[0]
        best = sorted(sc, key=lambda r: (-r["dev"], r["lr"]))[0]
        N("w1.sweep.%s.chosen" % f, win["lr"]), N("w1.sweep.%s.best_raw" % f, best["lr"]), N("w1.sweep.%s.best_over_chosen" % f, best["lr"] / win["lr"])
        for r in rs:
            why = " and ".join(n_ for c_, n_ in (("L", "length"), ("C", "cap"), ("E", "entropy")) if c_ in r["why"])
            N("w1.sweep.%s.%g.rate" % (f, r["lr"]), r["lr"])
            N("w1.sweep.%s.%g.status" % (f, r["lr"]), "**chosen**" if r is win else ("rejected: " + why if r["rejected"] else "kept, not chosen"))
        P("    -> %s: chosen rate %.3g (dev %d). Best raw dev: rate %.3g (dev %d). Best-raw / chosen rate = %.1fx."
          % (f, win["lr"], win["dev"], best["lr"], best["dev"], best["lr"] / win["lr"]))
        P("       entropy ratio minus the 0.25 reject line: chosen rate %.3g: %+.3f (above the line, kept) ; " % (win["lr"], win["entropy_ratio"] - 0.25)
          + " ; ".join("rejected rate %.3g: %+.3f" % (r["lr"], r["entropy_ratio"] - 0.25) for r in rs if "E" in r["why"]))


# ---------------------------------------------------------------- S4
def s4_fisher():
    P("\n==== S4. W1 Fisher estimator and mask (from w1_run.py do_fisher and fisher_report.json)")
    fr = jd("w1", "runs", "fisher", "fisher_report.json")
    P("formula: F_j = sum over i=1..N of ( d/d theta_j  sum_t log p_theta(y_i,t | x_i, y_i,<t) )^2 ; one response y_i per prompt, sampled from the base model at temperature 1; gradient of the summed token log-probability of the whole response; no division by N or by length; base weights (step 0).")
    P("mask: the k weights with the largest F_j over ALL tensors (one global threshold found by bisection); one mask for all seeds.")
    P("N prompts %d (first N of the training pool; sha %s); total weights %d; k target %d; k actual %d; threshold %.6g"
      % (fr["prompts"], fr["prompts_sha"][:16], fr["total_params"], fr["k_target"], fr["k_actual"], fr["threshold"]))
    for k_ in ("prompts", "total_params", "k_target", "k_actual", "threshold"):
        N("w1.fisher." + k_, fr[k_])
    P("W2 Fisher (Stage A): see stageA_report.json; 2 x 800 prompts, split halves A and B (masks chosen on A, mass measured on B).")


# ---------------------------------------------------------------- S5/S6
def s56_w1():
    P("\n==== S5. W1 arms, seeds and pairing (from each run's result.json)")
    runs = {}
    for d in sorted(glob.glob(path("w1", "runs", "a[0-9]_*"))):
        rf = os.path.join(d, "result.json")
        if os.path.exists(rf):
            USED.append(rf)
            runs[os.path.basename(d)] = json.load(open(rf))
    arms = {}
    for n, r in runs.items():
        arms.setdefault(n.split("_")[0], []).append((n, r))
    P("pairing rule in the runner: prompt batch at update s = Random(seed*100003 + s).sample(train, 4); engine sampling seed = seed; random-mask seed = seed. So runs with the same seed see the same prompt order in every arm; sampled responses differ once weights differ.")
    P("  arm mode rate seeds updates trainable_weights (one number when every seed has the same count, else one per seed) dev_correct_per_seed dev_mean%")
    for a in sorted(arms):
        rs = arms[a]
        r0 = rs[0][1]
        dev = [r["dev"]["correct"] for _, r in rs]
        tw = [r.get("mask_coords") or r.get("total_params") for _, r in rs]      # per seed: a Bernoulli random mask is drawn again for each seed
        N("w1.run.%s.rate" % a, r0["lr"]), N("w1.run.%s.updates" % a, r0["updates"]), N("w1.run.%s.w_min" % a, min(tw)), N("w1.run.%s.w_max" % a, max(tw))
        for (_, r), w_ in zip(rs, tw):
            N("w1.run.%s.w_s%d" % (a, r["seed"]), w_), N("w1.run.%s.dev_s%d" % (a, r["seed"]), r["dev"]["correct"])
        P("  %s %s %.3g %s %s %s %s %.1f" % (a, r0["arm"], r0["lr"], [r["seed"] for _, r in rs], r0["updates"], tw[0] if len(set(tw)) == 1 else tw, dev, 100 * mean(dev) / 500))
    P("\n==== S6. W1 sealed MATH-500: two scorings of the same BF16 weight files, both in batch mode, greedy")
    t1 = jd("w1", "runs", "test", "test_results.json")
    t2 = jd("w1", "runs", "rescore", "test_results.json")
    P("  run first_scoring second_scoring difference flips_of_500 mean@4_second(%)")
    fl, df = [], []
    by = {}
    for k in t1:
        g1, g2 = t1[k]["greedy"], t2[k]["greedy"]
        f = sum(x != y for x, y in zip(g1["per_item"], g2["per_item"]))
        m4 = t2[k].get("mean4", {}).get("accuracy")
        P("  %s %d %d %+d %d %s" % (k, g1["correct"], g2["correct"], g2["correct"] - g1["correct"], f, "%.2f" % (100 * m4) if m4 is not None else "-"))
        if k != "base":
            fl.append(f)
            df.append(g2["correct"] - g1["correct"])
            by.setdefault(k.split("/")[-1].split("_")[0], []).append((g1["correct"], g2["correct"], m4))
    P("  trained runs: flips min %d max %d (%.1f%% to %.1f%% of items); run total change min %+d max %+d problems (%.1f to %+.1f pts); base flips %d"
      % (min(fl), max(fl), min(fl) / 5, max(fl) / 5, min(df), max(df), min(df) / 5, max(df) / 5,
         sum(x != y for x, y in zip(t1["base"]["greedy"]["per_item"], t2["base"]["greedy"]["per_item"]))))
    N("w1.noise.flips_min", min(fl)), N("w1.noise.flips_max", max(fl)), N("w1.noise.flips_min_pct", min(fl) / 5), N("w1.noise.flips_max_pct", max(fl) / 5)
    N("w1.noise.d_min", min(df)), N("w1.noise.d_max", max(df)), N("w1.noise.base_flips", sum(x != y for x, y in zip(t1["base"]["greedy"]["per_item"], t2["base"]["greedy"]["per_item"])))
    P("  arm first_mean% second_mean% change_pts mean@4% (seeds)")
    ch = []
    for a in sorted(by):
        n = len(by[a])
        a1, a2 = 100 * sum(x[0] for x in by[a]) / (500 * n), 100 * sum(x[1] for x in by[a]) / (500 * n)
        ch.append(abs(a2 - a1))
        P("  %s %.2f %.2f %+.2f %.2f (%d)" % (a, a1, a2, a2 - a1, 100 * mean([x[2] for x in by[a]]), n))
    T["noise"] = {"largest_arm_mean_change_pts": max(ch), "flips_min": min(fl), "flips_max": max(fl)}
    P("  largest arm-mean change between scorings: %.2f pts. Base: greedy %d/500, mean@4 %.2f%%" % (max(ch), t1["base"]["greedy"]["correct"], 100 * t2["base"]["mean4"]["accuracy"]))
    N("w1.noise.arm_change", max(ch)), N("w1.base.g1_correct", t1["base"]["greedy"]["correct"]), N("w1.base.m4", 100 * t2["base"]["mean4"]["accuracy"])
    lo, hi = wilson(t1["base"]["greedy"]["correct"], 500)
    P("  Wilson 95%% interval for one run at the base rate: %.1f to %.1f %%" % (lo, hi))
    nr = jd("w2", "full", "noise_report.json")
    for k_, v_ in nr.items():
        if isinstance(v_, dict):
            N("w2.repeat.%s.n" % k_, v_["n"]), N("w2.repeat.%s.same" % k_, v_["identical_outputs"]), N("w2.repeat.%s.flips" % k_, v_["score_flips"])
    P("  W2 repeat check (greedy, the 500 DEV problems, not the sealed test; base weights and the trained weights of %s; 'seq' = one prompt per call, first 60 problems): " % os.path.basename(os.path.dirname(nr["run"])) + "; ".join("%s: n %d identical outputs %d score flips %d correct %s" % (k, v["n"], v["identical_outputs"], v["score_flips"], v["correct"]) for k, v in nr.items() if isinstance(v, dict)))


# ---------------------------------------------------------------- S7
def s7_floor():
    P("\n==== S7. BF16 floor (W2 Stage B floor report and the engine check)")
    f = jd("w2", "full", "floor_report.json")
    P("  trainer: KL between two BF16 passes on the same weights %.3g; FP32 against BF16 arithmetic on the same weights %.4f" % (f["bf16_repeat_same_weights"], f["fp32_vs_bf16_arithmetic_same_weights"]))
    for r in f["rows"]:
        P("  weights moved by 1-2 BF16 steps: %d -> KL in BF16 arithmetic %.4f ; in FP32 arithmetic %.3g" % (r["weights_changed_by_1_to_2_bf16_steps"], r["KL_bf16_arithmetic"], r["KL_fp32_arithmetic"]))
    N("w2.floor.repeat", f["bf16_repeat_same_weights"])
    N("w2.floor.w_lo", min(r["weights_changed_by_1_to_2_bf16_steps"] for r in f["rows"])), N("w2.floor.w_hi", max(r["weights_changed_by_1_to_2_bf16_steps"] for r in f["rows"]))
    N("w2.floor.bf16_lo", min(r["KL_bf16_arithmetic"] for r in f["rows"])), N("w2.floor.bf16_hi", max(r["KL_bf16_arithmetic"] for r in f["rows"]))
    N("w2.floor.fp32_lo", min(r["KL_fp32_arithmetic"] for r in f["rows"])), N("w2.floor.fp32_hi", max(r["KL_fp32_arithmetic"] for r in f["rows"]))
    e = jd("w2", "checks", "checks_engine_floor.json")
    P("  engine: repeat RMS log-prob difference %.3g (tokens %d)" % (e["engine_repeat_rms"], e["tokens"]))
    for r in e["rows"]:
        P("  weights changed %d -> engine RMS %.4f ; trainer BF16 RMS %.4f ; FP32 arithmetic RMS %.3g" % (r["weights_changed"], r["engine_rms"], r["trainer_bf16_rms"], r["fp32_arith_rms"]))
    rows = jl("w2", "full", "stageB_branches.jsonl")
    c1 = [r for r in rows if r["rate_index"] == 5 and r["mask"] != "M6"]
    P("  common rate 1e-5, one step, by mask (median over batches): " + "; ".join("%s K_fp32 %.3g K_bf16 %.3g" % (m, med([r["K_fp32"] for r in c1 if r["mask"] == m]), med([r["K_bf16"] for r in c1 if r["mask"] == m])) for m in sorted({r["mask"] for r in c1})))
    lowk = [r["K_bf16"] for r in rows if r["mask"] != "M6" and r["K_fp32"] < 1e-3]
    P("  BF16 floor: median K_bf16 over branches with K_fp32 < 1e-3: %.4f (n=%d)" % (med(lowk), len(lowk)))
    N("w2.floor.med", med(lowk)), N("w2.floor.n", len(lowk))


# ---------------------------------------------------------------- S9
def spearman(xs, ys):
    """rank correlation, average ranks for ties"""
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            for k in range(i, j + 1):
                r[s[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = rank(xs), rank(ys)
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    return (sum((x - ma) * (y - mb) for x, y in zip(a, b))
            / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)))


def s9_gate():
    P("\n==== S9. The W2 gate (proposal v0.3, section 7: stop and write the negative result if ANY of four conditions is true), recomputed here from the raw files")
    rows = jl("w2", "full", "stageB_branches.jsonl")
    main = [r for r in rows if r["mask"] != "M6"]
    small = [r for r in main if 1e-6 <= r["K_fp32"] <= 0.05]

    def p1(r):
        return 0.5 * r["lr"] ** 2 * r["trace_B"] * r["density"]

    def p3(r):
        return r["K_pred_P3"]

    def efac(rs, f, key="K_fp32"):
        return 2 ** med([abs(math.log2(r[key] / f(r))) for r in rs])

    def eq(ms, sub):
        return [r for r in sub if r["mask"] in ms]

    # ---- condition 1
    a = efac(main, p3)
    b3 = efac(eq(("M1", "M2", "M3", "M4", "M5"), main), p3)
    b1 = efac(eq(("M1", "M2", "M3", "M4", "M5"), main), p1)
    EQM = ("M1", "M2", "M3", "M4", "M5")
    Cg = {m: med([2 * r["K_fp32"] / r["lr"] ** 2 for r in small if r["mask"] == m]) for m in ("M0",) + EQM}
    ig = {r["mask"]: r for r in rows if r["batch"] == 0 and r["rate_index"] == 0}
    dbP1 = 0
    for m in EQM:
        phi = ig[m]["sumF_B"] / ig["M0"]["sumF_B"]
        cr = Cg[m] / Cg["M0"]
        dbP1 += int(max(ig[m]["density"] / cr, cr / ig[m]["density"]) < max(phi / cr, cr / phi))
    P("  C1 'median |log2(K_obs/K_pred)| above 1 AND P3 not better than P1 on same-density masks': median error factor %.1fx (above 2, so the first half holds), P3 %.1fx against P1 %.1fx on the equal-density masks under DEF A, the measure C1's own first half names (P3 IS better, so the second half does not). C1 DOES NOT FIRE. Under DEF B, which predicts each mask's ratio to full training instead of its absolute KL, P1 is closer on %d of the %d equal-density masks (S1 prints the per-mask table), so a referee who reads H2's 'prediction error' as error relative to full training would score C1 as FIRING. The gate outcome is the same either way, because condition 3 fires."
      % (a, b3, b1, dbP1, len(EQM)))
    N("w2.h2.defB.p1_closer", dbP1), N("w2.h2.defB.masks", len(EQM))
    # ---- condition 2
    sub = [r for r in main if r["frac_bf16_changed"] >= 0.01]
    P("  C2 'the prediction works only in FP32 and not in the BF16 rollout model' (locked form, Addendum 1 item 10: true only if the FP32 error passes and the BF16 error does not): on the %d branches where at least 1%% of masked weights changed in BF16, P3's error is %.1fx against the BF16 KL and %.1fx against the FP32 KL of the same branches. The FP32 error does not pass, so C2 DOES NOT FIRE."
      % (len(sub), efac(sub, p3, "K_bf16"), efac(sub, p3)))
    N("w2.gate.c2.n", len(sub)), N("w2.gate.c2.bf16", efac(sub, p3, "K_bf16")), N("w2.gate.c2.fp32", efac(sub, p3))
    # ---- condition 3
    tr = jl("w2", "full", "stageB_traj.jsonl")
    lr = {r["mask"]: r["lr"] for r in tr}
    seeds = sorted({r["seed"] for r in tr})
    steps = sorted({r["step"] for r in tr})
    C = {m: med([2 * r["K_fp32"] / r["lr"] ** 2 for r in small if r["mask"] == m]) for m in sorted({r["mask"] for r in main})}
    phi = {r["mask"]: r["sumF_B"] / r["trace_B"] for r in main}
    P("  C3 'the prediction breaks within 10 updates': %d runs, masks %s, seeds %s, updates %d to %d, each mask at its own W1 rate (%s). 48 evaluation responses, sampled from the BASE policy rather than the current one, an approximation stated in the addendum itself."
      % (len(seeds) * len({r["mask"] for r in tr}), " ".join(sorted({r["mask"] for r in tr})), " ".join(map(str, seeds)),
         min(steps), max(steps), "; ".join("%s %.3g" % (m, lr[m]) for m in sorted(lr))))
    P("      Rates and seeds are fixed in Addendum 1 item 8; the 48 responses and the base-policy sampling are item 1.")
    P("      Locked definition, Addendum 1 item 9, written before any Stage A or B data: take (step FP32 KL / rate squared) for a mask, divide by the same quantity for M0, and compare that observed ratio with the ratio of their Fisher mass; the gate fires if the median |log2(observed/predicted)| over updates 2 to 10, on the mean of the two seeds, is above 1 for M1 or for M2 against M0.")
    SK = {(m, t): mean([r["K_step_fp32"] for r in tr if r["mask"] == m and r["step"] == t])
          for m in ("M0", "M1", "M2") for t in steps}
    for m in ("M1", "M2"):
        eP, eC = [], []
        for t in [x for x in steps if x >= 2]:
            obs = (SK[(m, t)] / lr[m] ** 2) / (SK[("M0", t)] / lr["M0"] ** 2)
            eP.append(abs(math.log2(obs / (phi[m] / phi["M0"]))))
            eC.append(abs(math.log2(obs / (C[m] / C["M0"]))))
        P("      %s against M0 | Fisher-mass rule (the locked comparison): median |log2| %.3f, error factor %.1fx -> above 1, so this mask fires | single-step measured C ratio (POST HOC, not part of item 9): median |log2| %.3f, error factor %.3fx"
          % (m, med(eP), 2 ** med(eP), med(eC), 2 ** med(eC)))
        N("w2.gate.c3.%s.log2" % m, med(eP)), N("w2.gate.c3.%s.p3" % m, 2 ** med(eP)), N("w2.gate.c3.%s.cratio" % m, 2 ** med(eC))
        T.setdefault("gate3", {})[m] = {"p3_error_factor": 2 ** med(eP), "c_ratio_error_factor": 2 ** med(eC)}
    P("      C3 FIRES on both masks. All four figures are identical to the ones in data/w2/full/gate_summary.json; data/ records no author, timestamp or source code for that file, so this is a match between two computations of the same locked rule and not a check of its provenance.")
    P("      Also required by item 9, 'Absolute P3 and P4 errors are reported too', and absent from earlier drafts of this note. Same updates and seed averaging, no ratio to full:")
    for m in ("M0", "M1", "M2"):
        o = []
        for k, nm in (("K_pred_P3", "P3"), ("K_pred_P4", "P4")):
            v_ = 2 ** med([abs(math.log2(mean([r["K_step_fp32"] for r in tr if r["mask"] == m and r["step"] == t])
                                         / mean([r[k] for r in tr if r["mask"] == m and r["step"] == t])))
                           for t in [x for x in steps if x >= 2]])
            o.append("%s %.0fx" % (nm, v_))
            N("w2.gate.c3abs.%s.%s" % (m, nm), v_)
            T.setdefault("gate3_absolute", {}).setdefault(m, {})[nm] = o[-1]
        P("        %s | %s" % (m, " | ".join(o)))
    P("      POST HOC sensitivity of the C-ratio comparison only, because item 9 does not define it: repeating it on cumulative KL instead of per-step, and on each seed alone, or on both seeds POOLED rather than averaged as item 9 averages them, gives these readings. The pooled rows are therefore not the locked quantity: per-step M2 reads 2.33x where the locked average reads 1.577x.")
    K = {(r["mask"], r["seed"], r["step"]): r for r in tr}
    for key, kname in (("K_cum_fp32", "cumulative KL from base"), ("K_step_fp32", "per-step KL")):
        for ss, sname in ((seeds, "both seeds"),) + tuple(((s,), "seed %d" % s) for s in seeds):
            out = []
            for m in ("M1", "M2"):
                eP, eC = [], []
                for s in ss:
                    for t in [x for x in steps if x >= 2]:
                        obs = (K[(m, s, t)][key] / lr[m] ** 2) / (K[("M0", s, t)][key] / lr["M0"] ** 2)
                        eP.append(abs(math.log2(obs / (phi[m] / phi["M0"]))))
                        eC.append(abs(math.log2(obs / (C[m] / C["M0"]))))
                out.append("%s: P3 %.0fx, C ratio %.2fx" % (m, 2 ** med(eP), 2 ** med(eC)))
                T.setdefault("gate3_posthoc", {})["%s|%s|%s" % (key, sname, m)] = {"p3_error_factor": 2 ** med(eP), "c_ratio_error_factor": 2 ** med(eC)}
            P("        %s, %s | %s" % (kname, sname, " | ".join(out)))
    gp = [v["p3_error_factor"] for v in T["gate3_posthoc"].values()]
    gc = [v["c_ratio_error_factor"] for v in T["gate3_posthoc"].values()]
    N("w2.gate.post.p3_min", min(gp)), N("w2.gate.post.p3_max", max(gp)), N("w2.gate.post.c_min", min(gc)), N("w2.gate.post.c_max", max(gc))
    P("        Across those readings the Fisher-mass rule is out by %.0fx to %.0fx and the C ratio by %.2fx to %.2fx, so the gate outcome does not depend on the reading, but the C ratio's accuracy does: its worst reading is %.2fx."
      % (min(gp), max(gp), min(gc), max(gc), max(gc)))
    # ---- condition 4
    def oo(rs):
        bad = tot = 0
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                tot += 1
                if (rs[i]["K_pred_P3"] - rs[j]["K_pred_P3"]) * (rs[i]["K_fp32"] - rs[j]["K_fp32"]) < 0:
                    bad += 1
        return bad, tot
    ab, at = oo(main)
    wb, wt = 0, 0
    for m in sorted({r["mask"] for r in main}):
        for b in sorted({r["batch"] for r in main}):
            x, y = oo([r for r in main if r["mask"] == m and r["batch"] == b])
            wb += x
            wt += y
    N("w2.gate.c4.within_bad", wb), N("w2.gate.c4.within_tot", wt), N("w2.gate.c4.all_bad", ab), N("w2.gate.c4.all_tot", at), N("w2.gate.c4.spearman", spearman([r["K_fp32"] for r in main], [p3(r) for r in main]))
    P("  C4 'KL is not monotonic in eta^2 * phi': no threshold for this condition was fixed in advance, in the proposal or in Addendum 1, so how it is scored is OUR POST HOC CHOICE and the verdict below is a judgement, not a pre-registered test.")
    P("      Within each mask and gradient batch, where only the rate varies: %d of %d pairs of branches are out of order. Across all %d pre-registered branches together, where the mask varies too: %d of %d pairs are out of order, and the Spearman rank correlation of K_fp32 with the P3 prediction is %.4f. gate_summary.json gives 0.9477 for that correlation and we could not reproduce that value; nothing here turns on it."
      % (wb, wt, len(main), ab, at, spearman([r["K_fp32"] for r in main], [p3(r) for r in main])))
    P("      We read that as monotonic in the rate, and close to monotonic across masks, and we DO NOT TREAT C4 AS FIRING. A stricter reading of the same numbers is available to a referee.")
    P("  GATE OUTCOME: condition 3 fired on both masks; conditions 1, 2 and 4 did not. The gate was therefore not passed, and the rate-selection Stage C of proposal v0.3 was not run. A different Stage C, on BF16 export rounding, was approved later and locked (prereg/W2_stageC_plan_v0.2_LOCKED.md) and its preflight ran (w2/c/); its main runs never ran, and data/ holds no record of that decision or its reason, so nothing here attributes it to this gate.")
    # ---- H2 with a fitted constant, and DEF C scope
    P("  H2 with one constant fitted per rule inside each mask set, for comparison with the no-constant form in S1. Two constants are printed, because the choice changes the margin: 'median' is the median of observed/predicted on that set, and 'minimising' is the constant that makes each rule's own median error as small as it can be.")
    for label, ms in (("1% set (M1, M2, M3)", ("M1", "M2", "M3")), ("0.1% set (M4, M5)", ("M4", "M5")),
                      ("both sets pooled", ("M1", "M2", "M3", "M4", "M5"))):
        o = []
        rs = eq(ms, main)
        for nm, f in (("P3", p3), ("P1", p1)):
            rat = [r["K_fp32"] / f(r) for r in rs]
            c = med(rat)
            o.append("%s median %.2fx minimising %.2fx" % (nm, 2 ** med([abs(math.log2(x / c)) for x in rat]),
                                                           minfac([math.log2(x) for x in rat])))
        P("      %s | n=%d | %s" % (label, len(rs), " ; ".join(o)))
    rat = [r["K_fp32"] / p3(r) for r in main]
    c = med(rat)
    P("  DEF C over ALL %d pre-registered branches (not only the small-step ones): constant = KL factor %.1f; median residual KL factor %.2f with that median-ratio constant and %.2f with the constant that minimises the residual, so whether this reading clears a factor of 2 depends on how the constant is set. The %.2f reported in S1 is the small-step subset only."
      % (len(main), c, 2 ** med([abs(math.log2(x / c)) for x in rat]),
         minfac([math.log2(r["K_fp32"] / p3(r)) for r in main]),
         2 ** med([abs(math.log2(r["K_fp32"] / p3(r) / med([x["K_fp32"] / p3(x) for x in small]))) for r in small])))
    N("w2.defC.all.const", c), N("w2.defC.all.resid_med", 2 ** med([abs(math.log2(x / c)) for x in rat])), N("w2.defC.all.resid_best", minfac([math.log2(r["K_fp32"] / p3(r)) for r in main]))


# ---------------------------------------------------------------- S8
def s8_headline(C):
    import random
    P("\n==== S8. Headline contrasts (sealed MATH-500, 500 problems; every difference in percentage points, 'pts')")
    P("  interval definition (W1 card v2.2): 95% percentile interval from a paired bootstrap over the 500 problems with seeds resampled (10000 resamples, generator seed 0; same problem draw and same seed draw for both arms of a contrast). With 3 seeds (2 for a7, 1 for base) the seed part is coarse; per-seed values are printed. The interval does NOT cover the batch-scoring noise in S6.")
    t1 = jd("w1", "runs", "test", "test_results.json")
    t2 = jd("w1", "runs", "rescore", "test_results.json")
    rate = {}
    for d in sorted(glob.glob(path("w1", "runs", "a[0-9]_*"))):
        rf = os.path.join(d, "result.json")
        if os.path.exists(rf):
            rate[os.path.basename(d).split("_")[0]] = json.load(open(rf))["lr"]
    P("  rate ratios: a5/a3 (random 1%% tuned / shared) = %.0fx ; a5/a1 (random 1%% tuned / full) = %.0fx ; a6/a2 (Fisher tuned / shared) = %.0fx" % (rate["a5"] / rate["a3"], rate["a5"] / rate["a1"], rate["a6"] / rate["a2"]))
    metrics = (("greedy_first", t1, "greedy", 1), ("greedy_second", t2, "greedy", 1), ("mean@4_second", t2, "mean4", 4))
    MK = {"greedy_first": "g1", "greedy_second": "g2", "mean@4_second": "m4"}       # short metric names inside the named values
    V, S = {}, {}
    for mname, t, key, div in metrics:
        for k in t:
            a = "base" if k == "base" else k.split("/")[-1].split("_")[0]
            raw = t[k][key]["per_item"]          # w1_run.evaluate: problem-major order, div consecutive samples per problem
            assert len(raw) == 500 * div
            pi = [sum(raw[i * div:(i + 1) * div]) / div for i in range(500)]
            V.setdefault((mname, a), []).append(pi)
            S.setdefault((mname, a), []).append(100 * mean(pi))
    item = {k: [mean(col) for col in zip(*v)] for k, v in V.items()}
    rng = random.Random(0)
    NB = 10000
    idx = [[rng.randrange(500) for _ in range(500)] for _ in range(NB)]
    sdx = {n: [[rng.randrange(n) for _ in range(n)] for _ in range(NB)] for n in (1, 2, 3)}

    def ci(mname, x, y=None):
        """W1 card v2.2 method: paired bootstrap over problems, with seeds resampled (same seed draw for both arms when they share seeds)."""
        vx, vy = V[(mname, x)], (V[(mname, y)] if y else None)
        paired = vy is not None and len(vy) == len(vx)
        out = []
        for j in range(NB):
            ix = idx[j]
            sx = sdx[len(vx)][j]
            t = sum(vx[k][i] for k in sx for i in ix) / (500 * len(sx))
            if vy is not None:
                sy = sx if paired else sdx[len(vy)][(j * 7919 + 1) % NB]
                t -= sum(vy[k][i] for k in sy for i in ix) / (500 * len(sy))
            out.append(100 * t)
        out.sort()
        return out[249], out[9749]

    names = {"base": "Base", "a1": "Full 5e-7", "a2": "Fisher 1% 5e-7 (shared)", "a3": "Random 1% 5e-7 (shared)", "a4": "Fisher-spread 1% 5e-7", "a5": "Random 1% 1e-5 (tuned)", "a6": "Fisher 1% 1e-6 (tuned)", "a7": "Coin-flip reward, full 5e-7"}
    P("  ARM TABLE (Figure 1): arm metric mean% [95% interval] per-seed%")
    for a in ("base", "a1", "a2", "a3", "a5", "a6", "a4", "a7"):
        for mname, _, _, _ in metrics:
            x = item[(mname, a)]
            lo, hi = ci(mname, a)
            P("  %s | %s | %s | %.2f [%.2f, %.2f] | %s" % (a, names[a], mname, 100 * mean(x), lo, hi, " ".join("%.2f" % s for s in S[(mname, a)])))
            T.setdefault("arms", {}).setdefault(a, {"name": names[a]})[mname] = {"mean": 100 * mean(x), "lo": lo, "hi": hi, "seeds": S[(mname, a)]}
            k_ = "w1.arm.%s.%s." % (a, MK[mname])
            N(k_ + "mean", 100 * mean(x)), N(k_ + "lo", lo), N(k_ + "hi", hi), N(k_ + "seeds", len(S[(mname, a)]))
    P("  CONTRAST TABLE: 'x-y' always means (arm x) minus (arm y); the interval is for that same difference. contrast | metric | difference_pts [95% interval] | per-seed differences (same seed, pts)")
    cons = (("a1", "a3", "full minus random 1% at the shared rate"), ("a2", "a3", "Fisher 1% minus random 1% at the shared rate"), ("a1", "a2", "full minus Fisher 1% at the shared rate"),
            ("a5", "a3", "random 1% tuned (20x) minus random 1% shared"), ("a1", "a5", "full minus random 1% tuned"), ("a1", "a6", "full minus Fisher 1% tuned"),
            ("a6", "a5", "Fisher 1% tuned minus random 1% tuned"), ("a2", "a5", "Fisher 1% shared minus random 1% tuned"), ("a4", "a3", "Fisher-spread 1% minus random 1% at the shared rate"), ("a3", "base", "random 1% shared minus base"), ("a7", "base", "coin-flip reward minus base"))
    D = {}
    for x, y, label in cons:
        for mname, _, _, _ in metrics:
            dx = [p - q for p, q in zip(item[(mname, x)], item[(mname, y)])]
            lo, hi = ci(mname, x, y)
            D[(x, y, mname)] = 100 * mean(dx)
            ps = " ".join("%+.2f" % (p - q) for p, q in zip(S[(mname, x)], S[(mname, y)])) if y != "base" else " ".join("%+.2f" % (p - S[(mname, "base")][0]) for p in S[(mname, x)])
            P("  %s-%s | %s | %s | %+.2f [%+.2f, %+.2f] | %s" % (x, y, label, mname, 100 * mean(dx), lo, hi, ps))
            k_ = "w1.c.%s-%s.%s." % (x, y, MK[mname])
            N(k_ + "d", 100 * mean(dx)), N(k_ + "lo", lo), N(k_ + "hi", hi)
    P("  SHARE CLOSED by the 20x rate. Numerator always = (random 1% tuned minus random 1% shared) = a5-a3. Two denominators:")
    for mname, _, _, _ in metrics:
        P("    %s: denominator (full minus random 1%% shared) = a1-a3: %.1f%% ; denominator (Fisher 1%% shared minus random 1%% shared) = a2-a3: %.1f%% ; remaining (full minus random 1%% tuned) = a1-a5: %+.2f pts"
          % (mname, 100 * D[("a5", "a3", mname)] / D[("a1", "a3", mname)], 100 * D[("a5", "a3", mname)] / D[("a2", "a3", mname)], D[("a1", "a5", mname)]))
        N("w1.share.%s.of_full" % MK[mname], 100 * D[("a5", "a3", mname)] / D[("a1", "a3", mname)]), N("w1.share.%s.of_fisher" % MK[mname], 100 * D[("a5", "a3", mname)] / D[("a2", "a3", mname)])
    CK["D8"] = D
    N("w1.rate_ratio.a5_a3", rate["a5"] / rate["a3"]), N("w1.rate_ratio.a5_a1", rate["a5"] / rate["a1"]), N("w1.rate_ratio.a6_a2", rate["a6"] / rate["a2"])
    P("  W2 one-step movement at a shared rate (S1, small-step medians): C(top-Fisher 1%%)/C(random 1%%) = %.0fx in KL (%.1fx in rate) ; at 0.1%%: C(M5)/C(M4) = %.0fx in KL (%.1fx in rate)" % (C["M2"] / C["M1"], (C["M2"] / C["M1"]) ** 0.5, C["M5"] / C["M4"], (C["M5"] / C["M4"]) ** 0.5))
    rows = jl("w2", "checks", "checks_branches.jsonl")
    for b, kind in sorted({(r["batch"], r["kind"]) for r in rows}):
        c = {m: med([r["C"] for r in rows if r["batch"] == b and r["mask"] == m]) for m in ("M0", "M1", "M2")}
        P("  W2 checks batch %d (%s reward): C(M2)/C(M1) = %.0fx ; equal-KL rate multiplier M1 %.1fx, M2 %.2fx" % (b, "coin-flip" if kind == "null" else kind, c["M2"] / c["M1"], (c["M0"] / c["M1"]) ** 0.5, (c["M0"] / c["M2"]) ** 0.5))
        k_ = "w2.checks.b%d_%s." % (b, "coinflip" if kind == "null" else "real")
        N(k_ + "M2_M1", c["M2"] / c["M1"]), N(k_ + "M1.mult", (c["M0"] / c["M1"]) ** 0.5), N(k_ + "M2.mult", (c["M0"] / c["M2"]) ** 0.5)


# ---------------------------------------------------------------- S10
def s10_owed(D8):
    """Everything the locked files said would be checked or reported and that S1 to S9 do not print.
    Added after an outside review listed them. Nothing here is a new experiment: every line reads a raw file."""
    P("\n==== S10. Items the locked files promised and S1 to S9 do not print (added after outside review; no new data)")
    T10 = T.setdefault("s10", {})

    # ---- (a) W1 card v2.2, 'Order of work': per-run validity
    P("  (a) W1 run validity, W1 card v2.2: 'A run whose mean |gap_kl| is above 0.01 is invalid'; engine weights equal the BF16 cast of the trainer weights at the end (0 mismatches); for masked arms max |dw_frozen| == 0.0.")
    P("      run | updates logged | mean |gap_kl| | max |gap_kl| | engine==trainer mismatched tensors | frozen max abs change | seconds per update (gen+train+sync) | wall hours | verdict")
    bad, unfinished, worst, hours, nrun, ndone = [], [], 0.0, 0.0, 0, 0
    for d in sorted(glob.glob(path("w1", "runs", "*"))):
        n = os.path.basename(d)
        if not os.path.exists(os.path.join(d, "log.jsonl")):
            continue
        L = jl("w1", "runs", n, "log.jsonl")
        g = [abs(x["gap_kl"]) for x in L if "gap_kl" in x]
        rf = os.path.join(d, "result.json")
        r = jd("w1", "runs", n, "result.json") if os.path.exists(rf) else None
        mm = r["verify_final"]["mismatched_tensors"] if r else None
        fz = r.get("frozen_max_abs_delta") if r else None
        masked = bool(r and r.get("mask_coords"))
        if r is None:                                  # no result.json: the end-of-run checks never ran, so this run is NOT counted as passing
            last = L[-1]
            unfinished.append("%s: stopped after %d updates with no result.json, so the engine and frozen-weight checks never ran; mean |gap_kl| %.5f over those updates (%s the 0.01 limit); in its last update reward %.3g, token entropy %.3f, %d of %d responses at the token cap"
                              % (n, len(L), mean(g), "within" if mean(g) <= 0.01 else "ABOVE", last["reward"], last["entropy"], last["hit_max"], round(last["tokens"] / last["mean_len"])))
            verdict = "UNFINISHED (not counted as valid)"
        else:
            ok = mean(g) <= 0.01 and mm == 0 and (not masked or fz == 0.0)
            ndone += 1
            verdict = "valid" if ok else "INVALID"
            if not ok:
                bad.append(n)
        if n[0] == "a":
            nrun += 1
            worst = max(worst, mean(g))
            hours += r["wall_hours"] if r else 0.0
        P("      %s | %d | %.5f | %.5f | %s | %s | %.1f | %s | %s" % (n, len(L), mean(g), max(g), mm, "n/a (no mask)" if r and not masked else fz,
                                                             mean([x["gen_s"] + x["train_s"] + x["sync_s"] for x in L]), "%.2f" % r["wall_hours"] if r else "n/a", verdict))
    P("      completed runs (with result.json): %d, of which main runs (names a*) %d ; completed runs failing any rule: %d %s ; largest mean |gap_kl| of a main run %.5f against the limit 0.01 ; wall hours of the main runs summed %.1f (the card's price basis is $2.19 per hour, so %.0f dollars)"
      % (ndone, nrun, len(bad), bad, worst, hours, hours * 2.19))
    N("w1.valid.completed", ndone), N("w1.valid.main", nrun), N("w1.valid.sweep", ndone - nrun), N("w1.valid.failing", len(bad)), N("w1.valid.unfinished", len(unfinished))
    N("w1.valid.gap_max", worst), N("w1.valid.hours", hours), N("w1.valid.usd", hours * 2.19)
    for u in unfinished:
        P("      UNFINISHED, not in the count above: " + u)
    T10["w1_validity"] = {"completed_runs": ndone, "main_runs": nrun, "largest_mean_gap_kl": worst, "failing": bad, "unfinished": len(unfinished), "main_wall_hours": hours}
    # the card's two dev gates
    a0 = jd("w1", "runs", "a0_dev", "result.json")["dev"]["correct"]
    sw = {os.path.basename(d): jd("w1", "runs", os.path.basename(d), "result.json")["dev"]["correct"] for d in sorted(glob.glob(path("w1", "runs", "sw_full_*"))) if os.path.exists(os.path.join(d, "result.json"))}
    best = max(sw, key=sw.get)
    a7 = jd("w1", "runs", "a7_s0", "result.json")["dev"]["correct"]
    kept = [n for n in sw if jd("w1", "runs", n, "result.json")["lr"] == jd("w1", "runs", "a1_s0", "result.json")["lr"]][0]      # the sweep run at the rate the main full arm used
    P("      Gate 1, headroom (card: 'the best LR_full sweep run must be 8 pp or more above A0 on dev'): base A0 %d/500 ; LR_full sweep runs %s ; best by dev %s, %d/500 = %+.1f pts against A0 ; the run at the rate the reject rule kept, %s, %d/500 = %+.1f pts -> %s on either reading"
      % (a0, " ".join("%s %d" % kv for kv in sorted(sw.items())), best, sw[best], (sw[best] - a0) / 5, kept, sw[kept], (sw[kept] - a0) / 5, "PASSED" if min(sw[best], sw[kept]) - a0 >= 40 else "CHECK"))
    P("      Gate 2, null reward (card: 'if A7 gains more than 5 pp on dev, halt'): A7 seed 0 %d/500 = %+.1f pts against A0 -> %s"
      % (a7, (a7 - a0) / 5, "PASSED (no halt)" if (a7 - a0) / 5 <= 5 else "HALT"))
    N("w1.gate1.a0", a0), N("w1.gate1.best", sw[best]), N("w1.gate1.kept", sw[kept]), N("w1.gate1.best_pts", (sw[best] - a0) / 5), N("w1.gate1.kept_pts", (sw[kept] - a0) / 5)
    N("w1.gate2.a7", a7), N("w1.gate2.pts", (a7 - a0) / 5)
    T10["w1_gates"] = {"gate1_pts": (sw[best] - a0) / 5, "gate2_pts": (a7 - a0) / 5}

    # ---- (b) W1 card: Wilson intervals for rates
    P("  (b) W1 card v2.2, 'Intervals: Wilson 95% for rates'. S8's arm table gives bootstrap intervals instead. Wilson, greedy pass@1, counts pooled over an arm's seeds (this treats every problem-seed pair as independent, so it is narrower than S8's):")
    for tname, t in (("first scoring", jd("w1", "runs", "test", "test_results.json")), ("second scoring", jd("w1", "runs", "rescore", "test_results.json"))):
        arms = {}
        for k in t:
            a = "base" if k == "base" else k.split("/")[-1].split("_")[0]
            arms.setdefault(a, []).append(t[k]["greedy"]["correct"])
        for a in sorted(arms):
            k_, n_ = sum(arms[a]), 500 * len(arms[a])
            lo, hi = wilson(k_, n_)
            kk = "w1.wilson.%s.%s." % ("g1" if tname == "first scoring" else "g2", a)
            N(kk + "k", k_), N(kk + "n", n_), N(kk + "pct", 100 * k_ / n_), N(kk + "lo", lo), N(kk + "hi", hi)
            P("      %s | %s | %d/%d = %.2f%% | Wilson 95%% %.2f to %.2f" % (tname, a, k_, n_, 100 * k_ / n_, lo, hi))

    # ---- (c) seed-level t intervals (post hoc sensitivity)
    P("  (c) POST HOC sensitivity, not the card's method: a t interval on the per-seed differences alone (seeds as the only replicates; t = 4.303 for 3 seeds, 12.706 for 2). The two intervals answer different questions. S8's bootstrap is mostly the spread from which 500 problems were drawn, and its seed part, 3 seeds resampled with replacement, understates seed-to-seed spread. This one is seed spread alone with 2 degrees of freedom (1 for a7) and ignores the problem draw. Where this one is the wider of the two, S8's interval is too narrow for that contrast.")
    t1 = jd("w1", "runs", "test", "test_results.json")
    t2 = jd("w1", "runs", "rescore", "test_results.json")
    Sd = {}
    for mname, t, key in (("greedy_first", t1, "greedy"), ("greedy_second", t2, "greedy"), ("mean@4_second", t2, "mean4")):
        for k in sorted(t):
            a = "base" if k == "base" else k.split("/")[-1].split("_")[0]
            Sd.setdefault((mname, a), []).append(100 * t[k][key]["accuracy"])
    TQ = {2: 12.7062, 3: 4.302653}
    for x, y in (("a2", "a3"), ("a5", "a3"), ("a1", "a3"), ("a1", "a5"), ("a6", "a5"), ("a4", "a3"), ("a1", "a2"), ("a2", "a5"), ("a7", "base")):
        for mname in ("greedy_first", "greedy_second", "mean@4_second"):
            dx = [p - (Sd[(mname, y)][i] if y != "base" else Sd[(mname, "base")][0]) for i, p in enumerate(Sd[(mname, x)])]
            n = len(dx)
            m_, sd = D8[(x, y, mname)], statistics.stdev(dx)      # the point estimate is S8's own number, so two sections never differ in the last digit
            h = TQ[n] * sd / math.sqrt(n)
            P("      %s-%s | %s | per-seed differences %s | mean %+.2f | seed-level t interval %+.2f to %+.2f" % (x, y, mname, " ".join("%+.2f" % v for v in dx), m_, m_ - h, m_ + h))
            T10.setdefault("t_intervals", {})["%s-%s|%s" % (x, y, mname)] = [m_, m_ - h, m_ + h]
            k_ = "w1.c.%s-%s.%s." % (x, y, {"greedy_first": "g1", "greedy_second": "g2", "mean@4_second": "m4"}[mname])
            N(k_ + "t_lo", m_ - h), N(k_ + "t_hi", m_ + h)

    # ---- (d) W1 card secondary outcomes
    fr = jd("w1", "runs", "fisher", "fisher_report.json")
    kinds = {}
    for name, c in fr["counts"].items():
        kd = name.split(".")[-2] if name.startswith("model.layers.") else name.replace(".weight", "")     # matrix type: q_proj, up_proj, ...
        e = kinds.setdefault(kd, [0, 0])
        e[0] += c
        e[1] += fr["numel"][name]
    P("  (d) W1 card secondary outcome 'How the Fisher mask is spread across matrix types' (fisher_report.json; share of the mask, and the mask's density inside that type):")
    for kd, (c, nmel) in sorted(kinds.items(), key=lambda kv: -kv[1][0]):
        N("w1.mtype.%s.share" % kd, 100 * c / fr["k_actual"]), N("w1.mtype.%s.dens" % kd, 100 * c / nmel)
        P("      %s | %d weights | %.2f%% of the mask | %.3f%% of that type's weights" % (kd, c, 100 * c / fr["k_actual"], 100 * c / nmel))
    P("      sum over types %d weights = k actual %d: %s" % (sum(c for c, _ in kinds.values()), fr["k_actual"], "equal" if sum(c for c, _ in kinds.values()) == fr["k_actual"] else "NOT EQUAL"))
    P("      'Share of runs that collapse' is named by the card with no definition, so no share is computed. The last-update reward and entropy of every run are in its log.jsonl; every main run finished its 300 updates and passed the checks in (a).")

    # ---- (e) W2 proposal section 5 and 7: every predictor, H1's measure
    rows = jl("w2", "full", "stageB_branches.jsonl")
    gs = jd("w2", "full", "gate_summary.json")
    main = [r for r in rows if r["mask"] != "M6"]
    small = [r for r in main if 1e-6 <= r["K_fp32"] <= 0.05]
    preds = (("P1 density, lr^2 * p", "P1_density", lambda r: r["lr"] ** 2 * r["density"], "pre-registered"),
             ("P2 density squared, lr^2 * p^2", "P2_density_sq", lambda r: r["lr"] ** 2 * r["density"] ** 2, "pre-registered"),
             ("P3 Fisher mass, 0.5 * lr^2 * sum F", "P3_fisher_mass", lambda r: r["K_pred_P3"], "pre-registered, H1"),
             ("P4 Adam-weighted diagonal Fisher", "P4_adam_fisher", lambda r: r["K_pred_P4"], "pre-registered"),
             ("P6 share of weights whose BF16 value changes", "P6_frac_bf16_changed", lambda r: r["frac_bf16_changed"], "pre-registered"),
             ("P7 update norm squared", "P7_update_norm_sq", lambda r: r["update_norm"] ** 2, "pre-registered baseline"),
             ("P9 (sum sqrt F)^2 * lr^2", "P9_posthoc_sqrtFisher_L1_sq", lambda r: r["lr"] ** 2 * r["sum_sqrtF_B"] ** 2, "POST HOC"))
    P("  (e) W2 proposal v0.3, section 5 and Stage B: 'all predictors P1 to P7'. Each scored as H1 is scored on FP32 one-step KL: median |log2(observed/predicted)|, as a factor. P1, P2, P6, P7 and P9 have no absolute scale, so only their fitted-constant column means anything; P3 and P4 are absolute predictions.")
    P("      'fitted' = one constant per predictor, the median observed/predicted ratio; 'best fit' = the constant that minimises the median error (minfac). 'pod' = the same fitted figure in gate_summary.json, written on the rented machine at the time (no source code for that file is in data/).")
    for sname, rs, gkey in (("all 108 main branches", main, "H1_all_main_branches"), ("57 small-step branches", small, "small_step_branches")):
        for label, gk, f, status in preds:
            lg = [math.log2(r["K_fp32"] / f(r)) for r in rs]
            c = med(lg)
            fit = 2 ** med([abs(x - c) for x in lg])
            P("      %s | %s (%s) | no constant %.4gx | fitted %.2fx | best fit %.2fx | worst after fit %.0fx | pod fitted %.2fx"
              % (sname, label, status, 2 ** med([abs(x) for x in lg]), fit, minfac(lg), 2 ** max(abs(x - c) for x in lg), 2 ** gs[gkey][gk]["fitted_const_median_log2_err"]))
            T10.setdefault("predictors", {}).setdefault(sname, {})[gk] = {"fitted": fit, "best_fit": minfac(lg), "no_constant": 2 ** med([abs(x) for x in lg])}
            k_ = "w2.pred.%s.%s." % ("all" if rs is main else "small", gk.split("_")[0])
            N(k_ + "fit", fit), N(k_ + "best", minfac(lg)), N(k_ + "worst", 2 ** max(abs(x - c) for x in lg)), N(k_ + "abs", 2 ** med([abs(x) for x in lg]))
            N(k_ + "worst_mask", max(zip(lg, rs), key=lambda p_: abs(p_[0] - c))[1]["mask"])
    # P5: Addendum 1 item 6
    for idx, status in ((0, "as locked in Addendum 1 item 6: the lowest-rate branch"), (1, "POST HOC variant: the second-lowest rate")):
        for sname, rs in (("all main branches", main), ("small-step targets only", small)):
            lg = []
            for r in rs:
                if r["rate_index"] <= idx:
                    continue
                b = [x for x in main if x["mask"] == r["mask"] and x["batch"] == r["batch"] and x["rate_index"] == idx][0]
                lg.append(math.log2(r["K_fp32"] / (b["K_fp32"] / b["lr"] ** 2 * r["lr"] ** 2)))
            kk = "w2.p5.%s.%s." % ("locked" if idx == 0 else "posthoc", "all" if rs is main else "small")
            N(kk + "n", len(lg)), N(kk + "err", 2 ** med([abs(x) for x in lg])), N(kk + "worst", 2 ** max(abs(x) for x in lg))
            P("      P5 calibration (one measured step of the same mask and batch, scaled by rate squared; %s) | %s | n=%d | median error %.2fx | worst %.2fx" % (status, sname, len(lg), 2 ** med([abs(x) for x in lg]), 2 ** max(abs(x) for x in lg)))
    P("      Why the locked P5 misses: Addendum 2 added two lower rate levels after Addendum 1 item 6 had fixed 'the lowest-rate branch' as the calibration step, so the calibration step became the K_target 1e-10 branch. Per mask, calibration branch at rate index 0 against rate index 1 (median over batches; 'FP32 moved' = share of the mask's weights whose FP32 value changed at all in that step):")
    for m in sorted({r["mask"] for r in main}):
        out = []
        for idx in (0, 1):
            cal = [x for x in main if x["mask"] == m and x["rate_index"] == idx]
            lg = []
            for r in main:
                if r["mask"] == m and r["rate_index"] > idx:
                    b = [x for x in cal if x["batch"] == r["batch"]][0]
                    lg.append(abs(math.log2(r["K_fp32"] / (b["K_fp32"] / b["lr"] ** 2 * r["lr"] ** 2))))
            if idx == 0:
                N("w2.p5.mask.%s.rate" % m, med([x["lr"] for x in cal])), N("w2.p5.mask.%s.moved_pct" % m, 100 * med([x["frac_fp32_moved"] for x in cal]))
                N("w2.p5.mask.%s.cal_kl" % m, med([x["K_fp32"] for x in cal])), N("w2.p5.mask.%s.err" % m, 2 ** med(lg))
            out.append("index %d: rate %.3g, FP32 moved %.1f%%, calibration KL %.3g, P5 median error %.2fx" % (idx, med([x["lr"] for x in cal]), 100 * med([x["frac_fp32_moved"] for x in cal]), med([x["K_fp32"] for x in cal]), 2 ** med(lg)))
        P("      %s | %s" % (m, " | ".join(out)))
    P("      pod figures for P5 in gate_summary.json: from rate index 0, n=%d, %.2fx ; from rate index 1, n=%d, %.2fx. Its branch subset is not recorded, so the n differs from the lines above."
      % (gs["P5_calibrated_from_rate_index_0"]["n"], 2 ** gs["P5_calibrated_from_rate_index_0"]["abs_median_log2_err"], gs["P5_calibrated_from_rate_index_1"]["n"], 2 ** gs["P5_calibrated_from_rate_index_1"]["abs_median_log2_err"]))

    # ---- (f) stress mask M6
    m6 = [r for r in rows if r["mask"] == "M6"]
    P("  (f) Stress mask M6, bottom-Fisher 1%% (proposal: 'Stress test only (not a claim)'): %d branches, %d weights, rates %.3g to %.3g. Largest |FP32 KL| %.3g and largest |BF16 KL| %.3g nats per response: no measurable movement at any rate, on the %d evaluation responses of each branch."
      % (len(m6), m6[0]["count"], min(r["lr"] for r in m6), max(r["lr"] for r in m6), max(abs(r["K_fp32"]) for r in m6), max(abs(r["K_bf16"]) for r in m6), len(m6[0]["K_fp32_per_seq"])))

    N("w2.m6.n", len(m6)), N("w2.m6.count", m6[0]["count"]), N("w2.m6.rate_lo", min(r["lr"] for r in m6)), N("w2.m6.rate_hi", max(r["lr"] for r in m6))
    N("w2.m6.kl_max", max(abs(r["K_fp32"]) for r in m6)), N("w2.m6.resp", len(m6[0]["K_fp32_per_seq"]))
    # ---- (g) reward alignment, Addendum 1 item 7
    P("  (g) Reward alignment, Addendum 1 item 7: dot(reference reward gradient, update) / sqrt(2 K_fp32), reference gradient from 16 other prompts. Median over a mask's branches in each gradient batch; 'own' uses the step's own gradient for scale.")
    for m in sorted({r["mask"] for r in main}):
        bs = sorted({r["batch"] for r in main})
        ref = [med([r["dot_ref"] / math.sqrt(2 * r["K_fp32"]) for r in main if r["mask"] == m and r["batch"] == b]) for b in bs]
        own = [med([r["dot_own"] / math.sqrt(2 * r["K_fp32"]) for r in main if r["mask"] == m and r["batch"] == b]) for b in bs]
        CK.setdefault("align", []).extend(abs(a_ / b_) for a_, b_ in zip(ref, own))
        CK.setdefault("align_sign", []).append(len({v > 0 for v in ref}) == 2)
        P("      %s | reference, by batch: %s | own gradient, by batch: %s | reference/own: %s" % (m, " ".join("%+.3g" % v for v in ref), " ".join("%+.3g" % v for v in own), " ".join("%+.3f" % (a_ / b_) for a_, b_ in zip(ref, own))))
    P("      The reference alignment changes sign between batches for every mask and is about 1/50 or less of the own-gradient value, so Stage B shows no stable alignment of one step with a held-out reward gradient.")

    N("w2.align.ratio_max", max(CK["align"])), N("w2.align.sign_flips", sum(CK["align_sign"])), N("w2.align.masks", len(CK["align_sign"]))
    # ---- (h) Stage A split-half
    sa = jd("w2", "full", "stageA_report.json")
    P("  (h) Stage A, two Fisher halves of %d prompts: log-Fisher correlation between halves %.4f ; trace half A %.4g, half B %.4g ; top-Fisher masks chosen on half A that are also top on half B: %s"
      % (sa["half"], sa["log_corr_halves"], sa["trace_A"], sa["trace_B"], " ; ".join("%s %.1f%%" % (m, 100 * sa["masks"][m]["split_half_overlap"]) for m in sorted(sa["masks"]) if "split_half_overlap" in sa["masks"][m])))

    N("w2.stageA.half", sa["half"]), N("w2.stageA.corr", sa["log_corr_halves"])
    for m in sorted(sa["masks"]):
        if "split_half_overlap" in sa["masks"][m]:
            N("w2.stageA.overlap.%s" % m, 100 * sa["masks"][m]["split_half_overlap"])
    k2 = {}
    for name, c in sa["masks"]["M2"]["counts"].items():
        kd = name.split(".")[-2] if name.startswith("model.layers.") else name.replace(".weight", "")
        e = k2.setdefault(kd, [0, 0])
        e[0] += c
        e[1] += fr["numel"][name]
    P("      W2's own top-Fisher 1% mask M2 (Stage A, half A) by matrix type, which the tensor-matched random mask M3 copies tensor by tensor: " + " ; ".join("%s %.2f%% of the mask, %.2f%% of the type" % (kd, 100 * c / sa["masks"]["M2"]["count"], 100 * c / nm) for kd, (c, nm) in sorted(k2.items(), key=lambda kv: -kv[1][0])))

    # ---- (i) Stage B with ratios paired inside each gradient batch
    def cb(m, b):
        return med([2 * r["K_fp32"] / r["lr"] ** 2 for r in small if r["mask"] == m and r["batch"] == b])     # C as S1 defines it
    bs = sorted({r["batch"] for r in small})
    P("  (i) Stage B ratios PAIRED inside each gradient batch (S1's DEF B table divides a median over all batches by another median over all batches, which need not come from the same batch). C = 2 * K_fp32 / rate^2 as in S1, small-step branches:")
    for m in ("M1", "M2", "M3", "M4", "M5"):
        rr = [cb(m, b) / cb("M0", b) for b in bs]
        P("      %s | C(M)/C(full) by batch %s | median %.4g | equal-KL rate multiplier by batch %s | median %.2fx (S1 pooled: see its table)" % (m, " ".join("%.4g" % v for v in rr), med(rr), " ".join("%.2f" % v ** -0.5 for v in rr), med(rr) ** -0.5))
        T10.setdefault("paired", {})[m] = {"c_ratio_by_batch": rr, "multiplier_by_batch": [v ** -0.5 for v in rr]}
        N("w2.pair.%s.c_ratio" % m, med(rr)), N("w2.pair.%s.mult" % m, med(rr) ** -0.5), N("w2.pair.%s.mult_lo" % m, max(rr) ** -0.5), N("w2.pair.%s.mult_hi" % m, min(rr) ** -0.5)
        for b_, v in zip(bs, rr):
            N("w2.pair.%s.mult_b%d" % (m, b_), v ** -0.5)
    for hi, lo in (("M2", "M1"), ("M5", "M4"), ("M3", "M1")):
        rr = [cb(hi, b) / cb(lo, b) for b in bs]
        P("      C(%s)/C(%s) by batch %s | median %.4g | range %.4g to %.4g" % (hi, lo, " ".join("%.4g" % v for v in rr), med(rr), min(rr), max(rr)))
        T10["paired"]["%s/%s" % (hi, lo)] = rr
        N("w2.pair.%s_%s.med" % (hi, lo), med(rr)), N("w2.pair.%s_%s.lo" % (hi, lo), min(rr)), N("w2.pair.%s_%s.hi" % (hi, lo), max(rr)), N("w2.pair.%s_%s.rate" % (hi, lo), med(rr) ** 0.5)

    # ---- (j) Addendum 3 check 1 with the locked statistic, P2 and P3 scored the same way
    pred = jd("w2", "checks", "checks_predictions.json")
    ch = [r for r in jl("w2", "checks", "checks_branches.jsonl") if r["kind"] == "real"]
    P("  (j) Addendum 3, check 1, with the statistic as locked: '|log2(C ratio observed / predicted)| <= 1.17, median over batches and rates', and 'P2 (density squared) and P3 (Fisher mass) are scored the same way'. Real batches only; each branch's C is divided by the median C of full training in the same batch. S2 above compares the median observed multiplier instead.")
    npass = {"P9": 0, "P2": 0, "P3": 0}
    for m in ("M1", "M2", "N1", "N2", "N3", "N4"):
        obs = [r["C"] / med([x["C"] for x in ch if x["mask"] == "M0" and x["batch"] == r["batch"]]) for r in ch if r["mask"] == m]
        out = []
        for k in ("P9", "P2", "P3"):
            e = med([abs(math.log2(o / pred["pred"][m][k + "_C_ratio"])) for o in obs])
            ok = e <= 1.17
            if m.startswith("N"):
                npass[k] += int(ok)
            out.append("%s median |log2| %.3f (rate factor %.3f) %s" % (k, e, 2 ** (e / 2), "pass" if ok else "FAIL"))
        P("      %s (%s, %d branches) | %s" % (m, "new" if m.startswith("N") else "fitted-on", len(obs), " | ".join(out)))
    P("      new masks passing, of 4: P9 %d, P2 %d, P3 %d. The rule needs 3." % (npass["P9"], npass["P2"], npass["P3"]))
    for k in npass:
        N("w2.a3.%s" % k, npass[k])
    N("w2.a3.new", 4), N("w2.a3.need", 3)
    T10["addendum3"] = npass

    # ---- (k) Addendum 3 check 3 reading rule
    e = jd("w2", "checks", "checks_engine_floor.json")
    r100 = min(e["rows"], key=lambda r: abs(r["weights_changed"] - 100))
    P("  (k) Addendum 3, check 3, reading rule: the floor is 'confirmed in the engine' if, for 100 changed weights, the engine's RMS change is at least 10 times the FP32-arithmetic RMS change. The row nearest 100 changed %d weights: engine RMS %.4g, FP32 arithmetic RMS %.4g, ratio %.0f -> %s"
      % (r100["weights_changed"], r100["engine_rms"], r100["fp32_arith_rms"], r100["engine_rms"] / r100["fp32_arith_rms"], "CONFIRMED" if r100["engine_rms"] >= 10 * r100["fp32_arith_rms"] else "NOT confirmed"))
    N("w2.efloor.weights", r100["weights_changed"]), N("w2.efloor.ratio", r100["engine_rms"] / r100["fp32_arith_rms"])
    # ---- (m) W2 proposal, Stage A: implementation audit
    au = jd("w2", "full", "stageB_meta.json")["audit"]
    kt, ac = au["kl_selftest"], au["adam_check"]
    fz = max(au["frozen_max_move_outside_mask"].values())
    P("  (m) W2 proposal, Stage A, 'Implementation audit: mask applied to gradient and to the Adam state; weight sync to the rollout engine; KL code tested on a case with a known answer' (the record the run itself wrote, stageB_meta.json): KL self-test got %.8f against the known %.8f (relative difference %.1e; a model against itself gives %s) ; base against base in FP32 gives KL %s ; closed-form masked Adam step against torch AdamW on %d tensors: largest difference inside the mask %.2e of one rate step, largest move outside the mask %s ; 10-update runs, largest move of a frozen weight %s over %d runs ; engine equals trainer after the runs: %s"
      % (kt["got"], kt["ref"], abs(kt["got"] - kt["ref"]) / kt["ref"], kt["self"], au["kl_base_base_fp32_repeat"], ac["tensors_checked"], ac["max_diff_inside_in_units_of_lr"], ac["max_move_outside_mask"], fz, len(au["frozen_max_move_outside_mask"]), au["engine_equals_trainer_after_runs"]))
    N("w2.audit.kl_rel", abs(kt["got"] - kt["ref"]) / kt["ref"]), N("w2.audit.repeat", au["kl_base_base_fp32_repeat"]), N("w2.audit.tensors", ac["tensors_checked"])
    N("w2.audit.adam_diff", ac["max_diff_inside_in_units_of_lr"]), N("w2.audit.adam_outside", ac["max_move_outside_mask"]), N("w2.audit.frozen_max", fz)
    N("w2.audit.frozen_runs", len(au["frozen_max_move_outside_mask"])), N("w2.audit.engine_equal", "equal" if au["engine_equals_trainer_after_runs"] else "NOT equal")
    # ---- (l) the W1 card's six forecasts, scored
    c_ = lambda x, y: D8[(x, y, "greedy_first")]
    fc = (("P1", "D_rep (a2-a3) is 10 pp or more", c_("a2", "a3"), c_("a2", "a3") >= 10),
          ("P2", "D_alloc (a4-a3) is under 5 pp", c_("a4", "a3"), c_("a4", "a3") < 5),
          ("P3", "D_lr (a5-a3) is 10 pp or more", c_("a5", "a3"), c_("a5", "a3") >= 10),
          ("P4", "D_net (a6-a5) is under 5 pp", c_("a6", "a5"), c_("a6", "a5") < 5),
          ("P5", "A7 ends within 3 pp of A0 on the sealed test", c_("a7", "base"), abs(c_("a7", "base")) <= 3))
    P("  (l) The six forecasts of W1 card v2.2, scored on the primary metric (greedy pass@1, first scoring; point estimates from S8, no interval used):")
    for k, text, v, ok in fc:
        P("      %s '%s': %+.2f pts -> %s" % (k, text, v, "held" if ok else "did not hold"))
        N("w1.fc.%s" % k, "held" if ok else "did not hold")
    lf, lu = jd("w1", "runs", "a6_s0", "result.json")["lr"], jd("w1", "runs", "a1_s0", "result.json")["lr"]
    P("      P6 'LR_fisher is higher than LR_full (A6 does not collapse into A2)': %g against %g -> %s" % (lf, lu, "held" if lf > lu else "did not hold"))
    dv = lambda a: mean([jd("w1", "runs", os.path.basename(d), "result.json")["dev"]["correct"] for d in sorted(glob.glob(path("w1", "runs", a + "_s*")))]) / 5
    P("      Conditional arm A4t (card: runs only if D_alloc on dev is 5 pp or more): D_alloc on dev = a4 %.2f%% minus a3 %.2f%% = %+.2f pts -> %s" % (dv("a4"), dv("a3"), dv("a4") - dv("a3"), "condition met" if dv("a4") - dv("a3") >= 5 else "condition not met, A4t and D_coord did not run"))
    N("w1.a4t.dalloc_dev", dv("a4") - dv("a3"))
    N("w1.fc.P6", "held" if lf > lu else "did not hold")
    N("w1.fc.held", sum(ok for *_, ok in fc) + int(lf > lu)), N("w1.fc.n", len(fc) + 1)


def s11_aliases():
    """Named values taken from tables that earlier sections already filled."""
    for m, v in T["s2"].items():
        if m == "one_pct_pairs":
            N("w2.pairs1.correct", v["correct_order"]), N("w2.pairs1.pairs", v["pairs"]), N("w2.pairs1.err_min", v["phi_error_min"])
            N("w2.pairs1.err_max", v["phi_error_max"]), N("w2.pairs1.worse", v["phi_worse_than_no_difference"])
            continue
        k_ = "w2.p9.%s." % m
        N(k_ + "pred", v["p9_multiplier"]), N(k_ + "obs", v["observed_median"]), N(k_ + "ratio", v["pred_over_obs"]), N(k_ + "p3_mult", v["fisher_mass_multiplier"])
        N(k_ + "density_pct", 100 * v["density"]), N(k_ + "obs_b0", v["observed_by_batch"][0]), N(k_ + "obs_b1", v["observed_by_batch"][1])
        N(k_ + "verdict", "pass" if max(v["pred_over_obs"], 1 / v["pred_over_obs"]) <= 1.5 else "**fail**")
    new = [v for m, v in T["s2"].items() if m.startswith("N")]
    N("w2.p9.new", len(new)), N("w2.p9.passed", sum(max(v["pred_over_obs"], 1 / v["pred_over_obs"]) <= 1.5 for v in new)), N("w2.p9.bar", 1.5)
    v = T["h2_pairwise"]
    N("w2.pairsB.correct", v["correct_order"]), N("w2.pairsB.pairs", v["pairs"]), N("w2.pairsB.err_min", v["phi_error_min"]), N("w2.pairsB.err_max", v["phi_error_max"])
    N("w2.h1.boot.lo", T["h1_boot"]["median_ratio"][0]), N("w2.h1.boot.hi", T["h1_boot"]["median_ratio"][1]), N("w2.h1.boot.n", T["h1_boot"]["resamples"])
    b = T["h2_boot"]["both sets pooled"]
    N("w2.h2.boot.lo", b["ratio_no_constant"][0]), N("w2.h2.boot.hi", b["ratio_no_constant"][1]), N("w2.h2.boot.p3_better", b["p3_better_both_forms"])
    N("w2.h2.sign.wins", T["h2_sign_test"]["p3_wins"]), N("w2.h2.sign.batches", T["h2_sign_test"]["batches"]), N("w2.h2.sign.p", T["h2_sign_test"]["two_sided_p"])
    f = T["h2_free_constant"]
    N("w2.h2.free.n", f["n"]), N("w2.h2.free.p1_under", f["p1_underpredicts"]), N("w2.h2.free.p3_under", f["p3_underpredicts"]), N("w2.h2.free.p1x5", f["p1_times_5_error"])
    N("w2.h2.free.min_p3", f["fitted_minimising"][0]), N("w2.h2.free.min_p1", f["fitted_minimising"][1])
    for m, v in T["h2_defB"].items():
        N("w2.defB.%s.p1_err" % m, v["p1_error"]), N("w2.defB.%s.p3_err" % m, v["p3_error"])
        N("w2.defB.%s.phi_over_p" % m, v["phi"] / v["p"])
        N("w2.defB.%s.closer" % m, "Fisher mass" if v["p3_closer"] else "density")
    N("w2.pool.M2_M1", NV["w2.pool.M2.c_ratio"] / NV["w2.pool.M1.c_ratio"])


def s11_named():
    P("\n==== S11. Named values. Every result number in README.md, METHODS.md and claim_ledger.md is filled in from this list by name (scripts/check_prose.py); each value is computed in the section above that prints it. Full precision; the text states its own rounding.")
    for k in sorted(NV):
        v = NV[k]
        P("  %s = %s" % (k, ("%.10g" % v) if isinstance(v, float) else v))
    P("  (%d named values)" % len(NV))


if __name__ == "__main__":
    P("report_audit.py")
    for fn in (s1_p3, s2_prospective, s3_sweep, s4_fisher, s56_w1, s7_floor, s9_gate, lambda: s8_headline(CK["C"]), lambda: s10_owed(CK["D8"])):
        try:
            out = fn()
            if fn is s1_p3:
                CK["C"] = out
        except Exception as ex:                      # a missing file must be visible, never silently skipped
            P("!! SECTION %s FAILED: %r" % (getattr(fn, "__name__", "?"), ex))
    try:
        s11_aliases()
    except Exception as ex:
        P("!! SECTION s11_aliases FAILED: %r" % (ex,))
    s11_named()
    T["n"] = NV
    if len(sys.argv) > 2:
        json.dump(T, open(sys.argv[2], "w"), indent=1, sort_keys=True)
    P("\n==== raw files read (sha256, first 16)")
    for f in sorted(set(USED)):
        P("  %s %s" % (hashlib.sha256(open(f, "rb").read()).hexdigest()[:16], os.path.relpath(f, R)))
