# %% [markdown]
# # R15. Noise-only changes under misspecified constants, an empirical nuisance null, session order, and a pre-specified Oxford calibration
#
# Responses to the last pre-submission review. All parts use the frozen v5.1 networks; nothing is retrained.
#
# | part | reviewer point | what it does | new simulations | runtime |
# |---|---|---|---|---|
# | A | S4: noise alone under misspecified constants was never tested | noise-only cohorts (moderate and strong reductions) under w_GG ×0.5, τ_S/τ_G ×0.8 and BG delays ×1.25; does any reach the data's ×0.75? Also prints the largest noise change the trained change prior allows | yes (≈ 84 cohorts) | ≈ 1.5 h |
# | B | S2: the calibrated null assumes a nuisance model | within-session pseudo-pairs: two non-overlapping 120-s rest segments of the SAME session (OFF→OFF, ON→ON), run through the frozen joint network; compared with simulated nuisance-only cohorts on the same hemispheres and with the data | 40 nuisance-only cohorts | ≈ 1–1.5 h (reads the raw files again) |
# | B2 | S2: session order | OFF and ON acquisition times from the BIDS `*_scans.tsv` files | no | seconds |
# | C | S1: Oxford was never calibrated (optional) | pre-specified calibration of the STN-only joint network on Oxford: nuisance-only null cohorts and a w_GS calibration line from the Oxford OFF posteriors; one-sided calibrated test and bias-corrected change | yes (≈ 100 small cohorts) | ≈ 30–45 min + Oxford load |
#
# Part C is off by default. To run it: (1) run this notebook once with `RUN_S1 = False`; cell C.1 writes the
# pre-specification `R15/S1_prespecification.md`. (2) Commit that file to the GitHub repository (the commit time is the
# registration time). (3) Set `RUN_S1 = True` and `S1_PREREG_COMMITTED = True` and run again; parts A and B are
# loaded from their saved results. Part C prints and saves cohort-level results only: no per-hemisphere Oxford values.
#
# Every design is saved after it is simulated and the notebook resumes if re-run.

# %% [markdown]
# ## 0. Settings

# %%
import os
from pathlib import Path

REV_SCRIPT = Path(r"revision_analyses.py")    # ← round-1 script (the version with RUN_ONLY), same folder
PIPELINE = os.environ.get("PD_PAC_PIPELINE", "../notebooks/pd_stn_circuit_sbi.py")   # ← the frozen v5.1 pipeline
DS_ROOT = os.environ.get("DS004998_ROOT", "../data/ds004998")    # ← part B re-reads the raw files
OUT_DIR = os.environ.get("PD_PAC_OUT", "../notebooks/pd_pac_v4_outputs")   # ← SAME output folder as the v5.1 run
GPU_ID = int(os.environ.get("PD_PAC_GPU", "0"))
QUICK = False

RUN_A, RUN_B, RUN_S1 = True, True, False      # part C (Oxford) is optional; see the note above
S1_PREREG_COMMITTED = False                   # set True only after R15/S1_prespecification.md is committed

NOISE_MOD, NOISE_STRONG = (0.02, 0.20), (0.15, 0.25)          # as in R14
A_MISSPEC = ["w_GG ×0.5", "τ_S, τ_G ×0.8", "BG delays ×1.25"]
A_N_STRONG, A_N_MOD = 16, 12                  # cohorts per misspecification
B_N_NULL = 40                                 # simulated nuisance-only cohorts on the pseudo-pair hemispheres
C_N_NULL, C_N_CAL = 40, 16                    # Oxford: nuisance-only null cohorts; cohorts per calibration point
C_FACTORS = (1.0, 0.9, 0.8, 0.7)
TAU_TRUE, SIGMA_TRUE = 0.09, 0.05
SEED6 = 20261207

# %% [markdown]
# ## 1. Load the frozen pipeline and helper functions

# %%
import re

src = REV_SCRIPT.read_text(encoding="utf-8")
OVR = {"PIPELINE": f"Path(r\"{PIPELINE}\")", "DS_ROOT": f"r\"{DS_ROOT}\"", "OUT_DIR": f"r\"{OUT_DIR}\"", "GPU_ID": str(GPU_ID),
       "QUICK": str(QUICK), "RUN_OXFORD_REV": str(bool(RUN_S1 and S1_PREREG_COMMITTED)), "RUN_ONLY": "set()"}
for name, value in OVR.items():
    line = f"{name} = {value}"
    src, n = re.subn(rf"^{name}\s*=.*$", lambda _m, line=line: line, src, count=1, flags=re.M)
    assert n == 1, f"could not find the setting {name} in {REV_SCRIPT}"
exec(compile(src, str(REV_SCRIPT), "exec"), globals())
RUN_ONLY = None

# %%
import hashlib, datetime, json
from statsmodels.stats.proportion import proportion_confint

KEYS36 = [k for k in FS_DS if k in JS_DS]
SUBJ36 = np.array([k[0] for k in KEYS36])
KG = JP.index("w_GS"); KN = JP.index("log10_sig"); G0 = len(JP); WG = J_W[KG]; WN = J_W[KN]
R14 = REV / "R14"; R15 = REV / "R15"; R15.mkdir(exist_ok=True)
wilson = lambda k, n: proportion_confint(k, n, alpha=0.05, method="wilson")

mv_dat = np.array([flat_likelihood(JS_DS[k][:, G0 + KG], WG) for k in KEYS36])
H_DAT, _ = hierarchical_normal(mv_dat[:, 0], mv_dat[:, 1], SUBJ36, WG); EST = H_DAT["mu_med"]
_r = np.random.default_rng(0)
SPARSE_DAT = np.median(np.mean([JS_DS[k][_r.integers(0, len(JS_DS[k]), 4000), G0 + KG] for k in KEYS36], 0))
print(f"{len(KEYS36)} hemispheres, {len(pd.unique(SUBJ36))} patients; data: hierarchical ×{np.exp(EST):.3f}, sparse-prior cohort mean ×{np.exp(SPARSE_DAT):.3f}")
print(f"change prior half-widths: Δw_GS ±{WG:.3f} (log), Δlog10σ ±{WN:.3f} → the largest noise reduction the trained networks "
      f"cover is ×{10 ** -WN:.2f} in σ ({100 * (1 - 10 ** -WN):.0f}% reduction)")
SUMMARY["R15_noise_bound"] = dict(half_width_log10=WN, factor=10 ** -WN)


def cohort_estimates(Ds, subj, seed=0):
    """Δw_GS posterior samples per hemisphere → (sparse-prior cohort mean, hierarchical estimate dict)."""
    r_ = np.random.default_rng(seed)
    G = np.mean([d[r_.integers(0, len(d), 4000)] for d in Ds], 0)
    mv = np.array([flat_likelihood(d, WG) for d in Ds]); h, _ = hierarchical_normal(mv[:, 0], mv[:, 1], np.asarray(subj), WG)
    return np.median(G), h


def sim_cohorts(keys, off_fn, post, cols, fac, nr, ms, n_c, seed, tau=TAU_TRUE, sig=SIGMA_TRUE, nuisance_only=False):
    """Cohorts with the given hemisphere structure. Each hemisphere: OFF from off_fn, true Δw_GS = log(fac) + patient + hemisphere
    effect (exactly 0 if nuisance_only), Δlog10σ = −U(nr) if nr, session nuisance as in training; misspecified constants ms."""
    rng = np.random.default_rng(seed); subs = pd.unique(np.array([k[0] for k in keys], dtype=object)); base_c = dict(CIRC)
    TO, TN, meta = [], [], []
    for c in range(n_c):
        u = dict(zip(subs, tau * rng.standard_normal(len(subs))))
        for h, k in enumerate(keys):
            d = 0.0 if nuisance_only else float(np.clip(np.log(fac) + u[k[0]] + sig * rng.standard_normal(), -0.95 * WG, 0.95 * WG))
            th = off_fn(rng, k); Dm = np.zeros((1, nM)); Dm[0, KG] = d
            dn = -rng.uniform(*nr) if nr is not None else 0.0; Dm[0, KN] = dn
            TO.append(th); TN.append(apply_full(th, Dm, nuisance_draw(th, rng))); meta.append((c, h, d, dn))
    TO, TN = np.concatenate(TO), np.concatenate(TN)
    try:
        for kk, v in (MISSPEC[ms].items() if ms else []):
            CIRC[kk] = base_c[kk] * v
        S = simulate_stats(np.concatenate([TO, TN]), seed + 7)
    finally:
        CIRC.clear(); CIRC.update(base_c)
    F = pair_features(S[:len(TO)], S[len(TO):])
    F = F if cols is None else F[:, cols]
    ok = np.isfinite(F).all(1)
    D = [joint_samples(post, F[i], 2000)[:, G0:] if ok[i] else None for i in range(len(F))]
    rows = []
    for c in range(n_c):
        idx = [i for i, m in enumerate(meta) if m[0] == c and D[i] is not None]
        if len(idx) < 3:
            continue
        sp, h = cohort_estimates([D[i][:, KG] for i in idx], [keys[meta[i][1]][0] for i in idx], seed=c)
        rows.append(dict(cohort=c, true_mu=np.log(fac), true_sample_mean=np.mean([meta[i][2] for i in idx]),
                         mean_dnoise=np.mean([meta[i][3] for i in idx]), post_dnoise=np.mean([D[i][:, KN].mean() for i in idx]),
                         sparse_est=sp, hier_est=h["mu_med"], hier_lo=h["mu_lo"], hier_hi=h["mu_hi"], hier_P=h["P_mu_neg"]))
    return pd.DataFrame(rows)


def off_ds(rng, k):
    s_ = FS_DS[k]
    return np.clip(s_[rng.integers(0, len(s_), 1), :nP], PRIOR_LO, PRIOR_HI)

# %% [markdown]
# ## A. Noise-only changes under misspecified constants (S4)
#
# Cohorts as in R14 (36 hemispheres, 19 patients, OFF from the patients' posteriors, session nuisance as in training),
# with w_GS unchanged and input noise reduced, simulated under each misspecification and analysed with the networks
# trained under the assumed constants. If no cohort reaches the data's hierarchical estimate, noise alone does not
# reproduce the size of the shift under these constants either.

# %%
A_DESIGN = [(f"noise only (strong), {ms}", NOISE_STRONG, ms, A_N_STRONG) for ms in A_MISSPEC] + \
           [(f"noise only (moderate), {ms}", NOISE_MOD, ms, A_N_MOD) for ms in A_MISSPEC]


def R15A_simulate():
    for di, (lab, nr, ms, n_c) in enumerate(A_DESIGN):
        f = R15 / f"A_design_{di}.csv"
        if f.exists():
            print(f"[{lab}] loaded"); continue
        n_c = max(2, n_c // 4) if QUICK else n_c
        print(f"[{lab}] simulating {n_c} cohorts ({n_c * len(KEYS36)} pairs)"); t0 = time.time()
        T = sim_cohorts(KEYS36, off_ds, JPOST, None, 1.0, nr, ms, n_c, SEED6 + 100 * di)
        T.insert(0, "design", lab); T.insert(1, "misspec", ms); T.insert(2, "noise", "strong" if nr == NOISE_STRONG else "moderate")
        T.to_csv(f, index=False); print(f"   {time.time() - t0:.0f} s")


def R15A_summarise():
    T = pd.concat([pd.read_csv(R15 / f"A_design_{di}.csv") for di in range(len(A_DESIGN)) if (R15 / f"A_design_{di}.csv").exists()])
    if (R14 / "cohorts_all.csv").exists():     # the assumed-constant noise-only cohorts of R14, for comparison
        T14 = pd.read_csv(R14 / "cohorts_all.csv"); T14 = T14[T14.design.str.startswith("noise only")].copy()
        T14["misspec"] = "assumed"; T14["noise"] = np.where(T14.design.str.contains("strong"), "strong", "moderate")
        T = pd.concat([T14[T.columns.intersection(T14.columns)], T], ignore_index=True)
    T.to_csv(R15 / "A_cohorts_all.csv", index=False)
    rows = []
    for (ms, nz), g in T.groupby(["misspec", "noise"], sort=False):
        n = len(g); k = int((g.hier_est <= EST).sum()); lo, hi = wilson(k, n)
        rows.append(dict(constants=ms, noise=nz, n=n, hier_mean=np.exp(g.hier_est.mean()), hier_min=np.exp(g.hier_est.min()),
                         sd_log=g.hier_est.std(ddof=1), cohorts_le_data=f"{k}/{n}", wilson95=(round(lo, 2), round(hi, 2)),
                         z_data=(EST - g.hier_est.mean()) / g.hier_est.std(ddof=1), sparse_mean=np.exp(g.sparse_est.mean()),
                         post_dnoise=g.post_dnoise.mean(), true_dnoise=g.mean_dnoise.mean()))
    S_ = pd.DataFrame(rows)
    print(f"Hierarchical w_GS estimate of noise-only cohorts (no w_GS change) by fixed constants; data ×{np.exp(EST):.3f}")
    print(S_.round(3).to_string(index=False)); S_.to_csv(R15 / "A_summary.csv", index=False); SUMMARY["R15A"] = S_
    tot = S_[S_.constants != "assumed"]
    k_all = sum(int(s.split("/")[0]) for s in tot.cohorts_le_data); n_all = int(tot.n.sum())
    print(f"\nunder misspecified constants: {k_all}/{n_all} noise-only cohorts reached the data's estimate "
          f"(Wilson 95% {tuple(np.round(wilson(k_all, n_all), 3))}); lowest cohort ×{tot.hier_min.min():.3f}")
    if (R14 / "summary.csv").exists():
        R = pd.read_csv(R14 / "summary.csv"); R = R[R.design.str.contains("×0.80")]
        print("for reference, R14 cohorts with a true w_GS ×0.80: " + "; ".join(f"{r.design}: ×{r.hier_mean:.3f}" for r in R.itertuples()))


if RUN_A:
    run(R15A_simulate); run(R15A_summarise)

# %% [markdown]
# ## B. Empirical nuisance null from within-session pseudo-pairs (S2)
#
# For every ds004998 recording the pipeline analysed the first artefact-free 120-s window of the rest period
# (segment A). Segment B is the next artefact-free window that does not overlap A, in the same file, with the same
# STN pair, gradiometer and EMG masking. A→B pairs (OFF→OFF and ON→ON) contain no medication change, only
# within-session variability, so the frozen joint network should return a cohort w_GS change near the simulated
# nuisance-only value, not the data's. Within-session pairs miss between-session variance, so this is a lower bound on
# real nuisance; if it already reached the data's shift, the simulated null would be too narrow.
#
# Comparators: (i) 40 simulated nuisance-only cohorts on the same hemispheres (OFF from the patients' posteriors);
# (ii) the data's OFF→ON estimate on the same hemispheres.

# %%
def clean_windows(raw, L):
    """Starts (s) of non-overlapping artefact-free windows of length L inside 'rest', greedy from the first one
    (the first is the pipeline's rest_segment)."""
    sh = raw.first_time if raw.annotations.orig_time is not None else 0.0
    ann = [(a["onset"] - sh, a["duration"], a["description"]) for a in raw.annotations]
    rest = [(o, d) for o, d, s in ann if s.lower() == "rest"]
    if not rest:
        rest = [(0.0, raw.n_times / raw.info["sfreq"])] if "rest" in Path(raw.filenames[0]).name.lower() else []
    bad = [(o, o + d) for o, d, s in ann if "bad" in s.lower()]
    out, nxt = [], -np.inf
    for o, d in rest:
        for t0 in np.arange(o, o + d - L + 1e-9, 1.0):
            if t0 >= nxt and not any(b0 < t0 + L and b1 > t0 for b0, b1 in bad):
                out.append(float(t0)); nxt = t0 + L
    return out


def seg_stats(seg, pair, grad):
    fs = PIPE["fs"]; n = int(PIPE["seg_len"] * fs)
    lfp = seg["lfp"][pair][:n]; meg = seg["grad"][seg["grad_names"].index(grad)][:n]
    w, _ = emg_mask(seg["emg"][:, :n], fs)
    return compute_stats(lfp[None], meg[None], w=w[None])[0]


def R15B_segments():
    f = R15 / "B_segment_stats.csv"
    if f.exists():
        print(f"loaded {f.name}"); return
    L = PIPE["seg_len"] + 2.0; rows, n_checked = [], 0
    for (subj, med), cand in MAN.groupby(["subject", "med"], sort=True):
        hemis = [(sd, SEL.get(f"{subj}_{sd}")) for sd in ("left", "right")]
        hemis = [(sd, s) for sd, s in hemis if s is not None and (subj, sd) in FS_DS]
        if not hemis:
            continue
        for _, r in cand.iterrows():                       # the file the pipeline used: first with a clean window
            try:
                raw = read_recording(r.path); W = clean_windows(raw, L)
            except Exception as e:
                print(f"  ! {Path(r.path).name}: {e}"); W = []
            if W:
                break
        if not W:
            continue
        info = dict(subject=subj, med=med, file=Path(r.path).name, tA=W[0], n_windows=len(W))
        if len(W) < 2:
            rows += [dict(info, side=sd, tB=np.nan) for sd, _ in hemis]; continue
        tB = W[1]; orig = globals()["rest_segment"]
        try:
            globals()["rest_segment"] = lambda raw_, L_, _t=tB: _t
            segB = preprocess_recording(r.path)
            if n_checked < 2:                              # check: segment A recomputed here equals the pipeline's statistics
                globals()["rest_segment"] = lambda raw_, L_, _t=W[0]: _t
                segA = preprocess_recording(r.path)
        finally:
            globals()["rest_segment"] = orig
        for sd, s in hemis:
            SB = seg_stats(segB, s["pair"], s["grad"])
            if n_checked < 2:
                SA = seg_stats(segA, s["pair"], s["grad"])
                ref = M_DS[(M_DS.subject == subj) & (M_DS.side == sd) & (M_DS.med == med)][STAT_NAMES].values.astype(float)
                if len(ref):
                    print(f"  check {subj} {sd} {med}: max |segment A − pipeline| = {np.nanmax(np.abs(SA - ref[0])):.2e}")
            rows.append(dict(info, side=sd, tB=tB, **dict(zip(STAT_NAMES, SB))))
        n_checked += 1
        print(f"  {subj} {med}: {len(W)} clean windows (A {W[0]:.0f} s, B {tB:.0f} s)")
    pd.DataFrame(rows).to_csv(f, index=False)


def R15B_analyse():
    B = pd.read_csv(R15 / "B_segment_stats.csv"); B = B[B.tB.notna()]
    A = M_DS.set_index(["subject", "side", "med"])
    pairs = []
    for r in B.itertuples():
        k = (r.subject, r.side, r.med)
        if k in A.index:
            pairs.append((r.subject, r.side, r.med, A.loc[k, STAT_NAMES].values.astype(float), np.array([getattr(r, s) for s in STAT_NAMES], float)))
    print(f"pseudo-pairs: {len(pairs)} hemisphere-sessions with a second clean window "
          f"(OFF {sum(p[2] == 'MedOff' for p in pairs)}, ON {sum(p[2] == 'MedOn' for p in pairs)}; "
          f"{len({(p[0], p[1]) for p in pairs})} hemispheres, {len({p[0] for p in pairs})} patients)")
    F = pair_features(np.array([p[3] for p in pairs]), np.array([p[4] for p in pairs])); ok = np.isfinite(F).all(1)
    _, oo = ood_report(F[ok], J_F[:J_N], [f"off_{s}" for s in STAT_NAMES] + [f"d_{s}" for s in STAT_NAMES], return_flags=True)
    keep = np.where(ok)[0][~oo]
    P = [pairs[i] for i in keep]; DS_ = {i: joint_samples(JPOST, F[i], 4000)[:, G0:] for i in keep}
    rows, res = [], []
    for lab, sel in (("OFF→OFF", "MedOff"), ("ON→ON", "MedOn"), ("both", None)):
        ii = [i for i in keep if sel is None or pairs[i][2] == sel]
        if len(ii) < 3:
            continue
        sp, h = cohort_estimates([DS_[i][:, KG] for i in ii], [pairs[i][0] for i in ii])
        res.append(dict(pseudo_pairs=lab, n=len(ii), patients=len({pairs[i][0] for i in ii}), sparse_mean=np.exp(sp), hier=np.exp(h["mu_med"]),
                        hier_lo90=np.exp(h["mu_lo"]), hier_hi90=np.exp(h["mu_hi"]), P_decrease=h["P_mu_neg"],
                        mean_dlog10sig=np.mean([DS_[i][:, KN].mean() for i in ii]),
                        d_beta=np.nanmean([p[4][STAT_NAMES.index("stn_beta_res")] - p[3][STAT_NAMES.index("stn_beta_res")] for p in (pairs[i] for i in ii)])))
    for i in keep:
        rows.append(dict(subject=pairs[i][0], side=pairs[i][1], med=pairs[i][2], med_dwGS=np.median(DS_[i][:, KG]),
                         P_dec_wGS=(DS_[i][:, KG] < -J_EPS[KG]).mean()))
    pd.DataFrame(rows).to_csv(R15 / "B_pseudo_pair_posteriors.csv", index=False)
    R = pd.DataFrame(res)

    # same hemispheres: the data's OFF→ON estimate, and simulated nuisance-only cohorts
    hk = sorted({(pairs[i][0], pairs[i][1]) for i in keep if (pairs[i][0], pairs[i][1]) in KEYS36})
    sp_d, h_d = cohort_estimates([JS_DS[k][:, G0 + KG] for k in hk], [k[0] for k in hk])
    fN = R15 / "B_nuisance_null.csv"
    if fN.exists():
        N = pd.read_csv(fN)
    else:
        n_c = max(4, B_N_NULL // 4) if QUICK else B_N_NULL
        print(f"simulating {n_c} nuisance-only cohorts on the {len(hk)} pseudo-pair hemispheres")
        N = sim_cohorts(hk, off_ds, JPOST, None, 1.0, None, None, n_c, SEED6 + 5000, nuisance_only=True); N.to_csv(fN, index=False)
    pct = lambda v, col: 100 * np.mean(N[col] <= np.log(v))
    R["sim_null_pct_sparse"] = [pct(v, "sparse_est") for v in R["sparse_mean"]]; R["sim_null_pct_hier"] = [pct(v, "hier_est") for v in R["hier"]]
    print("\nWithin-session pseudo-pairs through the frozen joint network (no medication change):")
    print(R.round(3).to_string(index=False))
    print(f"\nsame {len(hk)} hemispheres: simulated nuisance-only cohorts sparse ×{np.exp(N.sparse_est.mean()):.3f} "
          f"[5–95%: {np.exp(N.sparse_est.quantile(.05)):.3f}, {np.exp(N.sparse_est.quantile(.95)):.3f}], hierarchical ×{np.exp(N.hier_est.mean()):.3f} "
          f"[{np.exp(N.hier_est.quantile(.05)):.3f}, {np.exp(N.hier_est.quantile(.95)):.3f}]")
    print(f"same hemispheres, data OFF→ON: sparse ×{np.exp(sp_d):.3f}, hierarchical ×{np.exp(h_d['mu_med']):.3f}")
    R.to_csv(R15 / "B_summary.csv", index=False); SUMMARY["R15B"] = R
    SUMMARY["R15B_ref"] = dict(n_hemis=len(hk), null_sparse=np.exp(N.sparse_est.mean()), null_hier=np.exp(N.hier_est.mean()),
                               data_sparse=np.exp(sp_d), data_hier=np.exp(h_d["mu_med"]))
    return R, N, sp_d, h_d


def R15B():
    R15B_segments(); globals()["_B"] = R15B_analyse()


if RUN_B:
    run(R15B)

# %% [markdown]
# ## B2. Session order and timing (S2)

# %%
def R15B2():
    rows = []
    for f in Path(DS_ROOT).glob("sub-*/**/*_scans.tsv"):
        t = pd.read_csv(f, sep="\t")
        if "acq_time" not in t:
            continue
        for r in t.itertuples():
            m = re.search(r"sub-([A-Za-z0-9]+).*acq-(MedOff|MedOn)", str(r.filename))
            if m and str(r.acq_time) not in ("nan", "n/a"):
                rows.append(dict(subject=m.group(1), med=m.group(2), file=Path(str(r.filename)).name,
                                 task=(re.search(r"task-([A-Za-z0-9]+)", str(r.filename)) or [None, ""])[1],
                                 acq_time=pd.to_datetime(r.acq_time, errors="coerce")))
    T = pd.DataFrame(rows)
    if T.empty or T.acq_time.isna().all():
        print("no usable acq_time in the scans.tsv files: session order must be taken from the dataset description"); return
    used = set(pd.read_csv(R15 / "B_segment_stats.csv").file) if (R15 / "B_segment_stats.csv").exists() else set()
    out = []
    for subj, g in T.groupby("subject"):
        first = {m: g[g.med == m].acq_time.min() for m in ("MedOff", "MedOn")}
        an = {m: g[(g.med == m) & g.file.isin(used)].acq_time.min() for m in ("MedOff", "MedOn")}
        if pd.isna(first["MedOff"]) or pd.isna(first["MedOn"]):
            continue
        out.append(dict(subject=subj, off_first=first["MedOff"] < first["MedOn"],
                        gap_h_first=(first["MedOn"] - first["MedOff"]).total_seconds() / 3600,
                        gap_h_analysed=((an["MedOn"] - an["MedOff"]).total_seconds() / 3600) if not (pd.isna(an["MedOff"]) or pd.isna(an["MedOn"])) else np.nan,
                        same_day=first["MedOff"].date() == first["MedOn"].date()))
    O = pd.DataFrame(out); O.to_csv(R15 / "B2_session_order.csv", index=False)
    print(f"{len(O)} patients with both sessions dated: OFF recorded first in {O.off_first.sum()}/{len(O)}; same calendar day in "
          f"{O.same_day.sum()}/{len(O)}; ON − OFF (first recordings) median {O.gap_h_first.median():.1f} h "
          f"[range {O.gap_h_first.min():.1f}, {O.gap_h_first.max():.1f}]; analysed recordings median {O.gap_h_analysed.median():.1f} h")
    print("(BIDS acq_time may be date-shifted for anonymisation; the order and gaps within a patient are still informative)")
    SUMMARY["R15B2"] = dict(n=len(O), off_first=int(O.off_first.sum()), same_day=int(O.same_day.sum()), gap_median_h=O.gap_h_first.median())


run(R15B2)

# %% [markdown]
# ## C. Pre-specified Oxford calibration (S1, optional)
#
# ### C.1 Pre-specification (written on every run; commit it before running C.2)

# %%
PREREG = R15 / "S1_prespecification.md"
PREREG_TEXT = f"""# Pre-specified calibration of the Oxford STN-only replication (R15 part C)

Written {datetime.datetime.now().isoformat(timespec='seconds')}, before the Oxford calibration was run. The registration
time is the time this file was committed to the public repository.

**Data.** Oxford MRC BNDU OFF/ON pairs with both sessions, statistics as in the v5.1 pipeline (§11), restricted to pairs
within the reach of the joint simulations (Mahalanobis distance of the STN-only pair features below the simulations'
99th percentile; if fewer than five are in reach, all pairs, as in §11.5b).

**Network and estimate.** The frozen v5.1 STN-only joint OFF/ON network (`JPOST_OX`). Observed statistic: the
hierarchical population change of w_GS (flat-prior-reweighted hemisphere likelihoods, normal patient effects), as for
ds004998.

**Null.** {C_N_NULL} simulated cohorts with the Oxford structure (same hemispheres and patients), OFF states drawn from the
Oxford single-session STN-only posteriors, session nuisance as in training, no change of any candidate parameter.

**Primary test.** One-sided calibrated p = (1 + number of null cohorts with an estimate at or below the observed
estimate) / (1 + {C_N_NULL}). The replication is called successful if p < 0.05.

**Secondary.** Calibration line E[μ̂] = a + bμ from {C_N_CAL} cohorts at each true population change ×{', ×'.join(str(f) for f in C_FACTORS)}
(patient effects s.d. {TAU_TRUE}, hemisphere effects s.d. {SIGMA_TRUE}); bias-corrected change with a Neyman-belt 90% confidence
interval. Reported: whether the interval excludes ×1 and whether it contains the ds004998 estimate ×0.76.

**Reporting.** The result is reported whatever it is, with the number of hemispheres and patients. Only cohort-level
values are reported. Power is expected to be low with about ten hemispheres; a non-significant result will be
reported as inconclusive, not as a failure to replicate a specific effect size.

Seeds: {SEED6 + 9000} onwards. Code: revision/revision_analyses_R15.py, part C.
"""
if not PREREG.exists():
    PREREG.write_text(PREREG_TEXT, encoding="utf-8"); print(f"wrote {PREREG} — commit it to the repository before running part C")
else:
    print(f"{PREREG.name} exists (kept unchanged); SHA-256 {hashlib.sha256(PREREG.read_bytes()).hexdigest()[:16]}…")

# %% [markdown]
# ### C.2 Oxford calibration (runs only with `RUN_S1 = True` and `S1_PREREG_COMMITTED = True`)

# %%
def R15C():
    assert "JPOST_OX" in globals() and "SAMP_OX" in globals() and "OXS" in globals(), \
        "the Oxford section of the pipeline did not run: check OX_ROOT in the pipeline settings"
    print(f"pre-specification SHA-256 {hashlib.sha256(PREREG.read_bytes()).hexdigest()}")
    o_ = OXS[OXS.med == "MedOff"].set_index(["subject", "side"]); n_ = OXS[OXS.med == "MedOn"].set_index(["subject", "side"])
    ii = [k for k in o_.index.intersection(n_.index) if (k[0], k[1], "MedOff") in SAMP_OX]
    F_ = pair_features(o_.loc[ii, STAT_NAMES].values.astype(float), n_.loc[ii, STAT_NAMES].values.astype(float))[:, PCOLS]
    ok = np.isfinite(F_).all(1); ii = [k for k, g in zip(ii, ok) if g]; F_ = F_[ok]
    _, oo = ood_report(F_, J_F[:J_N][:, PCOLS], [f"off_{s}" for s in OX_STATS] + [f"d_{s}" for s in OX_STATS], return_flags=True)
    if (~oo).sum() >= 5:
        ii = [k for k, o in zip(ii, oo) if not o]; F_ = F_[~oo]
    subj = [k[0] for k in ii]
    print(f"Oxford: {len(ii)} hemispheres from {len(set(subj))} patients enter the calibrated test")
    D = [joint_samples(JPOST_OX, x, 4000)[:, G0 + KG] for x in F_]
    sp_o, h_o = cohort_estimates(D, subj); EST_OX = h_o["mu_med"]

    def off_ox(rng, k):
        s_ = SAMP_OX[(k[0], k[1], "MedOff")]
        return np.clip(s_[rng.integers(0, len(s_), 1), :nP], PRIOR_LO, PRIOR_HI)

    fN = R15 / "oxford_S1_null.csv"; fC = R15 / "oxford_S1_calibration.csv"
    if fN.exists():
        N = pd.read_csv(fN)
    else:
        N = sim_cohorts(ii, off_ox, JPOST_OX, PCOLS, 1.0, None, None, C_N_NULL, SEED6 + 9000, nuisance_only=True); N.to_csv(fN, index=False)
    if fC.exists():
        C = pd.read_csv(fC)
    else:
        C = pd.concat([sim_cohorts(ii, off_ox, JPOST_OX, PCOLS, fac, None, None, C_N_CAL, SEED6 + 9100 + 10 * j).assign(factor=fac)
                       for j, fac in enumerate(C_FACTORS)], ignore_index=True); C.to_csv(fC, index=False)
    k = int((N.hier_est <= EST_OX).sum()); p = (1 + k) / (1 + len(N))
    mus = np.sort(C.true_mu.unique()); m = np.array([C[C.true_mu == u].hier_est.mean() for u in mus])
    s = np.array([C[C.true_mu == u].hier_est.std(ddof=1) for u in mus]); b, a = np.polyfit(mus, m, 1); s1, s0 = np.polyfit(mus, s, 1)
    grid = np.linspace(np.log(0.5), np.log(1.1), 1201); inside = np.abs(EST_OX - (a + b * grid)) <= 1.645 * np.maximum(s0 + s1 * grid, 1e-3)
    lo, hi = (np.exp(grid[inside].min()), np.exp(grid[inside].max())) if inside.any() else (np.nan, np.nan)
    corr = np.exp((EST_OX - a) / b)
    res = dict(hemispheres=len(ii), patients=len(set(subj)), hier_est=np.exp(EST_OX), sparse_est=np.exp(sp_o),
               null_mean=np.exp(N.hier_est.mean()), null_5=np.exp(N.hier_est.quantile(.05)), null_le_obs=f"{k}/{len(N)}", p_calibrated=p,
               primary_success=p < 0.05, cal_a=a, cal_b=b, corrected=corr, neyman_lo90=lo, neyman_hi90=hi,
               excludes_1=bool(hi < 1), contains_ds_0_76=bool(lo <= 0.76 <= hi))
    print("Pre-specified Oxford calibration (cohort level):")
    for kk, v in res.items():
        print(f"  {kk}: {v:.3f}" if isinstance(v, float) else f"  {kk}: {v}")
    pd.DataFrame([res]).to_csv(R15 / "oxford_S1_result.csv", index=False); SUMMARY["R15C"] = res


if RUN_S1:
    if not S1_PREREG_COMMITTED:
        print("part C not run: commit R15/S1_prespecification.md to the repository first, then set S1_PREREG_COMMITTED = True")
    else:
        run(R15C)

# %% [markdown]
# ## D. Figure

# %%
def R15_figure():
    have_A = (R15 / "A_cohorts_all.csv").exists(); have_B = "_B" in globals() and globals()["_B"] is not None
    if not (have_A or have_B):
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 3.0))
    if have_A:
        T = pd.read_csv(R15 / "A_cohorts_all.csv"); order = ["assumed"] + A_MISSPEC
        for j, ms in enumerate(order):
            for o, (nz, c) in enumerate((("moderate", "#9aa7b8"), ("strong", "#3d4b5c"))):
                g = T[(T.misspec == ms) & (T.noise == nz)]
                if len(g):
                    x = j + (o - .5) * .3
                    axs[0].plot(x + np.random.default_rng(j).uniform(-.06, .06, len(g)), np.exp(g.hier_est), "o", ms=2.5, color=c, alpha=.7,
                                label=f"noise only ({nz})" if j == 0 else None)
        axs[0].axhline(np.exp(EST), color="#c0392b", ls=":", lw=1, label="data")
        axs[0].axhline(1, color="k", lw=.5); axs[0].set_xticks(range(len(order)), ["assumed"] + [m.replace(", ", "/") for m in A_MISSPEC], fontsize=7)
        axs[0].set_ylabel(r"hierarchical $w_{GS}$ ON/OFF"); axs[0].set_title("a  noise-only cohorts by fixed constants", fontsize=8, loc="left")
        axs[0].legend(frameon=False, fontsize=6, loc="lower right")
    if have_B:
        R, N, sp_d, h_d = globals()["_B"]
        axs[1].hist(np.exp(N.hier_est), bins=15, color="#cfd6df", label="simulated nuisance-only cohorts")
        for r, c in zip(R.itertuples(), ("#2a78d6", "#1baf7a", "#3d4b5c")):
            axs[1].axvline(r.hier, color=c, lw=1.2, label=f"pseudo-pairs {r.pseudo_pairs} (n = {r.n})")
        axs[1].axvline(np.exp(h_d["mu_med"]), color="#c0392b", ls=":", lw=1.2, label="data OFF→ON, same hemispheres")
        axs[1].set_xlabel(r"hierarchical $w_{GS}$ ON/OFF"); axs[1].set_ylabel("cohorts")
        axs[1].set_title("b  within-session pseudo-pairs", fontsize=8, loc="left"); axs[1].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(REVF / "R15_noise_misspec_pseudopairs.png", dpi=300); plt.show()


run(R15_figure)

# %%
for k, v in SUMMARY.items():
    if k.startswith("R15"):
        print(f"== {k}\n{v if not isinstance(v, pd.DataFrame) else v.round(3).to_string(index=False)}")
