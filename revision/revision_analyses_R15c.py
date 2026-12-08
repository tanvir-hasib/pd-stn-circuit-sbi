# %% [markdown]
# # R15c. Within-session drift or network bias? Follow-up of the pseudo-pair result (R15 part B)
#
# R15 part B: two windows of the same session (≈ 2 min apart, no medication change, no β change) gave a hierarchical
# w_GS estimate of ×0.85, beyond every simulated nuisance-only cohort; the data's OFF→ON estimate is ×0.74.
# This notebook needs no new simulations (only the pipeline load) and asks:
#
# 1. **Reverse test.** Pseudo-pairs run backwards (B→A), and the data run backwards (ON→OFF). A systematic drift
#    within the session flips sign when the order is reversed; a bias of the network towards reporting w_GS decreases
#    for any unmodelled real-data change does not. On the log scale: drift ≈ (forward − reverse)/2,
#    order-independent part ≈ (forward + reverse)/2.
# 2. **Which statistics change within a session**, and how that compares with the OFF→ON changes.
# 3. **OFF→ON beyond within-session change**, hemisphere by hemisphere: hierarchical estimate of the difference
#    between each hemisphere's OFF→ON w_GS likelihood and its pseudo-pair likelihood, and a patient-level test.
# 4. **Effect size against the empirical null**: the R13 calibration slope with the empirical within-session
#    estimate as intercept, with a patient bootstrap interval.
# 5. **Monte Carlo spread** of the data's hierarchical estimate across posterior-sample seeds (it varied ×0.743–0.750
#    between runs because the draws were not seeded). All draws here are seeded.
#
# Needs `R15/B_segment_stats.csv` (R15 part B) and `R13/C_cohorts_all.csv` (R13 part C). Runtime ≈ pipeline load + 20 min.

# %% [markdown]
# ## 0. Settings

# %%
import os
from pathlib import Path

REV_SCRIPT = Path(r"revision_analyses.py")    # ← round-1 script, same folder
PIPELINE = os.environ.get("PD_PAC_PIPELINE", "../notebooks/pd_stn_circuit_sbi.py")
DS_ROOT = os.environ.get("DS004998_ROOT", "../data/ds004998")
OUT_DIR = os.environ.get("PD_PAC_OUT", "../notebooks/pd_pac_v4_outputs")
GPU_ID = int(os.environ.get("PD_PAC_GPU", "0"))
QUICK = False

N_DRAW = 4000            # posterior draws per pair
MC_SEEDS = (11, 22, 33)  # seeds for the Monte Carlo spread of the data's estimate
N_BOOT = 300             # patient bootstrap
SEED_C = 20261208

# %% [markdown]
# ## 1. Load the frozen pipeline and helper functions

# %%
import re

src = REV_SCRIPT.read_text(encoding="utf-8")
OVR = {"PIPELINE": f"Path(r\"{PIPELINE}\")", "DS_ROOT": f"r\"{DS_ROOT}\"", "OUT_DIR": f"r\"{OUT_DIR}\"", "GPU_ID": str(GPU_ID),
       "QUICK": str(QUICK), "RUN_OXFORD_REV": "False", "RUN_ONLY": "set()"}
for name, value in OVR.items():
    line = f"{name} = {value}"
    src, n = re.subn(rf"^{name}\s*=.*$", lambda _m, line=line: line, src, count=1, flags=re.M)
    assert n == 1, f"could not find the setting {name} in {REV_SCRIPT}"
exec(compile(src, str(REV_SCRIPT), "exec"), globals())
RUN_ONLY = None

# %%
import torch

KEYS36 = [k for k in FS_DS if k in JS_DS]
KG = JP.index("w_GS"); KN = JP.index("log10_sig"); G0 = len(JP); WG = J_W[KG]
R13 = REV / "R13"; R15 = REV / "R15"; R15c = REV / "R15c"; R15c.mkdir(exist_ok=True)
NAMES = [f"off_{s}" for s in STAT_NAMES] + [f"d_{s}" for s in STAT_NAMES]


def draws(F, seed):
    """Seeded joint-posterior draws of Δ (all candidates) for each row of F."""
    out = []
    for i, x in enumerate(F):
        torch.manual_seed(seed + i)
        out.append(joint_samples(JPOST, x, N_DRAW)[:, G0:])
    return out


def hier(D, subj):
    mv = np.array([flat_likelihood(d[:, KG], WG) for d in D])
    h, _ = hierarchical_normal(mv[:, 0], mv[:, 1], np.asarray(subj), WG)
    return h, mv


def sparse(D, seed=0):
    r_ = np.random.default_rng(seed)
    return np.median(np.mean([d[r_.integers(0, len(d), 4000), KG] for d in D], 0))


def fmt(h):
    return f"×{np.exp(h['mu_med']):.3f} (90% {np.exp(h['mu_lo']):.3f}–{np.exp(h['mu_hi']):.3f}), P(decrease) {h['P_mu_neg']:.3f}"


# window A = the pipeline's statistics; window B = R15 part B
B = pd.read_csv(R15 / "B_segment_stats.csv"); B = B[B.tB.notna()]
A = M_DS.set_index(["subject", "side", "med"])
PP = []
for r in B.itertuples():
    k = (r.subject, r.side, r.med)
    if k in A.index:
        PP.append(dict(subject=r.subject, side=r.side, med=r.med, SA=A.loc[k, STAT_NAMES].values.astype(float),
                       SB=np.array([getattr(r, s) for s in STAT_NAMES], float)))
print(f"{len(PP)} pseudo-pairs (OFF {sum(p['med'] == 'MedOff' for p in PP)}, ON {sum(p['med'] == 'MedOn' for p in PP)}), "
      f"{len({(p['subject'], p['side']) for p in PP})} hemispheres, {len({p['subject'] for p in PP})} patients")

# %% [markdown]
# ## 2. Reverse test, and Monte Carlo spread of the data's estimate

# %%
def R15c_reverse():
    res = []
    SA = np.array([p["SA"] for p in PP]); SB = np.array([p["SB"] for p in PP])
    Ff, Fr = pair_features(SA, SB), pair_features(SB, SA)
    ok = np.isfinite(Ff).all(1) & np.isfinite(Fr).all(1)
    _, oof = ood_report(Ff[ok], J_F[:J_N], NAMES, return_flags=True)
    _, oor = ood_report(Fr[ok], J_F[:J_N], NAMES, return_flags=True)
    keep = np.where(ok)[0][~oof & ~oor]
    Df, Dr = draws(Ff[keep], SEED_C), draws(Fr[keep], SEED_C + 10_000)
    meta = [PP[i] for i in keep]
    globals().update(PP_KEEP=meta, PP_DF=Df, PP_DR=Dr)
    for lab, sel in (("pseudo OFF→OFF", "MedOff"), ("pseudo ON→ON", "MedOn"), ("pseudo both", None)):
        ii = [j for j, p in enumerate(meta) if sel is None or p["med"] == sel]
        subj = [meta[j]["subject"] for j in ii]
        hf, _ = hier([Df[j] for j in ii], subj); hr, _ = hier([Dr[j] for j in ii], subj)
        res.append(dict(cohort=lab, n=len(ii), forward=np.exp(hf["mu_med"]), forward_lo=np.exp(hf["mu_lo"]), forward_hi=np.exp(hf["mu_hi"]),
                        reverse=np.exp(hr["mu_med"]), reverse_lo=np.exp(hr["mu_lo"]), reverse_hi=np.exp(hr["mu_hi"]),
                        sparse_fwd=np.exp(sparse([Df[j] for j in ii])), sparse_rev=np.exp(sparse([Dr[j] for j in ii])),
                        order_dependent=np.exp((hf["mu_med"] - hr["mu_med"]) / 2), order_independent=np.exp((hf["mu_med"] + hr["mu_med"]) / 2)))

    # data: OFF→ON and ON→OFF, the 36 in-reach hemispheres, seeded; MC spread over seeds
    off = M_DS[M_DS.med == "MedOff"].set_index(["subject", "side"]); on = M_DS[M_DS.med == "MedOn"].set_index(["subject", "side"])
    Xo = off.loc[KEYS36, STAT_NAMES].values.astype(float); Xn = on.loc[KEYS36, STAT_NAMES].values.astype(float)
    Fd, Fdr = pair_features(Xo, Xn), pair_features(Xn, Xo)
    _, oo = ood_report(Fdr, J_F[:J_N], NAMES, return_flags=True)
    print(f"data reversed (ON→OFF): {oo.sum()} of {len(oo)} pairs beyond the joint simulations' reach (kept, as the forward pairs are in reach)")
    subj = [k[0] for k in KEYS36]
    mc = []
    for s in MC_SEEDS:
        h_, _ = hier(draws(Fd, s * 1000), subj); mc.append(h_["mu_med"])
    h_js, _ = hier([JS_DS[k] for k in KEYS36], subj)
    print(f"Monte Carlo spread of the data's hierarchical estimate over seeds {MC_SEEDS}: "
          + ", ".join(f"×{np.exp(v):.3f}" for v in mc) + f"; with the pipeline's (unseeded) draws ×{np.exp(h_js['mu_med']):.3f}")
    Dd, Ddr = draws(Fd, SEED_C + 20_000), draws(Fdr, SEED_C + 30_000)
    hf, _ = hier(Dd, subj); hr, _ = hier(Ddr, subj)
    globals().update(DATA_DF=Dd, DATA_DR=Ddr, MC_EST=mc)
    res.append(dict(cohort="data OFF→ON", n=len(KEYS36), forward=np.exp(hf["mu_med"]), forward_lo=np.exp(hf["mu_lo"]), forward_hi=np.exp(hf["mu_hi"]),
                    reverse=np.exp(hr["mu_med"]), reverse_lo=np.exp(hr["mu_lo"]), reverse_hi=np.exp(hr["mu_hi"]),
                    sparse_fwd=np.exp(sparse(Dd)), sparse_rev=np.exp(sparse(Ddr)),
                    order_dependent=np.exp((hf["mu_med"] - hr["mu_med"]) / 2), order_independent=np.exp((hf["mu_med"] + hr["mu_med"]) / 2)))
    R = pd.DataFrame(res); R.to_csv(R15c / "reverse_test.csv", index=False)
    print("\nHierarchical w_GS change, forward and reversed order (×; 90% interval).\n"
          "order_dependent = exp((fwd − rev)/2): changes with the order (drift, or medication for the data);\n"
          "order_independent = exp((fwd + rev)/2): the same in both orders (a bias towards reporting decreases)")
    print(R.round(3).to_string(index=False))
    for r in R.itertuples():
        verdict = ("mostly order-dependent (drift-like)" if abs(np.log(r.order_dependent)) > 2 * abs(np.log(r.order_independent))
                   else "mostly order-independent (network bias)" if abs(np.log(r.order_independent)) > 2 * abs(np.log(r.order_dependent))
                   else "mixed")
        print(f"  {r.cohort}: {verdict}")
    SUMMARY["R15c_reverse"] = R


run(R15c_reverse)

# %% [markdown]
# ## 3. Which statistics change within a session?
#
# Per statistic: change from window A to window B (≈ 2 min later, same session), averaged per patient, Wilcoxon
# signed-rank across patients; next to it the OFF→ON change of the same statistic. `ratio` = within-session change /
# OFF→ON change (medians); a ratio near 1 with the same sign would mean the OFF→ON change of that statistic could be
# a time effect.

# %%
def R15c_features():
    rows = []
    D = pd.DataFrame([dict(subject=p["subject"], med=p["med"], **dict(zip(STAT_NAMES, p["SB"] - p["SA"]))) for p in PP])
    off = M_DS[M_DS.med == "MedOff"].set_index(["subject", "side"]); on = M_DS[M_DS.med == "MedOn"].set_index(["subject", "side"])
    ii = off.index.intersection(on.index)
    DM = (on.loc[ii, STAT_NAMES] - off.loc[ii, STAT_NAMES]).reset_index()
    for s in STAT_NAMES:
        w = D.groupby("subject")[s].mean().dropna(); m = DM.groupby("subject")[s].mean().dropna()
        sd = DM[s].std()
        rows.append(dict(stat=s, within_median=D[s].median(), within_p=stats.wilcoxon(w).pvalue if len(w) > 5 and (w != 0).any() else np.nan,
                         offon_median=DM[s].median(), offon_p=stats.wilcoxon(m).pvalue if len(m) > 5 and (m != 0).any() else np.nan,
                         within_std_units=D[s].median() / sd if sd > 0 else np.nan, offon_std_units=DM[s].median() / sd if sd > 0 else np.nan,
                         ratio=D[s].median() / DM[s].median() if DM[s].median() != 0 else np.nan))
    T = pd.DataFrame(rows); T.to_csv(R15c / "feature_drift.csv", index=False)
    print("Within-session change (A→B) vs OFF→ON change, per statistic (std units = median change / s.d. of the OFF→ON changes):")
    print(T.round(3).to_string(index=False))
    sig = T[T.within_p < 0.05]
    print(f"\nstatistics that change within a session (patient-level p < 0.05, uncorrected): {', '.join(sig.stat) if len(sig) else 'none'}")
    SUMMARY["R15c_features"] = T


run(R15c_features)

# %% [markdown]
# ## 4. OFF→ON beyond within-session change, hemisphere by hemisphere

# %%
def R15c_contrast():
    subj = [k[0] for k in KEYS36]
    mv_d = np.array([flat_likelihood(d[:, KG], WG) for d in DATA_DF])
    pp = {}
    for p, d in zip(PP_KEEP, PP_DF):
        pp.setdefault((p["subject"], p["side"]), []).append(flat_likelihood(d[:, KG], WG))
    idx = [i for i, k in enumerate(KEYS36) if k in pp]
    m_p = np.array([np.mean([v[0] for v in pp[KEYS36[i]]]) for i in idx])
    v_p = np.array([np.mean([v[1] for v in pp[KEYS36[i]]]) / len(pp[KEYS36[i]]) for i in idx])
    md, vd = mv_d[idx, 0] - m_p, mv_d[idx, 1] + v_p
    sj = np.array(subj)[idx]
    h, _ = hierarchical_normal(md, vd, sj, WG)
    pat = pd.DataFrame(dict(subject=sj, diff=md)).groupby("subject")["diff"].mean()
    p_w = stats.wilcoxon(pat).pvalue
    res = dict(hemispheres=len(idx), patients=len(pat), contrast=np.exp(h["mu_med"]), lo90=np.exp(h["mu_lo"]), hi90=np.exp(h["mu_hi"]),
               P_decrease=h["P_mu_neg"], patients_with_larger_decrease_offon=f"{(pat < 0).sum()}/{len(pat)}", wilcoxon_p=p_w)
    pd.DataFrame([res]).to_csv(R15c / "offon_vs_within.csv", index=False)
    print("OFF→ON w_GS likelihood minus the same hemisphere's within-session likelihood (hierarchical, log ratio as ×):")
    for k, v in res.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    SUMMARY["R15c_contrast"] = res
    globals().update(CON_IDX=idx, CON_MP=m_p, CON_VP=v_p, CON_SUBJ=sj)


run(R15c_contrast)

# %% [markdown]
# ## 5. Effect size against the empirical null (patient bootstrap)
#
# The R13 calibration gives E[μ̂] = a + b·μ under the simulated nuisance. Replacing the intercept a by the empirical
# within-session estimate μ̂₀ (pseudo-pairs, same hemispheres) gives μ = (μ̂_data − μ̂₀)/b. Patients are resampled
# with replacement and both estimates recomputed. This assumes that between-session nuisance is no larger than
# within-session nuisance (not testable here; pseudo-pairs are ≈ 2 min apart, OFF and ON ≈ 1.4 h).

# %%
def R15c_empirical_correction():
    C = pd.read_csv(R13 / "C_cohorts_all.csv"); C = C[(C.dist == "normal") & (C.tau_true == 0.09)]
    mus = np.sort(C.true_mu.unique()); m = np.array([C[C.true_mu == u].hier_est.mean() for u in mus])
    b, a = np.polyfit(mus, m, 1)
    idx = CON_IDX; sj = CON_SUBJ
    mv_d = np.array([flat_likelihood(DATA_DF[i][:, KG], WG) for i in idx])
    pp_all = [(p["subject"], flat_likelihood(d[:, KG], WG)) for p, d in zip(PP_KEEP, PP_DF)]

    def est(subs):
        """Hierarchical estimates of the data and of the pseudo-pairs on a (re)sampled set of patients;
        a patient drawn k times enters as k separate patients."""
        lab_d, lab_p = [], []
        for s, k in pd.Series(subs).value_counts().items():
            for c in range(k):
                lab_d += [(f"{s}#{c}", mv_d[j]) for j, t in enumerate(sj) if t == s]
                lab_p += [(f"{s}#{c}", v) for t, v in pp_all if t == s]
        hd, _ = hierarchical_normal(np.array([v[0] for _, v in lab_d]), np.array([v[1] for _, v in lab_d]), np.array([l for l, _ in lab_d]), WG)
        hp, _ = hierarchical_normal(np.array([v[0] for _, v in lab_p]), np.array([v[1] for _, v in lab_p]), np.array([l for l, _ in lab_p]), WG)
        return hd["mu_med"], hp["mu_med"]

    pats = list(pd.unique(np.asarray(sj, dtype=object)))
    e_d, e_0 = est(pats)
    point = (e_d - e_0) / b; point_sim = (e_d - a) / b
    rng = np.random.default_rng(SEED_C); bs = []
    nb = max(20, N_BOOT // 10) if QUICK else N_BOOT
    t0 = time.time()
    for i in range(nb):
        s_ = list(rng.choice(pats, len(pats), replace=True))
        d_, z_ = est(s_); bs.append((d_ - z_) / b)
    bs = np.array(bs); lo, hi = np.percentile(bs, [5, 95])
    res = dict(calib_a=a, calib_b=b, data_hier=np.exp(e_d), empirical_null=np.exp(e_0), simulated_null_intercept=np.exp(a),
               corrected_simulated_null=np.exp(point_sim), corrected_empirical_null=np.exp(point), boot90_lo=np.exp(lo), boot90_hi=np.exp(hi),
               boot_P_no_decrease=(bs >= 0).mean(), n_boot=nb)
    pd.DataFrame([res]).to_csv(R15c / "empirical_null_correction.csv", index=False)
    print(f"({nb} bootstraps, {time.time() - t0:.0f} s)")
    for k, v in res.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    SUMMARY["R15c_correction"] = res


run(R15c_empirical_correction)

# %% [markdown]
# ## 6. Figure

# %%
def R15c_figure():
    if "R15c_reverse" not in SUMMARY:
        return
    R = SUMMARY["R15c_reverse"]
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 3.0), gridspec_kw=dict(width_ratios=[1, 1.2]))
    y = np.arange(len(R))
    for off, (col, c, lab) in enumerate((("forward", "#2a78d6", "forward (A→B; OFF→ON)"), ("reverse", "#eb6834", "reversed (B→A; ON→OFF)"))):
        axs[0].errorbar(R[col], y + (off - .5) * .25, xerr=np.clip(np.vstack([R[col] - R[f"{col}_lo"], R[f"{col}_hi"] - R[col]]), 0, None),
                        fmt="o", ms=4, color=c, lw=.9, label=lab)
    axs[0].axvline(1, color="k", lw=.5); axs[0].set_yticks(y, R.cohort, fontsize=7); axs[0].invert_yaxis()
    axs[0].set_xlabel(r"hierarchical $w_{GS}$ change (×, 90%)"); axs[0].legend(frameon=False, fontsize=6)
    axs[0].set_title("a  reverse test", fontsize=8, loc="left")
    if "R15c_features" in SUMMARY:
        T = SUMMARY["R15c_features"].dropna(subset=["within_std_units", "offon_std_units"])
        axs[1].scatter(T.offon_std_units, T.within_std_units, s=12, color="#3d4b5c")
        for r in T.itertuples():
            if abs(r.within_std_units) > .15 or abs(r.offon_std_units) > .4:
                axs[1].annotate(r.stat, (r.offon_std_units, r.within_std_units), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        lim = max(1.0, np.nanmax(np.abs(T[["within_std_units", "offon_std_units"]].values)) * 1.1)
        axs[1].plot([-lim, lim], [-lim, lim], "k--", lw=.5); axs[1].axhline(0, color="k", lw=.4); axs[1].axvline(0, color="k", lw=.4)
        axs[1].set_xlabel("OFF→ON change (s.d. units)"); axs[1].set_ylabel("within-session change (s.d. units)")
        axs[1].set_title("b  statistics: within session vs OFF→ON", fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(REVF / "R15c_reverse_and_drift.png", dpi=300); plt.show()


run(R15c_figure)

# %%
for k, v in SUMMARY.items():
    if k.startswith("R15c"):
        print(f"== {k}\n{v if not isinstance(v, pd.DataFrame) else v.round(3).to_string(index=False)}")
