# %% [markdown]
# # R16b. Bias-free comparison by order reversal
#
# R15c: on real recordings the frozen joint network reports a w_GS decrease of about ×0.87 whatever the order of
# the two windows (pseudo-pairs: forward ×0.854, reversed ×0.890; order-dependent part ×0.98, i.e. no drift). R16:
# simulations cannot reproduce this bias (it arises from the misfit of real recordings, not from the size of real
# changes), so calibrations based only on simulations miss it.
#
# A bias that does not depend on the order cancels in the **order-dependent component**
# ½·(estimate for OFF→ON − estimate for ON→OFF). For the data this is ×0.86. Here the same component is computed
# for every simulated cohort of R16 (statistics in `R16/sim_*.npz`; no new simulations), giving
#
# 1. a calibration line for the order-dependent hierarchical w_GS estimate (true w_GS ×1.0–0.7) and the data's
#    bias-free change with a Neyman 90% interval;
# 2. whether noise-only or slow-input cohorts (no w_GS change) reach the data's order-dependent estimate;
# 3. the typicality of the data's order-dependent signature (w_GS, noise and slow-input components) under each scenario.
#
# Assumption: the bias of real recordings is the same in both orders (measured within sessions: order-dependent part
# ×0.98). Not testable: drift over the ≈ 1.4 h between OFF and ON.
#
# Needs `R15/B_segment_stats.csv` and `R16/sim_*.npz`. Runtime ≈ pipeline load + 1.5 h (posterior draws only).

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

LEVELS = {"emp×1": 1.0}       # add "none": 0.0 for a reference without injected nuisance (+ ≈ 1.5 h)
N_DRAW = 2000
SEED7 = 20261209              # as in R16 (same injected nuisance, same posterior seeds for the forward pairs)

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
from sklearn.covariance import LedoitWolf
from statsmodels.stats.proportion import proportion_confint

KEYS36 = [k for k in FS_DS if k in JS_DS]
SUBJ36 = np.array([k[0] for k in KEYS36], dtype=object)
KG, KN, KS = JP.index("w_GS"), JP.index("log10_sig"), JP.index("sig_slow"); G0 = len(JP); WG = J_W[KG]
R15 = REV / "R15"; R16 = REV / "R16"; R16b = REV / "R16b"; R16b.mkdir(exist_ok=True)
wilson = lambda k, n: proportion_confint(k, n, alpha=0.05, method="wilson")
SIG = ["hier_est", "post_dnoise", "post_dslow"]

DESIGNS = [("nuisance only", "null", None, 24)] + \
          [(f"w_GS ×{f:.1f}", "wgs", f, 12) for f in (1.0, 0.9, 0.8, 0.7)] + \
          [("noise only (moderate)", "noise", (0.02, 0.20), 12), ("noise only (strong)", "noise", (0.15, 0.25), 16),
           ("slow input only", "slow", (0.5, 0.8), 16)]          # as in R16

_B = pd.read_csv(R15 / "B_segment_stats.csv"); _B = _B[_B.tB.notna()]
_A = M_DS.set_index(["subject", "side", "med"])
DELTA = np.array([np.array([getattr(r, s) for s in STAT_NAMES], float) - _A.loc[(r.subject, r.side, r.med), STAT_NAMES].values.astype(float)
                  for r in _B.itertuples() if (r.subject, r.side, r.med) in _A.index])
DELTA = DELTA[np.isfinite(DELTA).all(1)]


def draws(F, seed, n=N_DRAW):
    out = []
    for i, x in enumerate(F):
        torch.manual_seed(int(seed) + i)
        out.append(joint_samples(JPOST, x, n)[:, G0:])
    return out


def signature(D, subj):
    mv = np.array([flat_likelihood(d[:, KG], WG) for d in D])
    h, _ = hierarchical_normal(mv[:, 0], mv[:, 1], np.asarray(subj), WG)
    return dict(hier_est=h["mu_med"], post_dnoise=np.mean([d[:, KN].mean() for d in D]), post_dslow=np.mean([d[:, KS].mean() for d in D]))


def split(fw, rv):
    """order-dependent ½(fw − rv) and order-independent ½(fw + rv) parts of each signature component."""
    return {**{f"od_{c}": (fw[c] - rv[c]) / 2 for c in SIG}, **{f"oi_{c}": (fw[c] + rv[c]) / 2 for c in SIG},
            **{f"fw_{c}": fw[c] for c in SIG}, **{f"rv_{c}": rv[c] for c in SIG}}


# the data: OFF→ON and ON→OFF (seeded)
off = M_DS[M_DS.med == "MedOff"].set_index(["subject", "side"]); on = M_DS[M_DS.med == "MedOn"].set_index(["subject", "side"])
Xo = off.loc[KEYS36, STAT_NAMES].values.astype(float); Xn = on.loc[KEYS36, STAT_NAMES].values.astype(float)
DAT = split(signature(draws(pair_features(Xo, Xn), SEED7, 4000), SUBJ36), signature(draws(pair_features(Xn, Xo), SEED7 + 30_000, 4000), SUBJ36))
print(f"data: forward ×{np.exp(DAT['fw_hier_est']):.3f}, reversed ×{np.exp(DAT['rv_hier_est']):.3f} → order-dependent "
      f"×{np.exp(DAT['od_hier_est']):.3f}, order-independent ×{np.exp(DAT['oi_hier_est']):.3f}; order-dependent Δlog10σ "
      f"{DAT['od_post_dnoise']:+.3f}, Δlog σ_slow {DAT['od_post_dslow']:+.3f}")

# the pseudo-pairs again (seeded), for reference
PPd = [(r.subject, _A.loc[(r.subject, r.side, r.med), STAT_NAMES].values.astype(float), np.array([getattr(r, s) for s in STAT_NAMES], float))
       for r in _B.itertuples() if (r.subject, r.side, r.med) in _A.index]
PPd = [p for p in PPd if np.isfinite(p[1]).all() and np.isfinite(p[2]).all()]
PSE = split(signature(draws(pair_features(np.array([p[1] for p in PPd]), np.array([p[2] for p in PPd])), SEED7 + 60_000, 4000), [p[0] for p in PPd]),
            signature(draws(pair_features(np.array([p[2] for p in PPd]), np.array([p[1] for p in PPd])), SEED7 + 70_000, 4000), [p[0] for p in PPd]))
print(f"pseudo-pairs ({len(PPd)}): order-dependent ×{np.exp(PSE['od_hier_est']):.3f}, order-independent ×{np.exp(PSE['oi_hier_est']):.3f}")
SUMMARY["R16b_data"] = DAT; SUMMARY["R16b_pseudo"] = PSE

# %% [markdown]
# ## 2. Forward and reversed analysis of every simulated cohort

# %%
def R16b_cohorts():
    f_all = R16b / "cohorts_all.csv"
    done = pd.read_csv(f_all) if f_all.exists() else pd.DataFrame()
    rows = [done] if len(done) else []
    for di, (lab, kind, par, _) in enumerate(DESIGNS):
        z = np.load(R16 / f"sim_{di}.npz"); S_off, S_on, meta = z["S_off"], z["S_on"], z["meta"]
        for lv, scale in LEVELS.items():
            if len(done) and ((done.design == lab) & (done.nuisance == lv)).any():
                print(f"[{lab} | {lv}] loaded"); continue
            t0 = time.time()
            rng = np.random.default_rng(SEED7 + 1000 * di + int(10 * scale))       # the same injected nuisance as R16
            dlt = DELTA[rng.integers(0, len(DELTA), len(S_on))] * rng.choice([-1.0, 1.0], (len(S_on), 1)) * scale
            S_on2 = S_on + dlt
            Ff, Fr = pair_features(S_off, S_on2), pair_features(S_on2, S_off)
            ok = np.isfinite(Ff).all(1) & np.isfinite(Fr).all(1); ii = np.where(ok)[0]
            Df = dict(zip(ii, draws(Ff[ok], SEED7 + 50_000 + 1000 * di)))
            Dr = dict(zip(ii, draws(Fr[ok], SEED7 + 80_000 + 1000 * di)))
            for c in np.unique(meta[:, 0]).astype(int):
                idx = [i for i in np.where(meta[:, 0] == c)[0] if i in Df]
                if len(idx) < 3:
                    continue
                sj = SUBJ36[meta[idx, 1].astype(int)]
                s = split(signature([Df[i] for i in idx], sj), signature([Dr[i] for i in idx], sj))
                rows.append(pd.DataFrame([dict(design=lab, kind=kind, nuisance=lv, cohort=c,
                                               true_mu=np.log(par) if kind == "wgs" else 0.0, **s)]))
            pd.concat(rows, ignore_index=True).to_csv(f_all, index=False)
            print(f"[{lab} | {lv}] {time.time() - t0:.0f} s")


run(R16b_cohorts)

# %% [markdown]
# ## 3. Calibration, alternatives and signature typicality on the order-dependent component

# %%
def belt(T, est, col):
    mus = np.sort(T.true_mu.unique()); m = np.array([T[T.true_mu == u][col].mean() for u in mus])
    s = np.array([T[T.true_mu == u][col].std(ddof=1) for u in mus])
    b, a = np.polyfit(mus, m, 1); s1, s0 = np.polyfit(mus, s, 1)
    grid = np.linspace(np.log(0.4), np.log(1.2), 1601)
    inside = np.abs(est - (a + b * grid)) <= 1.645 * np.maximum(s0 + s1 * grid, 1e-3)
    lo, hi = (np.exp(grid[inside].min()), np.exp(grid[inside].max())) if inside.any() else (np.nan, np.nan)
    return dict(a=a, b=b, corrected=np.exp((est - a) / b), lo90=lo, hi90=hi, P_inside_at_1=bool(np.abs(est - a) <= 1.645 * max(s0, 1e-3)))


def R16b_results():
    T = pd.read_csv(R16b / "cohorts_all.csv")
    print("order-independent part of the simulated cohorts (the real recordings give ×0.87):")
    for lab, g in T.groupby("design", sort=False):
        print(f"   {lab:22s} ×{np.exp(g.oi_hier_est.mean()):.3f}")

    print(f"\n(1) calibration of the order-dependent hierarchical w_GS estimate; data ×{np.exp(DAT['od_hier_est']):.3f}")
    cal = []
    for lv in LEVELS:
        for col, est in (("od_hier_est", DAT["od_hier_est"]), ("fw_hier_est", DAT["fw_hier_est"])):
            r = belt(T[(T.kind == "wgs") & (T.nuisance == lv)], est, col); r.update(nuisance=lv, estimator=col); cal.append(r)
    CAL = pd.DataFrame(cal)[["nuisance", "estimator", "a", "b", "corrected", "lo90", "hi90", "P_inside_at_1"]]
    print(CAL.round(3).to_string(index=False)); CAL.to_csv(R16b / "calibration.csv", index=False)
    print("   (od = order-dependent, bias-free; fw = forward only, as in R13/R16, for comparison)")

    print("\n(2) scenarios without a w_GS change: do they reach the data's order-dependent estimate?")
    alt = []
    for lab in ("nuisance only", "noise only (moderate)", "noise only (strong)", "slow input only", "w_GS ×1.0", "w_GS ×0.9", "w_GS ×0.8", "w_GS ×0.7"):
        for lv in LEVELS:
            g = T[(T.design == lab) & (T.nuisance == lv)]
            if not len(g):
                continue
            k = int((g.od_hier_est <= DAT["od_hier_est"]).sum()); lo, hi = wilson(k, len(g))
            alt.append(dict(scenario=lab, nuisance=lv, n=len(g), od_mean=np.exp(g.od_hier_est.mean()), od_min=np.exp(g.od_hier_est.min()),
                            od_max=np.exp(g.od_hier_est.max()), le_data=f"{k}/{len(g)}", wilson95=(round(lo, 2), round(hi, 2)),
                            z_data=(DAT["od_hier_est"] - g.od_hier_est.mean()) / g.od_hier_est.std(ddof=1),
                            od_dnoise=g.od_post_dnoise.mean(), od_dslow=g.od_post_dslow.mean()))
    ALT = pd.DataFrame(alt); print(ALT.round(3).to_string(index=False)); ALT.to_csv(R16b / "alternatives.csv", index=False)
    print(f"   data: order-dependent Δlog10σ {DAT['od_post_dnoise']:+.3f}, Δlog σ_slow {DAT['od_post_dslow']:+.3f}")
    null = T[T.design == "nuisance only"]
    for lv in LEVELS:
        g = null[null.nuisance == lv]
        print(f"   calibrated test against nuisance only ({lv}): p = {(1 + (g.od_hier_est <= DAT['od_hier_est']).sum()) / (1 + len(g)):.3f} "
              f"(z = {(DAT['od_hier_est'] - g.od_hier_est.mean()) / g.od_hier_est.std(ddof=1):.2f})")

    print("\n(3) typicality of the data's order-dependent signature (w_GS, Δnoise, Δslow)")
    cols = [f"od_{c}" for c in SIG]; x = np.array([DAT[c] for c in cols]); typ = []
    for lv in LEVELS:
        for lab in ("w_GS ×0.9", "w_GS ×0.8", "w_GS ×0.7", "noise only (moderate)", "noise only (strong)", "slow input only", "nuisance only"):
            g = T[(T.design == lab) & (T.nuisance == lv)][cols].values
            if len(g) < 6:
                continue
            lw = LedoitWolf().fit(g); d2 = (x - lw.location_) @ np.linalg.pinv(lw.covariance_) @ (x - lw.location_)
            typ.append(dict(nuisance=lv, scenario=lab, n=len(g), mahal2=d2, typicality=stats.chi2.sf(d2, 3),
                            loglik=-0.5 * d2 - 0.5 * np.linalg.slogdet(lw.covariance_)[1]))
    TY = pd.DataFrame(typ)
    TY["rel_lik"] = TY.groupby("nuisance").loglik.transform(lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum())
    print(TY.round(3).to_string(index=False)); TY.to_csv(R16b / "typicality.csv", index=False)
    for lv in LEVELS:
        t = TY[TY.nuisance == lv]
        print(f"   {lv}: relative likelihood, w_GS ×0.7–0.9 together {t[t.scenario.str.startswith('w_GS')].rel_lik.sum():.3f}; "
              f"noise only {t[t.scenario.str.startswith('noise')].rel_lik.sum():.3f}; slow input {t[t.scenario == 'slow input only'].rel_lik.sum():.3f}; "
              f"nuisance {t[t.scenario == 'nuisance only'].rel_lik.sum():.3f}")
    SUMMARY.update(R16b_cal=CAL, R16b_alt=ALT, R16b_typ=TY)


run(R16b_results)

# %% [markdown]
# ## 4. Figure

# %%
def R16b_figure():
    T = pd.read_csv(R16b / "cohorts_all.csv"); lv = PRIMARY = list(LEVELS)[0]; T = T[T.nuisance == lv]
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 3.0))
    for ax, col, est, ttl in ((axs[0], "fw_hier_est", DAT["fw_hier_est"], "a  forward only (as before)"),
                              (axs[1], "od_hier_est", DAT["od_hier_est"], "b  order-dependent component (bias-free)")):
        w = T[T.kind == "wgs"]
        for f_, gg in w.groupby("true_mu"):
            m = np.exp(gg[col].mean())
            ax.errorbar(np.exp(f_), m, yerr=[[m - np.exp(gg[col].quantile(.05))], [np.exp(gg[col].quantile(.95)) - m]], fmt="o", ms=4, color="#2a78d6", lw=.9)
        for lab, c, xx in (("nuisance only", "#888888", 1.03), ("noise only (strong)", "#3d4b5c", 1.06),
                           ("noise only (moderate)", "#9aa7b8", 1.09), ("slow input only", "#1baf7a", 1.12)):
            gg = T[T.design == lab]
            ax.plot(np.full(len(gg), xx) + np.random.default_rng(1).uniform(-.006, .006, len(gg)), np.exp(gg[col]), "o", ms=2, color=c, alpha=.7,
                    label=lab if col == "od_hier_est" else None)
        ax.axhline(np.exp(est), color="#c0392b", ls=":", lw=1, label="data" if col == "od_hier_est" else None)
        ax.plot([.65, 1.13], [.65, 1.13], "k--", lw=.5); ax.set_xlabel("true population change of w_GS (×)")
        ax.set_ylabel("hierarchical estimate (×)"); ax.set_title(ttl, fontsize=8, loc="left")
    axs[1].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(); fig.savefig(REVF / "R16b_order_dependent_calibration.png", dpi=300); plt.show()


run(R16b_figure)

# %%
for k, v in SUMMARY.items():
    if k.startswith("R16b"):
        print(f"== {k}\n{v.round(3).to_string(index=False) if isinstance(v, pd.DataFrame) else v}")
