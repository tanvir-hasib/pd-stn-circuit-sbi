# %% [markdown]
# # R16. Calibration under an empirical nuisance model
#
# R15/R15c: real within-session changes (two windows ≈ 2 min apart, no medication) make the frozen joint network
# report a w_GS decrease (×0.85–0.87, the same in both orders), far beyond the simulated session nuisance (×0.93–0.96).
# The calibrations of R13/R14/R15A used simulated nuisance only, so they missed this real-data bias.
#
# Here the simulated OFF→ON pairs get **empirical nuisance**: to each simulated pair's ON statistics we add the
# change between the two windows of a randomly drawn real pseudo-pair (52 available, random sign, because the
# reverse test showed this change has no consistent direction). Pairs are simulated once without simulated session
# nuisance and saved; three nuisance levels are then applied to the same simulations:
#
# * `none`: no nuisance (reference),
# * `emp×1`: empirical within-session nuisance (primary),
# * `emp×1.5`: 1.5 × the empirical changes (sensitivity: between-session nuisance larger than within-session).
#
# Designs (36 hemispheres, 19 patients, OFF from the patients' posteriors, as in R13/R14):
#
# | design | true change | cohorts |
# |---|---|---|
# | nuisance only | none | 24 |
# | w_GS ×1.0, ×0.9, ×0.8, ×0.7 | w_GS (patient s.d. 0.09, hemisphere s.d. 0.05) | 12 each |
# | noise only, moderate / strong | Δlog₁₀σ = −U(0.02, 0.20) / −U(0.15, 0.25) | 12 / 16 |
# | slow input only | σ_slow × U(0.5, 0.8) | 16 |
#
# Analyses: (1) validation: nuisance-only cohorts under `emp×1` should reproduce the pseudo-pair estimate (×0.85);
# (2) calibration line and Neyman 90% interval for the data under each nuisance level; (3) do noise-only or
# slow-input cohorts reach the data's estimate?; (4) typicality of the data's cohort signature (w_GS, noise and slow-input
# estimates) under each scenario.
#
# Needs `R15/B_segment_stats.csv`. Runtime ≈ pipeline load + 2–2.5 h. Each design is saved and resumed if re-run.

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

NUIS_LEVELS = {"none": 0.0, "emp×1": 1.0, "emp×1.5": 1.5}
PRIMARY = "emp×1"
TAU_TRUE, SIGMA_TRUE = 0.09, 0.05
N_DRAW = 2000
SEED7 = 20261209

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
R15 = REV / "R15"; R16 = REV / "R16"; R16.mkdir(exist_ok=True)
wilson = lambda k, n: proportion_confint(k, n, alpha=0.05, method="wilson")

# empirical within-session changes (window B − window A) of the 52 real pseudo-pairs
_B = pd.read_csv(R15 / "B_segment_stats.csv"); _B = _B[_B.tB.notna()]
_A = M_DS.set_index(["subject", "side", "med"])
DELTA = np.array([np.array([getattr(r, s) for s in STAT_NAMES], float) - _A.loc[(r.subject, r.side, r.med), STAT_NAMES].values.astype(float)
                  for r in _B.itertuples() if (r.subject, r.side, r.med) in _A.index])
DELTA = DELTA[np.isfinite(DELTA).all(1)]
print(f"{len(DELTA)} empirical within-session change vectors")


def draws(F, seed, n=N_DRAW):
    out = []
    for i, x in enumerate(F):
        torch.manual_seed(int(seed) + i)
        out.append(joint_samples(JPOST, x, n)[:, G0:])
    return out


def cohort_signature(D, subj):
    """Hierarchical w_GS estimate and cohort-mean posterior changes of noise and slow input."""
    mv = np.array([flat_likelihood(d[:, KG], WG) for d in D])
    h, _ = hierarchical_normal(mv[:, 0], mv[:, 1], np.asarray(subj), WG)
    return dict(hier_est=h["mu_med"], hier_P=h["P_mu_neg"], post_dnoise=np.mean([d[:, KN].mean() for d in D]),
                post_dslow=np.mean([d[:, KS].mean() for d in D]))


# the data (seeded draws, as in R15c)
off = M_DS[M_DS.med == "MedOff"].set_index(["subject", "side"]); on = M_DS[M_DS.med == "MedOn"].set_index(["subject", "side"])
F_DAT = pair_features(off.loc[KEYS36, STAT_NAMES].values.astype(float), on.loc[KEYS36, STAT_NAMES].values.astype(float))
SIG_DAT = cohort_signature(draws(F_DAT, SEED7, 4000), SUBJ36); EST = SIG_DAT["hier_est"]
print(f"data (36 hemispheres, seeded): hierarchical ×{np.exp(EST):.3f}, posterior Δlog10σ {SIG_DAT['post_dnoise']:+.3f}, "
      f"Δlog σ_slow {SIG_DAT['post_dslow']:+.3f}")

# %% [markdown]
# ## 2. Simulate the designs (no simulated session nuisance; statistics saved)

# %%
DESIGNS = [("nuisance only", "null", None, 24)] + \
          [(f"w_GS ×{f:.1f}", "wgs", f, 12) for f in (1.0, 0.9, 0.8, 0.7)] + \
          [("noise only (moderate)", "noise", (0.02, 0.20), 12), ("noise only (strong)", "noise", (0.15, 0.25), 16),
           ("slow input only", "slow", (0.5, 0.8), 16)]


def off_ds(rng, k):
    s_ = FS_DS[k]
    return np.clip(s_[rng.integers(0, len(s_), 1), :nP], PRIOR_LO, PRIOR_HI)


def R16_simulate():
    for di, (lab, kind, par, n_c) in enumerate(DESIGNS):
        f = R16 / f"sim_{di}.npz"
        if f.exists():
            print(f"[{lab}] loaded"); continue
        n_c = max(2, n_c // 4) if QUICK else n_c
        rng = np.random.default_rng(SEED7 + 100 * di); subs = pd.unique(SUBJ36)
        TO, TN, meta = [], [], []
        for c in range(n_c):
            u = dict(zip(subs, TAU_TRUE * rng.standard_normal(len(subs))))
            for h, k in enumerate(KEYS36):
                th = off_ds(rng, k); Dm = np.zeros((1, nM)); d = 0.0
                if kind == "wgs":
                    d = float(np.clip(np.log(par) + u[k[0]] + SIGMA_TRUE * rng.standard_normal(), -0.95 * WG, 0.95 * WG)); Dm[0, KG] = d
                elif kind == "noise":
                    Dm[0, KN] = -rng.uniform(*par)
                elif kind == "slow":
                    Dm[0, KS] = np.log(rng.uniform(*par))
                TO.append(th); TN.append(apply_full(th, Dm, np.zeros_like(nuis_delta(th, th)))); meta.append((c, h, d))
        TO, TN = np.concatenate(TO), np.concatenate(TN)
        print(f"[{lab}] simulating {n_c} cohorts ({len(TO)} pairs)"); t0 = time.time()
        S = simulate_stats(np.concatenate([TO, TN]), SEED7 + 100 * di + 7)
        np.savez(f, S_off=S[:len(TO)], S_on=S[len(TO):], meta=np.array(meta))
        print(f"   {time.time() - t0:.0f} s")


run(R16_simulate)

# %% [markdown]
# ## 3. Apply the nuisance levels and analyse every cohort

# %%
def R16_cohorts():
    f_all = R16 / "cohorts_all.csv"
    done = pd.read_csv(f_all) if f_all.exists() else pd.DataFrame()
    rows = [done] if len(done) else []
    for di, (lab, kind, par, _) in enumerate(DESIGNS):
        z = np.load(R16 / f"sim_{di}.npz"); S_off, S_on, meta = z["S_off"], z["S_on"], z["meta"]
        for lv, scale in NUIS_LEVELS.items():
            if len(done) and ((done.design == lab) & (done.nuisance == lv)).any():
                continue
            rng = np.random.default_rng(SEED7 + 1000 * di + int(10 * scale))
            dlt = DELTA[rng.integers(0, len(DELTA), len(S_on))] * rng.choice([-1.0, 1.0], (len(S_on), 1)) * scale
            F = pair_features(S_off, S_on + dlt); ok = np.isfinite(F).all(1)
            D = {i: d for i, d in zip(np.where(ok)[0], draws(F[ok], SEED7 + 50_000 + 1000 * di))}
            for c in np.unique(meta[:, 0]).astype(int):
                idx = [i for i in np.where(meta[:, 0] == c)[0] if i in D]
                if len(idx) < 3:
                    continue
                sig = cohort_signature([D[i] for i in idx], SUBJ36[meta[idx, 1].astype(int)])
                rows.append(pd.DataFrame([dict(design=lab, kind=kind, factor=par if kind == "wgs" else np.nan, nuisance=lv, cohort=c,
                                               true_mu=np.log(par) if kind == "wgs" else 0.0, true_sample_mean=meta[idx, 2].mean(), **sig)]))
            print(f"[{lab} | {lv}] done")
            pd.concat(rows, ignore_index=True).to_csv(f_all, index=False)


run(R16_cohorts)

# %% [markdown]
# ## 4. Validation, calibration, and the alternative scenarios

# %%
def belt(T, est):
    """Linear calibration E[μ̂] = a + bμ with linearly varying s.d.; Neyman 90% interval for the observed estimate."""
    mus = np.sort(T.true_mu.unique()); m = np.array([T[T.true_mu == u].hier_est.mean() for u in mus])
    s = np.array([T[T.true_mu == u].hier_est.std(ddof=1) for u in mus])
    b, a = np.polyfit(mus, m, 1); s1, s0 = np.polyfit(mus, s, 1)
    grid = np.linspace(np.log(0.4), np.log(1.2), 1601)
    inside = np.abs(est - (a + b * grid)) <= 1.645 * np.maximum(s0 + s1 * grid, 1e-3)
    lo, hi = (np.exp(grid[inside].min()), np.exp(grid[inside].max())) if inside.any() else (np.nan, np.nan)
    return dict(a=a, b=b, corrected=np.exp((est - a) / b), lo90=lo, hi90=hi)


def R16_results():
    T = pd.read_csv(R16 / "cohorts_all.csv")
    print("(1) validation: nuisance-only cohorts (no true change) vs the real pseudo-pairs (×0.854, R15)")
    for lv in NUIS_LEVELS:
        g = T[(T.design == "nuisance only") & (T.nuisance == lv)]
        print(f"   {lv:8s}: hierarchical ×{np.exp(g.hier_est.mean()):.3f} [5–95%: {np.exp(g.hier_est.quantile(.05)):.3f}, "
              f"{np.exp(g.hier_est.quantile(.95)):.3f}]; cohorts at or below the data: {(g.hier_est <= EST).sum()}/{len(g)}")

    print(f"\n(2) calibration of the hierarchical estimate (true w_GS ×1.0–0.7) and the data's corrected change (data ×{np.exp(EST):.3f})")
    cal = []
    for lv in NUIS_LEVELS:
        r = belt(T[(T.kind == "wgs") & (T.nuisance == lv)], EST); r["nuisance"] = lv; cal.append(r)
    CAL = pd.DataFrame(cal)[["nuisance", "a", "b", "corrected", "lo90", "hi90"]]; print(CAL.round(3).to_string(index=False))
    CAL.to_csv(R16 / "calibration.csv", index=False)
    null = T[(T.design == "nuisance only")]
    print("   calibrated test against nuisance only: p = (1 + cohorts at or below the data)/(1 + n): " + "; ".join(
        f"{lv} p = {(1 + (null[null.nuisance == lv].hier_est <= EST).sum()) / (1 + (null.nuisance == lv).sum()):.3f}" for lv in NUIS_LEVELS))

    print("\n(3) do alternative scenarios (no w_GS change) reach the data's estimate?")
    alt = []
    for lab in ("noise only (moderate)", "noise only (strong)", "slow input only", "nuisance only"):
        for lv in NUIS_LEVELS:
            g = T[(T.design == lab) & (T.nuisance == lv)]
            if not len(g):
                continue
            k = int((g.hier_est <= EST).sum()); lo, hi = wilson(k, len(g))
            alt.append(dict(scenario=lab, nuisance=lv, n=len(g), hier_mean=np.exp(g.hier_est.mean()), hier_min=np.exp(g.hier_est.min()),
                            le_data=f"{k}/{len(g)}", wilson95=(round(lo, 2), round(hi, 2)),
                            z_data=(EST - g.hier_est.mean()) / g.hier_est.std(ddof=1)))
    ALT = pd.DataFrame(alt); print(ALT.round(3).to_string(index=False)); ALT.to_csv(R16 / "alternatives.csv", index=False)

    print("\n(4) typicality of the data's cohort signature (hierarchical w_GS, posterior Δnoise, posterior Δslow) under each scenario")
    sig_cols = ["hier_est", "post_dnoise", "post_dslow"]; x = np.array([SIG_DAT[c] for c in sig_cols])
    typ = []
    scen = {"w_GS ×0.8": T.design == "w_GS ×0.8", "w_GS ×0.7": T.design == "w_GS ×0.7", "w_GS ×0.9": T.design == "w_GS ×0.9",
            "noise only (strong)": T.design == "noise only (strong)", "noise only (moderate)": T.design == "noise only (moderate)",
            "slow input only": T.design == "slow input only", "nuisance only": T.design == "nuisance only"}
    for lv in NUIS_LEVELS:
        for nm, m in scen.items():
            g = T[m & (T.nuisance == lv)][sig_cols].values
            if len(g) < 6:
                continue
            lw = LedoitWolf().fit(g); d2 = (x - lw.location_) @ np.linalg.pinv(lw.covariance_) @ (x - lw.location_)
            typ.append(dict(nuisance=lv, scenario=nm, n=len(g), mahal2=d2, typicality=stats.chi2.sf(d2, 3),
                            loglik=-0.5 * d2 - 0.5 * np.linalg.slogdet(lw.covariance_)[1]))
    TY = pd.DataFrame(typ)
    TY["rel_lik_within_level"] = TY.groupby("nuisance").loglik.transform(lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum())
    print(TY.round(3).to_string(index=False)); TY.to_csv(R16 / "typicality.csv", index=False)
    print("   (rel_lik_within_level: Gaussian likelihood of the data's signature under each scenario, normalised over scenarios;\n"
          "    w_GS ×0.7–0.9 are three variants of one hypothesis, so compare their best with the alternatives)")
    SUMMARY.update(R16_cal=CAL, R16_alt=ALT, R16_typ=TY)


run(R16_results)

# %% [markdown]
# ## 5. Figure

# %%
def R16_figure():
    T = pd.read_csv(R16 / "cohorts_all.csv")
    fig, axs = plt.subplots(1, len(NUIS_LEVELS), figsize=(7.48, 2.9), sharey=True)
    for ax, lv in zip(axs, NUIS_LEVELS):
        g = T[T.nuisance == lv]
        w = g[g.kind == "wgs"]
        for f_, gg in w.groupby("factor"):
            ax.errorbar(f_, np.exp(gg.hier_est.mean()), yerr=[[np.exp(gg.hier_est.mean()) - np.exp(gg.hier_est.quantile(.05))],
                                                               [np.exp(gg.hier_est.quantile(.95)) - np.exp(gg.hier_est.mean())]],
                        fmt="o", ms=4, color="#2a78d6", lw=.9)
        for lab, c, xx in (("nuisance only", "#888888", 1.03), ("noise only (strong)", "#3d4b5c", 1.06), ("slow input only", "#1baf7a", 1.09)):
            gg = g[g.design == lab]
            if len(gg):
                ax.plot(np.full(len(gg), xx) + np.random.default_rng(0).uniform(-.006, .006, len(gg)), np.exp(gg.hier_est), "o", ms=2,
                        color=c, alpha=.7, label=lab if lv == "none" else None)
        ax.axhline(np.exp(EST), color="#c0392b", ls=":", lw=1, label="data" if lv == "none" else None)
        ax.plot([.65, 1.1], [.65, 1.1], "k--", lw=.5)
        ax.set_xlabel("true population change (×)"); ax.set_title(f"nuisance: {lv}", fontsize=8)
    axs[0].set_ylabel(r"hierarchical $w_{GS}$ estimate (×)"); axs[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(); fig.savefig(REVF / "R16_empirical_nuisance_calibration.png", dpi=300); plt.show()


run(R16_figure)

# %%
for k, v in SUMMARY.items():
    if k.startswith("R16"):
        print(f"== {k}\n{v.round(3).to_string(index=False) if isinstance(v, pd.DataFrame) else v}")
