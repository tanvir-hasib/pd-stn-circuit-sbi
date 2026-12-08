# Changelog

Each model revision was triggered by a failed check in the previous full run; the analysis was frozen at v5.1. The revision analyses (v5.1-rev1) run on the frozen v5.1 networks.
Caches are keyed by a configuration hash, so revisions that change the model rebuild every simulation bank and
network.

## v5.1-rev1 — revision analyses on the frozen v5.1 networks
No change to the model, priors, statistics, networks, classifiers or pipeline lock (`pipeline_lock_v51.json`). The
analyses in `revision/` execute the v5.1 pipeline with its caches and add simulations only for calibration and
misspecification tests.
* R1–R9: patient-level and mixed-model tests; HFO notch/HPI/artefact sensitivity; PAC partial correlations;
  change-prior sparsity; misspecified fixed constants; simulation-calibrated null (R5b); predictive check under a
  less sparse prior; Oxford bipolar-only; channel selection; clinical associations.
* R10–R12b: recovery and sensitivity of the hierarchical population estimate; comparison of complete posterior
  signatures across scenarios (nuisance, noise ↓, slow input ↓, w_GS ↓, w_GS ↓ + noise ↓) under assumed and
  misspecified constants.
* R13: one set of 36 in-reach hemispheres for all joint-network results; calibration of the hierarchical estimator on
  184 simulated cohorts (bias-corrected population w_GS change ×0.76, Neyman 90 % CI 0.71–0.82); signature stability
  with 12 pairs per hemisphere.
* R14: calibration under alternative true effects (noise only, w_GS + noise, w_GG ×0.5, BG delays ×1.25): noise-only
  cohorts never reach the data's shift under the assumed constants; corrected estimates ×0.76–0.82.
* R15: noise-only cohorts under misspecified constants (0/84 reach the forward estimate); within-session pseudo-pairs
  (two windows of the same rest recording) give a forward w_GS estimate of ×0.85, below every simulated nuisance-only
  cohort; session order from the BIDS acquisition times (OFF first in 20/20, ON ≈ 1.4 h later).
* R15c: reverse test: the pseudo-pair decrease is the same in both orders (order-independent ×0.87, order-dependent
  ×0.98), i.e. a bias of the network on real recordings, not drift; the data's order-independent part matches it.
* R16: adding real within-session changes to simulated pairs does not reproduce the bias (nuisance-only ×0.94).
* R16b: the order-dependent component cancels the bias; calibrated on simulated cohorts with empirical nuisance it gives
  the **primary estimate ×0.81 (90 % CI 0.74–0.89)**; noise-only and slow-input cohorts reach this size in some cases,
  but the bias-free signature favours a w_GS decrease (relative likelihood 0.85 vs 0.09 and 0.06).
* Interpretation revised accordingly (supersedes the R13/R14 bias-corrected ×0.76, which contains the real-data bias): the v5.1 README's "≈ 14 % decrease" was the shrunk sparse-prior cohort mean;
  the population effect is reported as the calibrated ×0.76, and a contribution of reduced input noise is not excluded.
* Tools: `collect_results.py --revision`; `strip_restricted_outputs.py --scrub-paths` and `--check-only`.

## v5.1 — β-state HFO-gate ablation (frozen)
* §10.8: the §10.7 posterior draws re-simulated with the fitted HFO gate, a frozen gate (both sessions at the OFF
  β state) and no gate (κ_H = ν_H = 0), with identical circuit runs and noise.
* Result: the gate does not explain the HFO increase ON (gated vs frozen p = .09; κ_H, ν_H posteriors equal the
  prior). The HFO increase is reported as an effect dissociable from the β change. β results are unchanged by the gate.

## v5 — model revision
* **Absolute-scale observation model.** v4 z-scored the circuit field before adding the background, so a circuit
  change that weakened β was normalised away and β power above 1/f could only change through measurement terms
  (shown by the v4.7 reachability analysis). Circuit fields are now divided by fixed reference amplitudes
  (U_REF_S = 50, U_REF_E = 24, B_REF = 50; calibrated at w_GS = 3), and background, HFO and the low-frequency
  component have absolute sizes; SNR is the subject's gain of circuit vs background.
* **β-state gated HFO**: amplitude a_H·E_β^(−κ_H)·(1 + λ_H tanh z(S)), frequency f_H − ν_H ln E_β, with E_β the
  0.5-s smoothed β envelope of the STN input (new parameters κ_H, ν_H). Prior on log₁₀a_H widened to −3.5…0.5.
* All banks, pairs, joint simulations and networks rebuilt.

## v4.7 — full joint network and β reachability
* §10.7: joint posterior over all OFF parameters + 11 candidate changes + 8 session-nuisance changes, giving a
  self-consistent posterior predictive check (OFF, ON, OFF→ON, ablation of the candidate changes).
* β reachability near each hemisphere's OFF state: how often the observed β drop is reached, which changes
  produce it, and whether the accompanying changes match the data (signature test).

## v4.6 — joint OFF/ON network
* §10.6: one posterior network sees both sessions of a hemisphere, x = [S_OFF, S_ON − S_OFF], and returns θ_OFF
  and Δθ for 11 candidate parameters under a neutral, sparse, two-sided change prior. Validated on held-out pairs,
  by attribution on the hypothesis pairs, and by a posterior predictive check. STN-only version for Oxford.

## v4.5.1–v4.5.4 — Oxford loader
* MATLAB v7.3 (HDF5) and v5 reader; channel-title field chosen by channel count; only raw bipolar STN channels of
  the file's side (fallback: a label shared by OFF and ON); flat channels dropped.
* DBS/stimulation detection (sustained narrow line ≥ 15 dB in 110–270 Hz); segments only **before the first
  stimulation block**, searched within the first 300 s of every session; ERNA files excluded.

## v4.5 — factorial hypotheses and Oxford replication
* §6: β route {none, GPe→STN, slow burst input, noise} × HFO shift {no, yes} + hyperdirect, BG→cortex, cortical
  gain, β-locking (12 hypotheses); family-level RFX-BMS and family recovery. (v4.4's winner had been the only
  hypothesis combining a β reduction with an HFO shift.)
* §11: Oxford MRC BNDU STN-only replication with the model locked; DBS described (exploratory).

## v4.4
* Free-bandwidth low-frequency component (3–12 Hz) at both sites; session nuisance in every simulated OFF/ON pair;
  paired posterior test of OFF→ON parameter changes.

## v4.3
* Wider noise floors and SNR range; shared 3–7 Hz tremor component; rejection sampling of in-prior posterior
  samples; boundary diagnostic; leave-one-subject-out and multi-seed robustness of the model comparison.

## v4.2
* STN HFO generator (f_H, a_H, β-locking λ_H); slow GPe→STN gain fluctuation for β bursts (σ_slow); k_d scales BG
  delays and time constants (β 14–35 Hz); HFO statistics; gentle EMG mask; calibrated coupling statistics on the
  full rest period (circular-shift and cross-session nulls).

## v4.1
* Event alignment fix (first-sample offset); identical notches in data and simulations; robust β-envelope
  variability; free BG delay scale; cortical E–I gain; free noise floors; parallel statistics.

## v4 — circuit model on ds004998
* GPU rate model of cortex, STN, GPe and BG→cortex output with Erlang delays (stochastic Heun, 0.2 ms, CUDA graphs);
  LFP/MEG observation model; NPE; amortised model comparison; ds004998 loading and preprocessing.

## Before v4
* v1–v3 (scalp EEG, UCSD dataset): δ–β PAC absent; the β–γ medication effect disappeared after ICA (muscle),
  motivating the move to invasive STN recordings.
