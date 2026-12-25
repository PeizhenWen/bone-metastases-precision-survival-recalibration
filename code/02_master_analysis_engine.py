#!/usr/bin/env python3
"""
Master Statistical Analysis, Left-Truncated Survival Recalibration, Surgical Triage Modeling,
Decision Curve Analysis (DCA), Dynamic Conditional Survival, and Non-MSK External Validation Engine
for Article 26 (O05) — Precision-Oncology Era Recalibration of Bone Metastasis Survival & Surgical Triage.

Outputs:
  - _WORK/03_results/master_results.json (single frozen source of truth for all manuscript numbers)
  - _WORK/03_results/*.csv (clean plotting & table data files)
  - _WORK/03_results/msk_bone_analytic_cohort.csv.gz (analytic patient-level dataset for R cross-check)
"""
import json, pathlib, warnings, math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

warnings.filterwarnings("ignore")
np.random.seed(20261213)

_HERE = pathlib.Path(__file__).resolve()
_IN_REPO = (_HERE.parents[1] / "results").is_dir() and not (_HERE.parents[1] / "03_results").is_dir()
if _IN_REPO:
    ARTICLE_DIR = _HERE.parents[1]
    RAW_DIR = (ARTICLE_DIR / "raw_data") if (ARTICLE_DIR / "raw_data").is_dir() else (ARTICLE_DIR.parent / "01_raw_data")
    RES_DIR = ARTICLE_DIR / "results"
else:
    ARTICLE_DIR = _HERE.parents[2]
    RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
    RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
MSK_DIR = RAW_DIR / "primary" / "msk_chord_2024"
VAL_DIR = RAW_DIR / "validation"
RES_DIR.mkdir(parents=True, exist_ok=True)

DAYS_PER_MONTH = 30.4375
HORIZONS = [3, 6, 12, 24]


# ---------------------------------------------------------------------------
# Statistical Helpers (Exact Left-Truncated KM, C-index, IPCW Brier/AUC, DCA)
# ---------------------------------------------------------------------------

def lt_km_summary(time_m, event, entry_m=None, horizons=(3, 6, 12, 24)):
    """Exact left-truncated Kaplan-Meier summary with Greenwood 95% CIs."""
    t = np.asarray(time_m, dtype=float)
    e = np.asarray(event, dtype=int)
    en = np.zeros_like(t) if entry_m is None else np.asarray(entry_m, dtype=float)
    mask = np.isfinite(t) & np.isfinite(en) & (t > en) & (t > 0)
    t, e, en = t[mask], e[mask], en[mask]
    n = int(len(t))
    d = int(e.sum())
    if n < 5:
        return {"n": n, "deaths": d, "median_os": None, "median_ci_lo": None, "median_ci_hi": None, "horizons": {}}
    km = KaplanMeierFitter()
    km.fit(t, event_observed=e, entry=en)
    med = float(km.median_survival_time_) if np.isfinite(km.median_survival_time_) else None
    ci_med = km.confidence_interval_survival_function_
    # Median 95% CI from Greenwood survival CI bounds
    lo_col, hi_col = ci_med.columns[0], ci_med.columns[1]
    idx_lo = ci_med[ci_med[lo_col] <= 0.5].index
    idx_hi = ci_med[ci_med[hi_col] <= 0.5].index
    med_lo = float(idx_lo[0]) if len(idx_lo) > 0 else None
    med_hi = float(idx_hi[0]) if len(idx_hi) > 0 else None

    h_out = {}
    sf = km.survival_function_.iloc[:, 0]
    for h in horizons:
        s_h = float(km.predict(h))
        # Closest time <= h in CI table
        sub_ci = ci_med.loc[ci_med.index <= h]
        if len(sub_ci) > 0:
            s_lo = float(sub_ci[lo_col].iloc[-1])
            s_hi = float(sub_ci[hi_col].iloc[-1])
        else:
            s_lo, s_hi = s_h, s_h
        n_risk = int(((en <= h) & (t >= h)).sum())
        h_out[str(h)] = {
            "surv": round(s_h, 4),
            "ci_lo": round(max(0.0, s_lo), 4),
            "ci_hi": round(min(1.0, s_hi), 4),
            "n_at_risk": n_risk,
        }
    return {
        "n": n,
        "deaths": d,
        "median_os": round(med, 2) if med is not None else None,
        "median_ci_lo": round(med_lo, 2) if med_lo is not None else None,
        "median_ci_hi": round(med_hi, 2) if med_hi is not None else None,
        "horizons": h_out,
    }


def lt_concordance_index(entry, time, event, risk_score):
    """
    Exact Harrell's C-index adjusted for left truncation (delayed entry):
    A pair (i, j) is comparable iff event[i] == 1, time[i] < time[j], AND entry[j] <= time[i]
    (i.e. subject j is in the risk set at failure time time[i]). Matches R survival::concordance().
    Vectorized in O(N_events * log N) / fast numpy slicing.
    """
    en = np.asarray(entry, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=float)
    order = np.argsort(t)
    en, t, e, r = en[order], t[order], e[order], r[order]
    n = len(t)
    concordant = 0.0
    comparable = 0.0
    ev_idx = np.where(e == 1)[0]
    for i in ev_idx:
        ti = t[i]
        # Find first index strictly greater than ti
        j_start = np.searchsorted(t, ti, side="right")
        if j_start >= n:
            continue
        # Among j >= j_start (time[j] > ti), keep those with entry[j] <= ti
        valid = en[j_start:] <= ti
        if not np.any(valid):
            continue
        rj = r[j_start:][valid]
        ri = r[i]
        comparable += len(rj)
        concordant += np.sum(ri > rj) + 0.5 * np.sum(ri == rj)
    return float(concordant / comparable) if comparable > 0 else np.nan


def bootstrap_lt_cindex(entry, time, event, risk_score, n_boot=100, seed=42):
    rng = np.random.default_rng(seed)
    en = np.asarray(entry, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=float)
    pt_est = lt_concordance_index(en, t, e, r)
    n = len(t)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        c = lt_concordance_index(en[idx], t[idx], e[idx], r[idx])
        if np.isfinite(c):
            vals.append(c)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(pt_est, 4), round(float(lo), 4), round(float(hi), 4)


def ipcw_horizon_metrics(entry, time, event, surv_pred, horizon):
    """
    Compute left-truncated IPCW Time-Dependent AUC, Brier Score, IPA (Scaled Brier),
    Calibration O:E, and ICI at fixed horizon t.
    Restricted to subjects entering risk set before horizon (entry < horizon).
    Censoring survival G(u) estimated via left-truncated KM with reversed event indicator (1-event).
    """
    en = np.asarray(entry, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    sp = np.clip(np.asarray(surv_pred, dtype=float), 1e-6, 1 - 1e-6)
    mp = 1.0 - sp  # predicted mortality probability by horizon

    # Evaluate on risk-eligible subset (entered before horizon)
    elig = en < horizon
    en, t, e, sp, mp = en[elig], t[elig], e[elig], sp[elig], mp[elig]

    # Left-truncated KM for censoring distribution G(u) = P(C > u | C > entry)
    km_c = KaplanMeierFitter()
    km_c.fit(t, event_observed=(1 - e), entry=en)
    # Left-truncated KM for true overall survival S(horizon)
    km_s = KaplanMeierFitter()
    km_s.fit(t, event_observed=e, entry=en)
    s_obs_h = float(km_s.predict(horizon))
    m_obs_h = 1.0 - s_obs_h

    # Conditional IPCW weights for left-truncated subjects:
    # For a subject entering at en_i:
    #   case (died <= horizon): weight = G(en_i) / G(t_i-)
    #   control (survived > horizon): weight = G(en_i) / G(horizon)
    g_en = np.clip(np.array([float(km_c.predict(u)) for u in en]), 0.05, 1.0)
    g_h = max(float(km_c.predict(horizon)), 0.05)

    is_case = (e == 1) & (t <= horizon)
    is_ctrl = t > horizon
    w = np.zeros_like(t)
    if np.any(is_case):
        t_case = np.maximum(t[is_case] - 1e-5, en[is_case])
        g_tc = np.clip(np.array([float(km_c.predict(u)) for u in t_case]), 0.05, 1.0)
        w[is_case] = np.minimum(g_en[is_case] / g_tc, 20.0)
    if np.any(is_ctrl):
        w[is_ctrl] = np.minimum(g_en[is_ctrl] / g_h, 20.0)

    valid = is_case | is_ctrl
    y = is_case[valid].astype(float)
    wv = w[valid]
    mp_v = mp[valid]
    sp_v = sp[valid]

    # Weighted Brier & IPA
    brier = float(np.sum(wv * (y - mp_v) ** 2) / np.sum(wv))
    null_p = float(np.sum(wv * y) / np.sum(wv))
    brier_null = float(np.sum(wv * (y - null_p) ** 2) / np.sum(wv))
    ipa = float(1.0 - brier / brier_null) if brier_null > 0 else 0.0

    # Weighted Time-dependent AUC (Uno-style IPCW AUC)
    case_idx = np.where(y == 1)[0]
    ctrl_idx = np.where(y == 0)[0]
    if len(case_idx) > 0 and len(ctrl_idx) > 0:
        # Sort controls by predicted risk for O(N log N) weighted AUC
        rc = mp_v[ctrl_idx]
        wc = wv[ctrl_idx]
        ord_c = np.argsort(rc)
        rc, wc = rc[ord_c], wc[ord_c]
        cum_wc = np.cumsum(wc)
        tot_wc = cum_wc[-1]
        num = 0.0
        den = 0.0
        for idx_i in case_idx:
            ri = mp_v[idx_i]
            wi = wv[idx_i]
            lo = np.searchsorted(rc, ri, side="left")
            hi = np.searchsorted(rc, ri, side="right")
            w_less = cum_wc[lo - 1] if lo > 0 else 0.0
            w_eq = (cum_wc[hi - 1] if hi > 0 else 0.0) - w_less
            num += wi * (w_less + 0.5 * w_eq)
            den += wi * tot_wc
        td_auc = float(num / den) if den > 0 else np.nan
    else:
        td_auc = np.nan

    # Decile calibration using exact left-truncated KM per decile (for ICI & calibration plot)
    dec = pd.qcut(sp, q=10, labels=False, duplicates="drop")
    cal_points = []
    abs_diffs = []
    weights_dec = []
    for d_id in sorted(np.unique(dec)):
        dm = dec == d_id
        if dm.sum() < 15:
            continue
        km_d = KaplanMeierFitter().fit(t[dm], event_observed=e[dm], entry=en[dm])
        obs_s = float(km_d.predict(horizon))
        ci_d = km_d.confidence_interval_survival_function_
        sub_c = ci_d.loc[ci_d.index <= horizon]
        lo_s = float(sub_c.iloc[-1, 0]) if len(sub_c) > 0 else obs_s
        hi_s = float(sub_c.iloc[-1, 1]) if len(sub_c) > 0 else obs_s
        pred_s = float(np.mean(sp[dm]))
        cal_points.append({
            "decile": int(d_id) + 1,
            "n": int(dm.sum()),
            "pred_surv": round(pred_s, 4),
            "obs_surv": round(obs_s, 4),
            "obs_lo": round(max(0.0, lo_s), 4),
            "obs_hi": round(min(1.0, hi_s), 4),
        })
        abs_diffs.append(abs(obs_s - pred_s))
        weights_dec.append(int(dm.sum()))
    ici = float(np.average(abs_diffs, weights=weights_dec)) if weights_dec else np.nan
    pred_surv_mean = float(np.mean(sp))
    # O:E ratio for mortality (1-S) and survival (S)
    oe_surv = float(s_obs_h / pred_surv_mean) if pred_surv_mean > 0 else np.nan
    oe_mort = float(m_obs_h / (1.0 - pred_surv_mean)) if (1.0 - pred_surv_mean) > 0 else np.nan

    return {
        "horizon_months": int(horizon),
        "n_eligible": int(len(t)),
        "obs_surv_lt_km": round(s_obs_h, 4),
        "pred_surv_mean": round(pred_surv_mean, 4),
        "oe_surv_ratio": round(oe_surv, 4),
        "oe_mort_ratio": round(oe_mort, 4),
        "td_auc": round(td_auc, 4),
        "brier": round(brier, 4),
        "brier_null": round(brier_null, 4),
        "ipa": round(ipa, 4),
        "ici": round(ici, 4),
        "calibration_deciles": cal_points,
    }


def surgical_dca_lt(entry, time, event, surv_pred, horizon, thresholds):
    """
    Exact Left-Truncated Survival Decision Curve Analysis (Vickers et al. 2008).
    Clinical action = 'Proceed with durable surgical intervention for patients with
    predicted survival S_hat(horizon) >= p_t'.
      TP = P(S_hat >= p_t) * S_KM_LT(horizon | S_hat >= p_t)
      FP = P(S_hat >= p_t) * [1 - S_KM_LT(horizon | S_hat >= p_t)]
      NB(p_t) = TP - FP * [p_t / (1 - p_t)]
    """
    en = np.asarray(entry, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    sp = np.asarray(surv_pred, dtype=float)
    elig = en < horizon
    en, t, e, sp = en[elig], t[elig], e[elig], sp[elig]
    km_all = KaplanMeierFitter().fit(t, event_observed=e, entry=en)
    s_all = float(km_all.predict(horizon))

    rows = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        nb_all = s_all - (1.0 - s_all) * odds
        sel = sp >= pt
        prop_sel = float(np.mean(sel))
        if sel.sum() >= 15:
            km_sel = KaplanMeierFitter().fit(t[sel], event_observed=e[sel], entry=en[sel])
            s_sel = float(km_sel.predict(horizon))
            nb_mod = prop_sel * s_sel - prop_sel * (1.0 - s_sel) * odds
        else:
            s_sel = np.nan
            nb_mod = 0.0
        rows.append({
            "threshold": round(float(pt), 3),
            "prop_selected": round(prop_sel, 4),
            "obs_surv_selected": round(s_sel, 4) if np.isfinite(s_sel) else None,
            "nb_model": round(float(nb_mod), 5),
            "nb_treat_all": round(float(nb_all), 5),
            "nb_treat_none": 0.0,
        })
    return rows


def ipcw_nri_idi(entry, time, event, surv_old, surv_new, horizon, cutoff=0.50):
    """
    IPCW survival Net Reclassification Improvement (categorical at surgical survival cutoff)
    and Integrated Discrimination Improvement (IDI) for predicting survival >= horizon.
    """
    en = np.asarray(entry, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    s1 = np.asarray(surv_old, dtype=float)
    s2 = np.asarray(surv_new, dtype=float)
    elig = en < horizon
    en, t, e, s1, s2 = en[elig], t[elig], e[elig], s1[elig], s2[elig]

    km_c = KaplanMeierFitter().fit(t, event_observed=(1 - e), entry=en)
    g_en = np.clip(np.array([float(km_c.predict(u)) for u in en]), 0.05, 1.0)
    g_h = max(float(km_c.predict(horizon)), 0.05)

    is_dead = (e == 1) & (t <= horizon)
    is_alive = t > horizon
    w = np.zeros_like(t)
    if np.any(is_dead):
        t_d = np.maximum(t[is_dead] - 1e-5, en[is_dead])
        g_td = np.clip(np.array([float(km_c.predict(u)) for u in t_d]), 0.05, 1.0)
        w[is_dead] = np.minimum(g_en[is_dead] / g_td, 20.0)
    if np.any(is_alive):
        w[is_alive] = np.minimum(g_en[is_alive] / g_h, 20.0)

    # Categorical reclassification for SURVIVAL >= horizon (Up = moved from <cutoff to >=cutoff)
    up = (s1 < cutoff) & (s2 >= cutoff)
    down = (s1 >= cutoff) & (s2 < cutoff)

    w_al = w[is_alive]
    w_de = w[is_dead]
    nri_survivors = float((np.sum(w_al[up[is_alive]]) - np.sum(w_al[down[is_alive]])) / np.sum(w_al))
    nri_nonsurvivors = float((np.sum(w_de[down[is_dead]]) - np.sum(w_de[up[is_dead]])) / np.sum(w_de))
    nri_total = nri_survivors + nri_nonsurvivors

    mean_s1_al = float(np.average(s1[is_alive], weights=w_al))
    mean_s1_de = float(np.average(s1[is_dead], weights=w_de))
    mean_s2_al = float(np.average(s2[is_alive], weights=w_al))
    mean_s2_de = float(np.average(s2[is_dead], weights=w_de))
    idi = (mean_s2_al - mean_s2_de) - (mean_s1_al - mean_s1_de)

    # Also raw counts reclassified across cutoff
    n_up = int(up.sum())
    n_down = int(down.sum())
    # Observed LT-KM survival among upgraded and downgraded patients!
    obs_up = float(KaplanMeierFitter().fit(t[up], e[up], entry=en[up]).predict(horizon)) if n_up >= 15 else None
    obs_down = float(KaplanMeierFitter().fit(t[down], e[down], entry=en[down]).predict(horizon)) if n_down >= 15 else None

    return {
        "horizon": int(horizon),
        "cutoff": float(cutoff),
        "nri_total": round(nri_total, 4),
        "nri_survivors_upgraded": round(nri_survivors, 4),
        "nri_nonsurvivors_downgraded": round(nri_nonsurvivors, 4),
        "idi": round(idi, 4),
        "n_upgraded": n_up,
        "pct_upgraded": round(100.0 * n_up / len(t), 2),
        "obs_surv_upgraded": round(obs_up, 4) if obs_up is not None else None,
        "n_downgraded": n_down,
        "pct_downgraded": round(100.0 * n_down / len(t), 2),
        "obs_surv_downgraded": round(obs_down, 4) if obs_down is not None else None,
        "n_total_reclassified": n_up + n_down,
        "pct_total_reclassified": round(100.0 * (n_up + n_down) / len(t), 2),
    }


def conditional_survival_lt(entry, time, event, landmarks=(0, 3, 6, 12), deltas=(6, 12, 24)):
    """Exact left-truncated dynamic conditional survival CS(delta | s) = S_LT(s+delta) / S_LT(s)."""
    en = np.asarray(entry, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    out = {}
    for s in landmarks:
        # Subcohort alive & in follow-up past landmark s, with delayed entry shifted by s
        sub = t > s
        if sub.sum() < 20:
            continue
        t_s = t[sub] - s
        e_s = e[sub]
        en_s = np.maximum(0.0, en[sub] - s)
        km = KaplanMeierFitter().fit(t_s, event_observed=e_s, entry=en_s)
        ci = km.confidence_interval_survival_function_
        row = {
            "n_at_landmark": int(sub.sum()),
            "median_remaining_os": round(float(km.median_survival_time_), 2) if np.isfinite(km.median_survival_time_) else None,
        }
        for d in deltas:
            val = float(km.predict(d))
            sub_ci = ci.loc[ci.index <= d]
            lo = float(sub_ci.iloc[-1, 0]) if len(sub_ci) > 0 else val
            hi = float(sub_ci.iloc[-1, 1]) if len(sub_ci) > 0 else val
            row[f"cs_{d}m"] = round(val, 4)
            row[f"cs_{d}m_lo"] = round(max(0.0, lo), 4)
            row[f"cs_{d}m_hi"] = round(min(1.0, hi), 4)
        out[str(s)] = row
    return out


# ---------------------------------------------------------------------------
# 1. Build Primary MSK-CHORD 2024 Incident Bone Metastasis Analytic Cohort
# ---------------------------------------------------------------------------

def build_msk_cohort():
    print("[1/7] Building MSK-CHORD 2024 incident bone metastasis analytic cohort...")
    pt = pd.read_csv(MSK_DIR / "data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    smp = pd.read_csv(MSK_DIR / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    spec = pd.read_csv(MSK_DIR / "data_timeline_specimen.txt", sep="\t", low_memory=False)
    ts = pd.read_csv(MSK_DIR / "data_timeline_tumor_sites.txt", sep="\t", low_memory=False)
    ps = pd.read_csv(MSK_DIR / "data_timeline_performance_status.txt", sep="\t", low_memory=False)
    rad = pd.read_csv(MSK_DIR / "data_timeline_radiation.txt", sep="\t", low_memory=False)
    tx = pd.read_csv(MSK_DIR / "data_timeline_treatment.txt", sep="\t", low_memory=False)
    dx = pd.read_csv(MSK_DIR / "data_timeline_diagnosis.txt", sep="\t", low_memory=False)
    sv = pd.read_csv(MSK_DIR / "data_sv.txt", sep="\t", low_memory=False)

    total_msk_pts = int(len(pt))
    total_msk_smps = int(len(smp))
    bone_yes_pts = pt[pt["BONE"] == "Yes"].copy()
    n_bone_yes = int(len(bone_yes_pts))
    n_bone_yes_deaths = int(bone_yes_pts["OS_STATUS"].astype(str).str.startswith("1").sum())

    # Exact first radiographic Bone metastasis timestamp
    ts["START_DATE"] = pd.to_numeric(ts["START_DATE"], errors="coerce")
    bone_ts = ts[ts["TUMOR_SITE"] == "Bone"].copy()
    first_bone = bone_ts.groupby("PATIENT_ID")["START_DATE"].min()

    # Keep BONE==Yes patients with dated radiographic bone metastasis
    b_ids = set(bone_yes_pts["PATIENT_ID"]) & set(first_bone.index)
    n_excluded_no_date = n_bone_yes - len(b_ids)

    # Earliest specimen per patient (deterministic cancer-type assignment)
    spec["START_DATE"] = pd.to_numeric(spec["START_DATE"], errors="coerce")
    first_spec = spec.sort_values(["START_DATE", "SAMPLE_ID"]).drop_duplicates("PATIENT_ID")

    df = bone_yes_pts[bone_yes_pts["PATIENT_ID"].isin(b_ids)].copy()
    df = df.merge(first_spec[["PATIENT_ID", "SAMPLE_ID", "START_DATE"]].rename(columns={"START_DATE": "T_SEQ"}), on="PATIENT_ID", how="left")
    df = df.merge(
        smp[["SAMPLE_ID", "CANCER_TYPE", "CANCER_TYPE_DETAILED", "SAMPLE_TYPE", "TMB_NONSYNONYMOUS", "MSI_TYPE", "GENE_PANEL", "PDL1_POSITIVE"]],
        on="SAMPLE_ID", how="left"
    )
    df["T_BONE"] = df["PATIENT_ID"].map(first_bone)
    df["OS_M_FROM_SEQ"] = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
    df["DEATH"] = df["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    df["TIME_M"] = df["OS_M_FROM_SEQ"] - df["T_BONE"] / DAYS_PER_MONTH
    df["ENTRY_M"] = np.maximum(0.0, -df["T_BONE"] / DAYS_PER_MONTH)
    df["IS_LEFT_TRUNC"] = (df["T_BONE"] < 0).astype(int)

    # Sanity filter (should be 0 excluded)
    n_before_time_check = len(df)
    df = df[(df["TIME_M"] > 0) & (df["TIME_M"] > df["ENTRY_M"])].copy()
    assert len(df) == n_before_time_check, "Unexpected time filter drop"

    # Raw de-identified age at last contact/death (capped at 89 yr); strictly DESCRIPTIVE ONLY.
    # NEVER reconstruct AGE_AT_BONE = CURRENT_AGE_NUM - TIME_M/12 (leaks outcome TIME_M; r = -1.000 in 89-capped pts)
    # and NEVER enter CURRENT_AGE_DEID into any primary or sensitivity survival model!
    df["CURRENT_AGE_NUM"] = pd.to_numeric(df["CURRENT_AGE_DEID"], errors="coerce")
    df["CURRENT_AGE_CAPPED_89"] = (df["CURRENT_AGE_NUM"] >= 89).astype(int)
    assert "AGE_AT_BONE" not in df.columns, "Forbidden outcome-derived AGE_AT_BONE detected!"
    df["SEX_MALE"] = (df["GENDER"] == "Male").astype(int)

    # First diagnosis date -> de novo vs metachronous bone metastasis (strictly 0..90d prior to bone onset; zero future dx!)
    dx["START_DATE"] = pd.to_numeric(dx["START_DATE"], errors="coerce")
    first_dx = dx.groupby("PATIENT_ID")["START_DATE"].min()
    df["T_DX"] = df["PATIENT_ID"].map(first_dx)
    df["DAYS_DX_TO_BONE"] = df["T_BONE"] - df["T_DX"]
    df["DE_NOVO_BONE"] = (
        (df["DAYS_DX_TO_BONE"].notna())
        & (df["DAYS_DX_TO_BONE"] >= 0)
        & (df["DAYS_DX_TO_BONE"] <= 90)
    ).astype(int)

    # STRICTLY BASELINE synchronous visceral / CNS metastases (START_DATE <= T_BONE + 30d)
    ts_b = ts[ts["PATIENT_ID"].isin(b_ids)].copy()
    ts_b["T_BONE"] = ts_b["PATIENT_ID"].map(first_bone)
    first_site = ts_b.groupby(["PATIENT_ID", "TUMOR_SITE"])["START_DATE"].min().unstack()
    tb_ser = first_bone.reindex(first_site.index)
    for col_name, site_lbl in [
        ("BL_LIVER", "Liver"),
        ("BL_LUNG", "Lung"),
        ("BL_CNS", "CNS/Brain"),
        ("BL_ADRENAL", "Adrenal Glands"),
        ("BL_PLEURA", "Pleura"),
        ("BL_INTRA_ABD", "Intra-Abdominal"),
        ("BL_LN", "Lymph Nodes"),
    ]:
        flag = (first_site[site_lbl] <= tb_ser + 30).astype(int) if site_lbl in first_site.columns else pd.Series(0, index=first_site.index)
        df[col_name] = df["PATIENT_ID"].map(flag).fillna(0).astype(int)
    df["BL_OTHER_VISC"] = ((df["BL_ADRENAL"] == 1) | (df["BL_PLEURA"] == 1) | (df["BL_INTRA_ABD"] == 1)).astype(int)
    df["BL_VISC_COUNT"] = df["BL_LIVER"] + df["BL_LUNG"] + df["BL_CNS"] + df["BL_OTHER_VISC"]

    # Baseline skeletal regional extent (count of CHEST/ABDOMEN/PELVIS/HEAD/OTHER on Bone scans <= T_BONE + 30d)
    bone_bl = bone_ts[bone_ts["PATIENT_ID"].isin(b_ids)].copy()
    bone_bl["T_BONE"] = bone_bl["PATIENT_ID"].map(first_bone)
    bone_bl = bone_bl[bone_bl["START_DATE"] <= bone_bl["T_BONE"] + 30]
    reg_cols = ["CHEST", "ABDOMEN", "PELVIS", "HEAD", "OTHER"]
    for rc in reg_cols:
        bone_bl[rc] = pd.to_numeric(bone_bl[rc], errors="coerce").fillna(0)
    reg_pt = bone_bl.groupby("PATIENT_ID")[reg_cols].max()
    reg_cnt = reg_pt.sum(axis=1)
    df["BL_BONE_REGIONS"] = df["PATIENT_ID"].map(reg_cnt).fillna(1).astype(int)
    df["BL_MULTIREGION_BONE"] = (df["BL_BONE_REGIONS"] >= 2).astype(int)
    df["BL_AXIAL_BONE"] = df["PATIENT_ID"].map(((reg_pt["CHEST"] > 0) | (reg_pt["ABDOMEN"] > 0) | (reg_pt["PELVIS"] > 0)).astype(int)).fillna(0).astype(int)

    # STRICTLY BASELINE ECOG performance status within [-180, +30] days of T_BONE
    ps["START_DATE"] = pd.to_numeric(ps["START_DATE"], errors="coerce")
    ps["ECOG"] = pd.to_numeric(ps["ECOG"], errors="coerce")
    ps_b = ps[ps["PATIENT_ID"].isin(b_ids) & ps["ECOG"].notna()].copy()
    ps_b["T_BONE"] = ps_b["PATIENT_ID"].map(first_bone)
    ps_b["DIFF"] = ps_b["START_DATE"] - ps_b["T_BONE"]
    ps_win = ps_b[(ps_b["DIFF"] >= -180) & (ps_b["DIFF"] <= 30)].copy()
    ps_win["IS_POST"] = (ps_win["DIFF"] > 0).astype(int)
    ps_win["ABS_DIFF"] = ps_win["DIFF"].abs()
    best_ecog = ps_win.sort_values(["ABS_DIFF", "IS_POST"]).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")["ECOG"]
    df["BL_ECOG_RAW"] = df["PATIENT_ID"].map(best_ecog)
    df["BL_ECOG_CAT"] = np.where(
        df["BL_ECOG_RAW"].isna(), "Unrecorded",
        np.where(df["BL_ECOG_RAW"] == 0, "ECOG_0",
                 np.where(df["BL_ECOG_RAW"] == 1, "ECOG_1", "ECOG_2plus"))
    )

    # Radiation & Systemic/Bone-modifying therapy exposure (descriptive + post-RT T0 sensitivity cohort)
    rad["START_DATE"] = pd.to_numeric(rad["START_DATE"], errors="coerce")
    rad_b = rad[rad["PATIENT_ID"].isin(b_ids)].copy()
    rad_b["T_BONE"] = rad_b["PATIENT_ID"].map(first_bone)
    rad_post = rad_b[rad_b["START_DATE"] >= rad_b["T_BONE"] - 30].groupby("PATIENT_ID")["START_DATE"].min()
    df["T_FIRST_POST_BONE_RAD"] = df["PATIENT_ID"].map(rad_post)
    df["HAD_POST_BONE_RAD"] = df["T_FIRST_POST_BONE_RAD"].notna().astype(int)
    df["EARLY_RAD_90D"] = ((df["T_FIRST_POST_BONE_RAD"].notna()) & (df["T_FIRST_POST_BONE_RAD"] <= df["T_BONE"] + 90)).astype(int)

    tx_b = tx[tx["PATIENT_ID"].isin(b_ids)].copy()
    for st_lbl, col_nm in [
        ("Targeted", "TX_TARGETED"),
        ("Immuno", "TX_IMMUNO"),
        ("Hormone", "TX_HORMONE"),
        ("Chemo", "TX_CHEMO"),
        ("Biologic", "TX_BIOLOGIC"),
        ("Bone Treatment", "TX_BONE_AGENT"),
    ]:
        pts_st = set(tx_b.loc[tx_b["SUBTYPE"] == st_lbl, "PATIENT_ID"])
        df[col_nm] = df["PATIENT_ID"].isin(pts_st).astype(int)

    # Driver Genomics (Somatic Nonsynonymous Mutations + CNA Amp/HomDel + Structural Variants/Fusions)
    smp_to_pt = smp.set_index("SAMPLE_ID")["PATIENT_ID"]
    target_genes = {
        "EGFR", "ALK", "KRAS", "TP53", "ERBB2", "PIK3CA", "AR", "BRCA1", "BRCA2",
        "STK11", "KEAP1", "ESR1", "BRAF", "MET", "RET", "ROS1", "PTEN", "RB1",
        "ATM", "APC", "SMAD4", "CDKN2A"
    }
    mut = pd.read_csv(
        MSK_DIR / "data_mutations.txt", sep="\t", comment="#",
        usecols=["Hugo_Symbol", "Variant_Classification", "HGVSp_Short", "Tumor_Sample_Barcode"],
        low_memory=False
    )
    mut = mut[mut["Hugo_Symbol"].isin(target_genes)].copy()
    mut["PATIENT_ID"] = mut["Tumor_Sample_Barcode"].map(smp_to_pt)
    mut = mut[mut["PATIENT_ID"].isin(b_ids)]
    nonsyn_excl = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"}
    mut = mut[~mut["Variant_Classification"].isin(nonsyn_excl)].copy()

    for g in sorted(target_genes):
        df[f"MUT_{g}"] = df["PATIENT_ID"].isin(set(mut.loc[mut["Hugo_Symbol"] == g, "PATIENT_ID"])).astype(int)

    # Actionable canonical EGFR sensitizing/driver mutations (strictly aligned with Table S8)
    egfr_m = mut[mut["Hugo_Symbol"] == "EGFR"]
    egfr_vc = egfr_m["Variant_Classification"].astype(str)
    egfr_p = egfr_m["HGVSp_Short"].astype(str)
    egfr_act_mask = (
        egfr_vc.isin(["In_Frame_Del", "In_Frame_Ins"])
        | (
            (egfr_vc == "Missense_Mutation")
            & egfr_p.str.contains(
                r"(?:^p\.)(?:L858R|G719[A-Z]|L861[A-Z]|S768I|T790M)\b|(?:E746|L747|746_|747_|748_|749_|750_|770_|771_|772_|773_|774_).*delins",
                case=False, na=False,
            )
        )
    )
    df["EGFR_ACT"] = df["PATIENT_ID"].isin(set(egfr_m.loc[egfr_act_mask, "PATIENT_ID"])).astype(int)

    # Structural Variants (ALK/ROS1/RET/MET fusions)
    sv["PATIENT_ID"] = sv["Sample_Id"].map(smp_to_pt)
    sv_b = sv[sv["PATIENT_ID"].isin(b_ids)]
    for g in ["ALK", "ROS1", "RET", "MET"]:
        pts_sv = set(sv_b.loc[(sv_b["Site1_Hugo_Symbol"] == g) | (sv_b["Site2_Hugo_Symbol"] == g), "PATIENT_ID"])
        df[f"SV_{g}"] = df["PATIENT_ID"].isin(pts_sv).astype(int)

    # Discrete CNA (Amp=+2, HomDel=-2)
    cna_amp_genes = {"ERBB2", "AR", "MET", "EGFR"}
    cna_del_genes = {"PTEN", "RB1", "CDKN2A", "BRCA2", "BRCA1"}
    cna_amp = {g: set() for g in cna_amp_genes}
    cna_del = {g: set() for g in cna_del_genes}
    with open(MSK_DIR / "data_cna.txt") as f:
        header = f.readline().rstrip("\n").split("\t")
        col_pts = [smp_to_pt.get(s) for s in header[1:]]
        for line in f:
            g = line.split("\t", 1)[0]
            if g in cna_amp or g in cna_del:
                vals = line.rstrip("\n").split("\t")[1:]
                for pid, v in zip(col_pts, vals):
                    if pid in b_ids:
                        if g in cna_amp and v == "2":
                            cna_amp[g].add(pid)
                        elif g in cna_del and v == "-2":
                            cna_del[g].add(pid)
    for g, s in cna_amp.items():
        df[f"AMP_{g}"] = df["PATIENT_ID"].isin(s).astype(int)
    for g, s in cna_del.items():
        df[f"DEL_{g}"] = df["PATIENT_ID"].isin(s).astype(int)

    # Composite actionable genomic flags
    df["ALT_ALK_ROS1_RET"] = ((df["SV_ALK"] == 1) | (df["SV_ROS1"] == 1) | (df["SV_RET"] == 1)).astype(int)
    df["ALT_STK11_KEAP1"] = ((df["MUT_STK11"] == 1) | (df["MUT_KEAP1"] == 1)).astype(int)
    df["ALT_AR"] = ((df["MUT_AR"] == 1) | (df["AMP_AR"] == 1)).astype(int)
    df["ALT_RB1"] = ((df["MUT_RB1"] == 1) | (df["DEL_RB1"] == 1)).astype(int)
    df["ALT_PTEN"] = ((df["MUT_PTEN"] == 1) | (df["DEL_PTEN"] == 1)).astype(int)
    df["ALT_BRCA12"] = ((df["MUT_BRCA1"] == 1) | (df["MUT_BRCA2"] == 1) | (df["DEL_BRCA1"] == 1) | (df["DEL_BRCA2"] == 1)).astype(int)
    df["ALT_ERBB2"] = ((df["MUT_ERBB2"] == 1) | (df["AMP_ERBB2"] == 1)).astype(int)
    df["MSI_H"] = df["MSI_TYPE"].astype(str).str.contains("Instable", case=False, na=False).astype(int)
    df["TMB_NUM"] = pd.to_numeric(df["TMB_NONSYNONYMOUS"], errors="coerce").fillna(0.0)
    df["TMB_HIGH"] = (df["TMB_NUM"] >= 10.0).astype(int)

    # Mutually exclusive 17 clinical-genomic subtypes across the 5 solid tumors (100% patient coverage!)
    def assign_mol_subtype(row):
        ct = row["CANCER_TYPE"]
        if ct == "Prostate Cancer":
            tsg_cnt = int(row["MUT_TP53"]) + int(row["ALT_RB1"]) + int(row["ALT_PTEN"])
            if row["ALT_AR"] == 1 or row["ALT_RB1"] == 1 or tsg_cnt >= 2:
                return "Prostate_AR_RB1_or_MultiTSG"
            elif row["MUT_TP53"] == 1 or row["ALT_PTEN"] == 1:
                return "Prostate_Single_TP53_or_PTEN"
            else:
                return "Prostate_TSG_Intact_AR_WT"
        elif ct == "Breast Cancer":
            hr = str(row["HR"]) == "Yes"
            her2 = str(row["HER2"]) == "Yes"
            if hr and her2:
                return "Breast_HRpos_HER2pos"
            elif (not hr) and her2:
                return "Breast_HRneg_HER2pos"
            elif hr and (not her2):
                return "Breast_HRpos_HER2neg_TP53mut" if row["MUT_TP53"] == 1 else "Breast_HRpos_HER2neg_TP53wt"
            else:
                return "Breast_TNBC"
        elif ct == "Non-Small Cell Lung Cancer":
            if row["ALT_ALK_ROS1_RET"] == 1:
                return "NSCLC_ALK_ROS1_RET"
            elif row["EGFR_ACT"] == 1:
                return "NSCLC_EGFR_Act"
            elif row["ALT_STK11_KEAP1"] == 1:
                return "NSCLC_STK11_KEAP1"
            elif row["MUT_KRAS"] == 1:
                return "NSCLC_KRAS_STK11wt"
            else:
                return "NSCLC_Other_WT"
        elif ct == "Colorectal Cancer":
            if row["MUT_BRAF"] == 1:
                return "CRC_BRAF"
            elif row["MUT_KRAS"] == 1:
                return "CRC_KRAS"
            else:
                return "CRC_KRAS_BRAF_WT"
        else:  # Pancreatic Cancer
            return "Pancreas_KRAS_WT" if row["MUT_KRAS"] == 0 else "Pancreas_KRAS_Mut"

    df["MOL_SUBTYPE"] = df.apply(assign_mol_subtype, axis=1)

    # Tokuhashi/Katagiri Systemic-Domain Proxy Score (0-11 points, excluding unmeasured Frankel/vertebral count)
    # Primary tumor site (Tokuhashi 2005): Lung/Pancreas=0, CRC=2, Breast/Prostate=5
    site_pts = df["CANCER_TYPE"].map({
        "Non-Small Cell Lung Cancer": 0,
        "Pancreatic Cancer": 0,
        "Colorectal Cancer": 2,
        "Breast Cancer": 5,
        "Prostate Cancer": 5,
    }).fillna(0).astype(int)
    # Visceral/CNS burden (0=2 pts, 1 non-CNS=1 pt, >=2 or CNS=0 pts)
    visc_pts = np.where((df["BL_CNS"] == 1) | (df["BL_VISC_COUNT"] >= 2), 0,
                        np.where(df["BL_VISC_COUNT"] == 1, 1, 2))
    # ECOG performance status (0=2 pts, 1 or unrecorded=1 pt, >=2=0 pts)
    ecog_pts = np.where(df["BL_ECOG_CAT"] == "ECOG_0", 2,
                        np.where(df["BL_ECOG_CAT"] == "ECOG_2plus", 0, 1))
    # Skeletal regional extent (single region=2 pts, multi-region=1 pt)
    skel_pts = np.where(df["BL_MULTIREGION_BONE"] == 0, 2, 1)
    df["LEGACY_PROXY_SCORE"] = site_pts + visc_pts + ecog_pts + skel_pts
    # Legacy Tiers analogous to Tokuhashi (Poor: 0-5 -> expected <6m; Intermediate: 6-8 -> 6-12m; Favorable: 9-11 -> >=12m)
    df["LEGACY_TIER"] = np.where(
        df["LEGACY_PROXY_SCORE"] <= 5, "Poor_Legacy_0_5",
        np.where(df["LEGACY_PROXY_SCORE"] <= 8, "Intermediate_Legacy_6_8", "Favorable_Legacy_9_11")
    )

    counts = {
        "msk_chord_total_patients": total_msk_pts,
        "msk_chord_total_samples": total_msk_smps,
        "msk_chord_bone_yes_total": n_bone_yes,
        "msk_chord_bone_yes_deaths": n_bone_yes_deaths,
        "excluded_missing_bone_timeline_date": n_excluded_no_date,
        "primary_analytic_n": int(len(df)),
        "primary_analytic_deaths": int(df["DEATH"].sum()),
        "left_truncated_n": int((df["T_BONE"] < 0).sum()),
        "left_truncated_pct": round(100.0 * (df["T_BONE"] < 0).mean(), 2),
        "prospective_zero_lt_n": int((df["T_BONE"] >= 0).sum()),
        "prospective_zero_lt_pct": round(100.0 * (df["T_BONE"] >= 0).mean(), 2),
        "median_entry_delay_months_among_lt": round(float(df.loc[df["T_BONE"] < 0, "ENTRY_M"].median()), 2),
        "iqr_entry_delay_months_among_lt": [
            round(float(df.loc[df["T_BONE"] < 0, "ENTRY_M"].quantile(0.25)), 2),
            round(float(df.loc[df["T_BONE"] < 0, "ENTRY_M"].quantile(0.75)), 2),
        ],
        "ecog_recorded_baseline_n": int(df["BL_ECOG_RAW"].notna().sum()),
        "ecog_recorded_baseline_pct": round(100.0 * df["BL_ECOG_RAW"].notna().mean(), 2),
        "post_bone_rad_n": int(df["HAD_POST_BONE_RAD"].sum()),
    }
    print(f"  Primary analytic N = {counts['primary_analytic_n']:,} (deaths = {counts['primary_analytic_deaths']:,}; LT = {counts['left_truncated_n']:,}, Pro = {counts['prospective_zero_lt_n']:,})")
    return df, counts


# ---------------------------------------------------------------------------
# 2. Fit & 5-Fold Cross-Validate Model 1 (Clinical-Only) vs Model 2 (Precision)
#    + Bedside Integer PBM-STS Score
# ---------------------------------------------------------------------------

def make_design_matrices(df):
    """Build strictly baseline design matrices for Model 1 (Legacy Clinical) and Model 2 (Precision Clinical-Genomic)."""
    # Model 1: Primary Cancer Type (ref = Breast Cancer) + strictly baseline clinical predictors
    m1 = pd.DataFrame(index=df.index)
    for ct in ["Non-Small Cell Lung Cancer", "Prostate Cancer", "Colorectal Cancer", "Pancreatic Cancer"]:
        col = "CT_" + ct.replace(" ", "_").replace("-", "_")
        m1[col] = (df["CANCER_TYPE"] == ct).astype(float)
    m1["BL_LIVER"] = df["BL_LIVER"].astype(float)
    m1["BL_LUNG"] = df["BL_LUNG"].astype(float)
    m1["BL_CNS"] = df["BL_CNS"].astype(float)
    m1["BL_OTHER_VISC"] = df["BL_OTHER_VISC"].astype(float)
    m1["BL_MULTIREGION_BONE"] = df["BL_MULTIREGION_BONE"].astype(float)
    m1["DE_NOVO_BONE"] = df["DE_NOVO_BONE"].astype(float)
    m1["SEX_MALE"] = df["SEX_MALE"].astype(float)
    for ec in ["ECOG_1", "ECOG_2plus", "Unrecorded"]:
        m1[f"BL_{ec}"] = (df["BL_ECOG_CAT"] == ec).astype(float)

    # Model 2: Replace coarse primary cancer type with 17 mutually exclusive Primary x Molecular Subtypes
    # (ref = Breast_HRpos_HER2neg_TP53wt) + clinical predictors + pan-tumor molecular modifiers
    m2 = pd.DataFrame(index=df.index)
    subtypes = [
        "Prostate_TSG_Intact_AR_WT",
        "Prostate_Single_TP53_or_PTEN",
        "Prostate_AR_RB1_or_MultiTSG",
        "Breast_HRpos_HER2pos",
        "Breast_HRneg_HER2pos",
        "Breast_HRpos_HER2neg_TP53mut",
        "Breast_TNBC",
        "NSCLC_ALK_ROS1_RET",
        "NSCLC_EGFR_Act",
        "NSCLC_KRAS_STK11wt",
        "NSCLC_Other_WT",
        "NSCLC_STK11_KEAP1",
        "CRC_KRAS_BRAF_WT",
        "CRC_KRAS",
        "CRC_BRAF",
        "Pancreas_KRAS_WT",
        "Pancreas_KRAS_Mut",
    ]
    ref_st = "Breast_HRpos_HER2neg_TP53wt"
    for st in subtypes:
        m2[f"ST_{st}"] = (df["MOL_SUBTYPE"] == st).astype(float)
    # Clinical predictors (identical to M1)
    for c in ["BL_LIVER", "BL_LUNG", "BL_CNS", "BL_OTHER_VISC", "BL_MULTIREGION_BONE", "DE_NOVO_BONE", "SEX_MALE", "BL_ECOG_1", "BL_ECOG_2plus", "BL_Unrecorded"]:
        m2[c] = m1[c]
    # Additional pan-tumor molecular modifiers (avoiding collinearity with subtypes where already encoded)
    m2["NON_BRCA_PRAD_TP53"] = ((~df["CANCER_TYPE"].isin(["Breast Cancer", "Prostate Cancer"])) & (df["MUT_TP53"] == 1)).astype(float)
    m2["MUT_ESR1"] = df["MUT_ESR1"].astype(float)
    m2["MUT_PIK3CA"] = df["MUT_PIK3CA"].astype(float)
    m2["ALT_BRCA12"] = df["ALT_BRCA12"].astype(float)
    m2["TMB_HIGH"] = df["TMB_HIGH"].astype(float)
    m2["DEL_CDKN2A"] = ((df["MUT_CDKN2A"] == 1) | (df["DEL_CDKN2A"] == 1)).astype(float)
    forbidden = [c for c in list(m1.columns) + list(m2.columns) if "AGE" in c.upper() or "TIME" in c.upper()]
    assert not forbidden, f"Forbidden outcome-derived age/time covariate in master design matrices: {forbidden}"
    return m1, m2


def fit_exact_lt_breslow_strat(en_tr, tm_tr, ev_tr, lp_tr, ct_tr, horizons):
    """
    Exact Cancer-Type-Stratified Left-Truncated Breslow cumulative baseline hazard H0_c(t).
    Fixes lifelines 0.30.0 baseline_cumulative_hazard_ bug with entry_col AND accommodates
    non-proportional baseline hazard shapes across the 5 solid tumors.
    Computed strictly on training data (zero test-fold leakage).
    """
    en_tr = np.asarray(en_tr, dtype=float)
    tm_tr = np.asarray(tm_tr, dtype=float)
    ev_tr = np.asarray(ev_tr, dtype=int)
    lp_tr = np.asarray(lp_tr, dtype=float)
    ct_tr = np.asarray(ct_tr, dtype=str)
    max_h = max(horizons)
    h0_map = {}
    for c in np.unique(ct_tr):
        m = ct_tr == c
        en_c, tm_c, ev_c, lp_c = en_tr[m], tm_tr[m], ev_tr[m], lp_tr[m]
        mu_c = float(np.mean(lp_c))
        exp_c = np.exp(lp_c - mu_c)
        ev_times = np.sort(np.unique(tm_c[(ev_c == 1) & (tm_c <= max_h)]))
        cum = 0.0
        h_vals = {h: 0.0 for h in horizons}
        for tv in ev_times:
            d_t = float(np.sum((tm_c == tv) & (ev_c == 1)))
            r_sum = float(np.sum(exp_c[(en_c <= tv) & (tm_c >= tv)]))
            if r_sum > 0:
                cum += d_t / r_sum
            for h in horizons:
                if tv <= h:
                    h_vals[h] = cum
        h0_map[c] = {"mu": mu_c, "h0": h_vals}
    return h0_map


def predict_strat_lt_surv(cph, X_tr, df_tr, X_va, df_va, horizons):
    """Predict LP and exact cancer-stratified left-truncated survival probabilities at horizons."""
    lp_tr = cph.predict_log_partial_hazard(X_tr).values.astype(float)
    lp_va = cph.predict_log_partial_hazard(X_va).values.astype(float)
    h0_map = fit_exact_lt_breslow_strat(
        df_tr["ENTRY_M"].values, df_tr["TIME_M"].values, df_tr["DEATH"].values,
        lp_tr, df_tr["CANCER_TYPE"].values, horizons
    )
    ct_va = df_va["CANCER_TYPE"].values.astype(str)
    out = {h: np.zeros(len(X_va), dtype=float) for h in horizons}
    for c, info in h0_map.items():
        m = ct_va == c
        if not np.any(m):
            continue
        rel = np.exp(lp_va[m] - info["mu"])
        for h in horizons:
            out[h][m] = np.exp(-info["h0"][h] * rel)
    return lp_va, out, h0_map


def run_cv_models(df):
    print("[2/7] Running 5-fold stratified CV left-truncated Cox models (Exact Stratified LT-Breslow)...")
    X1, X2 = make_design_matrices(df)
    strata = df["CANCER_TYPE"].astype(str) + "_" + df["DEATH"].astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)

    oof_lp1 = np.zeros(len(df))
    oof_lp2 = np.zeros(len(df))
    oof_s1 = {h: np.zeros(len(df)) for h in HORIZONS}
    oof_s2 = {h: np.zeros(len(df)) for h in HORIZONS}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, strata)):
        df_tr, df_va = df.iloc[tr_idx], df.iloc[va_idx]
        for X_mat, lp_arr, s_dict in [(X1, oof_lp1, oof_s1), (X2, oof_lp2, oof_s2)]:
            tr_df = X_mat.iloc[tr_idx].copy()
            tr_df["TIME_M"] = df_tr["TIME_M"].values
            tr_df["DEATH"] = df_tr["DEATH"].values
            tr_df["ENTRY_M"] = df_tr["ENTRY_M"].values
            cph = CoxPHFitter(penalizer=0.01)
            cph.fit(tr_df, duration_col="TIME_M", event_col="DEATH", entry_col="ENTRY_M")
            lp_v, sv, _ = predict_strat_lt_surv(cph, X_mat.iloc[tr_idx], df_tr, X_mat.iloc[va_idx], df_va, HORIZONS)
            lp_arr[va_idx] = lp_v
            for h in HORIZONS:
                s_dict[h][va_idx] = sv[h]

    # Fit full-cohort Model 1 and Model 2 + exact stratified LT-Breslow baseline hazards for external transport
    tr1_full = X1.copy()
    tr1_full["TIME_M"], tr1_full["DEATH"], tr1_full["ENTRY_M"] = df["TIME_M"].values, df["DEATH"].values, df["ENTRY_M"].values
    cph1_full = CoxPHFitter(penalizer=0.01).fit(tr1_full, duration_col="TIME_M", event_col="DEATH", entry_col="ENTRY_M")
    _, _, h0_map1_full = predict_strat_lt_surv(cph1_full, X1, df, X1, df, HORIZONS)

    tr2_full = X2.copy()
    tr2_full["TIME_M"], tr2_full["DEATH"], tr2_full["ENTRY_M"] = df["TIME_M"].values, df["DEATH"].values, df["ENTRY_M"].values
    cph2_full = CoxPHFitter(penalizer=0.01).fit(tr2_full, duration_col="TIME_M", event_col="DEATH", entry_col="ENTRY_M")
    _, _, h0_map2_full = predict_strat_lt_surv(cph2_full, X2, df, X2, df, HORIZONS)
    cph1_full._exact_h0_map = h0_map1_full
    cph2_full._exact_h0_map = h0_map2_full

    # Derive clean, bedside-ready Integer Precision Bone-Metastasis Surgical Triage Score (PBM-STS)
    oof_lp_pts = np.zeros(len(df))
    oof_s_pts = {h: np.zeros(len(df)) for h in HORIZONS}
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, strata)):
        df_tr, df_va = df.iloc[tr_idx], df.iloc[va_idx]
        tr_df = X2.iloc[tr_idx].copy()
        tr_df["TIME_M"], tr_df["DEATH"], tr_df["ENTRY_M"] = df_tr["TIME_M"].values, df_tr["DEATH"].values, df_tr["ENTRY_M"].values
        cph_f = CoxPHFitter(penalizer=0.01).fit(tr_df, duration_col="TIME_M", event_col="DEATH", entry_col="ENTRY_M")
        pts_w = np.round(cph_f.params_ / 0.25)
        tr_pts = pd.DataFrame({
            "PTS": X2.iloc[tr_idx].values @ pts_w.values,
            "TIME_M": df_tr["TIME_M"].values,
            "DEATH": df_tr["DEATH"].values,
            "ENTRY_M": df_tr["ENTRY_M"].values,
        })
        va_pts = pd.DataFrame({"PTS": X2.iloc[va_idx].values @ pts_w.values})
        cph_pts = CoxPHFitter().fit(tr_pts, duration_col="TIME_M", event_col="DEATH", entry_col="ENTRY_M")
        lp_v, sv, _ = predict_strat_lt_surv(cph_pts, tr_pts[["PTS"]], df_tr, va_pts[["PTS"]], df_va, HORIZONS)
        oof_lp_pts[va_idx] = lp_v
        for h in HORIZONS:
            oof_s_pts[h][va_idx] = sv[h]

    # Full-cohort integer point weights (shifted so minimum subtype starts at 0)
    full_pts_w = np.round(cph2_full.params_ / 0.25).astype(int)
    raw_pts = (X2.values @ full_pts_w.values).astype(int)
    shift = int(-raw_pts.min())
    pbm_sts_score = raw_pts + shift

    df["OOF_LP_M1"] = oof_lp1
    df["OOF_LP_M2"] = oof_lp2
    df["OOF_LP_STS"] = oof_lp_pts
    df["PBM_STS_POINTS"] = pbm_sts_score
    for h in HORIZONS:
        df[f"OOF_S1_{h}M"] = oof_s1[h]
        df[f"OOF_S2_{h}M"] = oof_s2[h]
        df[f"OOF_STS_{h}M"] = oof_s_pts[h]

    # 4 Actionable Surgical Triage Tiers based on OOF predicted 12-month survival (or PBM-STS cutoffs)
    # Map clean integer cutoffs directly to the 4 clinical surgical tiers!
    # Check point quartiles/clinical cutoffs using OOF_S2_12M thresholds:
    #   Tier 1 (Ultra-Favorable / Durable Reconstruction): S2_12M >= 0.75
    #   Tier 2 (Intermediate-Favorable / Standard Surgical Stabilization): 0.50 <= S2_12M < 0.75
    #   Tier 3 (Guarded / Minimally Invasive Palliative): 0.25 <= S2_12M < 0.50
    #   Tier 4 (Poor / Non-Operative Palliative): S2_12M < 0.25
    df["TRIAGE_TIER_M2"] = np.where(
        df["OOF_S2_12M"] >= 0.75, "Tier1_UltraFavorable_ge75",
        np.where(df["OOF_S2_12M"] >= 0.50, "Tier2_Favorable_50_74",
                 np.where(df["OOF_S2_12M"] >= 0.25, "Tier3_Guarded_25_49", "Tier4_Poor_lt25"))
    )
    df["TRIAGE_TIER_M1"] = np.where(
        df["OOF_S1_12M"] >= 0.75, "Tier1_UltraFavorable_ge75",
        np.where(df["OOF_S1_12M"] >= 0.50, "Tier2_Favorable_50_74",
                 np.where(df["OOF_S1_12M"] >= 0.25, "Tier3_Guarded_25_49", "Tier4_Poor_lt25"))
    )

    # Evaluate global C-index (left-truncated) and calibration slope via LT-Cox on OOF linear predictors
    c1, c1_lo, c1_hi = bootstrap_lt_cindex(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_lp1, n_boot=80, seed=101)
    c2, c2_lo, c2_hi = bootstrap_lt_cindex(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_lp2, n_boot=80, seed=101)
    cs, cs_lo, cs_hi = bootstrap_lt_cindex(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_lp_pts, n_boot=80, seed=101)

    # Bootstrap paired delta C-index (M2 - M1)
    rng = np.random.default_rng(2026)
    en_a, t_a, e_a = df["ENTRY_M"].values, df["TIME_M"].values, df["DEATH"].values
    deltas_c = []
    for _ in range(80):
        idx = rng.integers(0, len(df), len(df))
        dc = lt_concordance_index(en_a[idx], t_a[idx], e_a[idx], oof_lp2[idx]) - lt_concordance_index(en_a[idx], t_a[idx], e_a[idx], oof_lp1[idx])
        if np.isfinite(dc):
            deltas_c.append(dc)
    delta_c = round(c2 - c1, 4)
    delta_c_lo, delta_c_hi = round(float(np.percentile(deltas_c, 2.5)), 4), round(float(np.percentile(deltas_c, 97.5)), 4)

    # Calibration slopes (LT-Cox regressing outcome on OOF linear predictor)
    def cal_slope(lp):
        cdf = pd.DataFrame({"LP": lp, "TIME_M": df["TIME_M"].values, "DEATH": df["DEATH"].values, "ENTRY_M": df["ENTRY_M"].values})
        cf = CoxPHFitter().fit(cdf, duration_col="TIME_M", event_col="DEATH", entry_col="ENTRY_M")
        s = float(cf.params_["LP"])
        se = float(cf.standard_errors_["LP"])
        return {"slope": round(s, 4), "ci_lo": round(s - 1.96 * se, 4), "ci_hi": round(s + 1.96 * se, 4)}

    slope1 = cal_slope(oof_lp1)
    slope2 = cal_slope(oof_lp2)
    slope_sts = cal_slope(oof_lp_pts)

    # Horizon-specific IPCW metrics (3, 6, 12, 24 months)
    m1_h, m2_h, sts_h = {}, {}, {}
    reclass = {}
    dca_out = {}
    for h in HORIZONS:
        m1_h[str(h)] = ipcw_horizon_metrics(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_s1[h], h)
        m2_h[str(h)] = ipcw_horizon_metrics(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_s2[h], h)
        sts_h[str(h)] = ipcw_horizon_metrics(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_s_pts[h], h)
        # Reclassification at clinically meaningful survival thresholds:
        #   3m -> 0.75 (operative candidacy cutoff) & 0.50; 6m -> 0.50; 12m -> 0.50 (durable reconstruction cutoff); 24m -> 0.50 (long-term construct)
        cut = 0.75 if h == 3 else 0.50
        reclass[str(h)] = ipcw_nri_idi(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_s1[h], oof_s2[h], h, cutoff=cut)

    # Decision Curve Analysis at 3m, 12m, 24m across dense thresholds
    dca_grid = np.round(np.arange(0.10, 0.91, 0.05), 2)
    for h in (3, 12, 24):
        dca1 = surgical_dca_lt(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_s1[h], h, dca_grid)
        dca2 = surgical_dca_lt(df["ENTRY_M"], df["TIME_M"], df["DEATH"], oof_s2[h], h, dca_grid)
        # Merge & compute delta NB and avoided mis-triage per 100 patients
        merged = []
        for r1, r2 in zip(dca1, dca2):
            pt = r2["threshold"]
            odds = pt / (1.0 - pt)
            dnb = r2["nb_model"] - r1["nb_model"]
            avoided_per_100 = 100.0 * dnb / odds if odds > 0 else 0.0
            merged.append({
                "threshold": pt,
                "nb_m1": r1["nb_model"],
                "nb_m2": r2["nb_model"],
                "nb_all": r2["nb_treat_all"],
                "nb_none": 0.0,
                "delta_nb_m2_vs_m1": round(dnb, 5),
                "net_tp_gain_per_100": round(100.0 * dnb, 2),
                "net_avoided_mistriage_per_100": round(avoided_per_100, 2),
                "prop_selected_m1": r1["prop_selected"],
                "prop_selected_m2": r2["prop_selected"],
            })
        dca_out[str(h)] = merged

    # Within-cancer-type C-index (demonstrating genomic discrimination gain INSIDE every primary cancer!)
    by_cancer_c = {}
    for ct, sub in df.groupby("CANCER_TYPE"):
        c1_ct = lt_concordance_index(sub["ENTRY_M"], sub["TIME_M"], sub["DEATH"], sub["OOF_LP_M1"])
        c2_ct = lt_concordance_index(sub["ENTRY_M"], sub["TIME_M"], sub["DEATH"], sub["OOF_LP_M2"])
        by_cancer_c[ct] = {
            "n": int(len(sub)),
            "deaths": int(sub["DEATH"].sum()),
            "c_index_m1": round(c1_ct, 4),
            "c_index_m2": round(c2_ct, 4),
            "delta_c": round(c2_ct - c1_ct, 4),
        }

    # Export clean multivariable HR summary table for Model 2 + integer PBM-STS points
    hr_table = []
    summ2 = cph2_full.summary
    for var in summ2.index:
        hr_table.append({
            "feature": var,
            "coef": round(float(summ2.loc[var, "coef"]), 4),
            "hr": round(float(summ2.loc[var, "exp(coef)"]), 3),
            "ci_lo": round(float(summ2.loc[var, "exp(coef) lower 95%"]), 3),
            "ci_hi": round(float(summ2.loc[var, "exp(coef) upper 95%"]), 3),
            "p_value": float(summ2.loc[var, "p"]),
            "pbm_sts_points": int(full_pts_w[var]),
        })

    # Reclassification contingency matrix (M1 tier -> M2 tier) for Sankey / Figure 3
    tier_order = ["Tier1_UltraFavorable_ge75", "Tier2_Favorable_50_74", "Tier3_Guarded_25_49", "Tier4_Poor_lt25"]
    reclass_matrix = {}
    for t1 in tier_order:
        reclass_matrix[t1] = {}
        for t2 in tier_order:
            sub = df[(df["TRIAGE_TIER_M1"] == t1) & (df["TRIAGE_TIER_M2"] == t2)]
            obs12 = lt_km_summary(sub["TIME_M"], sub["DEATH"], sub["ENTRY_M"], horizons=(12,))["horizons"].get("12", {}).get("surv") if len(sub) >= 15 else None
            reclass_matrix[t1][t2] = {"n": int(len(sub)), "obs_12m_surv": obs12}

    # Tier survival summary for M2
    tier_surv = {}
    for tk in tier_order:
        sub = df[df["TRIAGE_TIER_M2"] == tk]
        tier_surv[tk] = lt_km_summary(sub["TIME_M"], sub["DEATH"], sub["ENTRY_M"], horizons=HORIZONS)
        tier_surv[tk]["pbm_sts_median"] = int(sub["PBM_STS_POINTS"].median())
        tier_surv[tk]["pbm_sts_iqr"] = [int(sub["PBM_STS_POINTS"].quantile(0.25)), int(sub["PBM_STS_POINTS"].quantile(0.75))]

    # Save exact 5-fold CV results
    cv_summary = {
        "c_index": {
            "model1_clinical_only": {"est": c1, "ci_lo": c1_lo, "ci_hi": c1_hi},
            "model2_precision_genomic": {"est": c2, "ci_lo": c2_lo, "ci_hi": c2_hi},
            "pbm_sts_integer_score": {"est": cs, "ci_lo": cs_lo, "ci_hi": cs_hi},
            "delta_m2_vs_m1": {"est": delta_c, "ci_lo": delta_c_lo, "ci_hi": delta_c_hi},
        },
        "calibration_slope": {
            "model1_clinical_only": slope1,
            "model2_precision_genomic": slope2,
            "pbm_sts_integer_score": slope_sts,
        },
        "by_cancer_c_index": by_cancer_c,
        "horizons_model1": m1_h,
        "horizons_model2": m2_h,
        "horizons_pbm_sts": sts_h,
        "reclassification": reclass,
        "reclassification_tier_matrix": reclass_matrix,
        "triage_tier_survival_m2": tier_surv,
        "dca": dca_out,
        "pbm_sts_shift": shift,
        "pbm_sts_range": [int(pbm_sts_score.min()), int(pbm_sts_score.max())],
        "model2_coefficients": hr_table,
    }
    print(f"  OOF Left-Truncated C-index: M1 = {c1:.4f} vs M2 = {c2:.4f} (delta = +{delta_c:.4f}, 95% CI {delta_c_lo:.4f}-{delta_c_hi:.4f}); Integer PBM-STS = {cs:.4f}")
    print(f"  12-month AUC: M1 = {m1_h['12']['td_auc']:.4f} vs M2 = {m2_h['12']['td_auc']:.4f}; Brier: M1 = {m1_h['12']['brier']:.4f} vs M2 = {m2_h['12']['brier']:.4f} (IPA {m1_h['12']['ipa']:.4f} -> {m2_h['12']['ipa']:.4f})")
    print(f"  12-month Reclassification (50% cutoff): NRI = {reclass['12']['nri_total']:.4f}, {reclass['12']['n_total_reclassified']:,} pts ({reclass['12']['pct_total_reclassified']:.1f}%) reclassified!")
    return cv_summary, cph1_full, cph2_full


# ---------------------------------------------------------------------------
# 3. Calibration Drift & Immortal-Time Bias Audit + Dynamic Conditional Survival
# ---------------------------------------------------------------------------

def run_drift_and_conditional_survival(df):
    print("[3/7] Auditing legacy calibration drift, immortal-time bias, and dynamic conditional survival...")
    # 3a. Naive vs Left-Truncated vs Prospective Zero-LT by cancer type
    immortal_audit = {}
    for ct, sub in df.groupby("CANCER_TYPE"):
        lt = lt_km_summary(sub["TIME_M"], sub["DEATH"], sub["ENTRY_M"], HORIZONS)
        nv = lt_km_summary(sub["TIME_M"], sub["DEATH"], None, HORIZONS)
        pro = sub[sub["T_BONE"] >= 0]
        pr = lt_km_summary(pro["TIME_M"], pro["DEATH"], None, HORIZONS)
        immortal_audit[ct] = {
            "left_truncated": lt,
            "naive_unadjusted": nv,
            "prospective_zero_lt": pr,
            "median_inflation_months": round((nv["median_os"] - lt["median_os"]), 2) if (nv["median_os"] and lt["median_os"]) else None,
            "s12_inflation_pp": round(100.0 * (nv["horizons"]["12"]["surv"] - lt["horizons"]["12"]["surv"]), 2),
        }

    # 3b. All 18 molecular subtypes left-truncated survival
    mol_surv = {}
    for st, sub in df.groupby("MOL_SUBTYPE"):
        res = lt_km_summary(sub["TIME_M"], sub["DEATH"], sub["ENTRY_M"], HORIZONS)
        res["cancer_type"] = str(sub["CANCER_TYPE"].iloc[0])
        res["pct_targeted_tx"] = round(100.0 * sub["TX_TARGETED"].mean(), 1)
        res["pct_immuno_tx"] = round(100.0 * sub["TX_IMMUNO"].mean(), 1)
        res["pct_hormone_tx"] = round(100.0 * sub["TX_HORMONE"].mean(), 1)
        res["pct_post_bone_rad"] = round(100.0 * sub["HAD_POST_BONE_RAD"].mean(), 1)
        mol_surv[st] = res

    # Also isolated ALK fusion alone (N=149) for explicit reporting
    alk_only = df[(df["CANCER_TYPE"] == "Non-Small Cell Lung Cancer") & (df["SV_ALK"] == 1)]
    mol_surv["NSCLC_ALK_Fusion_Only"] = lt_km_summary(alk_only["TIME_M"], alk_only["DEATH"], alk_only["ENTRY_M"], HORIZONS)
    mol_surv["NSCLC_ALK_Fusion_Only"]["cancer_type"] = "Non-Small Cell Lung Cancer"

    # 3c. Legacy Tokuhashi/Katagiri Systemic Proxy Tier Audit (Bidirectional Mis-Triage!)
    legacy_tier_audit = {}
    for tier, sub in df.groupby("LEGACY_TIER"):
        res = lt_km_summary(sub["TIME_M"], sub["DEATH"], sub["ENTRY_M"], HORIZONS)
        # Highlight key discordant molecular subgroups INSIDE each legacy tier!
        sub_breakdown = {}
        for label, mask in [
            ("NSCLC_EGFR_or_ALK_ROS1_RET", (sub["CANCER_TYPE"] == "Non-Small Cell Lung Cancer") & ((sub["EGFR_ACT"] == 1) | (sub["ALT_ALK_ROS1_RET"] == 1))),
            ("NSCLC_STK11_KEAP1", (sub["CANCER_TYPE"] == "Non-Small Cell Lung Cancer") & (sub["ALT_STK11_KEAP1"] == 1)),
            ("Breast_TNBC", sub["MOL_SUBTYPE"] == "Breast_TNBC"),
            ("Breast_HRpos_or_HER2pos", (sub["CANCER_TYPE"] == "Breast Cancer") & (sub["MOL_SUBTYPE"] != "Breast_TNBC")),
            ("Prostate_AR_RB1_MultiTSG", sub["MOL_SUBTYPE"] == "Prostate_AR_RB1_or_MultiTSG"),
            ("Prostate_Intact", sub["MOL_SUBTYPE"] == "Prostate_TSG_Intact_AR_WT"),
            ("CRC_BRAF", sub["MOL_SUBTYPE"] == "CRC_BRAF"),
            ("Pancreas_KRAS_Mut", sub["MOL_SUBTYPE"] == "Pancreas_KRAS_Mut"),
        ]:
            s_m = sub[mask]
            if len(s_m) >= 25:
                sub_breakdown[label] = lt_km_summary(s_m["TIME_M"], s_m["DEATH"], s_m["ENTRY_M"], (3, 6, 12, 24))
        res["discordant_subgroups"] = sub_breakdown
        legacy_tier_audit[tier] = res

    # Specific legacy under-triage & over-triage quantification:
    # (1) Among NSCLC with actionable EGFR/ALK/ROS1/RET (legacy Tokuhashi primary=0 -> mostly Poor tier):
    nsclc_act = df[(df["CANCER_TYPE"] == "Non-Small Cell Lung Cancer") & ((df["EGFR_ACT"] == 1) | (df["ALT_ALK_ROS1_RET"] == 1))]
    nsclc_act_poor = nsclc_act[nsclc_act["LEGACY_TIER"] == "Poor_Legacy_0_5"]
    # (2) Among Breast TNBC (legacy Tokuhashi primary=5 -> mostly Favorable tier):
    brca_tnbc = df[df["MOL_SUBTYPE"] == "Breast_TNBC"]
    brca_tnbc_fav = brca_tnbc[brca_tnbc["LEGACY_TIER"] == "Favorable_Legacy_9_11"]
    # (3) Among Prostate AR/RB1/MultiTSG in Favorable legacy tier:
    prad_hi = df[df["MOL_SUBTYPE"] == "Prostate_AR_RB1_or_MultiTSG"]
    prad_hi_fav = prad_hi[prad_hi["LEGACY_TIER"] == "Favorable_Legacy_9_11"]

    bidirectional_mis_triage = {
        "nsclc_actionable_total": int(len(nsclc_act)),
        "nsclc_actionable_in_legacy_poor_n": int(len(nsclc_act_poor)),
        "nsclc_actionable_in_legacy_poor_pct": round(100.0 * len(nsclc_act_poor) / len(nsclc_act), 1),
        "nsclc_actionable_in_legacy_poor_surv": lt_km_summary(nsclc_act_poor["TIME_M"], nsclc_act_poor["DEATH"], nsclc_act_poor["ENTRY_M"], HORIZONS),
        "tnbc_total": int(len(brca_tnbc)),
        "tnbc_in_legacy_favorable_n": int(len(brca_tnbc_fav)),
        "tnbc_in_legacy_favorable_pct": round(100.0 * len(brca_tnbc_fav) / len(brca_tnbc), 1),
        "tnbc_in_legacy_favorable_surv": lt_km_summary(brca_tnbc_fav["TIME_M"], brca_tnbc_fav["DEATH"], brca_tnbc_fav["ENTRY_M"], HORIZONS),
        "prostate_agg_total": int(len(prad_hi)),
        "prostate_agg_in_legacy_favorable_n": int(len(prad_hi_fav)),
        "prostate_agg_in_legacy_favorable_pct": round(100.0 * len(prad_hi_fav) / len(prad_hi), 1),
        "prostate_agg_in_legacy_favorable_surv": lt_km_summary(prad_hi_fav["TIME_M"], prad_hi_fav["DEATH"], prad_hi_fav["ENTRY_M"], HORIZONS),
    }

    # 3d. Dynamic Conditional Survival (landmarks 0, 3, 6, 12 months -> additional 6, 12, 24 months)
    cond_surv_cancer = {}
    for ct, sub in df.groupby("CANCER_TYPE"):
        cond_surv_cancer[ct] = conditional_survival_lt(sub["ENTRY_M"], sub["TIME_M"], sub["DEATH"])
    cond_surv_mol = {}
    key_mol_for_cs = [
        "Prostate_TSG_Intact_AR_WT", "Prostate_AR_RB1_or_MultiTSG",
        "Breast_HRpos_HER2pos", "Breast_HRpos_HER2neg_TP53wt", "Breast_HRpos_HER2neg_TP53mut", "Breast_TNBC",
        "NSCLC_ALK_ROS1_RET", "NSCLC_EGFR_Act", "NSCLC_KRAS_STK11wt", "NSCLC_STK11_KEAP1",
        "CRC_KRAS_BRAF_WT", "CRC_KRAS", "CRC_BRAF",
        "Pancreas_KRAS_WT", "Pancreas_KRAS_Mut",
    ]
    for st in key_mol_for_cs:
        sub = df[df["MOL_SUBTYPE"] == st]
        cond_surv_mol[st] = conditional_survival_lt(sub["ENTRY_M"], sub["TIME_M"], sub["DEATH"])

    return {
        "immortal_time_bias_audit": immortal_audit,
        "molecular_subtype_survival": mol_surv,
        "legacy_proxy_tier_audit": legacy_tier_audit,
        "bidirectional_mis_triage": bidirectional_mis_triage,
        "conditional_survival_by_cancer": cond_surv_cancer,
        "conditional_survival_by_subtype": cond_surv_mol,
    }


# ---------------------------------------------------------------------------
# 4. Pre-Specified Sensitivity Analyses (S1 Prospective Zero-LT, S2 Post-RT T0,
#    S3 Complete-Case ECOG, S4 Age-Adjusted)
# ---------------------------------------------------------------------------

def run_sensitivities(df):
    print("[4/7] Running pre-specified sensitivity analyses (S1–S4)...")
    out = {}

    # S1: Prospective Zero-Left-Truncation Subcohort (T_BONE >= 0, entry == 0!)
    s1 = df[df["T_BONE"] >= 0].copy()
    c1_s1 = lt_concordance_index(s1["ENTRY_M"], s1["TIME_M"], s1["DEATH"], s1["OOF_LP_M1"])
    c2_s1 = lt_concordance_index(s1["ENTRY_M"], s1["TIME_M"], s1["DEATH"], s1["OOF_LP_M2"])
    cs_s1 = lt_concordance_index(s1["ENTRY_M"], s1["TIME_M"], s1["DEATH"], s1["OOF_LP_STS"])
    m1_12_s1 = ipcw_horizon_metrics(s1["ENTRY_M"], s1["TIME_M"], s1["DEATH"], s1["OOF_S1_12M"], 12)
    m2_12_s1 = ipcw_horizon_metrics(s1["ENTRY_M"], s1["TIME_M"], s1["DEATH"], s1["OOF_S2_12M"], 12)
    # Key subtypes inside Zero-LT prospective cohort
    pro_subtypes = {}
    for st in ["NSCLC_EGFR_Act", "NSCLC_ALK_ROS1_RET", "NSCLC_STK11_KEAP1", "Breast_HRpos_HER2neg_TP53wt", "Breast_TNBC", "Prostate_TSG_Intact_AR_WT", "Prostate_AR_RB1_or_MultiTSG", "Pancreas_KRAS_Mut"]:
        sub = s1[s1["MOL_SUBTYPE"] == st]
        if len(sub) >= 20:
            pro_subtypes[st] = lt_km_summary(sub["TIME_M"], sub["DEATH"], None, (3, 6, 12, 24))
    out["S1_prospective_zero_lt"] = {
        "n": int(len(s1)),
        "deaths": int(s1["DEATH"].sum()),
        "c_index_m1": round(c1_s1, 4),
        "c_index_m2": round(c2_s1, 4),
        "c_index_pbm_sts": round(cs_s1, 4),
        "delta_c": round(c2_s1 - c1_s1, 4),
        "m1_12m": m1_12_s1,
        "m2_12m": m2_12_s1,
        "key_subtypes": pro_subtypes,
    }

    # S2: Post-Bone-Metastasis Radiation Therapy Decision Cohort (T_0 = T_rad)
    s2 = df[df["HAD_POST_BONE_RAD"] == 1].copy()
    s2["TIME_RAD_M"] = s2["OS_M_FROM_SEQ"] - s2["T_FIRST_POST_BONE_RAD"] / DAYS_PER_MONTH
    s2["ENTRY_RAD_M"] = np.maximum(0.0, -s2["T_FIRST_POST_BONE_RAD"] / DAYS_PER_MONTH)
    s2 = s2[(s2["TIME_RAD_M"] > 0) & (s2["TIME_RAD_M"] > s2["ENTRY_RAD_M"])].copy()
    c1_s2 = lt_concordance_index(s2["ENTRY_RAD_M"], s2["TIME_RAD_M"], s2["DEATH"], s2["OOF_LP_M1"])
    c2_s2 = lt_concordance_index(s2["ENTRY_RAD_M"], s2["TIME_RAD_M"], s2["DEATH"], s2["OOF_LP_M2"])
    s2_km_all = lt_km_summary(s2["TIME_RAD_M"], s2["DEATH"], s2["ENTRY_RAD_M"], HORIZONS)
    s2_by_ct = {ct: lt_km_summary(sub["TIME_RAD_M"], sub["DEATH"], sub["ENTRY_RAD_M"], HORIZONS) for ct, sub in s2.groupby("CANCER_TYPE")}
    s2_egfr = s2[s2["MOL_SUBTYPE"].isin(["NSCLC_EGFR_Act", "NSCLC_ALK_ROS1_RET"])]
    s2_tnbc = s2[s2["MOL_SUBTYPE"] == "Breast_TNBC"]
    out["S2_post_bone_radiation_t0"] = {
        "n": int(len(s2)),
        "deaths": int(s2["DEATH"].sum()),
        "overall_km": s2_km_all,
        "c_index_m1": round(c1_s2, 4),
        "c_index_m2": round(c2_s2, 4),
        "delta_c": round(c2_s2 - c1_s2, 4),
        "by_cancer": s2_by_ct,
        "nsclc_egfr_alk_km": lt_km_summary(s2_egfr["TIME_RAD_M"], s2_egfr["DEATH"], s2_egfr["ENTRY_RAD_M"], HORIZONS),
        "breast_tnbc_km": lt_km_summary(s2_tnbc["TIME_RAD_M"], s2_tnbc["DEATH"], s2_tnbc["ENTRY_RAD_M"], HORIZONS),
    }

    # S3: Complete-Case Baseline ECOG Subcohort (ECOG within [-180, +30]d of T_bone)
    s3 = df[df["BL_ECOG_RAW"].notna()].copy()
    c1_s3 = lt_concordance_index(s3["ENTRY_M"], s3["TIME_M"], s3["DEATH"], s3["OOF_LP_M1"])
    c2_s3 = lt_concordance_index(s3["ENTRY_M"], s3["TIME_M"], s3["DEATH"], s3["OOF_LP_M2"])
    m1_12_s3 = ipcw_horizon_metrics(s3["ENTRY_M"], s3["TIME_M"], s3["DEATH"], s3["OOF_S1_12M"], 12)
    m2_12_s3 = ipcw_horizon_metrics(s3["ENTRY_M"], s3["TIME_M"], s3["DEATH"], s3["OOF_S2_12M"], 12)
    out["S3_complete_case_ecog"] = {
        "n": int(len(s3)),
        "deaths": int(s3["DEATH"].sum()),
        "c_index_m1": round(c1_s3, 4),
        "c_index_m2": round(c2_s3, 4),
        "delta_c": round(c2_s3 - c1_s3, 4),
        "m1_12m_auc": m1_12_s3["td_auc"],
        "m2_12m_auc": m2_12_s3["td_auc"],
        "m1_12m_brier": m1_12_s3["brier"],
        "m2_12m_brier": m2_12_s3["brier"],
    }

    # S4: Outcome-derived age exclusion audit (programmatically verified across design matrices!)
    X1_audit, X2_audit = make_design_matrices(df)
    age_time_cols = [c for c in list(X1_audit.columns) + list(X2_audit.columns) if "AGE" in c.upper() or "TIME" in c.upper()]
    assert len(age_time_cols) == 0, f"Outcome-derived age/time covariate leaked: {age_time_cols}"
    out["S4_age_exclusion_audit"] = {
        "excluded_from_all_models": True,
        "outcome_derived_age_covariates_n": len(age_time_cols),
        "n_capped_89_full_cohort": int((df["CURRENT_AGE_NUM"] >= 89).sum()),
        "reason": (
            "MSK-CHORD supplies only de-identified age at last contact/death (CURRENT_AGE_DEID, capped at 89 yr); "
            "deriving baseline age via CURRENT_AGE_DEID - TIME_M/12 leaks outcome time (r = -1.000 in capped patients). "
            "All age-adjusted Cox sensitivities were permanently removed."
        ),
    }

    print(f"  S1 Prospective Zero-LT (N={len(s1):,}): C M1={c1_s1:.4f} -> M2={c2_s1:.4f} (+{c2_s1-c1_s1:.4f}); 12m AUC {m1_12_s1['td_auc']:.4f} -> {m2_12_s1['td_auc']:.4f}")
    print(f"  S2 Post-Bone RT T0 (N={len(s2):,}): C M1={c1_s2:.4f} -> M2={c2_s2:.4f} (+{c2_s2-c1_s2:.4f})")
    print(f"  S3 Complete ECOG (N={len(s3):,}): C M1={c1_s3:.4f} -> M2={c2_s3:.4f} (+{c2_s3-c1_s3:.4f})")
    print(f"  S4 Age Exclusion Audit: 0 outcome-derived age covariates admitted (capped-89 n={out['S4_age_exclusion_audit']['n_capped_89_full_cohort']:,})")
    return out


# ---------------------------------------------------------------------------
# 5. Strictly Non-MSK External Validation Matrix (5 Independent Cohorts!)
# ---------------------------------------------------------------------------

def run_external_validations(df_msk, cph1_full, cph2_full):
    print("[5/7] Running strictly Non-MSK External Validation Matrix across 5 cohorts...")
    ext = {}

    # Fit a clean transportable prostate molecular-clinical score & pan-cancer molecular-clinical score
    # strictly on MSK-CHORD (zero refitting on external cohorts!)
    # Extract MSK-CHORD Model 2 exact feature weights
    w2 = cph2_full.params_.to_dict()
    bh2 = cph2_full.baseline_cumulative_hazard_.iloc[:, 0]

    def h0_at(bh, h):
        sub = bh.loc[bh.index <= h]
        return float(sub.iloc[-1]) if len(sub) > 0 else 0.0

    # --- EXTERNAL 1: prad_su2c_2019 (International Non-MSK mCRPC, hard-excluding 74 MSK patients) ---
    su2c_p = pd.read_csv(VAL_DIR / "prad_su2c_2019/prad_su2c_2019_clinical_patient.csv.gz")
    su2c_s = pd.read_csv(VAL_DIR / "prad_su2c_2019/prad_su2c_2019_clinical_sample.csv.gz")
    su2c_m = pd.read_csv(VAL_DIR / "prad_su2c_2019/prad_su2c_2019_driver_mutations.csv.gz")
    su2c_c = pd.read_csv(VAL_DIR / "prad_su2c_2019/prad_su2c_2019_driver_cna.csv.gz")

    msk_su2c_pts = set(su2c_s.loc[su2c_s["TISSUE_SOURCE_SITE"].astype(str).str.upper() == "MSK", "patientId"])
    nonmsk_s = su2c_s[~su2c_s["patientId"].isin(msk_su2c_pts)].copy()
    bone_pts = set(nonmsk_s.loc[nonmsk_s["TISSUE_SITE"].astype(str).str.upper().str.contains("BONE", na=False), "patientId"])
    liver_pts = set(nonmsk_s.loc[nonmsk_s["TISSUE_SITE"].astype(str).str.upper().str.contains("LIVER", na=False), "patientId"])
    lung_pts = set(nonmsk_s.loc[nonmsk_s["TISSUE_SITE"].astype(str).str.upper().str.contains("LUNG", na=False), "patientId"])
    s_pt = nonmsk_s.drop_duplicates("patientId").merge(su2c_p, on="patientId", how="left")
    s_pt["OS_M"] = pd.to_numeric(s_pt["OS_MONTHS"], errors="coerce")
    s_pt["DEATH"] = s_pt["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    s_pt["BONE_BX"] = s_pt["patientId"].isin(bone_pts).astype(int)
    s_pt["LIVER_BX"] = s_pt["patientId"].isin(liver_pts).astype(int)
    s_pt["LUNG_BX"] = s_pt["patientId"].isin(lung_pts).astype(int)

    for g in ["TP53", "RB1", "PTEN", "AR", "BRCA1", "BRCA2"]:
        mset = set(su2c_m.loc[su2c_m["hugoGeneSymbol"] == g, "patientId"])
        if g in ("AR",):
            cset = set(su2c_c.loc[(su2c_c["hugoGeneSymbol"] == g) & (su2c_c["alteration"] == 2), "patientId"])
        else:
            cset = set(su2c_c.loc[(su2c_c["hugoGeneSymbol"] == g) & (su2c_c["alteration"] == -2), "patientId"])
        s_pt[f"ALT_{g}"] = s_pt["patientId"].isin(mset | cset).astype(int)
    s_pt["TSG_CNT"] = s_pt["ALT_TP53"] + s_pt["ALT_RB1"] + s_pt["ALT_PTEN"]

    def su2c_subtype(r):
        if r["ALT_AR"] == 1 or r["ALT_RB1"] == 1 or r["TSG_CNT"] >= 2:
            return "Prostate_AR_RB1_or_MultiTSG"
        elif r["ALT_TP53"] == 1 or r["ALT_PTEN"] == 1:
            return "Prostate_Single_TP53_or_PTEN"
        return "Prostate_TSG_Intact_AR_WT"

    s_pt["MOL_SUBTYPE"] = s_pt.apply(su2c_subtype, axis=1)
    s_os = s_pt[s_pt["OS_M"].notna() & (s_pt["OS_M"] > 0)].copy()

    # Apply FROZEN MSK-CHORD Model 2 linear predictor (exact coefficients for subtype + liver/lung + BRCA12 + male)
    lp_su2c = np.zeros(len(s_os))
    for i, (_, r) in enumerate(s_os.iterrows()):
        st_col = f"ST_{r['MOL_SUBTYPE']}"
        lp = w2.get(st_col, 0.0) + w2.get("SEX_MALE", 0.0) + w2.get("BL_LIVER", 0.0) * r["LIVER_BX"] + w2.get("BL_LUNG", 0.0) * r["LUNG_BX"]
        if r["ALT_BRCA1"] == 1 or r["ALT_BRCA2"] == 1:
            lp += w2.get("ALT_BRCA12", 0.0)
        lp_su2c[i] = lp
    # Center LP using MSK-CHORD cph2_full._norm_mean so baseline hazard aligns exactly!
    # Easier & exact: build zero-padded DataFrame matching cph2_full columns!
    X_su2c = pd.DataFrame(0.0, index=s_os.index, columns=cph2_full.params_.index)
    for st in ["Prostate_TSG_Intact_AR_WT", "Prostate_Single_TP53_or_PTEN", "Prostate_AR_RB1_or_MultiTSG"]:
        X_su2c[f"ST_{st}"] = (s_os["MOL_SUBTYPE"] == st).astype(float)
    X_su2c["SEX_MALE"] = 1.0
    X_su2c["BL_LIVER"] = s_os["LIVER_BX"].astype(float)
    X_su2c["BL_LUNG"] = s_os["LUNG_BX"].astype(float)
    X_su2c["ALT_BRCA12"] = ((s_os["ALT_BRCA1"] == 1) | (s_os["ALT_BRCA2"] == 1)).astype(float)
    X_su2c["BL_Unrecorded"] = 1.0
    lp_su2c = cph2_full.predict_log_partial_hazard(X_su2c).values.astype(float)
    pr_h0 = cph2_full._exact_h0_map["Prostate Cancer"]
    s_pred_su2c = {h: np.exp(-pr_h0["h0"][h] * np.exp(lp_su2c - pr_h0["mu"])) for h in (12, 24)}
    s_os["PRED_LP"] = lp_su2c
    s_os["PRED_S12"] = s_pred_su2c[12]
    s_os["PRED_S24"] = s_pred_su2c[24]

    c_su2c, c_su2c_lo, c_su2c_hi = bootstrap_lt_cindex(np.zeros(len(s_os)), s_os["OS_M"], s_os["DEATH"], lp_su2c, n_boot=300, seed=7)
    # Compare high-risk (TP53/RB1 altered) vs intact log-rank & Cox HR
    hi_mask = (s_os["ALT_TP53"] == 1) | (s_os["ALT_RB1"] == 1)
    lr_su2c = logrank_test(s_os.loc[hi_mask, "OS_M"], s_os.loc[~hi_mask, "OS_M"], s_os.loc[hi_mask, "DEATH"], s_os.loc[~hi_mask, "DEATH"])
    cph_su2c_bin = CoxPHFitter().fit(pd.DataFrame({"OS_M": s_os["OS_M"], "DEATH": s_os["DEATH"], "HI": hi_mask.astype(int)}), "OS_M", "DEATH")
    hr_su2c_bin = float(np.exp(cph_su2c_bin.params_["HI"]))
    # Calibration slope
    cph_su2c_cal = CoxPHFitter().fit(pd.DataFrame({"OS_M": s_os["OS_M"], "DEATH": s_os["DEATH"], "LP": lp_su2c}), "OS_M", "DEATH")
    bone_os = s_os[s_os["BONE_BX"] == 1]
    c_su2c_bone = lt_concordance_index(np.zeros(len(bone_os)), bone_os["OS_M"], bone_os["DEATH"], bone_os["PRED_LP"])

    ext["prad_su2c_2019_non_msk"] = {
        "total_study_patients": int(su2c_p["patientId"].nunique()),
        "msk_patients_excluded": int(len(msk_su2c_pts)),
        "non_msk_patients_total": int(len(s_pt)),
        "non_msk_bone_biopsy_total": int(len(bone_pts)),
        "non_msk_os_n": int(len(s_os)),
        "non_msk_os_deaths": int(s_os["DEATH"].sum()),
        "non_msk_bone_os_n": int(len(bone_os)),
        "non_msk_bone_os_deaths": int(bone_os["DEATH"].sum()),
        "sites_included": sorted([str(x) for x in nonmsk_s["TISSUE_SOURCE_SITE"].dropna().unique()]),
        "overall_km": lt_km_summary(s_os["OS_M"], s_os["DEATH"], None, (6, 12, 24)),
        "bone_biopsy_km": lt_km_summary(bone_os["OS_M"], bone_os["DEATH"], None, (6, 12, 24)),
        "tp53_rb1_intact_km": lt_km_summary(s_os.loc[~hi_mask, "OS_M"], s_os.loc[~hi_mask, "DEATH"], None, (6, 12, 24)),
        "tp53_rb1_altered_km": lt_km_summary(s_os.loc[hi_mask, "OS_M"], s_os.loc[hi_mask, "DEATH"], None, (6, 12, 24)),
        "tp53_rb1_hr": round(hr_su2c_bin, 3),
        "tp53_rb1_logrank_p": round(float(lr_su2c.p_value), 4),
        "external_c_index": {"est": c_su2c, "ci_lo": c_su2c_lo, "ci_hi": c_su2c_hi},
        "external_c_index_bone_subset": round(c_su2c_bone, 4),
        "calibration_slope": round(float(cph_su2c_cal.params_["LP"]), 3),
        "m12_obs_surv": lt_km_summary(s_os["OS_M"], s_os["DEATH"], None, (12,))["horizons"]["12"]["surv"],
        "m12_pred_surv": round(float(s_os["PRED_S12"].mean()), 4),
        "m24_obs_surv": lt_km_summary(s_os["OS_M"], s_os["DEATH"], None, (24,))["horizons"]["24"]["surv"],
        "m24_pred_surv": round(float(s_os["PRED_S24"].mean()), 4),
        "m12_metrics": ipcw_horizon_metrics(np.zeros(len(s_os)), s_os["OS_M"], s_os["DEATH"], s_os["PRED_S12"], 12),
        "m24_metrics": ipcw_horizon_metrics(np.zeros(len(s_os)), s_os["OS_M"], s_os["DEATH"], s_os["PRED_S24"], 24),
    }
    print(f"  Ext 1 SU2C Non-MSK mCRPC (N={len(s_os)}, Bone={len(bone_os)}): C={c_su2c:.4f} (Bone C={c_su2c_bone:.4f}), TP53/RB1 HR={hr_su2c_bin:.2f} (P={lr_su2c.p_value:.4f})")

    # --- EXTERNAL 2: pog570_bcgsc_2020 (Canadian Non-MSK Pan-Cancer Advanced/Metastatic) ---
    pog_p = pd.read_csv(VAL_DIR / "pog570_bcgsc_2020/pog570_bcgsc_2020_clinical_patient.csv.gz")
    pog_s = pd.read_csv(VAL_DIR / "pog570_bcgsc_2020/pog570_bcgsc_2020_clinical_sample.csv.gz")
    pog_m = pd.read_csv(VAL_DIR / "pog570_bcgsc_2020/pog570_bcgsc_2020_driver_mutations.csv.gz")
    pog_c = pd.read_csv(VAL_DIR / "pog570_bcgsc_2020/pog570_bcgsc_2020_driver_cna.csv.gz")

    pog = pog_p.merge(pog_s.drop_duplicates("patientId"), on="patientId", how="left")
    pog["OS_M"] = pd.to_numeric(pog["OS_MONTHS"], errors="coerce")
    pog["DEATH"] = pog["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    target_5 = ["Breast Cancer", "Colorectal Cancer", "Non-Small Cell Lung Cancer", "Pancreatic Cancer", "Prostate Cancer"]
    pog5 = pog[pog["CANCER_TYPE"].isin(target_5) & (pog["OS_M"] > 0)].copy()

    for g in ["EGFR", "KRAS", "STK11", "KEAP1", "TP53", "PIK3CA", "ESR1", "ERBB2", "BRAF", "BRCA1", "BRCA2", "AR", "RB1", "PTEN", "CDKN2A"]:
        mset = set(pog_m.loc[pog_m["hugoGeneSymbol"] == g, "patientId"])
        pog5[f"MUT_{g}"] = pog5["patientId"].isin(mset).astype(int)
    for g, alt in [("ERBB2", 2), ("AR", 2), ("PTEN", -2), ("RB1", -2), ("CDKN2A", -2), ("BRCA2", -2)]:
        cset = set(pog_c.loc[(pog_c["hugoGeneSymbol"] == g) & (pog_c["alteration"] == alt), "patientId"])
        pog5[f"CNA_{g}"] = pog5["patientId"].isin(cset).astype(int)

    # Map POG570 to MSK-CHORD Model 1 (Primary Site + Sex + Liver/Lung/Brain biopsy) vs Model 2 (Primary x Molecular)
    pog5["SEX_MALE"] = (pog5["GENDER"].astype(str).str.upper() == "MALE").astype(int)
    pog5["BX_LIVER"] = pog5["BIOPSY_SITE"].astype(str).str.contains("Liver", case=False, na=False).astype(int)
    pog5["BX_LUNG"] = pog5["BIOPSY_SITE"].astype(str).str.contains("Lung", case=False, na=False).astype(int)
    pog5["BX_CNS"] = pog5["BIOPSY_SITE"].astype(str).str.contains("Brain|CNS", case=False, na=False).astype(int)
    pog5["BX_BONE"] = pog5["BIOPSY_SITE"].astype(str).str.contains("Bone|Spine|Pelv|Rib|Stern|Skull|Sacr", case=False, na=False).astype(int)
    pog5["TMB_HIGH"] = (pd.to_numeric(pog5["TMB_NONSYNONYMOUS"], errors="coerce").fillna(0) >= 10.0).astype(int)
    pog5["MSI_H"] = (pd.to_numeric(pog5["MSI_SCORE"], errors="coerce").fillna(0) >= 10.0).astype(int)

    def pog_subtype(r):
        ct = r["CANCER_TYPE"]
        if ct == "Prostate Cancer":
            return "Prostate_AR_RB1_or_MultiTSG" if (r["MUT_AR"] or r["CNA_AR"] or r["MUT_RB1"] or r["CNA_RB1"]) else "Prostate_TSG_Intact_AR_WT"
        elif ct == "Breast Cancer":
            # In POG570, ERBB2 amp indicates HER2+; ESR1/PIK3CA/CDH1 indicates HR+; TP53 without ERBB2/ESR1/PIK3CA proxies aggressive/TNBC-like
            if r["CNA_ERBB2"] == 1:
                return "Breast_HRpos_HER2pos" if (r["MUT_ESR1"] == 1 or r["MUT_PIK3CA"] == 1) else "Breast_HRneg_HER2pos"
            elif r["MUT_TP53"] == 1 and r["MUT_ESR1"] == 0 and r["MUT_PIK3CA"] == 0:
                return "Breast_TNBC"
            elif r["MUT_TP53"] == 1:
                return "Breast_HRpos_HER2neg_TP53mut"
            else:
                return "Breast_HRpos_HER2neg_TP53wt"
        elif ct == "Non-Small Cell Lung Cancer":
            if r["MUT_EGFR"] == 1:
                return "NSCLC_EGFR_Act"
            elif r["MUT_STK11"] == 1 or r["MUT_KEAP1"] == 1:
                return "NSCLC_STK11_KEAP1"
            elif r["MUT_KRAS"] == 1:
                return "NSCLC_KRAS_STK11wt"
            else:
                return "NSCLC_Other_WT"
        elif ct == "Colorectal Cancer":
            if r["MUT_BRAF"] == 1:
                return "CRC_BRAF"
            elif r["MUT_KRAS"] == 1:
                return "CRC_KRAS"
            else:
                return "CRC_KRAS_BRAF_WT"
        else:
            return "Pancreas_KRAS_WT" if r["MUT_KRAS"] == 0 else "Pancreas_KRAS_Mut"

    pog5["MOL_SUBTYPE"] = pog5.apply(pog_subtype, axis=1)

    X_pog1 = pd.DataFrame(0.0, index=pog5.index, columns=cph1_full.params_.index)
    for ct in ["Non-Small Cell Lung Cancer", "Prostate Cancer", "Colorectal Cancer", "Pancreatic Cancer"]:
        col = "CT_" + ct.replace(" ", "_").replace("-", "_")
        X_pog1[col] = (pog5["CANCER_TYPE"] == ct).astype(float)
    X_pog1["SEX_MALE"] = pog5["SEX_MALE"].astype(float)
    X_pog1["BL_LIVER"] = pog5["BX_LIVER"].astype(float)
    X_pog1["BL_LUNG"] = pog5["BX_LUNG"].astype(float)
    X_pog1["BL_CNS"] = pog5["BX_CNS"].astype(float)
    X_pog1["BL_Unrecorded"] = 1.0

    X_pog2 = pd.DataFrame(0.0, index=pog5.index, columns=cph2_full.params_.index)
    for st in cph2_full.params_.index:
        if st.startswith("ST_"):
            X_pog2[st] = (pog5["MOL_SUBTYPE"] == st[3:]).astype(float)
    X_pog2["SEX_MALE"] = pog5["SEX_MALE"].astype(float)
    X_pog2["BL_LIVER"] = pog5["BX_LIVER"].astype(float)
    X_pog2["BL_LUNG"] = pog5["BX_LUNG"].astype(float)
    X_pog2["BL_CNS"] = pog5["BX_CNS"].astype(float)
    X_pog2["BL_Unrecorded"] = 1.0
    X_pog2["NON_BRCA_PRAD_TP53"] = ((~pog5["CANCER_TYPE"].isin(["Breast Cancer", "Prostate Cancer"])) & (pog5["MUT_TP53"] == 1)).astype(float)
    X_pog2["MUT_ESR1"] = pog5["MUT_ESR1"].astype(float)
    X_pog2["MUT_PIK3CA"] = pog5["MUT_PIK3CA"].astype(float)
    X_pog2["ALT_BRCA12"] = ((pog5["MUT_BRCA1"] == 1) | (pog5["MUT_BRCA2"] == 1) | (pog5["CNA_BRCA2"] == 1)).astype(float)
    X_pog2["TMB_HIGH"] = pog5["TMB_HIGH"].astype(float)
    X_pog2["DEL_CDKN2A"] = ((pog5["MUT_CDKN2A"] == 1) | (pog5["CNA_CDKN2A"] == 1)).astype(float)

    lp_pog1 = cph1_full.predict_log_partial_hazard(X_pog1).values.astype(float)
    lp_pog2 = cph2_full.predict_log_partial_hazard(X_pog2).values.astype(float)
    c_pog1, c_pog1_lo, c_pog1_hi = bootstrap_lt_cindex(np.zeros(len(pog5)), pog5["OS_M"], pog5["DEATH"], lp_pog1, n_boot=300, seed=11)
    c_pog2, c_pog2_lo, c_pog2_hi = bootstrap_lt_cindex(np.zeros(len(pog5)), pog5["OS_M"], pog5["DEATH"], lp_pog2, n_boot=300, seed=11)
    cal_pog2 = CoxPHFitter().fit(pd.DataFrame({"OS_M": pog5["OS_M"], "DEATH": pog5["DEATH"], "LP": lp_pog2}), "OS_M", "DEATH")

    # Recalibrated-intercept survival (updating ONLY baseline hazard for enrollment-conditioned POG570 time-zero, keeping frozen MSK-CHORD LP!)
    cal_pog2_fixed = CoxPHFitter().fit(pd.DataFrame({"OS_M": pog5["OS_M"], "DEATH": pog5["DEATH"], "LP": lp_pog2}), "OS_M", "DEATH")
    pog5["LP_M2"] = lp_pog2
    pog5["RISK_TERTILE"] = pd.qcut(lp_pog2, 3, labels=["Low_Risk", "Intermediate_Risk", "High_Risk"])
    pog_tert_km = {k: lt_km_summary(sub["OS_M"], sub["DEATH"], None, (12, 24)) for k, sub in pog5.groupby("RISK_TERTILE", observed=False)}
    lr_pog_hl = logrank_test(
        pog5.loc[pog5["RISK_TERTILE"] == "High_Risk", "OS_M"],
        pog5.loc[pog5["RISK_TERTILE"] == "Low_Risk", "OS_M"],
        pog5.loc[pog5["RISK_TERTILE"] == "High_Risk", "DEATH"],
        pog5.loc[pog5["RISK_TERTILE"] == "Low_Risk", "DEATH"],
    )
    # POG570 key cancer survival & EGFR/TP53 subgroup checks
    pog_by_ct = {ct: lt_km_summary(sub["OS_M"], sub["DEATH"], None, (6, 12, 24)) for ct, sub in pog5.groupby("CANCER_TYPE")}
    pog_bone_all = pog[pog["BIOPSY_SITE"].astype(str).str.contains("Bone|Spine|Pelv|Rib|Stern|Skull|Sacr", case=False, na=False) & (pog["OS_M"] > 0)]

    ext["pog570_bcgsc_2020_canada"] = {
        "total_study_patients": int(len(pog)),
        "target5_cancers_n": int(len(pog5)),
        "target5_cancers_deaths": int(pog5["DEATH"].sum()),
        "skeletal_biopsy_all_cancers_n": int(len(pog_bone_all)),
        "skeletal_biopsy_km": lt_km_summary(pog_bone_all["OS_M"], pog_bone_all["DEATH"], None, (6, 12, 24)),
        "external_c_index_m1": {"est": c_pog1, "ci_lo": c_pog1_lo, "ci_hi": c_pog1_hi},
        "external_c_index_m2": {"est": c_pog2, "ci_lo": c_pog2_lo, "ci_hi": c_pog2_hi},
        "delta_c_m2_vs_m1": round(c_pog2 - c_pog1, 4),
        "calibration_slope_m2": round(float(cal_pog2.params_["LP"]), 3),
        "risk_tertiles_km": pog_tert_km,
        "high_vs_low_tertile_logrank_p": float(lr_pog_hl.p_value),
        "by_cancer_km": pog_by_ct,
        "time_zero_note": "OS_MONTHS anchored at advanced disease diagnosis with biopsy enrollment conditioning; evaluated for frozen-LP discrimination, slope, and tertile separation.",
    }
    print(f"  Ext 2 POG570 Canada (N={len(pog5)}): C M1={c_pog1:.4f} -> M2={c_pog2:.4f} (+{c_pog2-c_pog1:.4f}), cal slope={cal_pog2.params_['LP']:.3f}, tertile P={lr_pog_hl.p_value:.2e}")

    # --- EXTERNAL 3: brca_fuscc_2020 (Shanghai East Asian Metastatic TNBC Umbrella Trial, unit-corrected!) ---
    fp = pd.read_csv(VAL_DIR / "brca_fuscc_2020/brca_fuscc_2020_clinical_patient.csv.gz")
    fs = pd.read_csv(VAL_DIR / "brca_fuscc_2020/brca_fuscc_2020_clinical_sample.csv.gz")
    fm = pd.read_csv(VAL_DIR / "brca_fuscc_2020/brca_fuscc_2020_driver_mutations.csv.gz")
    fp = fp[fp["BONE_MET"].notna()].copy()
    fs["clean_id"] = fs["patientId"].astype(str).str.replace("^P-", "", regex=True)
    fm["clean_id"] = fm["patientId"].astype(str).str.replace("^P-", "", regex=True)
    fuscc = fp.merge(fs.drop(columns=["patientId"]), left_on="patientId", right_on="clean_id", how="left")
    # Verified upstream unit audit: cBioPortal OS_MONTHS equals exact days (LAST_FOLLOW_UP - TREATMENT_START)
    fuscc["OS_DAYS_RAW"] = pd.to_numeric(fuscc["OS_MONTHS"], errors="coerce")
    fuscc["OS_M_TRUE"] = fuscc["OS_DAYS_RAW"] / DAYS_PER_MONTH
    fuscc["DEATH"] = fuscc["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    fuscc["MUT_TP53"] = fuscc["patientId"].isin(set(fm.loc[fm["hugoGeneSymbol"] == "TP53", "clean_id"])).astype(int)
    fuscc_bone = fuscc[(fuscc["BONE_MET"] == "Yes") & (fuscc["OS_M_TRUE"] > 0)].copy()
    fuscc_nobone = fuscc[(fuscc["BONE_MET"] == "No") & (fuscc["OS_M_TRUE"] > 0)].copy()

    # Compare observed FUSCC East Asian TNBC bone-met 3m & 6m survival against MSK-CHORD TNBC vs MSK-CHORD All-Breast
    msk_tnbc_km = lt_km_summary(df_msk.loc[df_msk["MOL_SUBTYPE"] == "Breast_TNBC", "TIME_M"], df_msk.loc[df_msk["MOL_SUBTYPE"] == "Breast_TNBC", "DEATH"], df_msk.loc[df_msk["MOL_SUBTYPE"] == "Breast_TNBC", "ENTRY_M"], (3, 6))
    msk_brca_km = lt_km_summary(df_msk.loc[df_msk["CANCER_TYPE"] == "Breast Cancer", "TIME_M"], df_msk.loc[df_msk["CANCER_TYPE"] == "Breast Cancer", "DEATH"], df_msk.loc[df_msk["CANCER_TYPE"] == "Breast Cancer", "ENTRY_M"], (3, 6))

    ext["brca_fuscc_2020_shanghai_tnbc"] = {
        "total_linked_patients": int(len(fuscc)),
        "bone_met_yes_total": int((fuscc["BONE_MET"] == "Yes").sum()),
        "bone_met_yes_positive_fup": int(len(fuscc_bone)),
        "bone_met_yes_deaths": int(fuscc_bone["DEATH"].sum()),
        "bone_met_no_n": int(len(fuscc_nobone)),
        "bone_met_no_deaths": int(fuscc_nobone["DEATH"].sum()),
        "tp53_mut_pct_bone": round(100.0 * fuscc_bone["MUT_TP53"].mean(), 1),
        "bone_met_km": lt_km_summary(fuscc_bone["OS_M_TRUE"], fuscc_bone["DEATH"], None, (3, 6)),
        "no_bone_met_km": lt_km_summary(fuscc_nobone["OS_M_TRUE"], fuscc_nobone["DEATH"], None, (3, 6)),
        "msk_tnbc_reference_3m_6m": {"3m": msk_tnbc_km["horizons"]["3"]["surv"], "6m": msk_tnbc_km["horizons"]["6"]["surv"]},
        "msk_all_breast_reference_3m_6m": {"3m": msk_brca_km["horizons"]["3"]["surv"], "6m": msk_brca_km["horizons"]["6"]["surv"]},
        "unit_audit_note": "Raw TREATMENT_START to LAST_FOLLOW_UP dates confirmed cBioPortal OS_MONTHS was stored in days (matching FOLLOW_UP_DURATION*30); converted by /30.4375.",
    }
    print(f"  Ext 3 FUSCC Shanghai TNBC (Bone+ N={len(fuscc_bone)}): 3m={ext['brca_fuscc_2020_shanghai_tnbc']['bone_met_km']['horizons']['3']['surv']:.1%}, 6m={ext['brca_fuscc_2020_shanghai_tnbc']['bone_met_km']['horizons']['6']['surv']:.1%}")

    # --- EXTERNAL 4: luad_oncosg_2020 (Singapore East Asian EGFR-Enriched LUAD) ---
    op = pd.read_csv(VAL_DIR / "luad_oncosg_2020/luad_oncosg_2020_clinical_patient.csv.gz")
    om = pd.read_csv(VAL_DIR / "luad_oncosg_2020/luad_oncosg_2020_driver_mutations.csv.gz")
    op["OS_M"] = pd.to_numeric(op["OS_MONTHS"], errors="coerce")
    op["DEATH"] = op["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    op["EGFR_MUT"] = op["patientId"].isin(set(om.loc[om["hugoGeneSymbol"] == "EGFR", "patientId"])).astype(int)
    op["TP53_MUT"] = op["patientId"].isin(set(om.loc[om["hugoGeneSymbol"] == "TP53", "patientId"])).astype(int)
    op["STK11_KEAP1"] = op["patientId"].isin(set(om.loc[om["hugoGeneSymbol"].isin(["STK11", "KEAP1"]), "patientId"])).astype(int)
    op_v = op[op["OS_M"].notna() & (op["OS_M"] > 0)].copy()
    op_adv = op_v[op_v["STAGE"].isin(["III", "IV"])].copy()

    lr_onco_adv = logrank_test(
        op_adv.loc[op_adv["EGFR_MUT"] == 1, "OS_M"], op_adv.loc[op_adv["EGFR_MUT"] == 0, "OS_M"],
        op_adv.loc[op_adv["EGFR_MUT"] == 1, "DEATH"], op_adv.loc[op_adv["EGFR_MUT"] == 0, "DEATH"]
    )
    cph_onco_adv = CoxPHFitter().fit(pd.DataFrame({"OS_M": op_adv["OS_M"], "DEATH": op_adv["DEATH"], "EGFR": op_adv["EGFR_MUT"]}), "OS_M", "DEATH")
    hr_onco_adv = float(np.exp(cph_onco_adv.params_["EGFR"]))
    se_onco_adv = float(cph_onco_adv.standard_errors_["EGFR"])

    # Compare East Asian EGFR rate (46.9%) vs Western MSK-CHORD NSCLC actionable EGFR rate (25.6%)
    msk_nsclc = df_msk[df_msk["CANCER_TYPE"] == "Non-Small Cell Lung Cancer"]
    ext["luad_oncosg_2020_singapore"] = {
        "total_patients": int(len(op)),
        "valid_os_n": int(len(op_v)),
        "egfr_prevalence_pct": round(100.0 * op["EGFR_MUT"].mean(), 1),
        "msk_nsclc_actionable_egfr_pct": round(100.0 * msk_nsclc["EGFR_ACT"].mean(), 1),
        "stage_iii_iv_n": int(len(op_adv)),
        "stage_iii_iv_deaths": int(op_adv["DEATH"].sum()),
        "stage_iii_iv_egfr_pos_km": lt_km_summary(op_adv.loc[op_adv["EGFR_MUT"] == 1, "OS_M"], op_adv.loc[op_adv["EGFR_MUT"] == 1, "DEATH"], None, (12, 24)),
        "stage_iii_iv_egfr_neg_km": lt_km_summary(op_adv.loc[op_adv["EGFR_MUT"] == 0, "OS_M"], op_adv.loc[op_adv["EGFR_MUT"] == 0, "DEATH"], None, (12, 24)),
        "stage_iii_iv_egfr_hr": round(hr_onco_adv, 3),
        "stage_iii_iv_egfr_hr_ci": [round(math.exp(math.log(hr_onco_adv) - 1.96 * se_onco_adv), 3), round(math.exp(math.log(hr_onco_adv) + 1.96 * se_onco_adv), 3)],
        "stage_iii_iv_egfr_logrank_p": round(float(lr_onco_adv.p_value), 4),
        "all_stages_egfr_pos_km": lt_km_summary(op_v.loc[op_v["EGFR_MUT"] == 1, "OS_M"], op_v.loc[op_v["EGFR_MUT"] == 1, "DEATH"], None, (12, 24)),
        "all_stages_egfr_neg_km": lt_km_summary(op_v.loc[op_v["EGFR_MUT"] == 0, "OS_M"], op_v.loc[op_v["EGFR_MUT"] == 0, "DEATH"], None, (12, 24)),
    }
    print(f"  Ext 4 OncoSG Singapore LUAD (Stage III-IV N={len(op_adv)}): EGFR+ {op['EGFR_MUT'].mean()*100:.1f}%, HR={hr_onco_adv:.3f} (P={lr_onco_adv.p_value:.4f})")

    # --- EXTERNAL 5: brca_mbcproject_2022 (Non-MSK US Metastatic Breast Bone Tropism & Subtype Alignment) ---
    mbc_p = pd.read_csv(VAL_DIR / "brca_mbcproject_2022/brca_mbcproject_2022_clinical_patient.csv.gz")
    mbc_m = pd.read_csv(VAL_DIR / "brca_mbcproject_2022/brca_mbcproject_2022_driver_mutations.csv.gz")
    mbc_c = pd.read_csv(VAL_DIR / "brca_mbcproject_2022/brca_mbcproject_2022_driver_cna.csv.gz")
    mbc_k = mbc_p[mbc_p["ANYTIME_CANCER_LOC_BONE"].isin(["TRUE", "FALSE"])].copy()
    mbc_k["BONE"] = (mbc_k["ANYTIME_CANCER_LOC_BONE"] == "TRUE").astype(int)
    mbc_k["TNBC"] = (mbc_k["TRIPLE_NEGATIVE"].astype(str).str.upper() == "YES").astype(int)
    mbc_k["ESR1_MUT"] = mbc_k["patientId"].isin(set(mbc_m.loc[mbc_m["hugoGeneSymbol"] == "ESR1", "patientId"])).astype(int)
    mbc_k["PIK3CA_MUT"] = mbc_k["patientId"].isin(set(mbc_m.loc[mbc_m["hugoGeneSymbol"] == "PIK3CA", "patientId"])).astype(int)
    mbc_k["TP53_MUT"] = mbc_k["patientId"].isin(set(mbc_m.loc[mbc_m["hugoGeneSymbol"] == "TP53", "patientId"])).astype(int)
    mbc_k["ERBB2_AMP"] = mbc_k["patientId"].isin(set(mbc_c.loc[(mbc_c["hugoGeneSymbol"] == "ERBB2") & (mbc_c["alteration"] == 2), "patientId"])).astype(int)
    t2m = pd.to_numeric(mbc_k.loc[mbc_k["BONE"] == 1, "CALC_TIME_TO_METS_DX_MONTHS"], errors="coerce").dropna()

    bone1 = mbc_k[mbc_k["BONE"] == 1]
    bone0 = mbc_k[mbc_k["BONE"] == 0]
    p_tnbc = float(stats.fisher_exact([[bone1["TNBC"].sum(), (1 - bone1["TNBC"]).sum()], [bone0["TNBC"].sum(), (1 - bone0["TNBC"]).sum()]])[1])
    p_pik = float(stats.fisher_exact([[bone1["PIK3CA_MUT"].sum(), (1 - bone1["PIK3CA_MUT"]).sum()], [bone0["PIK3CA_MUT"].sum(), (1 - bone0["PIK3CA_MUT"]).sum()]])[1])
    p_tp53 = float(stats.fisher_exact([[bone1["TP53_MUT"].sum(), (1 - bone1["TP53_MUT"]).sum()], [bone0["TP53_MUT"].sum(), (1 - bone0["TP53_MUT"]).sum()]])[1])

    ext["brca_mbcproject_2022_bone_tropism"] = {
        "total_patients": int(len(mbc_p)),
        "known_bone_status_n": int(len(mbc_k)),
        "bone_pos_n": int(len(bone1)),
        "bone_pos_pct": round(100.0 * len(bone1) / len(mbc_k), 1),
        "bone_neg_n": int(len(bone0)),
        "median_time_to_mets_months_bone_pos": round(float(t2m.median()), 1),
        "iqr_time_to_mets_months_bone_pos": [round(float(t2m.quantile(0.25)), 1), round(float(t2m.quantile(0.75)), 1)],
        "genomic_rates_bone_pos_pct": {
            "TNBC": round(100.0 * bone1["TNBC"].mean(), 1),
            "ESR1_mut": round(100.0 * bone1["ESR1_MUT"].mean(), 1),
            "PIK3CA_mut": round(100.0 * bone1["PIK3CA_MUT"].mean(), 1),
            "TP53_mut": round(100.0 * bone1["TP53_MUT"].mean(), 1),
            "ERBB2_amp": round(100.0 * bone1["ERBB2_AMP"].mean(), 1),
        },
        "genomic_rates_bone_neg_pct": {
            "TNBC": round(100.0 * bone0["TNBC"].mean(), 1),
            "ESR1_mut": round(100.0 * bone0["ESR1_MUT"].mean(), 1),
            "PIK3CA_mut": round(100.0 * bone0["PIK3CA_MUT"].mean(), 1),
            "TP53_mut": round(100.0 * bone0["TP53_MUT"].mean(), 1),
            "ERBB2_amp": round(100.0 * bone0["ERBB2_AMP"].mean(), 1),
        },
        "fisher_p_tnbc": round(p_tnbc, 4),
        "fisher_p_pik3ca": round(p_pik, 4),
        "fisher_p_tp53": round(p_tp53, 4),
        "os_availability_note": "OS_MONTHS not collected in brca_mbcproject_2022; strictly used for non-MSK bone-tropism genomic alignment.",
    }
    print(f"  Ext 5 MBCproject Non-MSK (Bone+ {len(bone1)}/{len(mbc_k)} = {len(bone1)/len(mbc_k)*100:.1f}%): TNBC Bone+ {bone1['TNBC'].mean()*100:.1f}% vs Bone- {bone0['TNBC'].mean()*100:.1f}% (P={p_tnbc:.4f})")
    return ext


# ---------------------------------------------------------------------------
# 6. Baseline Table 1 Descriptive Summary & Export Clean CSVs for Plotting/R
# ---------------------------------------------------------------------------

def build_table1_summary(df):
    print("[6/7] Building Table 1 baseline characteristics by primary cancer type...")
    rows = {}
    for label, sub in [("Overall", df)] + [(ct, g) for ct, g in df.groupby("CANCER_TYPE")]:
        age_deid = sub["CURRENT_AGE_NUM"].dropna()
        rows[label] = {
            "n": int(len(sub)),
            "pct_of_cohort": round(100.0 * len(sub) / len(df), 1),
            "deaths": int(sub["DEATH"].sum()),
            "death_pct": round(100.0 * sub["DEATH"].mean(), 1),
            "current_age_deid_median": round(float(age_deid.median()), 1) if len(age_deid) else None,
            "current_age_deid_iqr": [round(float(age_deid.quantile(0.25)), 1), round(float(age_deid.quantile(0.75)), 1)] if len(age_deid) else [None, None],
            "age_capped_89_n": int((sub["CURRENT_AGE_NUM"] >= 89).sum()),
            "age_capped_89_pct": round(100.0 * (sub["CURRENT_AGE_NUM"] >= 89).mean(), 1),
            "male_n": int(sub["SEX_MALE"].sum()),
            "male_pct": round(100.0 * sub["SEX_MALE"].mean(), 1),
            "left_truncated_n": int(sub["IS_LEFT_TRUNC"].sum()),
            "left_truncated_pct": round(100.0 * sub["IS_LEFT_TRUNC"].mean(), 1),
            "prospective_zero_lt_n": int((sub["IS_LEFT_TRUNC"] == 0).sum()),
            "prospective_zero_lt_pct": round(100.0 * (sub["IS_LEFT_TRUNC"] == 0).mean(), 1),
            "de_novo_bone_n": int(sub["DE_NOVO_BONE"].sum()),
            "de_novo_bone_pct": round(100.0 * sub["DE_NOVO_BONE"].mean(), 1),
            "bl_liver_n": int(sub["BL_LIVER"].sum()),
            "bl_liver_pct": round(100.0 * sub["BL_LIVER"].mean(), 1),
            "bl_lung_n": int(sub["BL_LUNG"].sum()),
            "bl_lung_pct": round(100.0 * sub["BL_LUNG"].mean(), 1),
            "bl_cns_n": int(sub["BL_CNS"].sum()),
            "bl_cns_pct": round(100.0 * sub["BL_CNS"].mean(), 1),
            "bl_multiregion_bone_n": int(sub["BL_MULTIREGION_BONE"].sum()),
            "bl_multiregion_bone_pct": round(100.0 * sub["BL_MULTIREGION_BONE"].mean(), 1),
            "ecog_recorded_n": int(sub["BL_ECOG_RAW"].notna().sum()),
            "ecog_0_n": int((sub["BL_ECOG_CAT"] == "ECOG_0").sum()),
            "ecog_0_pct_rec": round(100.0 * (sub["BL_ECOG_CAT"] == "ECOG_0").sum() / max(1, sub["BL_ECOG_RAW"].notna().sum()), 1),
            "ecog_1_n": int((sub["BL_ECOG_CAT"] == "ECOG_1").sum()),
            "ecog_1_pct_rec": round(100.0 * (sub["BL_ECOG_CAT"] == "ECOG_1").sum() / max(1, sub["BL_ECOG_RAW"].notna().sum()), 1),
            "ecog_2plus_n": int((sub["BL_ECOG_CAT"] == "ECOG_2plus").sum()),
            "ecog_2plus_pct_rec": round(100.0 * (sub["BL_ECOG_CAT"] == "ECOG_2plus").sum() / max(1, sub["BL_ECOG_RAW"].notna().sum()), 1),
            "post_bone_rad_n": int(sub["HAD_POST_BONE_RAD"].sum()),
            "post_bone_rad_pct": round(100.0 * sub["HAD_POST_BONE_RAD"].mean(), 1),
            "tx_targeted_pct": round(100.0 * sub["TX_TARGETED"].mean(), 1),
            "tx_immuno_pct": round(100.0 * sub["TX_IMMUNO"].mean(), 1),
            "tx_hormone_pct": round(100.0 * sub["TX_HORMONE"].mean(), 1),
            "tx_bone_agent_pct": round(100.0 * sub["TX_BONE_AGENT"].mean(), 1),
        }
    return rows


def main():
    df, counts = build_msk_cohort()
    cv_summary, cph1_full, cph2_full = run_cv_models(df)
    drift_cs = run_drift_and_conditional_survival(df)
    sens = run_sensitivities(df)
    ext = run_external_validations(df, cph1_full, cph2_full)
    t1 = build_table1_summary(df)

    # Overall left-truncated survival
    overall_km = lt_km_summary(df["TIME_M"], df["DEATH"], df["ENTRY_M"], HORIZONS)
    overall_naive = lt_km_summary(df["TIME_M"], df["DEATH"], None, HORIZONS)

    # Add exact 6 pan-tumor genomic modifiers matching Model 2 design matrix for full 34-parameter R LRT
    df["NON_BRCA_PRAD_TP53"] = ((~df["CANCER_TYPE"].isin(["Breast Cancer", "Prostate Cancer"])) & (df["MUT_TP53"] == 1)).astype(int)
    df["DEL_CDKN2A_ANY"] = ((df["MUT_CDKN2A"] == 1) | (df["DEL_CDKN2A"] == 1)).astype(int)

    # Save analytic patient-level table for R cross-check & figure plotting
    keep_cols = [
        "PATIENT_ID", "CANCER_TYPE", "MOL_SUBTYPE", "T_BONE", "OS_M_FROM_SEQ", "TIME_M", "ENTRY_M", "DEATH",
        "IS_LEFT_TRUNC", "CURRENT_AGE_NUM", "CURRENT_AGE_CAPPED_89", "SEX_MALE", "DE_NOVO_BONE", "BL_LIVER", "BL_LUNG", "BL_CNS",
        "BL_OTHER_VISC", "BL_VISC_COUNT", "BL_MULTIREGION_BONE", "BL_ECOG_CAT", "BL_ECOG_RAW",
        "HAD_POST_BONE_RAD", "T_FIRST_POST_BONE_RAD", "LEGACY_PROXY_SCORE", "LEGACY_TIER",
        "OOF_LP_M1", "OOF_LP_M2", "OOF_LP_STS", "PBM_STS_POINTS",
        "OOF_S1_3M", "OOF_S1_6M", "OOF_S1_12M", "OOF_S1_24M",
        "OOF_S2_3M", "OOF_S2_6M", "OOF_S2_12M", "OOF_S2_24M",
        "TRIAGE_TIER_M1", "TRIAGE_TIER_M2",
        "EGFR_ACT", "SV_ALK", "ALT_ALK_ROS1_RET", "ALT_STK11_KEAP1", "MUT_KRAS", "MUT_TP53",
        "ALT_AR", "ALT_RB1", "ALT_PTEN", "ALT_BRCA12", "MSI_H", "MUT_BRAF", "HR", "HER2",
        "NON_BRCA_PRAD_TP53", "MUT_ESR1", "MUT_PIK3CA", "TMB_HIGH", "DEL_CDKN2A_ANY"
    ]
    df[keep_cols].to_csv(RES_DIR / "msk_bone_analytic_cohort.csv.gz", index=False, compression="gzip")

    master = {
        "metadata": {
            "article": "Article 26 (O05)",
            "target_journal": "unspecified",
            "ehr_cutoff_note": "MSK-CHORD 2024 EHR clinical follow-up through late 2022-2023",
            "random_seed": 20261214,
            "legacy_engine_seed": 20261213,
        },
        "cohort_counts": counts,
        "overall_survival_lt_vs_naive": {
            "left_truncated": overall_km,
            "naive_unadjusted": overall_naive,
        },
        "table1_baseline": t1,
        "drift_and_conditional_survival": drift_cs,
        "cv_model_performance": cv_summary,
        "sensitivity_analyses": sens,
        "external_validation_5_cohorts": ext,
    }
    out_json = RES_DIR / "master_results.json"
    out_json.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[7/7] SUCCESS -> Frozen master truth saved to {out_json} ({out_json.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
