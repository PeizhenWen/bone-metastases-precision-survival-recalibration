#!/usr/bin/env python3
"""
Extended strictly prediction-time metrics for the incident bone-metastasis cohort (N = 4,073)
and synchronized external KM plotting frames.

Does NOT modify any existing frozen keys in master_results.json; appends only
master_results["prediction_time_upgrade"]["incident_extended"].
"""
from __future__ import annotations

import importlib.util
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve()
_IN_REPO = (_HERE.parents[1] / "results").is_dir() and not (_HERE.parents[1] / "03_results").is_dir()
if _IN_REPO:
    ARTICLE_DIR = _HERE.parents[1]
    _RAW_ROOT = (ARTICLE_DIR / "raw_data") if (ARTICLE_DIR / "raw_data").is_dir() else (ARTICLE_DIR.parent / "01_raw_data")
    RAW = _RAW_ROOT / "primary" / "msk_chord_2024"
    VAL = _RAW_ROOT / "validation"
    RES = ARTICLE_DIR / "results"
else:
    ARTICLE_DIR = _HERE.parents[2]
    RAW = ARTICLE_DIR / "_WORK" / "01_raw_data" / "primary" / "msk_chord_2024"
    VAL = ARTICLE_DIR / "_WORK" / "01_raw_data" / "validation"
    RES = ARTICLE_DIR / "_WORK" / "03_results"

spec_c = importlib.util.spec_from_file_location("pt_up", _HERE.parent / "02c_prediction_time_upgrade.py")
pt = importlib.util.module_from_spec(spec_c)
spec_c.loader.exec_module(pt)

DAYS = pt.DAYS
SEED = pt.SEED


def rround(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), nd)


def km_summary_zero(time, event, horizons=(3, 6, 12, 24)):
    return pt.eng.lt_km_summary(np.asarray(time, dtype=float), np.asarray(event, dtype=int), None, horizons)


def summarize_baseline_group(df):
    n = len(df)
    deaths = int(df["EVENT"].sum())
    age_deid = df["CURRENT_AGE_DEID_NUM"].dropna()
    n_cap89 = int((df["CURRENT_AGE_DEID_NUM"] >= 89).sum())
    ecog_rec = df[df["BL_ECOG_CAT"] != "Unrecorded"]
    km = km_summary_zero(df["TIME"], df["EVENT"], (3, 6, 12, 24))
    return {
        "n": int(n),
        "deaths": deaths,
        "death_pct": rround(100.0 * deaths / n, 1) if n else None,
        "median_os": km["median_os"],
        "median_ci_lo": km["median_ci_lo"],
        "median_ci_hi": km["median_ci_hi"],
        "s12": km["horizons"]["12"]["surv"],
        "s12_lo": km["horizons"]["12"]["ci_lo"],
        "s12_hi": km["horizons"]["12"]["ci_hi"],
        "s24": km["horizons"]["24"]["surv"],
        "current_age_deid_median": rround(float(age_deid.median()), 1) if len(age_deid) else None,
        "current_age_deid_iqr": [rround(float(age_deid.quantile(0.25)), 1), rround(float(age_deid.quantile(0.75)), 1)] if len(age_deid) else [None, None],
        "age_capped_89_n": n_cap89,
        "age_capped_89_pct": rround(100.0 * n_cap89 / n, 1) if n else None,
        "male_n": int((df["SEX_MALE"] == 1).sum()),
        "male_pct": rround(100.0 * (df["SEX_MALE"] == 1).mean(), 1) if n else None,
        "de_novo_bone_n": int((df["DE_NOVO_BONE"] == 1).sum()),
        "de_novo_bone_pct": rround(100.0 * (df["DE_NOVO_BONE"] == 1).mean(), 1) if n else None,
        "bl_liver_n": int((df["BL_LIVER"] == 1).sum()),
        "bl_liver_pct": rround(100.0 * (df["BL_LIVER"] == 1).mean(), 1) if n else None,
        "bl_lung_n": int((df["BL_LUNG"] == 1).sum()),
        "bl_lung_pct": rround(100.0 * (df["BL_LUNG"] == 1).mean(), 1) if n else None,
        "bl_cns_n": int((df["BL_CNS"] == 1).sum()),
        "bl_cns_pct": rround(100.0 * (df["BL_CNS"] == 1).mean(), 1) if n else None,
        "bl_other_visc_n": int((df["BL_OTHER_VISC"] == 1).sum()),
        "bl_other_visc_pct": rround(100.0 * (df["BL_OTHER_VISC"] == 1).mean(), 1) if n else None,
        "bl_multiregion_bone_n": int((df["BL_MULTIREGION_BONE"] == 1).sum()),
        "bl_multiregion_bone_pct": rround(100.0 * (df["BL_MULTIREGION_BONE"] == 1).mean(), 1) if n else None,
        "ecog_recorded_n": int(len(ecog_rec)),
        "ecog_recorded_pct": rround(100.0 * len(ecog_rec) / n, 1) if n else None,
        "ecog_0_n": int((df["BL_ECOG_CAT"] == "ECOG_0").sum()),
        "ecog_0_pct_rec": rround(100.0 * (df["BL_ECOG_CAT"] == "ECOG_0").sum() / len(ecog_rec), 1) if len(ecog_rec) else None,
        "ecog_1_n": int((df["BL_ECOG_CAT"] == "ECOG_1").sum()),
        "ecog_1_pct_rec": rround(100.0 * (df["BL_ECOG_CAT"] == "ECOG_1").sum() / len(ecog_rec), 1) if len(ecog_rec) else None,
        "ecog_2plus_n": int((df["BL_ECOG_CAT"] == "ECOG_2plus").sum()),
        "ecog_2plus_pct_rec": rround(100.0 * (df["BL_ECOG_CAT"] == "ECOG_2plus").sum() / len(ecog_rec), 1) if len(ecog_rec) else None,
        "post_bone_rad_strict_n": int((df["STRICT_POST_RAD"] == 1).sum()),
        "post_bone_rad_strict_pct": rround(100.0 * (df["STRICT_POST_RAD"] == 1).mean(), 1) if n else None,
    }


def fit_incident_cox_full(df):
    X1, X2 = pt.design_matrices(df)
    forbidden = [c for c in list(X1.columns) + list(X2.columns) if "AGE" in c.upper() or "TIME" in c.upper()]
    assert not forbidden, f"Forbidden outcome-derived age/time covariate in full incident Cox: {forbidden}"
    tr1 = X1.copy()
    tr1["TIME"] = df["TIME"].to_numpy()
    tr1["EVENT"] = df["EVENT"].to_numpy()
    tr2 = X2.copy()
    tr2["TIME"] = df["TIME"].to_numpy()
    tr2["EVENT"] = df["EVENT"].to_numpy()

    # Ridge-penalized (exact same specification as CV model) + unpenalized LRT check
    cph1_r = CoxPHFitter(penalizer=0.01).fit(tr1, "TIME", "EVENT", show_progress=False)
    cph2_r = CoxPHFitter(penalizer=0.01).fit(tr2, "TIME", "EVENT", show_progress=False)
    cph1_u = CoxPHFitter(penalizer=0.0).fit(tr1, "TIME", "EVENT", show_progress=False)
    cph2_u = CoxPHFitter(penalizer=0.0).fit(tr2, "TIME", "EVENT", show_progress=False)

    lrt_stat = 2.0 * (cph2_u.log_likelihood_ - cph1_u.log_likelihood_)
    lrt_df = int(len(X2.columns) - len(X1.columns))
    lrt_p = float(stats.chi2.sf(lrt_stat, lrt_df))

    def pack_summary(cph):
        out = {}
        for feat, row in cph.summary.iterrows():
            out[str(feat)] = {
                "coef": rround(float(row["coef"]), 4),
                "hr": rround(float(row["exp(coef)"]), 3),
                "ci_lo": rround(float(row["exp(coef) lower 95%"]), 3),
                "ci_hi": rround(float(row["exp(coef) upper 95%"]), 3),
                "p": float(row["p"]),
            }
        return out

    return {
        "n": int(len(df)),
        "deaths": int(df["EVENT"].sum()),
        "lrt_unpenalized_chi2": rround(lrt_stat, 2),
        "lrt_df": lrt_df,
        "lrt_p": lrt_p,
        "model1_penalized": pack_summary(cph1_r),
        "model2_penalized": pack_summary(cph2_r),
        "model2_unpenalized": pack_summary(cph2_u),
    }


def cv_sensitivity(df, label=""):
    X1, X2 = pt.design_matrices(df)
    # Hard anti-leakage assertion: ZERO outcome-derived age or survival-time covariates in any sensitivity Cox model!
    forbidden = [c for c in list(X1.columns) + list(X2.columns) if "AGE" in c.upper() or "TIME" in c.upper()]
    assert len(forbidden) == 0, f"Forbidden outcome-derived age/time covariate leaked into sensitivity model: {forbidden}"

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    strata = pt.strata_for(df)
    n = len(df)
    lp1 = np.zeros(n)
    lp2 = np.zeros(n)
    s1_12 = np.zeros(n)
    s2_12 = np.zeros(n)
    t_arr = df["TIME"].to_numpy()
    e_arr = df["EVENT"].to_numpy()
    c_arr = df["CANCER_TYPE"].to_numpy()
    for tr, va in skf.split(df, strata):
        _, l1, l1_tr, _ = pt.fit_lp(X1.iloc[tr], t_arr[tr], e_arr[tr], X1.iloc[va])
        _, l2, l2_tr, _ = pt.fit_lp(X2.iloc[tr], t_arr[tr], e_arr[tr], X2.iloc[va])
        lp1[va] = l1
        lp2[va] = l2
        s1_12[va] = pt.predict_surv_strat(t_arr[tr], e_arr[tr], l1_tr, c_arr[tr], l1, c_arr[va], 12)
        s2_12[va] = pt.predict_surv_strat(t_arr[tr], e_arr[tr], l2_tr, c_arr[tr], l2, c_arr[va], 12)

    c1 = pt.c_index(t_arr, e_arr, lp1)
    c2 = pt.c_index(t_arr, e_arr, lp2)
    m1_12 = pt.eng.ipcw_horizon_metrics(np.zeros(n), t_arr, e_arr, s1_12, 12)
    m2_12 = pt.eng.ipcw_horizon_metrics(np.zeros(n), t_arr, e_arr, s2_12, 12)
    slope2 = float(CoxPHFitter().fit(pd.DataFrame({"LP": lp2, "TIME": t_arr, "EVENT": e_arr}), "TIME", "EVENT").params_["LP"])
    return {
        "label": label,
        "n": int(n),
        "deaths": int(e_arr.sum()),
        "c_model1": rround(c1, 4),
        "c_model2": rround(c2, 4),
        "delta_c": rround(c2 - c1, 4),
        "auc12_model1": m1_12["td_auc"],
        "auc12_model2": m2_12["td_auc"],
        "ici12_model2": m2_12["ici"],
        "cal_slope_model2": rround(slope2, 4),
    }


def conditional_survival_zero(df, landmarks=(0, 3, 6, 12)):
    """Exact conditional 12-month survival P(T > s + 12 | T > s) in zero-truncation cohort."""
    def run_group(sub):
        t = sub["TIME"].to_numpy()
        e = sub["EVENT"].to_numpy()
        res = {}
        for s in landmarks:
            mask = t > s
            n_at = int(mask.sum())
            if n_at < 20:
                res[str(s)] = {"n_at_risk": n_at, "cs_12m": None, "ci_lo": None, "ci_hi": None}
                continue
            rem_t = t[mask] - s
            rem_e = e[mask]
            km = km_summary_zero(rem_t, rem_e, (12,))
            h12 = km["horizons"]["12"]
            res[str(s)] = {
                "n_at_risk": n_at,
                "cs_12m": h12["surv"],
                "ci_lo": h12["ci_lo"],
                "ci_hi": h12["ci_hi"],
            }
        return res

    by_cancer = {"Overall": run_group(df)}
    for ct, sub in df.groupby("CANCER_TYPE"):
        by_cancer[ct] = run_group(sub)
    by_subtype = {}
    for st, sub in df.groupby("MOL_SUBTYPE"):
        by_subtype[st] = run_group(sub)
    return {"by_cancer": by_cancer, "by_subtype": by_subtype}


def tier_matrices_incident(pts_inc):
    df = pts_inc.copy()
    df["TIER_M1"] = np.where(df["S1_12"] >= 0.75, "Tier1", np.where(df["S1_12"] >= 0.50, "Tier2", np.where(df["S1_12"] >= 0.25, "Tier3", "Tier4")))
    tiers = ["Tier1", "Tier2", "Tier3", "Tier4"]
    m1_vs_m2 = {}
    for t1 in tiers:
        m1_vs_m2[t1] = {}
        for t2 in tiers:
            sub = df[(df["TIER_M1"] == t1) & (df["TIER_M2"] == t2)]
            obs = pt.km_at(sub["TIME"], sub["EVENT"], 12.0) if len(sub) >= 15 else None
            m1_vs_m2[t1][t2] = {"n": int(len(sub)), "obs_s12": rround(obs, 4)}
    n_shifted = int((df["TIER_M1"] != df["TIER_M2"]).sum())

    leg_vs_m2 = {}
    for lt in ["Favorable", "Intermediate", "Poor"]:
        leg_vs_m2[lt] = {}
        for t2 in tiers:
            sub = df[(df["LEGACY_TIER"] == lt) & (df["TIER_M2"] == t2)]
            obs = pt.km_at(sub["TIME"], sub["EVENT"], 12.0) if len(sub) >= 15 else None
            leg_vs_m2[lt][t2] = {"n": int(len(sub)), "obs_s12": rround(obs, 4)}

    return {
        "n": int(len(df)),
        "m1_vs_m2_tier_shifted_n": n_shifted,
        "m1_vs_m2_tier_shifted_pct": rround(100.0 * n_shifted / len(df), 1),
        "m1_vs_m2_matrix": m1_vs_m2,
        "legacy_vs_m2_matrix": leg_vs_m2,
    }


def export_external_km_frames():
    """Export clean patient-level external KM plotting frames matching frozen master_results.json."""
    # 1. SU2C non-MSK mCRPC (N=106)
    su2c_p = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_clinical_patient.csv.gz")
    su2c_s = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_clinical_sample.csv.gz")
    su2c_m = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_driver_mutations.csv.gz")
    su2c_c = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_driver_cna.csv.gz")
    msk_pts = set(su2c_s.loc[su2c_s["TISSUE_SOURCE_SITE"].astype(str).str.upper() == "MSK", "patientId"])
    non = su2c_s[~su2c_s["patientId"].isin(msk_pts)].copy()
    s_pt = non.drop_duplicates("patientId").merge(su2c_p, on="patientId", how="left")
    s_pt["OS_M"] = pd.to_numeric(s_pt["OS_MONTHS"], errors="coerce")
    s_pt["DEATH"] = s_pt["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    for g in ["TP53", "RB1"]:
        mset = set(su2c_m.loc[su2c_m["hugoGeneSymbol"] == g, "patientId"])
        cset = set(su2c_c.loc[(su2c_c["hugoGeneSymbol"] == g) & (su2c_c["alteration"] == -2), "patientId"])
        s_pt[f"ALT_{g}"] = s_pt["patientId"].isin(mset | cset).astype(int)
    s_os = s_pt[s_pt["OS_M"].notna() & (s_pt["OS_M"] > 0)].copy()
    s_os["GROUP"] = np.where((s_os["ALT_TP53"] == 1) | (s_os["ALT_RB1"] == 1), "TP53_or_RB1_Altered", "TP53_RB1_Intact")
    s_os["COHORT"] = "SU2C"

    # 2. OncoSG Stage III-IV LUAD (N=109)
    op = pd.read_csv(VAL / "luad_oncosg_2020/luad_oncosg_2020_clinical_patient.csv.gz")
    om = pd.read_csv(VAL / "luad_oncosg_2020/luad_oncosg_2020_driver_mutations.csv.gz")
    op["OS_M"] = pd.to_numeric(op["OS_MONTHS"], errors="coerce")
    op["DEATH"] = op["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    op["EGFR_MUT"] = op["patientId"].isin(set(om.loc[om["hugoGeneSymbol"] == "EGFR", "patientId"])).astype(int)
    op_adv = op[op["OS_M"].notna() & (op["OS_M"] > 0) & op["STAGE"].isin(["III", "IV"])].copy()
    op_adv["GROUP"] = np.where(op_adv["EGFR_MUT"] == 1, "EGFR_Mutant", "EGFR_Wildtype")
    op_adv["COHORT"] = "OncoSG_Stage_III_IV"

    # 3. FUSCC Shanghai TNBC bone met (N=29)
    fp = pd.read_csv(VAL / "brca_fuscc_2020/brca_fuscc_2020_clinical_patient.csv.gz")
    fp = fp[fp["BONE_MET"].notna()].copy()
    fp["OS_M"] = pd.to_numeric(fp["OS_MONTHS"], errors="coerce") / DAYS
    fp["DEATH"] = fp["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    fb = fp[(fp["BONE_MET"] == "Yes") & (fp["OS_M"] > 0)].copy()
    fb["GROUP"] = "TNBC_Bone_Met"
    fb["COHORT"] = "FUSCC"

    out = pd.concat([
        s_os[["COHORT", "GROUP", "OS_M", "DEATH"]],
        op_adv[["COHORT", "GROUP", "OS_M", "DEATH"]],
        fb[["COHORT", "GROUP", "OS_M", "DEATH"]],
    ], ignore_index=True)
    out.to_csv(RES / "external_km_curves.csv.gz", index=False, compression="gzip")
    print(f"  Exported external_km_curves.csv.gz ({len(out)} rows)")


def main():
    print("Computing extended incident-cohort metrics...")
    base = pd.read_csv(RES / "msk_bone_analytic_cohort.csv.gz")
    pts = pd.read_csv(RES / "prediction_time_patient_level.csv.gz")
    dates = pt.load_sample_dates()
    alt = pt.load_alteration_long(dates)
    first_site, bone = pt.first_site_table()
    ecog = pt.ecog_table()

    # Strict post-bone radiotherapy dates (START_DATE >= T_BONE)
    rad = pd.read_csv(RAW / "data_timeline_radiation.txt", sep="\t")
    rad["START_DATE"] = pd.to_numeric(rad["START_DATE"], errors="coerce")
    rad = rad.dropna(subset=["START_DATE"])
    tb_map = base.set_index("PATIENT_ID")["T_BONE"]
    rad = rad[rad["PATIENT_ID"].isin(tb_map.index)].copy()
    rad["T_BONE"] = rad["PATIENT_ID"].map(tb_map)
    strict_rad_first = rad[rad["START_DATE"] >= rad["T_BONE"]].groupby("PATIENT_ID")["START_DATE"].min()

    # Attach raw descriptive CURRENT_AGE_DEID directly from clinical_patient (NEVER AGE_AT_BONE = CURRENT_AGE_DEID - TIME_M/12;
    # strictly descriptive in Table 1 and NEVER entered into any Cox model!)
    clin_pt = pd.read_csv(RAW / "data_clinical_patient.txt", sep="\t", comment="#", usecols=["PATIENT_ID", "CURRENT_AGE_DEID"], low_memory=False)
    clin_pt["CURRENT_AGE_DEID_NUM"] = pd.to_numeric(clin_pt["CURRENT_AGE_DEID"], errors="coerce")
    deid_age_map = clin_pt.drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")["CURRENT_AGE_DEID_NUM"]

    incident, day30, sequencing = pt.prepare_base_frames(base, alt, first_site, bone, ecog)
    for frame in (incident, day30, sequencing):
        frame["CURRENT_AGE_DEID_NUM"] = frame["PATIENT_ID"].map(deid_age_map)
        assert "AGE_AT_BONE" not in frame.columns, "Forbidden outcome-derived AGE_AT_BONE present!"
        frame["STRICT_POST_RAD"] = frame["PATIENT_ID"].isin(strict_rad_first.index).astype(int)
        frame["T_STRICT_RAD"] = frame["PATIENT_ID"].map(strict_rad_first)

    # 1. Table 1 baseline characteristics for Incident Cohort (N=4,073) & Sequencing Landmark (N=6,297)
    t1_inc = {"Overall": summarize_baseline_group(incident)}
    for ct in ["Non-Small Cell Lung Cancer", "Breast Cancer", "Colorectal Cancer", "Prostate Cancer", "Pancreatic Cancer"]:
        t1_inc[ct] = summarize_baseline_group(incident[incident["CANCER_TYPE"] == ct])
    t1_seq_overall = summarize_baseline_group(sequencing)
    t1_d30_overall = summarize_baseline_group(day30)

    # 2. Full multivariable Cox regression in the incident cohort
    cox_inc = fit_incident_cox_full(incident)
    print(f"  Incident Cox LRT: chi2={cox_inc['lrt_unpenalized_chi2']}, df={cox_inc['lrt_df']}, p={cox_inc['lrt_p']:.2e}")

    # 3. Sensitivity analyses inside the incident cohort (ZERO outcome-derived age models!)
    sens = {}
    ecog_cc = incident[incident["BL_ECOG_CAT"] != "Unrecorded"].copy().reset_index(drop=True)
    sens["complete_case_ecog"] = cv_sensitivity(ecog_cc, label="Incident cohort, recorded pre-bone ECOG")
    # Load documented diagnosis date so >90d metachronous subgroup strictly excludes undated diagnosis patients
    _dx_tl = pd.read_csv(RAW / "data_timeline_diagnosis.txt", sep="\t", low_memory=False)
    _dx_min = _dx_tl.groupby("PATIENT_ID")["START_DATE"].min()
    _inc_tdx = incident["PATIENT_ID"].map(_dx_min)
    _inc_tbone = incident["PATIENT_ID"].map(base.set_index("PATIENT_ID")["T_BONE"])
    de_novo = incident[incident["DE_NOVO_BONE"] == 1].copy().reset_index(drop=True)
    metach = incident[_inc_tdx.notna() & ((_inc_tbone - _inc_tdx) > 90)].copy().reset_index(drop=True)
    sens["de_novo_bone"] = cv_sensitivity(de_novo, label="Incident cohort, de novo bone metastasis (0–90 d)")
    sens["metachronous_bone"] = cv_sensitivity(metach, label="Incident cohort, documented metachronous bone metastasis (>90 d)")

    # Incident patients with strict post-bone RT, clock starting at RT date
    os_seq_map = base.set_index("PATIENT_ID")["OS_M_FROM_SEQ"]
    inc_rt = incident[incident["STRICT_POST_RAD"] == 1].copy()
    inc_rt["TIME"] = inc_rt["PATIENT_ID"].map(os_seq_map) - inc_rt["T_STRICT_RAD"] / DAYS
    inc_rt = inc_rt[inc_rt["TIME"] > 0].copy().reset_index(drop=True)
    rt_km = km_summary_zero(inc_rt["TIME"], inc_rt["EVENT"], (3, 6, 12, 24))
    rt_cv = cv_sensitivity(inc_rt, label="Incident cohort, post-bone radiotherapy (clock from RT)")
    rt_cv["median_os"] = rt_km["median_os"]
    rt_cv["s12"] = rt_km["horizons"]["12"]["surv"]
    rt_cv["s12_lo"] = rt_km["horizons"]["12"]["ci_lo"]
    rt_cv["s12_hi"] = rt_km["horizons"]["12"]["ci_hi"]
    sens["incident_post_bone_rt"] = rt_cv

    for k, v in sens.items():
        print(f"  Sens {k:22s}: N={v['n']:,}, C1={v['c_model1']:.4f} -> C2={v['c_model2']:.4f} (dC={v['delta_c']:+.4f}), AUC12={v['auc12_model2']:.4f}")

    # 4. Tier transition matrices in the incident cohort
    pts_inc = pts[pts["COHORT"] == "incident"].copy().reset_index(drop=True)
    matrices = tier_matrices_incident(pts_inc)
    print(f"  Incident M1->M2 tier shift: {matrices['m1_vs_m2_tier_shifted_n']:,}/{matrices['n']:,} ({matrices['m1_vs_m2_tier_shifted_pct']}%)")

    # 5. Conditional survival in the zero-truncation incident cohort
    cs = conditional_survival_zero(incident)
    print("  Incident conditional 12-mo survival (Overall):", {k: (v["n_at_risk"], v["cs_12m"]) for k, v in cs["by_cancer"]["Overall"].items()})

    # 6. Export external KM curves
    export_external_km_frames()

    # Save cleanly into master_results.json without mutating any other key
    master_path = RES / "master_results.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))
    master["prediction_time_upgrade"]["incident_extended"] = pt.sanitize({
        "table1_incident_baseline": t1_inc,
        "table1_sequencing_overall": t1_seq_overall,
        "table1_day30_overall": t1_d30_overall,
        "incident_cox": cox_inc,
        "incident_sensitivities": sens,
        "incident_tier_matrices": matrices,
        "incident_conditional_survival": cs,
    })
    master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("Saved incident_extended into master_results.json cleanly.")


if __name__ == "__main__":
    main()
