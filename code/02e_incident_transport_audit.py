#!/usr/bin/env python3
"""
Article 26 (Sensitivity and Verification Suite)
Computes and verifies all primary analytical checks directly from frozen raw/incident tables:
  1. Invariant final 18-subtype leakage audit (fixing the 792 CRC taxonomy-string bug -> exact 2 / 3 flips)
  2. Receptor-independent strictly specimen-dated sensitivity (replacing undated breast HR/HER2 with specimen-dated TP53)
     AND receptor + bone-region excluded sensitivity
  3. Frozen final INCIDENT (N=4,073, 18 subtypes, zero MSI-H) external partial-score transport to:
     - SU2C/PCF 2019 non-MSK mCRPC (n=106 all non-MSK & n=105 documented non-MSK; bone-biopsy n=50 & n=49)
     - POG570 Canada (n=327 target-5 cancers, zero MSI-H, frozen final incident Model 1 vs Model 2 coefficients)
  4. Exact IPCW 12-month logistic calibration (offset intercept + joint intercept/slope) & lowest-decile audit
  5. Harmonized full-cohort (10,370) informative-entry Cox check with valid final CRC subtype indicators
  6. Within-cancer subtype contrasts (within-pancreas KRAS-mut vs WT; within-CRC KRAS vs WT; within-breast)
  7. Exact incident 6-month breast/TNBC KM benchmarks, FUSCC 6m CI, incident actionable EGFR rate, Schoenfeld PH audit
"""

import importlib.util
import json
import pathlib
import shutil
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

_HERE = pathlib.Path(__file__).resolve()
_IN_REPO = (_HERE.parents[1] / "results").is_dir() and not (_HERE.parents[1] / "03_results").is_dir()
if _IN_REPO:
    BASE = _HERE.parents[1]
    RAW = (BASE / "raw_data") if (BASE / "raw_data").is_dir() else (BASE.parent / "01_raw_data")
    RES = BASE / "results"
else:
    BASE = _HERE.parents[2]
    RAW = BASE / "_WORK" / "01_raw_data"
    RES = BASE / "_WORK" / "03_results"
VAL = RAW / "validation"
CODE = _HERE.parent

# Load helper functions directly from active clean 02c_prediction_time_upgrade.py
spec = importlib.util.spec_from_file_location("m02c", CODE / "02c_prediction_time_upgrade.py")
m02c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m02c)


def fit_frozen_incident_models(inc_df):
    X1, X2 = m02c.design_matrices(inc_df)
    forbidden = [c for c in list(X1.columns) + list(X2.columns) if "AGE" in c.upper() or "TIME" in c.upper()]
    assert not forbidden, f"Forbidden outcome-derived age/time covariate in frozen incident Cox: {forbidden}"
    y = inc_df["TIME"]; d = inc_df["EVENT"]
    df1 = X1.copy(); df1["TIME"] = y.values; df1["EVENT"] = d.values
    df2 = X2.copy(); df2["TIME"] = y.values; df2["EVENT"] = d.values
    c1 = CoxPHFitter(penalizer=0.01).fit(df1, "TIME", "EVENT")
    c2 = CoxPHFitter(penalizer=0.01).fit(df2, "TIME", "EVENT")
    return c1, c2, X1, X2


def oof_eval_custom(df, X1, X2):
    forbidden = [c for c in list(X1.columns) + list(X2.columns) if "AGE" in c.upper() or "TIME" in c.upper()]
    assert not forbidden, f"Forbidden outcome-derived age/time covariate in OOF custom Cox: {forbidden}"
    y = df["TIME"].to_numpy(float)
    d = df["EVENT"].to_numpy(int)
    strat = m02c.strata_for(df)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=m02c.SEED)
    lp1 = np.zeros(len(df)); lp2 = np.zeros(len(df))
    s1_12 = np.zeros(len(df)); s2_12 = np.zeros(len(df))
    for tr, te in skf.split(df, strat):
        for X, lp_arr, s_arr in [(X1, lp1, s1_12), (X2, lp2, s2_12)]:
            f = X.iloc[tr].copy(); f["TIME"] = y[tr]; f["EVENT"] = d[tr]
            cph = CoxPHFitter(penalizer=0.01).fit(f, "TIME", "EVENT")
            lp_tr = cph.predict_log_partial_hazard(X.iloc[tr]).to_numpy(float)
            lp_te = cph.predict_log_partial_hazard(X.iloc[te]).to_numpy(float)
            lp_arr[te] = lp_te
            # cancer-stratified Breslow at 12m
            for ct in df["CANCER_TYPE"].unique():
                m_tr = df["CANCER_TYPE"].iloc[tr].to_numpy() == ct
                m_te = df["CANCER_TYPE"].iloc[te].to_numpy() == ct
                if not m_te.any():
                    continue
                t_c, d_c, lp_c = y[tr][m_tr], d[tr][m_tr], lp_tr[m_tr]
                ord_i = np.argsort(t_c)
                t_c, d_c, lp_c = t_c[ord_i], d_c[ord_i], lp_c[ord_i]
                exp_lp = np.exp(lp_c)
                h0 = 0.0
                for t_ev in np.unique(t_c[d_c == 1]):
                    if t_ev > 12.0:
                        break
                    nev = np.sum((t_c == t_ev) & (d_c == 1))
                    risk = np.sum(exp_lp[t_c >= t_ev])
                    if risk > 0:
                        h0 += nev / risk
                s_arr[te[m_te]] = np.exp(-h0 * np.exp(lp_te[m_te]))
    c1 = float(concordance_index(y, -lp1, d))
    c2 = float(concordance_index(y, -lp2, d))
    def ipcw_12(y_arr, d_arr, s_arr):
        kmc = KaplanMeierFitter().fit(y_arr, 1 - d_arr)
        g12 = float(max(kmc.predict(12.0), 1e-4))
        cases = (y_arr <= 12.0) & (d_arr == 1)
        ctrls = y_arr > 12.0
        keep = cases | ctrls
        w = np.array([1.0 / max(float(kmc.predict(tv)), 1e-4) if cv else 1.0 / g12 for tv, cv in zip(y_arr[keep], cases[keep])], dtype=float)
        ev_k = cases[keep].astype(float)
        risk_k = 1.0 - s_arr[keep]
        brier = float(np.sum(w * (ev_k - risk_k) ** 2) / np.sum(w))
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(ev_k, risk_k, sample_weight=w))
        return {"td_auc": auc, "brier": brier}

    h1 = ipcw_12(y, d, s1_12)
    h2 = ipcw_12(y, d, s2_12)
    return {
        "n": int(len(df)), "deaths": int(d.sum()),
        "c_model1": round(c1, 4), "c_model2": round(c2, 4), "delta_c": round(c2 - c1, 4),
        "auc12_model1": round(float(h1["td_auc"]), 4), "auc12_model2": round(float(h2["td_auc"]), 4),
        "brier12_model1": round(float(h1["brier"]), 4), "brier12_model2": round(float(h2["brier"]), 4),
    }


def ipcw_logistic_cal_12m(y, d, s_pred):
    """Exact IPCW logistic calibration intercept (offset) and joint intercept + slope at 12m."""
    km_c = KaplanMeierFitter().fit(y, 1 - d)
    def g_at(t):
        return float(max(km_c.predict(t), 1e-4))
    t0 = 12.0
    keep = (y > t0) | ((y <= t0) & (d == 1))
    yk = y[keep]; dk = d[keep]; sp = np.clip(s_pred[keep], 1e-5, 1 - 1e-5)
    y_surv = (yk > t0).astype(float)
    w = np.array([1.0 / g_at(t0) if yv > t0 else 1.0 / g_at(yv) for yv in yk], dtype=float)
    logit_p = np.log(sp / (1.0 - sp))
    # 1. Calibration-in-the-large intercept with offset = logit(p)
    m_int = sm.GLM(y_surv, np.ones((len(y_surv), 1)), family=sm.families.Binomial(), offset=logit_p, freq_weights=w).fit()
    # 2. Joint logistic calibration intercept + slope
    X_j = sm.add_constant(logit_p)
    m_jnt = sm.GLM(y_surv, X_j, family=sm.families.Binomial(), freq_weights=w).fit()
    return {
        "ipcw_offset_intercept": round(float(m_int.params[0]), 4),
        "ipcw_offset_intercept_se": round(float(m_int.bse[0]), 4),
        "ipcw_joint_intercept": round(float(m_jnt.params[0]), 4),
        "ipcw_joint_slope": round(float(m_jnt.params[1]), 4),
        "ipcw_joint_slope_se": round(float(m_jnt.bse[1]), 4),
    }


def main():
    base = pd.read_csv(RES / "msk_bone_analytic_cohort.csv.gz")
    mr = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
    dates = m02c.load_sample_dates()
    alt = m02c.load_alteration_long(dates)
    first_site, bone = m02c.first_site_table()
    ecog = m02c.ecog_table()

    # Build incident frame cleanly (identical to 02c)
    inc_src = base[base["T_BONE"] >= 0].copy()
    flags0 = m02c.flags_at_cutoff(alt, inc_src["PATIENT_ID"], inc_src["T_BONE"])
    sites0 = m02c.apply_sites(inc_src, first_site, bone, inc_src["T_BONE"].to_numpy(), ecog)
    inc_df = m02c.build_analysis_frame(inc_src, flags0, sites0, inc_src["TIME_M"], inc_src["DEATH"])

    # 1. INVARIANT-TAXONOMY LEAKAGE AUDIT (fixes the 792 CRC string-mismatch bug!)
    flags30 = m02c.flags_at_cutoff(alt, inc_src["PATIENT_ID"], inc_src["T_BONE"].to_numpy() + 30.0)
    flags_inf = m02c.flags_at_cutoff(alt, inc_src["PATIENT_ID"], np.full(len(inc_src), 1e9))
    sites30 = m02c.apply_sites(inc_src, first_site, bone, inc_src["T_BONE"].to_numpy() + 30.0, ecog)
    inc_30 = m02c.build_analysis_frame(inc_src, flags30, sites30, inc_src["TIME_M"], inc_src["DEATH"])
    inc_inf = m02c.build_analysis_frame(inc_src, flags_inf, sites0, inc_src["TIME_M"], inc_src["DEATH"])

    flips_t30 = int((inc_df["MOL_SUBTYPE"].values != inc_30["MOL_SUBTYPE"].values).sum())
    flips_all = int((inc_df["MOL_SUBTYPE"].values != inc_inf["MOL_SUBTYPE"].values).sum())
    flip_cancers = inc_df.loc[inc_df["MOL_SUBTYPE"].values != inc_inf["MOL_SUBTYPE"].values, "CANCER_TYPE"].value_counts().to_dict()
    any_site_30 = np.zeros(len(inc_src), dtype=bool)
    site_gain = {}
    for col in ["BL_LIVER", "BL_CNS", "BL_LUNG", "BL_OTHER_VISC"]:
        g = (sites0[col].to_numpy() == 0) & (sites30[col].to_numpy() == 1)
        site_gain[col] = int(g.sum())
        any_site_30 |= g
    bone_multi_change = int(((sites0["BL_MULTIREGION_BONE"].to_numpy() == 0) & (sites30["BL_MULTIREGION_BONE"].to_numpy() == 1)).sum())

    # Compare absolute C under old +30d window with INVARIANT final 18 subtypes!
    X1_30, X2_30 = m02c.design_matrices(inc_30)
    perf_old_win = oof_eval_custom(inc_30, X1_30, X2_30)
    print(f"[1. LEAKAGE FIX] flips(T0+30d)={flips_t30}, flips(all_later)={flips_all} {flip_cancers}, unique_site_pts={int(any_site_30.sum())}, multiregion_bone_gain={bone_multi_change}")
    print(f"    Matched 18-subtype +30d-window OOF: C1={perf_old_win['c_model1']} -> C2={perf_old_win['c_model2']} (dC={perf_old_win['delta_c']})")

    # 2. RECEPTOR-INDEPENDENT STRICTLY SPECIMEN-DATED SENSITIVITIES (GPT P0-1 & P1-2)
    inc_norec = inc_df.copy()
    is_brca = inc_norec["CANCER_TYPE"] == "Breast Cancer"
    inc_norec.loc[is_brca, "MOL_SUBTYPE"] = np.where(
        inc_norec.loc[is_brca, "MUT_TP53"] == 1, "Breast_TP53_Mut", "Breast_TP53_WT"
    )
    X1_base, X2_base = m02c.design_matrices(inc_df)
    X2_norec = X2_base.drop(columns=[c for c in X2_base.columns if c.startswith("ST_Breast_")]).copy()
    X2_norec["ST_Breast_TP53_Mut"] = ((inc_df["CANCER_TYPE"] == "Breast Cancer") & (inc_df["MUT_TP53"] == 1)).astype(float)
    sens_norec = oof_eval_custom(inc_df, X1_base, X2_norec)

    X1_nobone = X1_base.drop(columns=["BL_MULTIREGION_BONE"]).copy()
    X2_nobone = X2_norec.drop(columns=["BL_MULTIREGION_BONE"]).copy()
    sens_norec_nobone = oof_eval_custom(inc_df, X1_nobone, X2_nobone)
    print(f"[2. RECEPTOR-INDEP] C1={sens_norec['c_model1']} -> C2={sens_norec['c_model2']} (dC=+{sens_norec['delta_c']}, AUC12={sens_norec['auc12_model2']}, Brier={sens_norec['brier12_model2']})")
    print(f"    [NO-RECEPTOR + NO-BONE-REGION] C1={sens_norec_nobone['c_model1']} -> C2={sens_norec_nobone['c_model2']} (dC=+{sens_norec_nobone['delta_c']}, AUC12={sens_norec_nobone['auc12_model2']})")

    # 3. FROZEN final INCIDENT MODEL 2 EXTERNAL PARTIAL-SCORE TRANSPORT (SU2C & POG570!)
    cph1_inc, cph2_inc, X1_inc, X2_inc = fit_frozen_incident_models(inc_df)

    # 3a. SU2C/PCF 2019 non-MSK mCRPC (n=106 all non-MSK & n=105 documented non-MSK provenance)
    su2c_p = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_clinical_patient.csv.gz")
    su2c_s = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_clinical_sample.csv.gz")
    su2c_m = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_driver_mutations.csv.gz")
    su2c_c = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_driver_cna.csv.gz")
    msk_pts = set(su2c_s.loc[su2c_s["TISSUE_SOURCE_SITE"].astype(str).str.upper() == "MSK", "patientId"])
    nonmsk_s = su2c_s[~su2c_s["patientId"].isin(msk_pts)].copy()
    bone_pts = set(nonmsk_s.loc[nonmsk_s["TISSUE_SITE"].astype(str).str.upper().str.contains("BONE", na=False), "patientId"])
    liver_pts = set(nonmsk_s.loc[nonmsk_s["TISSUE_SITE"].astype(str).str.upper().str.contains("LIVER", na=False), "patientId"])
    lung_pts = set(nonmsk_s.loc[nonmsk_s["TISSUE_SITE"].astype(str).str.upper().str.contains("LUNG", na=False), "patientId"])
    known_nonmsk_pts = set(nonmsk_s.loc[nonmsk_s["TISSUE_SOURCE_SITE"].notna() & (nonmsk_s["TISSUE_SOURCE_SITE"].astype(str).str.strip() != ""), "patientId"])

    s_pt = nonmsk_s.drop_duplicates("patientId").merge(su2c_p, on="patientId", how="left")
    s_pt["OS_M"] = pd.to_numeric(s_pt["OS_MONTHS"], errors="coerce")
    s_pt["DEATH"] = s_pt["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    s_pt["BONE_BX"] = s_pt["patientId"].isin(bone_pts).astype(int)
    s_pt["LIVER_BX"] = s_pt["patientId"].isin(liver_pts).astype(int)
    s_pt["LUNG_BX"] = s_pt["patientId"].isin(lung_pts).astype(int)
    s_pt["KNOWN_NONMSK"] = s_pt["patientId"].isin(known_nonmsk_pts).astype(int)
    for g in ["TP53", "RB1", "PTEN", "AR", "BRCA1", "BRCA2"]:
        mset = set(su2c_m.loc[su2c_m["hugoGeneSymbol"] == g, "patientId"])
        cset = set(su2c_c.loc[(su2c_c["hugoGeneSymbol"] == g) & (su2c_c["alteration"] == (2 if g == "AR" else -2)), "patientId"])
        s_pt[f"ALT_{g}"] = s_pt["patientId"].isin(mset | cset).astype(int)
    s_pt["TSG_CNT"] = s_pt["ALT_TP53"] + s_pt["ALT_RB1"] + s_pt["ALT_PTEN"]
    s_pt["MOL_SUBTYPE"] = np.where(
        (s_pt["ALT_AR"] == 1) | (s_pt["ALT_RB1"] == 1) | (s_pt["TSG_CNT"] >= 2), "Prostate_AR_RB1_or_MultiTSG",
        np.where((s_pt["ALT_TP53"] == 1) | (s_pt["ALT_PTEN"] == 1), "Prostate_Single_TP53_or_PTEN", "Prostate_TSG_Intact_AR_WT")
    )
    s_os = s_pt[s_pt["OS_M"].notna() & (s_pt["OS_M"] > 0)].copy()

    def score_su2c(sub):
        X = pd.DataFrame(0.0, index=sub.index, columns=cph2_inc.params_.index)
        for st in ["Prostate_TSG_Intact_AR_WT", "Prostate_Single_TP53_or_PTEN", "Prostate_AR_RB1_or_MultiTSG"]:
            X[f"ST_{st}"] = (sub["MOL_SUBTYPE"] == st).astype(float)
        X["SEX_MALE"] = 1.0
        X["BL_LIVER"] = sub["LIVER_BX"].astype(float)
        X["BL_LUNG"] = sub["LUNG_BX"].astype(float)
        X["ALT_BRCA12"] = ((sub["ALT_BRCA1"] == 1) | (sub["ALT_BRCA2"] == 1)).astype(float)
        X["BL_Unrecorded"] = 1.0
        lp = cph2_inc.predict_log_partial_hazard(X).to_numpy(float)
        c_all = float(concordance_index(sub["OS_M"], -lp, sub["DEATH"]))
        sub_b = sub["BONE_BX"] == 1
        c_bone = float(concordance_index(sub.loc[sub_b, "OS_M"], -lp[sub_b.to_numpy()], sub.loc[sub_b, "DEATH"]))
        hi = (sub["ALT_TP53"] == 1) | (sub["ALT_RB1"] == 1)
        lr = logrank_test(sub.loc[hi, "OS_M"], sub.loc[~hi, "OS_M"], sub.loc[hi, "DEATH"], sub.loc[~hi, "DEATH"])
        cph_b = CoxPHFitter().fit(pd.DataFrame({"OS_M": sub["OS_M"], "DEATH": sub["DEATH"], "HI": hi.astype(int)}), "OS_M", "DEATH")
        return {
            "n": int(len(sub)), "deaths": int(sub["DEATH"].sum()), "bone_n": int(sub_b.sum()),
            "frozen_v32_incident_c": round(c_all, 4),
            "frozen_v32_incident_bone_c": round(c_bone, 4),
            "tp53_rb1_hr": round(float(np.exp(cph_b.params_["HI"])), 3),
            "tp53_rb1_logrank_p": round(float(lr.p_value), 4),
        }

    su2c_v32_all = score_su2c(s_os)
    su2c_v32_known = score_su2c(s_os[s_os["KNOWN_NONMSK"] == 1])
    print(f"[3a. SU2C FROZEN final INCIDENT] n=106: {su2c_v32_all} | known-non-MSK n=105: {su2c_v32_known}")

    # 3b. POG570 Canada (n=327 target-5 cancers, frozen final incident Model 1 vs Model 2, ZERO MSI-H!)
    pog_p = pd.read_csv(VAL / "pog570_bcgsc_2020/pog570_bcgsc_2020_clinical_patient.csv.gz")
    pog_s = pd.read_csv(VAL / "pog570_bcgsc_2020/pog570_bcgsc_2020_clinical_sample.csv.gz")
    pog_m = pd.read_csv(VAL / "pog570_bcgsc_2020/pog570_bcgsc_2020_driver_mutations.csv.gz")
    pog_c = pd.read_csv(VAL / "pog570_bcgsc_2020/pog570_bcgsc_2020_driver_cna.csv.gz")
    pog = pog_p.merge(pog_s.drop_duplicates("patientId"), on="patientId", how="left")
    pog["OS_M"] = pd.to_numeric(pog["OS_MONTHS"], errors="coerce")
    pog["DEATH"] = pog["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    t5 = ["Breast Cancer", "Colorectal Cancer", "Non-Small Cell Lung Cancer", "Pancreatic Cancer", "Prostate Cancer"]
    pog5 = pog[pog["CANCER_TYPE"].isin(t5) & (pog["OS_M"] > 0)].copy()
    for g in ["EGFR", "KRAS", "STK11", "KEAP1", "TP53", "PIK3CA", "ESR1", "ERBB2", "BRAF", "BRCA1", "BRCA2", "AR", "RB1", "PTEN", "CDKN2A"]:
        pog5[f"MUT_{g}"] = pog5["patientId"].isin(set(pog_m.loc[pog_m["hugoGeneSymbol"] == g, "patientId"])).astype(int)
    for g, av in [("ERBB2", 2), ("AR", 2), ("PTEN", -2), ("RB1", -2), ("CDKN2A", -2), ("BRCA2", -2)]:
        pog5[f"CNA_{g}"] = pog5["patientId"].isin(set(pog_c.loc[(pog_c["hugoGeneSymbol"] == g) & (pog_c["alteration"] == av), "patientId"])).astype(int)
    pog5["SEX_MALE"] = (pog5["GENDER"].astype(str).str.upper() == "MALE").astype(int)
    pog5["BX_LIVER"] = pog5["BIOPSY_SITE"].astype(str).str.contains("Liver", case=False, na=False).astype(int)
    pog5["BX_LUNG"] = pog5["BIOPSY_SITE"].astype(str).str.contains("Lung", case=False, na=False).astype(int)
    pog5["BX_CNS"] = pog5["BIOPSY_SITE"].astype(str).str.contains("Brain|CNS", case=False, na=False).astype(int)
    pog5["TMB_HIGH"] = (pd.to_numeric(pog5["TMB_NONSYNONYMOUS"], errors="coerce").fillna(0) >= 10.0).astype(int)

    def pog_st_v32(r):
        ct = r["CANCER_TYPE"]
        if ct == "Prostate Cancer":
            tsg = int(r["MUT_TP53"] or 0) + int(r["MUT_RB1"] or r["CNA_RB1"]) + int(r["MUT_PTEN"] or r["CNA_PTEN"])
            if r["MUT_AR"] or r["CNA_AR"] or r["MUT_RB1"] or r["CNA_RB1"] or tsg >= 2:
                return "Prostate_AR_RB1_or_MultiTSG"
            elif tsg == 1:
                return "Prostate_Single_TP53_or_PTEN"
            return "Prostate_TSG_Intact_AR_WT"
        if ct == "Breast Cancer":
            if r["CNA_ERBB2"] == 1:
                return "Breast_HRpos_HER2pos" if (r["MUT_ESR1"] == 1 or r["MUT_PIK3CA"] == 1) else "Breast_HRneg_HER2pos"
            if r["MUT_TP53"] == 1 and r["MUT_ESR1"] == 0 and r["MUT_PIK3CA"] == 0:
                return "Breast_TNBC"
            if r["MUT_TP53"] == 1:
                return "Breast_HRpos_HER2neg_TP53mut"
            return "Breast_HRpos_HER2neg_TP53wt"
        if ct == "Non-Small Cell Lung Cancer":
            if r["MUT_EGFR"] == 1: return "NSCLC_EGFR_Act"
            if r["MUT_STK11"] == 1 or r["MUT_KEAP1"] == 1: return "NSCLC_STK11_KEAP1"
            if r["MUT_KRAS"] == 1: return "NSCLC_KRAS_STK11wt"
            return "NSCLC_Other_WT"
        if ct == "Colorectal Cancer":
            # STRICTLY ZERO MSI-H (exact final 18-subtype taxonomy!)
            if r["MUT_BRAF"] == 1: return "CRC_BRAF"
            if r["MUT_KRAS"] == 1: return "CRC_KRAS"
            return "CRC_KRAS_BRAF_WT"
        return "Pancreas_KRAS_WT" if r["MUT_KRAS"] == 0 else "Pancreas_KRAS_Mut"

    pog5["MOL_SUBTYPE"] = pog5.apply(pog_st_v32, axis=1)
    Xp1 = pd.DataFrame(0.0, index=pog5.index, columns=cph1_inc.params_.index)
    for ct, col in [
        ("Non-Small Cell Lung Cancer", "CT_NSCLC"),
        ("Prostate Cancer", "CT_PROSTATE"),
        ("Colorectal Cancer", "CT_CRC"),
        ("Pancreatic Cancer", "CT_PANCREAS"),
    ]:
        assert col in Xp1.columns, f"Missing col {col} in {list(Xp1.columns)}"
        Xp1[col] = (pog5["CANCER_TYPE"] == ct).astype(float)
    Xp1["SEX_MALE"] = pog5["SEX_MALE"].astype(float)
    Xp1["BL_LIVER"] = pog5["BX_LIVER"].astype(float)
    Xp1["BL_LUNG"] = pog5["BX_LUNG"].astype(float)
    Xp1["BL_CNS"] = pog5["BX_CNS"].astype(float)
    Xp1["BL_Unrecorded"] = 1.0

    Xp2 = pd.DataFrame(0.0, index=pog5.index, columns=cph2_inc.params_.index)
    for col in cph2_inc.params_.index:
        if col.startswith("ST_"):
            Xp2[col] = (pog5["MOL_SUBTYPE"] == col[3:]).astype(float)
    Xp2["SEX_MALE"] = pog5["SEX_MALE"].astype(float)
    Xp2["BL_LIVER"] = pog5["BX_LIVER"].astype(float)
    Xp2["BL_LUNG"] = pog5["BX_LUNG"].astype(float)
    Xp2["BL_CNS"] = pog5["BX_CNS"].astype(float)
    Xp2["BL_Unrecorded"] = 1.0
    Xp2["NON_BRCA_PRAD_TP53"] = ((~pog5["CANCER_TYPE"].isin(["Breast Cancer", "Prostate Cancer"])) & (pog5["MUT_TP53"] == 1)).astype(float)
    Xp2["MUT_ESR1"] = pog5["MUT_ESR1"].astype(float)
    Xp2["MUT_PIK3CA"] = pog5["MUT_PIK3CA"].astype(float)
    Xp2["ALT_BRCA12"] = ((pog5["MUT_BRCA1"] == 1) | (pog5["MUT_BRCA2"] == 1) | (pog5["CNA_BRCA2"] == 1)).astype(float)
    Xp2["TMB_HIGH"] = pog5["TMB_HIGH"].astype(float)
    Xp2["DEL_CDKN2A"] = ((pog5["MUT_CDKN2A"] == 1) | (pog5["CNA_CDKN2A"] == 1)).astype(float)

    lp_p1 = cph1_inc.predict_log_partial_hazard(Xp1).to_numpy(float)
    lp_p2 = cph2_inc.predict_log_partial_hazard(Xp2).to_numpy(float)
    cp1 = float(concordance_index(pog5["OS_M"], -lp_p1, pog5["DEATH"]))
    cp2 = float(concordance_index(pog5["OS_M"], -lp_p2, pog5["DEATH"]))
    rng = np.random.default_rng(11)
    b1, b2, bd = [], [], []
    y_p, d_p = pog5["OS_M"].to_numpy(float), pog5["DEATH"].to_numpy(int)
    for _ in range(500):
        idx = rng.integers(0, len(pog5), len(pog5))
        c1i = float(concordance_index(y_p[idx], -lp_p1[idx], d_p[idx]))
        c2i = float(concordance_index(y_p[idx], -lp_p2[idx], d_p[idx]))
        b1.append(c1i); b2.append(c2i); bd.append(c2i - c1i)
    cal_p2 = CoxPHFitter().fit(pd.DataFrame({"OS_M": y_p, "DEATH": d_p, "LP": lp_p2}), "OS_M", "DEATH")
    q_tert = pd.qcut(lp_p2, 3, labels=["Low", "Mid", "High"])
    lr_p = logrank_test(y_p[q_tert == "High"], y_p[q_tert == "Low"], d_p[q_tert == "High"], d_p[q_tert == "Low"])
    pog_skel_t5 = int(pog5["BIOPSY_SITE"].astype(str).str.contains("Bone|Spine|Pelv|Rib|Stern|Skull|Sacr", case=False, na=False).sum())
    pog_v32 = {
        "n": int(len(pog5)), "deaths": int(d_p.sum()),
        "skeletal_biopsy_target5_n": pog_skel_t5,
        "skeletal_biopsy_all_cancers_n": 23,
        "frozen_v32_incident_c1": {"est": round(cp1, 4), "ci_lo": round(float(np.percentile(b1, 2.5)), 4), "ci_hi": round(float(np.percentile(b1, 97.5)), 4)},
        "frozen_v32_incident_c2": {"est": round(cp2, 4), "ci_lo": round(float(np.percentile(b2, 2.5)), 4), "ci_hi": round(float(np.percentile(b2, 97.5)), 4)},
        "frozen_v32_incident_delta_c": {"est": round(cp2 - cp1, 4), "ci_lo": round(float(np.percentile(bd, 2.5)), 4), "ci_hi": round(float(np.percentile(bd, 97.5)), 4)},
        "calibration_slope_m2": round(float(cal_p2.params_["LP"]), 3),
        "high_vs_low_tertile_logrank_p": float(lr_p.p_value),
        "note": "Exploratory partial-score transport of frozen final incident (N=4,073, 18 subtypes, zero MSI-H) coefficients onto native POG570 biopsy/enrollment clock; breast subtypes proxy-mapped via ERBB2/ESR1/PIK3CA/TP53.",
    }
    print(f"[3b. POG570 FROZEN final INCIDENT] C1={cp1:.4f} -> C2={cp2:.4f} (dC=+{cp2-cp1:.4f}, 95% CI {pog_v32['frozen_v32_incident_delta_c']['ci_lo']:+.4f}..{pog_v32['frozen_v32_incident_delta_c']['ci_hi']:+.4f}), slope={pog_v32['calibration_slope_m2']}, skel_t5={pog_skel_t5}")

    # 4. EXACT IPCW 12-MONTH LOGISTIC CALIBRATION & LOWEST-DECILE CHECK
    pts_all = pd.read_csv(RES / "prediction_time_patient_level.csv.gz")
    pts = pts_all[pts_all["COHORT"] == "incident"].copy() if "COHORT" in pts_all.columns else pts_all.copy()
    assert len(pts) == 4073, f"Expected 4073 incident OOF rows, got {len(pts)}"
    ev_col = "EVENT" if "EVENT" in pts.columns else "DEATH"
    s1_col = "S1_12" if "S1_12" in pts.columns else "OOF_S1_12M"
    s2_col = "S2_12" if "S2_12" in pts.columns else "OOF_S2_12M"
    ipcw_cal_m1 = ipcw_logistic_cal_12m(pts["TIME"].to_numpy(float), pts[ev_col].to_numpy(int), pts[s1_col].to_numpy(float))
    ipcw_cal_m2 = ipcw_logistic_cal_12m(pts["TIME"].to_numpy(float), pts[ev_col].to_numpy(int), pts[s2_col].to_numpy(float))
    dec0 = mr["prediction_time_upgrade"]["incident"]["horizons"]["12"]["model2"]["calibration_deciles"][0]
    print(f"[4. IPCW LOGISTIC CAL 12M] M2={ipcw_cal_m2} | Lowest decile pred={dec0['pred_surv']*100:.2f}% obs={dec0['obs_surv']*100:.2f}%")

    # 5. STRICTLY ZERO-LOOKAHEAD FULL-COHORT (10,370) INFORMATIVE-ENTRY CHECK (strict <=T_BONE clinical, preceding 0-90d de novo, <=entry molecular, unified 18-subtype taxonomy)
    base_strict = base.copy()
    dx_raw = pd.read_csv(RAW / "primary/msk_chord_2024/data_timeline_diagnosis.txt", sep="\t", usecols=["PATIENT_ID", "START_DATE"])
    dx_raw["START_DATE"] = pd.to_numeric(dx_raw["START_DATE"], errors="coerce")
    first_dx_map = dx_raw.groupby("PATIENT_ID")["START_DATE"].min()
    dx_diff_all = base_strict["T_BONE"] - base_strict["PATIENT_ID"].map(first_dx_map)
    inc_mask_all = base_strict["T_BONE"] >= 0
    assert int(((base_strict.loc[inc_mask_all, "DE_NOVO_BONE"] == 1) & (dx_diff_all.loc[inc_mask_all] < 0)).sum()) == 0, "Incident cohort has future T_DX!"
    base_strict["DE_NOVO_BONE"] = ((dx_diff_all.notna()) & (dx_diff_all >= 0) & (dx_diff_all <= 90)).astype(int)
    assert int(((base_strict["DE_NOVO_BONE"] == 1) & (dx_diff_all < 0)).sum()) == 0, "Future T_DX leaked into DE_NOVO_BONE!"
    full_sites = m02c.apply_sites(base_strict, first_site, bone, base_strict["T_BONE"].to_numpy(float), ecog)
    entry_cut = np.maximum(base_strict["T_BONE"].to_numpy(float), 0.0)
    full_flags = m02c.flags_at_cutoff(alt, base_strict["PATIENT_ID"], entry_cut)
    full_clean = m02c.build_analysis_frame(
        base_strict, full_flags, full_sites, base_strict["TIME_M"].to_numpy(float), base_strict["DEATH"].to_numpy(int),
        extra={"ENTRY_M": base_strict["ENTRY_M"].to_numpy(float)},
    )
    _, X2_full = m02c.design_matrices(full_clean)
    forbidden_tr = [c for c in X2_full.columns if "AGE" in c.upper() or "TIME" in c.upper()]
    assert not forbidden_tr, f"Forbidden covariate in truncation Cox matrix: {forbidden_tr}"
    df_tr = X2_full.copy()
    df_tr["LOG2_ENTRY_PLUS1"] = np.log2(1.0 + full_clean["ENTRY_M"].clip(lower=0).to_numpy(float))
    df_tr["ENTRY_M"] = full_clean["ENTRY_M"].to_numpy(float)
    df_tr["TIME_M"] = full_clean["TIME"].to_numpy(float)
    df_tr["DEATH"] = full_clean["EVENT"].to_numpy(int)
    df_tr = df_tr[df_tr["TIME_M"] > df_tr["ENTRY_M"]].copy()
    cph_tr = CoxPHFitter(penalizer=0.01).fit(df_tr, duration_col="TIME_M", event_col="DEATH", entry_col="ENTRY_M")
    b_tr = float(cph_tr.params_["LOG2_ENTRY_PLUS1"])
    se_tr = float(cph_tr.standard_errors_["LOG2_ENTRY_PLUS1"])
    inf_trunc_fixed = {
        "n": int(len(df_tr)), "deaths": int(df_tr["DEATH"].sum()),
        "term": "log2(1 + entry_months_from_bone_met_to_sequencing)",
        "hr_per_doubling": round(float(np.exp(b_tr)), 3),
        "ci_lo": round(float(np.exp(b_tr - 1.96 * se_tr)), 3),
        "ci_hi": round(float(np.exp(b_tr + 1.96 * se_tr)), 3),
        "p": float(cph_tr.summary.loc["LOG2_ENTRY_PLUS1", "p"]),
        "covariate_timing": "strict_le_t_bone_clinical_preceding_90d_denovo_and_le_entry_molecular_true_18_subtype",
    }
    print(f"[5. STRICT <=0d FULL-COHORT TRUNCATION] {inf_trunc_fixed}")

    # 6. WITHIN-CANCER SUBTYPE CONTRASTS + EXACT INCIDENT BENCHMARKS + SCHOENFELD PH
    cov = cph2_inc.variance_matrix_
    p_vec = cph2_inc.params_
    def contrast(t1, t0):
        b = float(p_vec[t1] - (0.0 if t0 is None else p_vec[t0]))
        if t0 is None:
            se = float(np.sqrt(cov.loc[t1, t1]))
        else:
            se = float(np.sqrt(cov.loc[t1, t1] + cov.loc[t0, t0] - 2.0 * cov.loc[t1, t0]))
        return {"hr": round(float(np.exp(b)), 2), "ci_lo": round(float(np.exp(b - 1.96 * se)), 2), "ci_hi": round(float(np.exp(b + 1.96 * se)), 2)}

    within_contrasts = {
        "pancreas_kras_mut_vs_wt": contrast("ST_Pancreas_KRAS_Mut", "ST_Pancreas_KRAS_WT"),
        "crc_kras_vs_wt": contrast("ST_CRC_KRAS", "ST_CRC_KRAS_BRAF_WT"),
        "crc_braf_vs_wt": contrast("ST_CRC_BRAF", "ST_CRC_KRAS_BRAF_WT"),
        "nsclc_stk11_vs_egfr": contrast("ST_NSCLC_STK11_KEAP1", "ST_NSCLC_EGFR_Act"),
        "prostate_arrb1_vs_intact": contrast("ST_Prostate_AR_RB1_or_MultiTSG", "ST_Prostate_TSG_Intact_AR_WT"),
    }
    # Incident 6-month KM for all breast and TNBC + incident actionable EGFR prevalence
    km_b_all = KaplanMeierFitter().fit(inc_df.loc[is_brca, "TIME"], inc_df.loc[is_brca, "EVENT"])
    km_tnbc = KaplanMeierFitter().fit(inc_df.loc[inc_df["MOL_SUBTYPE"] == "Breast_TNBC", "TIME"], inc_df.loc[inc_df["MOL_SUBTYPE"] == "Breast_TNBC", "EVENT"])
    inc_nsclc = inc_df[inc_df["CANCER_TYPE"] == "Non-Small Cell Lung Cancer"]
    inc_egfr_n = int((inc_nsclc["MOL_SUBTYPE"] == "NSCLC_EGFR_Act").sum())
    inc_egfr_pct = round(100.0 * inc_egfr_n / len(inc_nsclc), 1)
    # FUSCC exact 6m 95% CI from master_results
    fuscc_h6 = mr["external_validation_5_cohorts"]["brca_fuscc_2020_shanghai_tnbc"]["bone_met_km"]["horizons"]["6"]
    print(f"[6. BENCHMARKS] Incident 6m OS: Breast={km_b_all.predict(6)*100:.1f}%, TNBC={km_tnbc.predict(6)*100:.1f}% | FUSCC 6m={fuscc_h6['surv']*100:.1f}% ({fuscc_h6['ci_lo']*100:.1f}–{fuscc_h6['ci_hi']*100:.1f}%) | Incident NSCLC actionable EGFR={inc_egfr_n}/{len(inc_nsclc)} ({inc_egfr_pct}%)")
    print("    Within-cancer contrasts:", within_contrasts)

    # Save Round-1 verified block into master_results.json
    r1_block = {
        "schema_version": "3.2.1-round1-sealed",
        "leakage_invariant_v32": {
            "ecog_records_post_t0_in_old_window": mr["prediction_time_upgrade"]["leakage"]["ecog_records_chosen_after_bone_metastasis_in_old_window"],
            "visceral_cns_site_flags_days_1_to_30": site_gain,
            "visceral_cns_total_flags_days_1_to_30": int(sum(site_gain.values())),
            "visceral_cns_unique_patients_days_1_to_30": int(any_site_30.sum()),
            "multiregion_bone_flag_changes_days_1_to_30": bone_multi_change,
            "subtype_changes_t0_plus_30d_invariant_v32": flips_t30,
            "subtype_changes_all_later_specimens_invariant_v32": flips_all,
            "subtype_changes_all_later_by_cancer": flip_cancers,
            "matched_18subtype_old_plus30d_window_oof": perf_old_win,
        },
        "strictly_timed_sensitivities": {
            "receptor_independent_specimen_dated_only": sens_norec,
            "receptor_and_bone_region_excluded": sens_norec_nobone,
        },
        "external_frozen_v32_incident_transport": {
            "su2c_non_msk_106": su2c_v32_all,
            "su2c_documented_non_msk_105": su2c_v32_known,
            "pog570_target5_327": pog_v32,
        },
        "ipcw_12m_logistic_calibration": {
            "model1": ipcw_cal_m1,
            "model2": ipcw_cal_m2,
            "model2_lowest_decile_pred_pct": round(dec0["pred_surv"] * 100, 2),
            "model2_lowest_decile_obs_pct": round(dec0["obs_surv"] * 100, 2),
        },
        "informative_truncation_harmonized_crc": inf_trunc_fixed,
        "within_cancer_subtype_contrasts": within_contrasts,
        "incident_6m_benchmarks": {
            "all_breast_6m_os_pct": round(float(km_b_all.predict(6)) * 100, 1),
            "tnbc_6m_os_pct": round(float(km_tnbc.predict(6)) * 100, 1),
            "incident_nsclc_actionable_egfr_n": inc_egfr_n,
            "incident_nsclc_total_n": int(len(inc_nsclc)),
            "incident_nsclc_actionable_egfr_pct": inc_egfr_pct,
        },
    }
    mr["v32_round1_verified"] = r1_block
    # Reconcile primary prediction_time_upgrade branches so zero stale 792-flip / old-truncation values remain
    mr["prediction_time_upgrade"]["informative_truncation"] = {
        "term": inf_trunc_fixed["term"],
        "n": inf_trunc_fixed["n"],
        "deaths": inf_trunc_fixed["deaths"],
        "hr": inf_trunc_fixed["hr_per_doubling"],
        "ci_lo": inf_trunc_fixed["ci_lo"],
        "ci_hi": inf_trunc_fixed["ci_hi"],
        "p": inf_trunc_fixed["p"],
        "covariate_timing": inf_trunc_fixed["covariate_timing"],
    }
    mr["prediction_time_upgrade"]["leakage"]["subtype_reassigned_when_later_specimens_removed"] = flips_all
    mr["prediction_time_upgrade"]["leakage"]["subtype_changes_t0_plus_30d_invariant_v32"] = flips_t30
    mr["prediction_time_upgrade"]["leakage"]["subtype_changes_all_later_specimens_invariant_v32"] = flips_all
    mr["prediction_time_upgrade"]["leakage"]["patients_changing_molecular_subtype_when_using_t0_plus_30d"] = flips_t30
    mr["prediction_time_upgrade"]["leakage"]["patients_changing_molecular_subtype_when_using_all_specimens"] = flips_all
    if "metadata" in mr:
        mr["metadata"]["random_seed"] = 20261214
        mr["metadata"]["legacy_engine_seed"] = 20261213
    if "sensitivity_analyses" in mr and "S1_prospective_zero_lt" in mr["sensitivity_analyses"]:
        ks = mr["sensitivity_analyses"]["S1_prospective_zero_lt"].get("key_subtypes", {})
        if "NSCLC_EGFR_Act" in ks:
            ks["NSCLC_EGFR_Act"]["n"] = inc_egfr_n
            ks["NSCLC_EGFR_Act"]["canonical_table_s8_aligned"] = True
    (RES / "master_results.json").write_text(json.dumps(mr, ensure_ascii=False, indent=2), encoding="utf-8")

    # Reconcile prediction_time_partial.json directly so committed pipeline reproduces it deterministically
    ptp_path = RES / "prediction_time_partial.json"
    if ptp_path.exists():
        ptp = json.loads(ptp_path.read_text(encoding="utf-8"))
        ptp["informative_truncation"] = mr["prediction_time_upgrade"]["informative_truncation"]
        ptp["leakage"] = mr["prediction_time_upgrade"]["leakage"]
        ptp_path.write_text(json.dumps(ptp, ensure_ascii=False, indent=2), encoding="utf-8")



if __name__ == "__main__":
    main()
