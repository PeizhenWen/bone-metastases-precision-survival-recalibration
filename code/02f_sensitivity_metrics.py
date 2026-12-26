#!/usr/bin/env python3
"""
Article 26 (v4.1 — sensitivity Arbitration Supplemental Verification Metrics)
Computes and saves strictly verified, reproducible auxiliary metrics without
mutating any frozen primary results in master_results.json:
  1. Reverse-KM follow-up duration, 12-month censoring counts, IPCW weight bounds,
     and sequencing-to-bone-metastasis lead-time distribution (T_bone).
  2. 18-subtype multivariate log-rank test (separate from multivariable Model 2 vs Model 1 LRT).
  3. Complete incident Model 1 (14 covariates) & Model 2 (33 covariates) log-HRs plus
     cancer-specific Breslow baseline survival S0_c(6, 12, 24) and mean linear predictors mu_c,
     verified to machine precision (<1e-12) for full prediction reconstructability.
  4. 18-subtype-only ablation (excluding the 6 somatic modifiers) in 5-fold OOF CV.
  5. Harmonized LUAD-to-LUAD EGFR prevalence audit (MSK incident LUAD vs OncoSG LUAD)
     under both any-EGFR and identical canonical/in-frame rules.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

BASE = Path(__file__).resolve().parents[2]
RAW = BASE / "_WORK" / "01_raw_data" / "primary" / "msk_chord_2024"
VAL = BASE / "_WORK" / "01_raw_data" / "validation"
RES = BASE / "_WORK" / "03_results"
CODE = BASE / "_WORK" / "02_code"

spec_c = importlib.util.spec_from_file_location("m02c", CODE / "02c_prediction_time_upgrade.py")
m02c = importlib.util.module_from_spec(spec_c)
spec_c.loader.exec_module(m02c)

spec_e = importlib.util.spec_from_file_location("m02e", CODE / "02e_v32_round1_fixes.py")
m02e = importlib.util.module_from_spec(spec_e)
spec_e.loader.exec_module(m02e)


def main() -> None:
    base = pd.read_csv(RES / "msk_bone_analytic_cohort.csv.gz")
    pts_all = pd.read_csv(RES / "prediction_time_patient_level.csv.gz")
    pts = pts_all[pts_all["COHORT"] == "incident"].copy().reset_index(drop=True)
    assert len(pts) == 4073

    dates = m02c.load_sample_dates()
    alt = m02c.load_alteration_long(dates)
    first_site, bone = m02c.first_site_table()
    ecog = m02c.ecog_table()

    inc_src = base[base["T_BONE"] >= 0].copy()
    flags0 = m02c.flags_at_cutoff(alt, inc_src["PATIENT_ID"], inc_src["T_BONE"])
    sites0 = m02c.apply_sites(inc_src, first_site, bone, inc_src["T_BONE"].to_numpy(), ecog)
    inc_df = m02c.build_analysis_frame(inc_src, flags0, sites0, inc_src["TIME_M"], inc_src["DEATH"])
    assert len(inc_df) == 4073

    # 1. Follow-up, censoring at 12m, IPCW weights, and T_bone lead time
    t = pts["TIME"].to_numpy(float)
    e = pts["EVENT"].to_numpy(int)
    km_rev = KaplanMeierFitter().fit(t, event_observed=(1 - e))
    sf = km_rev.survival_function_["KM_estimate"]
    q25_fu = float(sf[sf <= 0.75].index[0])
    q75_fu = float(sf[sf <= 0.25].index[0])
    med_fu = float(km_rev.median_survival_time_)
    g12 = float(km_rev.predict(12.0))
    w_dead = [1.0 / max(float(km_rev.predict(max(tv - 1e-5, 0.0))), 0.05) for tv in t[(e == 1) & (t <= 12.0)]]
    tb = inc_src["T_BONE"].to_numpy(float)
    followup_and_timing = {
        "n": 4073,
        "deaths": int(e.sum()),
        "censored_total": int((e == 0).sum()),
        "reverse_km_median_fu_mo": round(med_fu, 2),
        "reverse_km_iqr_fu_mo": [round(q25_fu, 2), round(q75_fu, 2)],
        "dead_le_12m": int(((e == 1) & (t <= 12.0)).sum()),
        "alive_gt_12m": int((t > 12.0).sum()),
        "censored_le_12m": int(((e == 0) & (t <= 12.0)).sum()),
        "censored_le_12m_pct": round(100.0 * float(((e == 0) & (t <= 12.0)).mean()), 1),
        "g_12m": round(g12, 4),
        "ipcw_alive_weight_12m": round(1.0 / g12, 4),
        "ipcw_max_dead_weight_12m": round(max(w_dead), 4),
        "t_bone_median_days": round(float(np.median(tb)), 1),
        "t_bone_iqr_days": [round(float(np.percentile(tb, 25)), 1), round(float(np.percentile(tb, 75)), 1)],
        "t_bone_eq_0_n": int((tb == 0).sum()),
        "t_bone_ge_14d_n": int((tb >= 14).sum()),
        "t_bone_ge_14d_pct": round(100.0 * float((tb >= 14).mean()), 1),
        "t_bone_ge_30d_n": int((tb >= 30).sum()),
        "t_bone_ge_30d_pct": round(100.0 * float((tb >= 30).mean()), 1),
    }

    # 2. 18-subtype log-rank test
    mlr = multivariate_logrank_test(pts["TIME"], pts["MOL_SUBTYPE"], pts["EVENT"])
    logrank_18 = {
        "chi2": round(float(mlr.test_statistic), 2),
        "df": int(mlr.degrees_of_freedom),
        "p": float(mlr.p_value),
    }

    # 3. Complete Model 1 & Model 2 specification + exact cancer-specific baseline S0_c(6,12,24) & mu_c
    X1, X2 = m02c.design_matrices(inc_df)
    y = inc_df["TIME"].to_numpy(float)
    d = inc_df["EVENT"].to_numpy(int)
    ct = inc_df["CANCER_TYPE"].to_numpy(str)

    model_specs = {}
    for key, X in [("model1", X1), ("model2", X2)]:
        tr = X.copy()
        tr["TIME"] = y
        tr["EVENT"] = d
        cph = CoxPHFitter(penalizer=0.01).fit(tr, "TIME", "EVENT", show_progress=False)
        beta = cph.params_
        raw_lp = X.to_numpy(float) @ beta.to_numpy(float)
        ll_lp = cph.predict_log_partial_hazard(X).to_numpy(float)

        coefs = {}
        for feat, row in cph.summary.iterrows():
            coefs[str(feat)] = {
                "coef": round(float(row["coef"]), 4),
                "hr": round(float(row["exp(coef)"]), 3),
                "ci_lo": round(float(row["exp(coef) lower 95%"]), 3),
                "ci_hi": round(float(row["exp(coef) upper 95%"]), 3),
                "p": float(row["p"]),
            }

        baselines = {}
        max_err = 0.0
        for c in sorted(np.unique(ct)):
            m = ct == c
            mu_raw = float(np.mean(raw_lp[m]))
            h_map = {}
            s0_map = {}
            for h in (6, 12, 24):
                H_raw, mu_r = m02c.cumhaz_at(y[m], d[m], raw_lp[m], h)
                H_ll, mu_ll = m02c.cumhaz_at(y[m], d[m], ll_lp[m], h)
                s_raw = np.exp(-H_raw * np.exp(raw_lp[m] - mu_r))
                s_ll = np.exp(-H_ll * np.exp(ll_lp[m] - mu_ll))
                max_err = max(max_err, float(np.max(np.abs(s_raw - s_ll))))
                h_map[str(h)] = round(float(H_raw), 4)
                s0_map[str(h)] = round(float(np.exp(-H_raw)), 4)
            baselines[c] = {
                "n": int(m.sum()),
                "mu_c_raw_lp": round(mu_raw, 4),
                "H0": h_map,
                "S0": s0_map,
            }
        assert max_err < 1e-12, f"Reconstruction mismatch {max_err}"
        model_specs[key] = {
            "n_covariates": int(len(beta)),
            "penalizer": 0.01,
            "formula": "S_hat(t | x, c) = S0_c(t) ^ exp(x'beta - mu_c)",
            "max_reconstruction_err": max_err,
            "coefficients": coefs,
            "cancer_baselines": baselines,
        }

    # 4. 18-subtype-only ablation (excluding 6 pan-cohort somatic modifiers)
    mod_cols = ["NON_BRCA_PRAD_TP53", "MUT_ESR1", "MUT_PIK3CA", "ALT_BRCA12", "TMB_HIGH", "DEL_CDKN2A"]
    X2_subonly = X2.drop(columns=mod_cols).copy()
    subtype_only_oof = m02e.oof_eval_custom(inc_df, X1, X2_subonly)

    # 5. Harmonized LUAD-to-LUAD EGFR audit (MSK incident LUAD vs OncoSG LUAD)
    smp = pd.read_csv(RAW / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    smp_pt = (
        smp.dropna(subset=["PATIENT_ID"])
        .groupby("PATIENT_ID")["CANCER_TYPE_DETAILED"]
        .apply(lambda s: "|".join(sorted(set(s.dropna().astype(str)))))
        .to_dict()
    )
    inc_nsclc = inc_df[inc_df["CANCER_TYPE"] == "Non-Small Cell Lung Cancer"].copy()
    inc_nsclc["CT_DET"] = inc_nsclc["PATIENT_ID"].map(smp_pt)
    luad_sub = inc_nsclc[inc_nsclc["CT_DET"].astype(str).str.contains("Lung Adenocarcinoma", case=False, na=False)]

    op = pd.read_csv(VAL / "luad_oncosg_2020/luad_oncosg_2020_clinical_patient.csv.gz")
    om = pd.read_csv(VAL / "luad_oncosg_2020/luad_oncosg_2020_driver_mutations.csv.gz")
    om_eg = om[om["hugoGeneSymbol"] == "EGFR"]
    ovc = om_eg["mutationType"].astype(str)
    opc = om_eg["proteinChange"].astype(str)
    o_act = ovc.isin(["In_Frame_Del", "In_Frame_Ins"]) | (
        (ovc == "Missense_Mutation")
        & opc.str.contains(
            r"(?:^p\.)?(?:L858R|G719[A-Z]|L861[A-Z]|S768I|T790M)\b|(?:E746|L747|746_|747_|748_|749_|750_|770_|771_|772_|773_|774_).*delins",
            case=False,
            na=False,
        )
    )
    o_any_pts = set(om_eg["patientId"])
    o_act_pts = set(om_eg.loc[o_act, "patientId"])
    op_adv = op[op["STAGE"].isin(["III", "IV"])]

    egfr_harmonized = {
        "msk_incident_nsclc_n": int(len(inc_nsclc)),
        "msk_incident_nsclc_any_egfr_n": int(inc_nsclc["MUT_EGFR"].sum()),
        "msk_incident_nsclc_any_egfr_pct": round(100.0 * float(inc_nsclc["MUT_EGFR"].mean()), 1),
        "msk_incident_nsclc_canonical_inframe_n": int((inc_nsclc["MOL_SUBTYPE"] == "NSCLC_EGFR_Act").sum()),
        "msk_incident_nsclc_canonical_inframe_pct": round(100.0 * float((inc_nsclc["MOL_SUBTYPE"] == "NSCLC_EGFR_Act").mean()), 1),
        "msk_incident_luad_n": int(len(luad_sub)),
        "msk_incident_luad_any_egfr_n": int(luad_sub["MUT_EGFR"].sum()),
        "msk_incident_luad_any_egfr_pct": round(100.0 * float(luad_sub["MUT_EGFR"].mean()), 1),
        "msk_incident_luad_canonical_inframe_n": int((luad_sub["MOL_SUBTYPE"] == "NSCLC_EGFR_Act").sum()),
        "msk_incident_luad_canonical_inframe_pct": round(100.0 * float((luad_sub["MOL_SUBTYPE"] == "NSCLC_EGFR_Act").mean()), 1),
        "oncosg_luad_n": int(len(op)),
        "oncosg_luad_any_egfr_n": int(len(o_any_pts)),
        "oncosg_luad_any_egfr_pct": round(100.0 * len(o_any_pts) / len(op), 1),
        "oncosg_luad_canonical_inframe_n": int(len(o_act_pts)),
        "oncosg_luad_canonical_inframe_pct": round(100.0 * len(o_act_pts) / len(op), 1),
        "oncosg_stage34_luad_n": int(len(op_adv)),
        "oncosg_stage34_luad_any_egfr_n": int(op_adv["patientId"].isin(o_any_pts).sum()),
        "oncosg_stage34_luad_any_egfr_pct": round(100.0 * float(op_adv["patientId"].isin(o_any_pts).mean()), 1),
        "oncosg_stage34_luad_canonical_inframe_n": int(op_adv["patientId"].isin(o_act_pts).sum()),
        "oncosg_stage34_luad_canonical_inframe_pct": round(100.0 * float(op_adv["patientId"].isin(o_act_pts).mean()), 1),
    }

    out = {
        "followup_and_timing": followup_and_timing,
        "logrank_18_subtypes": logrank_18,
        "model_specs_full_incident": model_specs,
        "subtype_only_oof": subtype_only_oof,
        "egfr_harmonized": egfr_harmonized,
    }
    out_path = RES / "astra_arbitration_metrics.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_path}")
    print("  Follow-up:", followup_and_timing["reverse_km_median_fu_mo"], "mo; censored<=12m:", followup_and_timing["censored_le_12m"])
    print("  Subtype-only OOF:", subtype_only_oof)
    print("  EGFR harmonized LUAD:", egfr_harmonized["msk_incident_luad_canonical_inframe_pct"], "% MSK vs", egfr_harmonized["oncosg_luad_canonical_inframe_pct"], "% OncoSG")


if __name__ == "__main__":
    main()
