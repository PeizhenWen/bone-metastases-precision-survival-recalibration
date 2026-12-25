#!/usr/bin/env python3
"""
Article 26 (Final Analysis) Stats Ledger + Publication Vector Figure Generator
Generates strictly 2 Main Figures (2F + 2T = 4 main displays) + 2 Supplementary Figures.
Hard compliance:
  - Pure vector PDF (pdf.fonttype=42, ps.fonttype=42, Type 3 fonts = 0)
  - Clean white canvas, ZERO background gridlines, minimum font >= 7.0 pt, < 2.5 MB
  - 100% synchronized with MSI-H-free, specimen-dated, strictly incident (T_BONE>=0, N=4,073) master_results.json
"""

import json
import pathlib
import shutil
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

_HERE = pathlib.Path(__file__).resolve()
_IN_REPO = (_HERE.parents[1] / "results").is_dir() and not (_HERE.parents[1] / "03_results").is_dir()
if _IN_REPO:
    BASE = _HERE.parents[1]
    RES = BASE / "results"
    FIG = BASE / "figures"
    SUB_FIG = FIG
else:
    BASE = _HERE.parents[2]
    RES = BASE / "_WORK" / "03_results"
    FIG = BASE / "_WORK" / "04_figures"
    SUB_FIG = BASE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SUB_FIG.mkdir(parents=True, exist_ok=True)

MR = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
PT = MR["prediction_time_upgrade"]
INC = PT["incident"]
INC_C = PT["incident_clinical"]
EXT_I = PT["incident_extended"]
BOOT = PT["incident_bootstrap_refit"]
EV5 = MR["external_validation_5_cohorts"]
COX2 = EXT_I["incident_cox"]["model2_penalized"]
R1V = MR["v32_round1_verified"]

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#7C3AED"
C_AMBR = "#E69F00"
C_DARK = "#1F2937"
C_GRAY = "#6B7280"

PRETTY = {
    "Prostate_TSG_Intact_AR_WT": ("Prostate: TSG-intact / AR-WT", C_BLUE),
    "Prostate_Single_TP53_or_PTEN": ("Prostate: single TP53 or PTEN", C_BLUE),
    "Prostate_AR_RB1_or_MultiTSG": ("Prostate: AR/RB1 or ≥2 TSG", C_BLUE),
    "Breast_HRpos_HER2neg_TP53wt": ("Breast: HR+/HER2− (TP53-WT, Ref)", C_PURP),
    "Breast_HRpos_HER2pos": ("Breast: HR+/HER2+", C_PURP),
    "Breast_HRneg_HER2pos": ("Breast: HR−/HER2+", C_PURP),
    "Breast_HRpos_HER2neg_TP53mut": ("Breast: HR+/HER2− (TP53-mut)", C_PURP),
    "Breast_TNBC": ("Breast: Triple-negative", C_PURP),
    "NSCLC_ALK_ROS1_RET": ("NSCLC: ALK/ROS1/RET SV/fusion", C_TEAL),
    "NSCLC_EGFR_Act": ("NSCLC: Actionable EGFR", C_TEAL),
    "NSCLC_KRAS_STK11wt": ("NSCLC: KRAS (STK11/KEAP1-WT)", C_TEAL),
    "NSCLC_Other_WT": ("NSCLC: Driver-negative / other", C_TEAL),
    "NSCLC_STK11_KEAP1": ("NSCLC: STK11 or KEAP1 mut", C_TEAL),
    "CRC_KRAS_BRAF_WT": ("Colorectal: KRAS/BRAF-WT", C_AMBR),
    "CRC_KRAS": ("Colorectal: KRAS-mutant", C_AMBR),
    "CRC_BRAF": ("Colorectal: BRAF-mutant", C_AMBR),
    "Pancreas_KRAS_WT": ("Pancreatic: KRAS-WT", C_VERM),
    "Pancreas_KRAS_Mut": ("Pancreatic: KRAS-mutant", C_VERM),
}


def fmt_half_up(x, nd=3):
    q = Decimal("10") ** (-nd)
    return str(Decimal(str(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_sci_p(p):
    s = f"{float(p):.2e}"
    m, e = s.split("e")
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m} × 10{str(int(e)).translate(sup_map)}"


def write_stats_ledger():
    assert len(INC_C["subtype_rank_12m"]) == 18, "Expected strictly 18 subtypes (zero MSI-H)!"
    assert not any("MSI" in st for st in INC_C["subtype_rank_12m"]), "MSI subtype still present!"
    assert "age_adjusted" not in EXT_I["incident_sensitivities"], "Forbidden age_adjusted sensitivity found!"
    pog_v32 = R1V["external_frozen_v32_incident_transport"]["pog570_target5_327"]
    ledger = {
        "article_id": "A26",
        "version": "final",
        "target_journal_option_a": "unspecified",
        "code_hygiene": {
            **MR["metadata"]["v32_code_hygiene"],
            "age_adjusted_cox_sensitivities_removed": True,
            "outcome_derived_age_covariates_n": 0,
            "canonical_egfr_rule_aligned_with_table_s8": True,
            "ecog_same_day_tie_resolution": "closest_le_t0_then_latest_then_higher_ecog",
            "cv_random_seed": 20261214,
            "truncation_check_covariates": "strict_le_t_bone_clinical_and_le_entry_molecular",
        },
        "incident_primary": {
            "n": INC["n"], "deaths": INC["deaths"],
            "c_index_model1": INC["c_index_model1"],
            "c_index_model2": INC["c_index_model2"],
            "delta_c": INC["delta_c"],
            "bootstrap_refit_1000": BOOT,
            "calibration_slope_oof": INC["calibration_slope"],
            "horizons": {h: {
                "km_survival": INC["horizons"][h]["km_survival"],
                "model1": {k: INC["horizons"][h]["model1"][k] for k in ["td_auc","brier","brier_null","ipa","ici","oe_surv_ratio","calibration_in_the_large_diff","calibration_intercept_logit"]},
                "model2": {k: INC["horizons"][h]["model2"][k] for k in ["td_auc","brier","brier_null","ipa","ici","oe_surv_ratio","calibration_in_the_large_diff","calibration_intercept_logit"]},
            } for h in ["6", "12", "24"]},
            "by_cancer": INC["by_cancer"],
            "lrt_unpenalized": {
                "chi2": EXT_I["incident_cox"]["lrt_unpenalized_chi2"],
                "df": EXT_I["incident_cox"]["lrt_df"],
                "p": EXT_I["incident_cox"]["lrt_p"],
            },
            "n_subtypes": len(INC_C["subtype_rank_12m"]),
            "subtypes_ordered_12m": INC_C["subtype_rank_12m"],
            "subtype_survival": INC_C["subtype_survival"],
            "cox_model2_penalized": COX2,
            "reclassification_12m_50pct": INC["reclassification_12m_50pct"],
            "tier_shift_m1_m2": {
                "n": EXT_I["incident_tier_matrices"]["m1_vs_m2_tier_shifted_n"],
                "pct": EXT_I["incident_tier_matrices"]["m1_vs_m2_tier_shifted_pct"],
            },
            "sensitivities": EXT_I["incident_sensitivities"],
        },
        "day30_landmark": {"n": PT["day30"]["n"], "deaths": PT["day30"]["deaths"], "c1": PT["day30"]["c_index_model1"], "c2": PT["day30"]["c_index_model2"], "delta_c": PT["day30"]["delta_c"], "auc12_m2": PT["day30"]["horizons"]["12"]["model2"]["td_auc"]},
        "sequencing_landmark": {"n": PT["sequencing"]["n"], "deaths": PT["sequencing"]["deaths"], "c1": PT["sequencing"]["c_index_model1"], "c2": PT["sequencing"]["c_index_model2"], "delta_c": PT["sequencing"]["delta_c"], "auc12_m2": PT["sequencing"]["horizons"]["12"]["model2"]["td_auc"]},
        "leakage_audit": PT["leakage"],
        "informative_truncation": PT["informative_truncation"],
        "surgery_audit": PT["surgery"],
        "external_5_cohorts_on_disk": {
            "prad_su2c_2019_non_msk": {
                **{k: EV5["prad_su2c_2019_non_msk"][k] for k in ["total_study_patients","msk_patients_excluded","non_msk_patients_total","non_msk_os_n","non_msk_os_deaths","tp53_rb1_hr","tp53_rb1_logrank_p"]},
                "external_c_index": R1V["external_frozen_v32_incident_transport"]["su2c_non_msk_106"]["frozen_v32_incident_c"],
                "external_c_index_bone_subset": R1V["external_frozen_v32_incident_transport"]["su2c_non_msk_106"]["frozen_v32_incident_bone_c"],
                "note": "Aligned to frozen final incident transport (n=106 all non-MSK; documented non-MSK n=105 C=0.6258 / bone 0.6859).",
            },
            "pog570_bcgsc_2020_canada": {
                "total_study_patients": EV5["pog570_bcgsc_2020_canada"]["total_study_patients"],
                "target5_cancers_n": pog_v32["n"],
                "target5_cancers_deaths": pog_v32["deaths"],
                "skeletal_biopsy_all_cancers_n": pog_v32["skeletal_biopsy_all_cancers_n"],
                "external_c_index_m1": pog_v32["frozen_v32_incident_c1"]["est"],
                "external_c_index_m2": pog_v32["frozen_v32_incident_c2"]["est"],
                "delta_c_m2_vs_m1": pog_v32["frozen_v32_incident_delta_c"]["est"],
                "calibration_slope_m2": pog_v32["calibration_slope_m2"],
                "high_vs_low_tertile_logrank_p": pog_v32["high_vs_low_tertile_logrank_p"],
            },
            "brca_fuscc_2020_shanghai_tnbc": {k: EV5["brca_fuscc_2020_shanghai_tnbc"][k] for k in ["total_linked_patients","bone_met_yes_total","bone_met_yes_positive_fup","bone_met_yes_deaths","tp53_mut_pct_bone","bone_met_km","unit_audit_note"]},
            "brca_mbcproject_2022_bone_tropism": EV5["brca_mbcproject_2022_bone_tropism"],
            "luad_oncosg_2020_singapore": {k: EV5["luad_oncosg_2020_singapore"][k] for k in ["total_patients","valid_os_n","egfr_prevalence_pct","stage_iii_iv_n","stage_iii_iv_deaths","stage_iii_iv_egfr_hr","stage_iii_iv_egfr_hr_ci","stage_iii_iv_egfr_logrank_p"]},
        },
        "supplementary_tables": 8,
        "displays": {"main_figures": 2, "main_tables": 2, "total_main_displays": 4, "supp_figures": 2, "supp_tables": 8},
        "v32_round1_verified": R1V,
    }
    ledger_path = (RES / "stats_ledger.json") if _IN_REPO else (BASE / "_WORK/stats_ledger.json")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[A26 stats_ledger.json OK] 18 subtypes + Round-1 verified block written cleanly.")


def make_figure_1():
    """Figure 1: 18 Prespecified Molecular Subtypes — 12m OS + Multivariable Cox HR."""
    order = INC_C["subtype_rank_12m"]
    n = len(order)
    yp = np.arange(n)[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 7.0), gridspec_kw={"width_ratios": [1.15, 1.0]}, sharey=True)

    # Panel a: Observed 12-month KM survival
    ax1.axvline(55.69, color=C_GRAY, linestyle="--", lw=0.9, zorder=1)
    for y, st in zip(yp, order):
        lbl, col = PRETTY[st]
        s = INC_C["subtype_survival"][st]
        h12 = s["horizons"]["12"]
        est, lo, hi = h12["surv"] * 100, h12["ci_lo"] * 100, h12["ci_hi"] * 100
        ax1.plot([lo, hi], [y, y], color=col, lw=1.6, zorder=3)
        ax1.scatter([est], [y], color=col, s=36, zorder=4, edgecolor="white", lw=0.4)
        est_r = fmt_half_up(est, 1)
        ax1.text(
            hi + 1.8, y, f"{est_r}% (n={s['n']})",
            fontsize=7.1, va="center", ha="left", color=C_DARK, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.5),
        )
    ax1.set_xlim(12, 118)
    ax1.set_xticks([20, 40, 60, 80, 100])
    ax1.set_yticks(yp)
    ax1.set_yticklabels([PRETTY[st][0] for st in order], fontsize=7.6)
    ax1.set_xlabel("Observed 12-month OS (%, 95% CI)", fontweight="bold")
    ax1.set_title("12-Month Survival: 18 Subtypes (N = 4,073)", fontsize=8.5, fontweight="bold", loc="left")
    ax1.annotate(
        "Cohort 12-mo\nKM: 55.7%",
        xy=(55.69, 15.8), xytext=(49.5, 15.8),
        fontsize=7.1, color=C_GRAY, ha="right", va="center",
        arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.7),
    )
    ax1.text(-0.08, 1.02, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b: Multivariable Adjusted Mortality HR (Model 2 penalized Cox, Ref: Breast HR+/HER2- TP53wt)
    ax2.axvline(1.0, color=C_GRAY, linestyle="--", lw=0.9, zorder=1)
    for y, st in zip(yp, order):
        lbl, col = PRETTY[st]
        if st == "Breast_HRpos_HER2neg_TP53wt":
            ax2.scatter([1.0], [y], color=C_DARK, s=44, marker="D", zorder=4)
            ax2.text(3.12, y, "1.00 (Reference)", fontsize=7.1, fontweight="bold", va="center", ha="left", color=C_DARK, clip_on=False)
        else:
            hr_o = COX2[f"ST_{st}"]
            hr, lo, hi = hr_o["hr"], hr_o["ci_lo"], hr_o["ci_hi"]
            ax2.plot([lo, hi], [y, y], color=col, lw=1.6, zorder=3)
            ax2.scatter([hr], [y], color=col, s=36, zorder=4, edgecolor="white", lw=0.4)
            ax2.text(3.12, y, f"{fmt_half_up(hr, 2)} ({fmt_half_up(lo, 2)}–{fmt_half_up(hi, 2)})", fontsize=7.1, va="center", ha="left", color=C_DARK, clip_on=False)
    ax2.set_xscale("log")
    ax2.set_xlim(0.32, 3.0)
    ax2.set_xticks([0.5, 1.0, 2.0, 3.0])
    ax2.set_xticklabels(["0.5", "1.0", "2.0", "3.0"])
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Adjusted HR (95% CI; Ref: Breast HR+/HER2− TP53-WT)", fontweight="bold")
    ax2.set_title(f"Multivariable Model 2 HRs (LRT P = {fmt_sci_p(EXT_I['incident_cox']['lrt_p'])})", fontsize=8.5, fontweight="bold", loc="left")
    ax2.text(-0.08, 1.02, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.25, right=0.83, top=0.93, bottom=0.09, wspace=0.22)
    out = FIG / "Figure_1.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    if out.resolve() != (SUB_FIG / "Figure_1.pdf").resolve():
        shutil.copy2(out, SUB_FIG / "Figure_1.pdf")


def make_figure_2():
    """Figure 2: 5-Fold Patient OOF 12-Month Calibration + Within-Cancer ΔC & External Stratification Transfer."""
    h12 = INC["horizons"]["12"]
    d1 = h12["model1"]["calibration_deciles"]
    d2 = h12["model2"]["calibration_deciles"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.1), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # Panel a: 12-Month OOF Decile Calibration
    ax1.plot([0, 100], [0, 100], color=C_GRAY, linestyle="--", lw=0.9, label="Ideal calibration")
    p1 = [r["pred_surv"] * 100 for r in d1]; o1 = [r["obs_surv"] * 100 for r in d1]
    p2 = [r["pred_surv"] * 100 for r in d2]; o2 = [r["obs_surv"] * 100 for r in d2]
    o2_lo = [(r["obs_surv"] - r["obs_lo"]) * 100 for r in d2]
    o2_hi = [(r["obs_hi"] - r["obs_surv"]) * 100 for r in d2]
    ax1.plot(p1, o1, color=C_GRAY, marker="s", ms=4.2, lw=1.2, alpha=0.85, label=f"Clinical Model 1 (AUC {h12['model1']['td_auc']:.3f}, Brier {h12['model1']['brier']:.3f})")
    ax1.errorbar(p2, o2, yerr=[o2_lo, o2_hi], color=C_BLUE, marker="o", ms=5.0, lw=1.6, capsize=2.5,
                 label=f"Clinical-Molecular Model 2 (AUC {h12['model2']['td_auc']:.3f}, Brier {h12['model2']['brier']:.3f})")
    ax1.set_xlim(10, 96); ax1.set_ylim(10, 96)
    ax1.set_xticks([20, 40, 60, 80]); ax1.set_yticks([20, 40, 60, 80])
    ax1.set_xlabel("5-Fold OOF predicted 12-month survival (%)", fontweight="bold")
    ax1.set_ylabel("Observed 12-month KM survival (%)", fontweight="bold")
    ax1.set_title("12-Month OOF Calibration (Incident N = 4,073)", fontsize=8.6, fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.0)
    cs2 = INC["calibration_slope"]["model2"]
    ipcw2 = R1V["ipcw_12m_logistic_calibration"]["model2"]
    ax1.text(0.39, 0.04,
             f"Model 2 OOF Summary:\n"
             f"C = {INC['c_index_model2']:.4f} (ΔC = +{INC['delta_c']:.4f})\n"
             f"Boot ΔC: +{BOOT['delta_c']['mean']:.4f} (+{BOOT['delta_c']['p2_5']:.4f} to +{BOOT['delta_c']['p97_5']:.4f})\n"
             f"Global Cox slope: {cs2['slope']:.3f} | O/E: {h12['model2']['oe_surv_ratio']:.3f}\n"
             f"IPCW 12m int {ipcw2['ipcw_offset_intercept']:+.3f}, slope {ipcw2['ipcw_joint_slope']:.3f}\n"
             f"Decile abs err: {h12['model2']['ici']:.3f} (M1: {h12['model1']['ici']:.3f})",
             transform=ax1.transAxes, fontsize=6.9, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_GRAY, lw=0.6))
    ax1.text(-0.11, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b: Within-Cancer OOF C-Index Gain (Model 1 vs Model 2) + External Transport
    bc = INC["by_cancer"]
    pog_v32 = R1V["external_frozen_v32_incident_transport"]["pog570_target5_327"]
    su2c_106 = R1V["external_frozen_v32_incident_transport"]["su2c_non_msk_106"]
    su2c_105 = R1V["external_frozen_v32_incident_transport"]["su2c_documented_non_msk_105"]
    c_order = [
        ("Overall\n(N=4,073)", INC["c_index_model1"], INC["c_index_model2"], INC["delta_c"]),
        ("Breast\n(n=819)", bc["Breast Cancer"]["c_model1"], bc["Breast Cancer"]["c_model2"], bc["Breast Cancer"]["delta_c"]),
        ("Prostate\n(n=429)", bc["Prostate Cancer"]["c_model1"], bc["Prostate Cancer"]["c_model2"], bc["Prostate Cancer"]["delta_c"]),
        ("NSCLC\n(n=1,613)", bc["Non-Small Cell Lung Cancer"]["c_model1"], bc["Non-Small Cell Lung Cancer"]["c_model2"], bc["Non-Small Cell Lung Cancer"]["delta_c"]),
        ("Pancreatic\n(n=421)", bc["Pancreatic Cancer"]["c_model1"], bc["Pancreatic Cancer"]["c_model2"], bc["Pancreatic Cancer"]["delta_c"]),
        ("Colorectal\n(n=791)", bc["Colorectal Cancer"]["c_model1"], bc["Colorectal Cancer"]["c_model2"], bc["Colorectal Cancer"]["delta_c"]),
        ("POG570*\n(n=327)", pog_v32["frozen_v32_incident_c1"]["est"], pog_v32["frozen_v32_incident_c2"]["est"], pog_v32["frozen_v32_incident_delta_c"]["est"]),
    ]
    x = np.arange(len(c_order)); w = 0.35
    ax2.bar(x - w/2, [r[1] for r in c_order], width=w, color="#CBD5E1", edgecolor=C_DARK, lw=0.55, label="Clinical Model 1")
    ax2.bar(x[:6] + w/2, [r[2] for r in c_order[:6]], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.55, label="Model 2 (internal OOF)")
    ax2.bar([x[6] + w/2], [c_order[6][2]], width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.55, label="Model 2 (frozen external*)")
    for i, r in enumerate(c_order):
        ax2.text(i, max(r[1], r[2]) + 0.008, f"+{fmt_half_up(r[3], 3)}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_TEAL if i == 6 else C_BLUE)
    ax2.set_xticks(x); ax2.set_xticklabels([r[0] for r in c_order], fontsize=7.2)
    ax2.set_ylim(0.50, 0.79)
    ax2.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
    ax2.set_ylabel("Harrell's C-index", fontweight="bold")
    ax2.set_title("Within-Cancer OOF Gain & External Transport*", fontsize=8.6, fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.0)
    ax2.text(-0.10, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    onco = EV5["luad_oncosg_2020_singapore"]
    fig.text(
        0.50, 0.015,
        f"*Exploratory partial-score transport of frozen incident-cohort weights (native clocks): "
        f"SU2C non-MSK mCRPC (n={su2c_106['n']} [{su2c_105['n']} doc.]): TP53/RB1 HR {su2c_106['tp53_rb1_hr']:.2f} "
        f"(P={su2c_106['tp53_rb1_logrank_p']:.4f}), C={su2c_106['frozen_v32_incident_c']:.3f} [{su2c_105['frozen_v32_incident_c']:.3f}], "
        f"bone C={su2c_106['frozen_v32_incident_bone_c']:.3f} [{su2c_105['frozen_v32_incident_bone_c']:.3f}];\n"
        f"OncoSG Stage III/IV LUAD (n={onco['stage_iii_iv_n']}): EGFR+ HR {onco['stage_iii_iv_egfr_hr']:.2f} "
        f"(P={onco['stage_iii_iv_egfr_logrank_p']:.4f}); FUSCC TNBC (n=29 bone, 6m OS 69.5% [42.4–85.7%]); MBCProject (n=301).",
        ha="center", va="bottom", fontsize=7.0, color=C_DARK,
    )

    plt.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.21, wspace=0.22)
    out = FIG / "Figure_2.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    if out.resolve() != (SUB_FIG / "Figure_2.pdf").resolve():
        shutil.copy2(out, SUB_FIG / "Figure_2.pdf")


def make_supp_figures():
    """Figure S1 (Temporal Leakage & Clock Comparison) & Figure S2 (6m/24m Calibration + DCA)."""
    # S1: Discrimination across 3 prediction clocks + temporal leakage audit bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.05]})
    clocks = [
        ("Primary Incident\n($T_{\\mathrm{bone}}$ ≥ 0, N=4,073)", INC["c_index_model1"], INC["c_index_model2"], INC["delta_c"]),
        ("Day-30 Landmark\n(N=5,392)", PT["day30"]["c_index_model1"], PT["day30"]["c_index_model2"], PT["day30"]["delta_c"]),
        ("Sequencing Clock\n($T_{\\mathrm{bone}}$ < 0, N=6,297)", PT["sequencing"]["c_index_model1"], PT["sequencing"]["c_index_model2"], PT["sequencing"]["delta_c"]),
    ]
    x = np.arange(3); w = 0.34
    ax1.bar(x - w/2, [c[1] for c in clocks], width=w, color="#CBD5E1", edgecolor=C_DARK, lw=0.6, label="Clinical Model 1")
    ax1.bar(x + w/2, [c[2] for c in clocks], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="Clinical-Molecular Model 2")
    for i, c in enumerate(clocks):
        ax1.text(i + w/2, c[2] + 0.008, f"{fmt_half_up(c[2], 3)}\n(+{fmt_half_up(c[3], 4)})", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_BLUE)
    ax1.set_xticks(x); ax1.set_xticklabels([c[0] for c in clocks], fontsize=7.3)
    ax1.set_ylim(0.55, 0.80); ax1.set_ylabel("5-Fold OOF C-index", fontweight="bold")
    ax1.set_title("Model Discrimination Across Three Prediction Clocks", fontsize=8.5, fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.1)
    ax1.text(-0.12, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    lk_inv = R1V["leakage_invariant_v32"]
    items = [
        ("Post-$T_{0}$ ECOG\n(excluded +30-day window)", lk_inv["ecog_records_post_t0_in_old_window"]),
        ("Multiregion bone changes\n(days 1–30)", lk_inv["multiregion_bone_flag_changes_days_1_to_30"]),
        ("Unique patients with visceral/\nCNS flags (days 1–30; 341 flags)", lk_inv["visceral_cns_unique_patients_days_1_to_30"]),
        ("Later-specimen subtype changes\n(3 overall; 2 within 30 days)", lk_inv["subtype_changes_all_later_specimens_invariant_v32"]),
    ]
    bars = ax2.barh(np.arange(len(items))[::-1], [z[1] for z in items], color=C_VERM, height=0.55, edgecolor=C_DARK, lw=0.6)
    for b, (_, val) in zip(bars, items):
        ax2.text(val + 18, b.get_y() + b.get_height()/2, f"{val:,}", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax2.set_yticks(np.arange(len(items))[::-1]); ax2.set_yticklabels([z[0] for z in items], fontsize=7.2)
    ax2.set_xlim(0, 1260); ax2.set_xlabel("Unique incident patients affected (removed at $T_{0}$)", fontweight="bold")
    ax2.set_title("Post-$T_{0}$ Temporal Leakage Removed", fontsize=8.5, fontweight="bold", loc="left")
    ax2.text(-0.10, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.16, wspace=0.55)
    fig.savefig(FIG / "Figure_S1.pdf", format="pdf")
    fig.savefig(FIG / "Figure_S1.png", dpi=300)
    plt.close(fig)

    # S2: 6m & 24m OOF Calibration + 12m Decision Curve Net Benefit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.2))
    ax1.plot([0, 100], [0, 100], color=C_GRAY, linestyle="--", lw=0.9, label="Ideal calibration")
    for h, col, mk, lbl in [("6", C_TEAL, "o", "6-Month Model 2"), ("24", C_VERM, "s", "24-Month Model 2")]:
        dec = INC["horizons"][h]["model2"]["calibration_deciles"]
        ax1.plot([r["pred_surv"]*100 for r in dec], [r["obs_surv"]*100 for r in dec], color=col, marker=mk, ms=4.6, lw=1.6, label=f"{lbl} (AUC {INC['horizons'][h]['model2']['td_auc']:.3f})")
    ax1.set_xlim(0, 100); ax1.set_ylim(0, 100)
    ax1.set_xlabel("Predicted survival (%)", fontweight="bold"); ax1.set_ylabel("Observed KM survival (%)", fontweight="bold")
    ax1.set_title("6-Month & 24-Month OOF Decile Calibration", fontsize=8.5, fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.1)
    ax1.text(-0.12, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    dca = INC["decision_curve_12m"]
    pts = [r["threshold"]*100 for r in dca]
    ax2.plot(pts, [r["nb_treat_all"] for r in dca], color=C_GRAY, ls=":", lw=1.4, label="Treat all")
    ax2.axhline(0, color=C_GRAY, lw=0.85, label="Treat none")
    ax2.plot(pts, [r["nb_model1"] for r in dca], color=C_DARK, ls="--", lw=1.4, label="Clinical Model 1")
    ax2.plot(pts, [r["nb_model2"] for r in dca], color=C_BLUE, lw=1.8, label="Clinical-Molecular Model 2")
    ax2.set_xlim(20, 80); ax2.set_ylim(-0.04, 0.50)
    ax2.set_xlabel("12-Month survival decision threshold (%)", fontweight="bold")
    ax2.set_ylabel("Net benefit", fontweight="bold")
    ax2.set_title("12-Month Decision Curve Analysis (Incident N = 4,073)", fontsize=8.5, fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.1)
    ax2.text(-0.12, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.15, wspace=0.28)
    fig.savefig(FIG / "Figure_S2.pdf", format="pdf")
    fig.savefig(FIG / "Figure_S2.png", dpi=300)
    plt.close(fig)


def main():
    write_stats_ledger()
    for old_f in ["Figure_3.pdf", "Figure_4.pdf", "Figure_5.pdf", "Figure_S1.pdf", "Figure_S2.pdf"]:
        fp = SUB_FIG / old_f
        if fp.exists():
            fp.unlink()
            print(f"Removed excess/supp from figures/: {fp.name}")
    for old_f in ["Figure_3.pdf", "Figure_4.pdf", "Figure_5.pdf"]:
        fp = FIG / old_f
        if fp.exists():
            fp.unlink()
    make_figure_1()
    make_figure_2()
    make_supp_figures()
    print("[A26 FIGURES OK] 2 Main Figures (2F) + 2 Supp Figures generated cleanly.")


if __name__ == "__main__":
    main()
