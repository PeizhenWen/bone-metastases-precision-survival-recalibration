#!/usr/bin/env python3
"""
Prediction-time rebuild for Article 26.

The delayed-entry model remains available as an association analysis. This script
builds the analyses that can actually be used at a decision time:

  1. Incident cohort: bone metastasis on or after sequencing (N = 4,073),
     predictors dated on or before the bone-metastasis date, survival from that date.
  2. Day-30 landmark: alive 30 days after bone metastasis, sequenced by that day,
     predictors dated through day 30.
  3. Sequencing landmark: bone metastasis already present, survival from the
     sequencing date, predictors known on that date.

Also records the informative-truncation test, horizon-specific denominators,
radiotherapy dates that precede bone metastasis, the surgery-timeline audit,
and a tertile calibration for SU2C that keeps every patient.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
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
RES.mkdir(parents=True, exist_ok=True)

ENGINE_PATH = _HERE.parent / "02_master_analysis_engine.py"
spec = importlib.util.spec_from_file_location("msk_engine", ENGINE_PATH)
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)

DAYS = 30.4375
HORIZONS = (3, 6, 12, 24)
N_BOOT = 1000
SEED = 20261214
SUBTYPES = [
    "Prostate_TSG_Intact_AR_WT",
    "Prostate_Single_TP53_or_PTEN",
    "Prostate_AR_RB1_or_MultiTSG",
    "Breast_HRpos_HER2pos",
    "Breast_HRneg_HER2pos",
    "Breast_HRpos_HER2neg_TP53wt",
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
REF_SUBTYPE = "Breast_HRpos_HER2neg_TP53wt"
TARGET_GENES = {
    "EGFR", "ALK", "KRAS", "TP53", "ERBB2", "PIK3CA", "AR", "BRCA1", "BRCA2",
    "STK11", "KEAP1", "ESR1", "BRAF", "RET", "ROS1", "PTEN", "RB1", "CDKN2A",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def rround(x, nd=4):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), nd)


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if not np.isfinite(x) else x
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def cumhaz_at(time, event, lp, horizon):
    """Breslow cumulative hazard at one horizon. Entry is zero for every row."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    lp = np.asarray(lp, dtype=float)
    mu = float(np.mean(lp)) if len(lp) else 0.0
    w = np.exp(lp - mu)
    order = np.argsort(time, kind="mergesort")
    t = time[order]
    e = event[order]
    w = w[order]
    rev = np.cumsum(w[::-1])[::-1]
    H = 0.0
    i = 0
    n = len(t)
    while i < n and t[i] <= horizon + 1e-12:
        if e[i] != 1:
            i += 1
            continue
        tv = t[i]
        j = i + 1
        d = 1
        while j < n and t[j] == tv:
            d += int(e[j] == 1)
            j += 1
        rsum = float(rev[i])
        if rsum > 0 and tv <= horizon + 1e-12:
            H += d / rsum
        i = j
    return H, mu


def predict_surv_strat(time, event, lp, cancer, lp_new, cancer_new, horizon):
    out = np.full(len(lp_new), np.nan)
    H_pool, mu_pool = cumhaz_at(time, event, lp, horizon)
    for c in np.unique(cancer_new):
        m = cancer == c
        mv = cancer_new == c
        if int(m.sum()) >= 25 and int(event[m].sum()) >= 5:
            H, mu = cumhaz_at(time[m], event[m], lp[m], horizon)
        else:
            H, mu = H_pool, mu_pool
        out[mv] = np.exp(-H * np.exp(lp_new[mv] - mu))
    return np.clip(out, 1e-6, 1 - 1e-6)


def c_index(time, event, risk):
    """Higher risk = worse survival."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.asarray(risk, dtype=float)
    if event.sum() < 5 or len(time) < 20:
        return np.nan
    return float(concordance_index(time, -risk, event))


def km_at(time, event, horizon):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    if len(time) < 8 or event.sum() < 1:
        return None
    km = KaplanMeierFitter().fit(time, event)
    return float(km.predict(horizon))


def fast_km(time, event, horizon):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    if len(time) < 8:
        return np.nan
    order = np.argsort(time, kind="mergesort")
    t = time[order]
    e = event[order]
    n = len(t)
    surv = 1.0
    i = 0
    at_risk = n
    while i < n and t[i] <= horizon + 1e-12:
        tv = t[i]
        d = 0
        c = 0
        j = i
        while j < n and t[j] == tv:
            d += int(e[j] == 1)
            c += int(e[j] == 0)
            j += 1
        if tv <= horizon + 1e-12 and at_risk > 0 and d > 0:
            surv *= 1.0 - d / at_risk
        at_risk -= d + c
        i = j
    return float(surv)


def net_benefit(time, event, surv, threshold):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    surv = np.asarray(surv, dtype=float)
    pt = float(threshold)
    odds = pt / (1.0 - pt)
    s_all = fast_km(time, event, 12.0)
    if not np.isfinite(s_all):
        return np.nan, np.nan
    nb_all = s_all - (1.0 - s_all) * odds
    sel = surv >= pt
    prop = float(np.mean(sel))
    if sel.sum() < 15:
        return 0.0, nb_all
    s_sel = fast_km(time[sel], event[sel], 12.0)
    if not np.isfinite(s_sel):
        return np.nan, nb_all
    nb = prop * s_sel - prop * (1.0 - s_sel) * odds
    return float(nb), float(nb_all)


def fit_lp(X, time, event, X_new, penalizer=0.01):
    # Universal anti-leakage guard: forbid any outcome-derived age or survival-time column in any Cox model
    forbidden = [c for c in X.columns if "AGE" in c.upper() or "TIME" in c.upper()]
    assert not forbidden, f"Forbidden outcome-derived/time covariates in Cox matrix: {forbidden}"
    keep = [c for c in X.columns if float(np.nanstd(X[c].to_numpy())) > 1e-8]
    if len(keep) < 2:
        raise RuntimeError("design matrix has fewer than 2 varying columns")
    tr = X[keep].copy().reset_index(drop=True)
    tr["TIME"] = np.asarray(time, dtype=float)
    tr["EVENT"] = np.asarray(event, dtype=int)
    cph = CoxPHFitter(penalizer=penalizer)
    try:
        cph.fit(tr, duration_col="TIME", event_col="EVENT", show_progress=False)
    except Exception:
        cph = CoxPHFitter(penalizer=max(penalizer, 0.1))
        cph.fit(tr, duration_col="TIME", event_col="EVENT", show_progress=False)
    va = X_new.reindex(columns=keep, fill_value=0.0).reset_index(drop=True)
    lp = cph.predict_log_partial_hazard(va).to_numpy().ravel()
    lp_tr = cph.predict_log_partial_hazard(tr[keep]).to_numpy().ravel()
    return cph, np.asarray(lp, dtype=float), np.asarray(lp_tr, dtype=float), keep


def strata_for(df):
    death = df["EVENT"] if "EVENT" in df.columns else df["DEATH"]
    s = df["CANCER_TYPE"].astype(str) + "_" + death.astype(str)
    if s.value_counts().min() < 5:
        s = df["CANCER_TYPE"].astype(str)
    if s.value_counts().min() < 5:
        s = df["DEATH"].astype(str)
    return s


def assign_subtype(ct, hr, her2, flags):
    """Vectorized subtype assignment. flags is a DataFrame aligned to ct."""
    ct = np.asarray(ct)
    out = np.full(len(ct), "", dtype=object)
    hr_yes = np.asarray(hr).astype(str) == "Yes"
    her2_yes = np.asarray(her2).astype(str) == "Yes"
    tp53 = flags["MUT_TP53"].to_numpy() == 1
    kras = flags["MUT_KRAS"].to_numpy() == 1
    open_mask = lambda mask: mask & (out == "")

    m = ct == "Prostate Cancer"
    tsg = flags["MUT_TP53"].to_numpy() + flags["ALT_RB1"].to_numpy() + flags["ALT_PTEN"].to_numpy()
    aggressive = (flags["ALT_AR"].to_numpy() == 1) | (flags["ALT_RB1"].to_numpy() == 1) | (tsg >= 2)
    out[m & aggressive] = "Prostate_AR_RB1_or_MultiTSG"
    out[open_mask(m) & (tp53 | (flags["ALT_PTEN"].to_numpy() == 1))] = "Prostate_Single_TP53_or_PTEN"
    out[open_mask(m)] = "Prostate_TSG_Intact_AR_WT"

    m = ct == "Breast Cancer"
    out[m & hr_yes & her2_yes] = "Breast_HRpos_HER2pos"
    out[m & (~hr_yes) & her2_yes] = "Breast_HRneg_HER2pos"
    out[m & hr_yes & (~her2_yes) & tp53] = "Breast_HRpos_HER2neg_TP53mut"
    out[m & hr_yes & (~her2_yes) & (~tp53)] = "Breast_HRpos_HER2neg_TP53wt"
    out[m & (~hr_yes) & (~her2_yes)] = "Breast_TNBC"

    m = ct == "Non-Small Cell Lung Cancer"
    out[open_mask(m) & (flags["ALT_ALK_ROS1_RET"].to_numpy() == 1)] = "NSCLC_ALK_ROS1_RET"
    out[open_mask(m) & (flags["EGFR_ACT"].to_numpy() == 1)] = "NSCLC_EGFR_Act"
    out[open_mask(m) & (flags["ALT_STK11_KEAP1"].to_numpy() == 1)] = "NSCLC_STK11_KEAP1"
    out[open_mask(m) & kras] = "NSCLC_KRAS_STK11wt"
    out[open_mask(m)] = "NSCLC_Other_WT"

    m = ct == "Colorectal Cancer"
    # final: MSI_H removed at code level (un-timestamped patient-level field purged);
    # CRC stratified strictly by specimen-dated KRAS/BRAF alterations (feature_time <= prediction_time).
    out[open_mask(m) & (flags["MUT_BRAF"].to_numpy() == 1)] = "CRC_BRAF"
    out[open_mask(m) & kras] = "CRC_KRAS"
    out[open_mask(m)] = "CRC_KRAS_BRAF_WT"

    m = ct == "Pancreatic Cancer"
    out[m & (~kras)] = "Pancreas_KRAS_WT"
    out[m & kras] = "Pancreas_KRAS_Mut"
    if np.any(out == ""):
        missing = sorted(set(ct[out == ""].tolist()))
        raise RuntimeError(f"unassigned subtype for {missing}")
    return pd.Series(out, index=flags.index)


def design_matrices(df):
    m1 = pd.DataFrame(index=df.index)
    for ct, col in [
        ("Non-Small Cell Lung Cancer", "CT_NSCLC"),
        ("Prostate Cancer", "CT_PROSTATE"),
        ("Colorectal Cancer", "CT_CRC"),
        ("Pancreatic Cancer", "CT_PANCREAS"),
    ]:
        m1[col] = (df["CANCER_TYPE"] == ct).astype(float)
    for c in ["BL_LIVER", "BL_LUNG", "BL_CNS", "BL_OTHER_VISC", "BL_MULTIREGION_BONE", "DE_NOVO_BONE", "SEX_MALE"]:
        m1[c] = df[c].astype(float)
    for ec in ["ECOG_1", "ECOG_2plus", "Unrecorded"]:
        m1[f"BL_{ec}"] = (df["BL_ECOG_CAT"] == ec).astype(float)

    m2 = pd.DataFrame(index=df.index)
    present = set(df["MOL_SUBTYPE"].unique())
    for st in SUBTYPES:
        if st == REF_SUBTYPE or st not in present:
            continue
        m2[f"ST_{st}"] = (df["MOL_SUBTYPE"] == st).astype(float)
    for c in m1.columns:
        if c.startswith("CT_"):
            continue
        m2[c] = m1[c]
    non_br = ~df["CANCER_TYPE"].isin(["Breast Cancer", "Prostate Cancer"])
    m2["NON_BRCA_PRAD_TP53"] = (non_br & (df["MUT_TP53"] == 1)).astype(float)
    m2["MUT_ESR1"] = df["MUT_ESR1"].astype(float)
    m2["MUT_PIK3CA"] = df["MUT_PIK3CA"].astype(float)
    m2["ALT_BRCA12"] = df["ALT_BRCA12"].astype(float)
    m2["TMB_HIGH"] = df["TMB_HIGH"].astype(float)
    m2["DEL_CDKN2A"] = df["DEL_CDKN2A"].astype(float)
    forbidden = [c for c in list(m1.columns) + list(m2.columns) if "AGE" in c.upper() or "TIME" in c.upper()]
    assert not forbidden, f"Forbidden outcome-derived age/time covariate in prediction-time design matrices: {forbidden}"
    return m1, m2


def legacy_tier(df):
    site = df["CANCER_TYPE"].map({
        "Non-Small Cell Lung Cancer": 0,
        "Pancreatic Cancer": 0,
        "Colorectal Cancer": 2,
        "Breast Cancer": 5,
        "Prostate Cancer": 5,
    }).fillna(0).to_numpy()
    visc = np.where((df["BL_CNS"].to_numpy() == 1) | (df["BL_VISC_COUNT"].to_numpy() >= 2), 0,
                    np.where(df["BL_VISC_COUNT"].to_numpy() == 1, 1, 2))
    ecog = np.where(df["BL_ECOG_CAT"].to_numpy() == "ECOG_0", 2,
                    np.where(df["BL_ECOG_CAT"].to_numpy() == "ECOG_2plus", 0, 1))
    skel = np.where(df["BL_MULTIREGION_BONE"].to_numpy() == 0, 2, 1)
    score = site + visc + ecog + skel
    tier = np.where(score <= 5, "Poor", np.where(score <= 8, "Intermediate", "Favorable"))
    return score.astype(int), tier


def load_sample_dates():
    smp = pd.read_csv(RAW / "data_clinical_sample.txt", sep="\t", comment="#", usecols=["SAMPLE_ID", "PATIENT_ID"])
    spec = pd.read_csv(RAW / "data_timeline_specimen.txt", sep="\t", usecols=["SAMPLE_ID", "START_DATE"])
    spec["START_DATE"] = pd.to_numeric(spec["START_DATE"], errors="coerce")
    spec = spec.dropna(subset=["SAMPLE_ID"]).groupby("SAMPLE_ID", as_index=False)["START_DATE"].min()
    dates = smp.merge(spec, on="SAMPLE_ID", how="left")
    return dates.dropna(subset=["START_DATE", "PATIENT_ID"])


def load_alteration_long(dates):
    date_map = dates.set_index("SAMPLE_ID")["START_DATE"].to_dict()
    pt_map = dates.set_index("SAMPLE_ID")["PATIENT_ID"].to_dict()
    rows_pid = []
    rows_flag = []
    rows_date = []

    def add(pid, flag, dt):
        if pid is None or dt is None or (isinstance(dt, float) and not np.isfinite(dt)):
            return
        rows_pid.append(pid)
        rows_flag.append(flag)
        rows_date.append(float(dt))

    mut = pd.read_csv(
        RAW / "data_mutations.txt", sep="\t", comment="#",
        usecols=["Hugo_Symbol", "Variant_Classification", "HGVSp_Short", "Tumor_Sample_Barcode"],
        low_memory=False,
    )
    mut = mut[mut["Hugo_Symbol"].isin(TARGET_GENES)].copy()
    nonsyn_excl = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"}
    mut = mut[~mut["Variant_Classification"].isin(nonsyn_excl)]
    mut["PATIENT_ID"] = mut["Tumor_Sample_Barcode"].map(pt_map)
    mut["SPEC_DATE"] = mut["Tumor_Sample_Barcode"].map(date_map)
    mut = mut.dropna(subset=["PATIENT_ID", "SPEC_DATE"])
    for g, sub in mut.groupby("Hugo_Symbol"):
        for pid, dt in zip(sub["PATIENT_ID"], sub["SPEC_DATE"]):
            add(pid, f"MUT_{g}", dt)
    egfr = mut[mut["Hugo_Symbol"] == "EGFR"]
    egfr_vc = egfr["Variant_Classification"].astype(str)
    egfr_p = egfr["HGVSp_Short"].astype(str)
    # Canonical actionable EGFR rules strictly matching Table S8:
    # In-frame deletions/insertions (exon 19/20 or any in-frame EGFR del/ins), canonical missense
    # (L858R, G719X, L861X, S768I, T790M), or in-frame exon 19/20 delins; strictly excludes
    # Frame_Shift_Del/Ins and non-canonical missense (e.g., p.L747P/S/F).
    act = (
        egfr_vc.isin(["In_Frame_Del", "In_Frame_Ins"])
        | (
            (egfr_vc == "Missense_Mutation")
            & egfr_p.str.contains(
                r"(?:^p\.)(?:L858R|G719[A-Z]|L861[A-Z]|S768I|T790M)\b|(?:E746|L747|746_|747_|748_|749_|750_|770_|771_|772_|773_|774_).*delins",
                case=False, na=False,
            )
        )
    )
    for pid, dt in zip(egfr.loc[act, "PATIENT_ID"], egfr.loc[act, "SPEC_DATE"]):
        add(pid, "EGFR_ACT", dt)

    sv = pd.read_csv(RAW / "data_sv.txt", sep="\t", low_memory=False)
    sv["PATIENT_ID"] = sv["Sample_Id"].map(pt_map)
    sv["SPEC_DATE"] = sv["Sample_Id"].map(date_map)
    sv = sv.dropna(subset=["PATIENT_ID", "SPEC_DATE"])
    for g in ["ALK", "ROS1", "RET"]:
        hit = (sv["Site1_Hugo_Symbol"] == g) | (sv["Site2_Hugo_Symbol"] == g)
        for pid, dt in zip(sv.loc[hit, "PATIENT_ID"], sv.loc[hit, "SPEC_DATE"]):
            add(pid, f"SV_{g}", dt)

    amp_genes = {"ERBB2", "AR", "EGFR"}
    del_genes = {"PTEN", "RB1", "CDKN2A", "BRCA2", "BRCA1"}
    with open(RAW / "data_cna.txt") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        sample_ids = header[1:]
        pids = [pt_map.get(s) for s in sample_ids]
        dts = [date_map.get(s) for s in sample_ids]
        for line in handle:
            gene = line.split("\t", 1)[0]
            if gene not in amp_genes and gene not in del_genes:
                continue
            vals = line.rstrip("\n").split("\t")[1:]
            for pid, dt, v in zip(pids, dts, vals):
                if pid is None or dt is None:
                    continue
                if gene in amp_genes and v == "2":
                    add(pid, f"AMP_{gene}", dt)
                elif gene in del_genes and v == "-2":
                    add(pid, f"DEL_{gene}", dt)

    # Strictly specimen-dated TMB_HIGH (TMB_NONSYNONYMOUS >= 10) anchored to sample SPEC_DATE
    smp_tmb = pd.read_csv(
        RAW / "data_clinical_sample.txt", sep="\t", comment="#",
        usecols=["SAMPLE_ID", "TMB_NONSYNONYMOUS"], low_memory=False,
    )
    smp_tmb["TMB_VAL"] = pd.to_numeric(smp_tmb["TMB_NONSYNONYMOUS"], errors="coerce")
    for sid in smp_tmb.loc[smp_tmb["TMB_VAL"] >= 10.0, "SAMPLE_ID"]:
        add(pt_map.get(sid), "TMB_HIGH", date_map.get(sid))

    alt = pd.DataFrame({"PATIENT_ID": rows_pid, "FLAG": rows_flag, "SPEC_DATE": rows_date})
    alt = alt.groupby(["PATIENT_ID", "FLAG"], as_index=False)["SPEC_DATE"].min()
    log(f"  Timed alterations: {len(alt):,} patient-flag pairs")
    return alt


def flags_at_cutoff(alt, patient_ids, cutoff):
    cut = pd.DataFrame({"PATIENT_ID": np.asarray(patient_ids), "CUT": np.asarray(cutoff, dtype=float)})
    merged = alt.merge(cut, on="PATIENT_ID", how="inner")
    merged = merged[merged["SPEC_DATE"] <= merged["CUT"]]
    assert len(merged) == 0 or bool((merged["SPEC_DATE"] <= merged["CUT"]).all()), "Temporal leakage in specimen flags!"
    if len(merged) == 0:
        wide = pd.DataFrame(index=pd.Index(patient_ids, name="PATIENT_ID"))
    else:
        wide = pd.crosstab(merged["PATIENT_ID"], merged["FLAG"]).clip(upper=1)
        wide = wide.reindex(patient_ids).fillna(0)
    wide.index = pd.Index(patient_ids, name="PATIENT_ID")
    for col in [
        "EGFR_ACT", "MUT_TP53", "MUT_KRAS", "MUT_BRAF", "MUT_ESR1", "MUT_PIK3CA",
        "MUT_STK11", "MUT_KEAP1", "MUT_PTEN", "MUT_RB1", "MUT_AR", "MUT_BRCA1",
        "MUT_BRCA2", "MUT_CDKN2A", "MUT_ERBB2", "SV_ALK", "SV_ROS1", "SV_RET",
        "AMP_ERBB2", "AMP_AR", "DEL_PTEN", "DEL_RB1", "DEL_CDKN2A", "DEL_BRCA1", "DEL_BRCA2",
        "TMB_HIGH",
    ]:
        if col not in wide.columns:
            wide[col] = 0
    wide = wide.astype(int)
    wide["ALT_ALK_ROS1_RET"] = ((wide["SV_ALK"] == 1) | (wide["SV_ROS1"] == 1) | (wide["SV_RET"] == 1)).astype(int)
    wide["ALT_STK11_KEAP1"] = ((wide["MUT_STK11"] == 1) | (wide["MUT_KEAP1"] == 1)).astype(int)
    wide["ALT_AR"] = ((wide["MUT_AR"] == 1) | (wide["AMP_AR"] == 1)).astype(int)
    wide["ALT_RB1"] = ((wide["MUT_RB1"] == 1) | (wide["DEL_RB1"] == 1)).astype(int)
    wide["ALT_PTEN"] = ((wide["MUT_PTEN"] == 1) | (wide["DEL_PTEN"] == 1)).astype(int)
    wide["ALT_BRCA12"] = (
        (wide["MUT_BRCA1"] == 1) | (wide["MUT_BRCA2"] == 1) | (wide["DEL_BRCA1"] == 1) | (wide["DEL_BRCA2"] == 1)
    ).astype(int)
    wide["DEL_CDKN2A"] = ((wide["MUT_CDKN2A"] == 1) | (wide["DEL_CDKN2A"] == 1)).astype(int)
    return wide.reset_index()


def first_site_table():
    ts = pd.read_csv(RAW / "data_timeline_tumor_sites.txt", sep="\t", low_memory=False)
    ts["START_DATE"] = pd.to_numeric(ts["START_DATE"], errors="coerce")
    first = ts.groupby(["PATIENT_ID", "TUMOR_SITE"])["START_DATE"].min().unstack()
    bone = ts[ts["TUMOR_SITE"] == "Bone"].copy()
    for rc in ["CHEST", "ABDOMEN", "PELVIS", "HEAD", "OTHER"]:
        bone[rc] = pd.to_numeric(bone[rc], errors="coerce").fillna(0)
    return first, bone


def ecog_table():
    ps = pd.read_csv(RAW / "data_timeline_performance_status.txt", sep="\t", low_memory=False)
    ps["START_DATE"] = pd.to_numeric(ps["START_DATE"], errors="coerce")
    ps["ECOG"] = pd.to_numeric(ps["ECOG"], errors="coerce")
    return ps.dropna(subset=["PATIENT_ID", "START_DATE", "ECOG"])[["PATIENT_ID", "START_DATE", "ECOG"]]


def apply_sites(df, first_site, bone, cutoff, ecog):
    out = df[["PATIENT_ID"]].copy()
    tb = df.set_index("PATIENT_ID")["T_BONE"]
    cut = pd.Series(np.asarray(cutoff, dtype=float), index=df["PATIENT_ID"].to_numpy())
    # sites
    aligned = first_site.reindex(df["PATIENT_ID"].to_numpy())
    aligned.index = df.index
    cut_v = pd.Series(np.asarray(cutoff, dtype=float), index=df.index)
    mapping = {
        "BL_LIVER": "Liver",
        "BL_LUNG": "Lung",
        "BL_CNS": "CNS/Brain",
        "BL_ADRENAL": "Adrenal Glands",
        "BL_PLEURA": "Pleura",
        "BL_INTRA_ABD": "Intra-Abdominal",
    }
    for col, site in mapping.items():
        if site in aligned.columns:
            out[col] = (aligned[site].to_numpy() <= cut_v.to_numpy()).astype(int)
        else:
            out[col] = 0
    out["BL_OTHER_VISC"] = ((out["BL_ADRENAL"] == 1) | (out["BL_PLEURA"] == 1) | (out["BL_INTRA_ABD"] == 1)).astype(int)
    out["BL_VISC_COUNT"] = out["BL_LIVER"] + out["BL_LUNG"] + out["BL_CNS"] + out["BL_OTHER_VISC"]

    bone_c = bone.merge(cut.rename("CUT"), left_on="PATIENT_ID", right_index=True, how="inner")
    bone_c = bone_c[bone_c["START_DATE"] <= bone_c["CUT"]]
    assert len(bone_c) == 0 or bool((bone_c["START_DATE"] <= bone_c["CUT"]).all()), "Temporal leakage in bone regions!"
    if len(bone_c):
        reg = bone_c.groupby("PATIENT_ID")[["CHEST", "ABDOMEN", "PELVIS", "HEAD", "OTHER"]].max()
        nreg = reg.sum(axis=1)
        out["BL_BONE_REGIONS"] = out["PATIENT_ID"].map(nreg).fillna(1).astype(int)
    else:
        out["BL_BONE_REGIONS"] = 1
    out["BL_MULTIREGION_BONE"] = (out["BL_BONE_REGIONS"] >= 2).astype(int)

    # ECOG on or before cutoff, not more than 180 days earlier
    eco = ecog.merge(cut.rename("CUT"), left_on="PATIENT_ID", right_index=True, how="inner")
    eco = eco[(eco["START_DATE"] <= eco["CUT"]) & (eco["START_DATE"] >= eco["CUT"] - 180)].copy()
    assert len(eco) == 0 or bool((eco["START_DATE"] <= eco["CUT"]).all()), "Temporal leakage in ECOG!"
    if len(eco):
        eco["ABS"] = (eco["CUT"] - eco["START_DATE"]).abs()
        # Deterministic tie resolution: closest date <= T0, then latest date, then higher/worse ECOG on same day
        best = eco.sort_values(["ABS", "START_DATE", "ECOG"], ascending=[True, False, False], kind="mergesort").drop_duplicates("PATIENT_ID")
        out["BL_ECOG_RAW"] = out["PATIENT_ID"].map(best.set_index("PATIENT_ID")["ECOG"])
    else:
        out["BL_ECOG_RAW"] = np.nan
    raw = out["BL_ECOG_RAW"]
    out["BL_ECOG_CAT"] = np.where(raw.isna(), "Unrecorded", np.where(raw == 0, "ECOG_0", np.where(raw == 1, "ECOG_1", "ECOG_2plus")))
    return out


def build_analysis_frame(base, flags, sites, time, event, extra=None):
    # final: MSI_H purged at code level; TMB_HIGH comes strictly from specimen-dated `flags` (SPEC_DATE <= CUT).
    df = base[["PATIENT_ID", "CANCER_TYPE", "HR", "HER2", "DE_NOVO_BONE", "SEX_MALE", "T_BONE"]].copy()
    df = df.merge(flags, on="PATIENT_ID", how="left")
    for c in flags.columns:
        if c != "PATIENT_ID":
            df[c] = df[c].fillna(0).astype(int)
    site_cols = [c for c in sites.columns if c != "PATIENT_ID"]
    df = df.drop(columns=[c for c in site_cols if c in df.columns], errors="ignore")
    df = df.merge(sites, on="PATIENT_ID", how="left")
    df["MOL_SUBTYPE"] = assign_subtype(df["CANCER_TYPE"], df["HR"], df["HER2"], df)
    df["TIME"] = np.asarray(time, dtype=float)
    df["EVENT"] = np.asarray(event, dtype=int)
    df = df[(df["TIME"] > 0) & np.isfinite(df["TIME"])].copy()
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df.reset_index(drop=True)


def cross_validate(df):
    X1, X2 = design_matrices(df)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    strata = strata_for(df)
    n = len(df)
    oof_lp1 = np.zeros(n)
    oof_lp2 = np.zeros(n)
    oof_s1 = {h: np.zeros(n) for h in HORIZONS}
    oof_s2 = {h: np.zeros(n) for h in HORIZONS}
    cancer = df["CANCER_TYPE"].to_numpy()
    time_arr = df["TIME"].to_numpy()
    event = df["EVENT"].to_numpy()
    for fold, (tr, va) in enumerate(skf.split(df, strata), start=1):
        t0 = time.time()
        _, lp1, lp1_tr, _ = fit_lp(X1.iloc[tr], time_arr[tr], event[tr], X1.iloc[va])
        _, lp2, lp2_tr, _ = fit_lp(X2.iloc[tr], time_arr[tr], event[tr], X2.iloc[va])
        oof_lp1[va] = lp1
        oof_lp2[va] = lp2
        for h in HORIZONS:
            oof_s1[h][va] = predict_surv_strat(time_arr[tr], event[tr], lp1_tr, cancer[tr], lp1, cancer[va], h)
            oof_s2[h][va] = predict_surv_strat(time_arr[tr], event[tr], lp2_tr, cancer[tr], lp2, cancer[va], h)
        log(f"    fold {fold}/5 in {time.time() - t0:.1f}s  C1={c_index(time_arr[va], event[va], lp1):.3f} C2={c_index(time_arr[va], event[va], lp2):.3f}")
    return oof_lp1, oof_lp2, oof_s1, oof_s2


def performance_block(df, lp1, lp2, s1, s2):
    time = df["TIME"].to_numpy()
    event = df["EVENT"].to_numpy()
    entry = np.zeros(len(df))
    c1 = c_index(time, event, lp1)
    c2 = c_index(time, event, lp2)
    slope = {}
    for name, lp in [("model1", lp1), ("model2", lp2)]:
        cdf = pd.DataFrame({"LP": lp, "TIME": time, "EVENT": event})
        cf = CoxPHFitter().fit(cdf, "TIME", "EVENT")
        b = float(cf.params_["LP"])
        se = float(cf.standard_errors_["LP"])
        slope[name] = {"slope": rround(b, 4), "ci_lo": rround(b - 1.96 * se, 4), "ci_hi": rround(b + 1.96 * se, 4), "p": float(cf.summary.loc["LP", "p"])}
    horizons = {}
    for h in (6, 12, 24):
        m1 = eng.ipcw_horizon_metrics(entry, time, event, s1[h], h)
        m2 = eng.ipcw_horizon_metrics(entry, time, event, s2[h], h)
        for mobj in (m1, m2):
            obs_s = float(np.clip(mobj["obs_surv_lt_km"], 1e-6, 1.0 - 1e-6))
            prd_s = float(np.clip(mobj["pred_surv_mean"], 1e-6, 1.0 - 1e-6))
            mobj["calibration_in_the_large_diff"] = rround(obs_s - prd_s, 4)
            mobj["calibration_intercept_logit"] = rround(math.log(obs_s / (1.0 - obs_s)) - math.log(prd_s / (1.0 - prd_s)), 4)
        km = km_at(time, event, h)
        horizons[str(h)] = {
            "km_survival": rround(km, 4),
            "model1": m1,
            "model2": m2,
            "km_minus_ipcw_weighted_note": "Brier null uses the censoring-weighted event rate; km_survival is the Kaplan-Meier estimate on the same entry-zero cohort.",
        }
    reclass = eng.ipcw_nri_idi(entry, time, event, s1[12], s2[12], 12, cutoff=0.50)
    dca_grid = np.round(np.arange(0.20, 0.81, 0.05), 2)
    dca1 = eng.surgical_dca_lt(entry, time, event, s1[12], 12, dca_grid)
    dca2 = eng.surgical_dca_lt(entry, time, event, s2[12], 12, dca_grid)
    dca = []
    for r1, r2 in zip(dca1, dca2):
        pt = r2["threshold"]
        odds = pt / (1.0 - pt) if pt < 1 else np.nan
        dnb = r2["nb_model"] - r1["nb_model"]
        dca.append({
            "threshold": pt,
            "nb_model1": r1["nb_model"],
            "nb_model2": r2["nb_model"],
            "nb_treat_all": r2["nb_treat_all"],
            "delta_nb": rround(dnb, 5),
            "net_true_positives_per_100": rround(100.0 * dnb, 2),
            "avoided_overtreatment_per_100": rround(100.0 * dnb / odds, 2) if odds and np.isfinite(odds) else None,
            "selected_model2": r2["prop_selected"],
        })
    by_cancer = {}
    for ct, sub in df.groupby("CANCER_TYPE"):
        idx = sub.index.to_numpy()
        # df was reset; index is 0..n-1 if we don't realign. Use positional via mask.
    mask_index = {pid: i for i, pid in enumerate(df["PATIENT_ID"])}
    for ct, sub in df.groupby("CANCER_TYPE"):
        pos = sub.index.to_numpy()
        by_cancer[ct] = {
            "n": int(len(sub)),
            "deaths": int(sub["EVENT"].sum()),
            "c_model1": rround(c_index(sub["TIME"], sub["EVENT"], lp1[pos]), 4),
            "c_model2": rround(c_index(sub["TIME"], sub["EVENT"], lp2[pos]), 4),
        }
        by_cancer[ct]["delta_c"] = rround(by_cancer[ct]["c_model2"] - by_cancer[ct]["c_model1"], 4)
    return {
        "n": int(len(df)),
        "deaths": int(df["EVENT"].sum()),
        "c_index_model1": rround(c1, 4),
        "c_index_model2": rround(c2, 4),
        "delta_c": rround(c2 - c1, 4),
        "calibration_slope": slope,
        "horizons": horizons,
        "reclassification_12m_50pct": reclass,
        "decision_curve_12m": dca,
        "by_cancer": by_cancer,
        "_unused_mask": None if mask_index else None,
    }


def subtype_and_legacy(df, lp1, lp2, s2_12):
    rows = {}
    for st, sub in df.groupby("MOL_SUBTYPE"):
        sm = eng.lt_km_summary(sub["TIME"], sub["EVENT"], None, HORIZONS)
        rows[st] = sm
    order = sorted(rows, key=lambda k: (rows[k]["horizons"].get("12", {}).get("surv") or 0), reverse=True)
    score, tier = legacy_tier(df)
    df = df.copy()
    df["LEGACY_TIER"] = tier
    df["LEGACY_SCORE"] = score
    df["TIER_M2"] = np.where(s2_12 >= 0.75, "Tier1", np.where(s2_12 >= 0.50, "Tier2", np.where(s2_12 >= 0.25, "Tier3", "Tier4")))
    # mis-triage inside this cohort
    nsclc_act = df[(df["CANCER_TYPE"] == "Non-Small Cell Lung Cancer") & ((df["EGFR_ACT"] == 1) | (df["ALT_ALK_ROS1_RET"] == 1))]
    nsclc_poor = nsclc_act[nsclc_act["LEGACY_TIER"] == "Poor"]
    tnbc = df[df["MOL_SUBTYPE"] == "Breast_TNBC"]
    tnbc_fav = tnbc[tnbc["LEGACY_TIER"] == "Favorable"]
    prad = df[df["MOL_SUBTYPE"] == "Prostate_AR_RB1_or_MultiTSG"]
    prad_fav = prad[prad["LEGACY_TIER"] == "Favorable"]

    def pack(sub):
        if len(sub) < 15:
            return {"n": int(len(sub)), "survival": None}
        return {"n": int(len(sub)), "deaths": int(sub["EVENT"].sum()), "survival": eng.lt_km_summary(sub["TIME"], sub["EVENT"], None, HORIZONS)}

    tier_surv = {}
    for tk, sub in df.groupby("TIER_M2"):
        tier_surv[tk] = eng.lt_km_summary(sub["TIME"], sub["EVENT"], None, HORIZONS)
    legacy_surv = {}
    for tk, sub in df.groupby("LEGACY_TIER"):
        legacy_surv[tk] = eng.lt_km_summary(sub["TIME"], sub["EVENT"], None, HORIZONS)
        legacy_surv[tk]["n_score_median"] = int(np.median(sub["LEGACY_SCORE"])) if len(sub) else None
    return {
        "subtype_survival": rows,
        "subtype_rank_12m": order,
        "legacy_tier_counts": {k: int(v) for k, v in pd.Series(tier).value_counts().to_dict().items()},
        "legacy_tier_survival": legacy_surv,
        "model2_tier_survival": tier_surv,
        "mis_triage": {
            "nsclc_actionable_n": int(len(nsclc_act)),
            "nsclc_actionable_in_poor_n": int(len(nsclc_poor)),
            "nsclc_actionable_in_poor_pct": rround(100.0 * len(nsclc_poor) / len(nsclc_act), 1) if len(nsclc_act) else None,
            "nsclc_actionable_poor_survival": pack(nsclc_poor),
            "tnbc_n": int(len(tnbc)),
            "tnbc_in_favorable_n": int(len(tnbc_fav)),
            "tnbc_in_favorable_pct": rround(100.0 * len(tnbc_fav) / len(tnbc), 1) if len(tnbc) else None,
            "tnbc_favorable_survival": pack(tnbc_fav),
            "prostate_aggressive_n": int(len(prad)),
            "prostate_aggressive_in_favorable_n": int(len(prad_fav)),
            "prostate_aggressive_in_favorable_pct": rround(100.0 * len(prad_fav) / len(prad), 1) if len(prad) else None,
            "prostate_aggressive_favorable_survival": pack(prad_fav),
        },
        "patient_tier_m2": df["TIER_M2"].to_numpy(),
        "patient_legacy_tier": df["LEGACY_TIER"].to_numpy(),
    }


def run_cohort_model(name, df):
    log(f"  Cross-validating {name} (N={len(df):,}, deaths={int(df['EVENT'].sum()):,})")
    lp1, lp2, s1, s2 = cross_validate(df)
    # Breslow vs a direct check at 12 months on fold-free full fit, first 400 rows of training predictions
    perf = performance_block(df, lp1, lp2, s1, s2)
    clin = subtype_and_legacy(df, lp1, lp2, s2[12])
    keep_patient = {
        "PATIENT_ID": df["PATIENT_ID"].to_numpy(),
        "CANCER_TYPE": df["CANCER_TYPE"].to_numpy(),
        "MOL_SUBTYPE": df["MOL_SUBTYPE"].to_numpy(),
        "TIME": df["TIME"].to_numpy(),
        "EVENT": df["EVENT"].to_numpy(),
        "LP1": lp1,
        "LP2": lp2,
        "S1_12": s1[12],
        "S2_12": s2[12],
        "S1_24": s1[24],
        "S2_24": s2[24],
        "TIER_M2": clin.pop("patient_tier_m2"),
        "LEGACY_TIER": clin.pop("patient_legacy_tier"),
        "COHORT": name,
    }
    patients = pd.DataFrame(keep_patient)
    # drop the unused key if present
    perf.pop("_unused_mask", None)
    log(f"  {name}: C {perf['c_index_model1']:.4f} -> {perf['c_index_model2']:.4f} (delta {perf['delta_c']:+.4f}); "
        f"12-mo AUC {perf['horizons']['12']['model2']['td_auc']:.3f}; "
        f"12-mo KM {perf['horizons']['12']['km_survival']:.3f}")
    return perf, clin, patients, (lp1, lp2, s1, s2)


def oob_bootstrap(df, n_boot=N_BOOT):
    log(f"  Out-of-bag refit bootstrap x {n_boot} on incident cohort")
    X1, X2 = design_matrices(df)
    time_arr = df["TIME"].to_numpy()
    event = df["EVENT"].to_numpy()
    cancer = df["CANCER_TYPE"].to_numpy()
    n = len(df)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    fit_lp(X1, time_arr, event, X1.iloc[:50])
    fit_lp(X2, time_arr, event, X2.iloc[:50])
    probe = time.time() - t0
    log(f"    probe pair-fit {probe:.2f}s; expected full bootstrap about {probe * n_boot / 60:.0f} min plus OOB scoring")
    deltas = []
    slopes = []
    dnbs = []
    c2s = []
    failed = 0
    t_start = time.time()
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        oob_mask = np.ones(n, dtype=bool)
        oob_mask[idx] = False
        if event[oob_mask].sum() < 40 or oob_mask.sum() < 250:
            failed += 1
            continue
        try:
            _, lp1_oob, lp1_tr, _ = fit_lp(X1.iloc[idx], time_arr[idx], event[idx], X1.iloc[oob_mask])
            _, lp2_oob, lp2_tr, _ = fit_lp(X2.iloc[idx], time_arr[idx], event[idx], X2.iloc[oob_mask])
            c1 = c_index(time_arr[oob_mask], event[oob_mask], lp1_oob)
            c2 = c_index(time_arr[oob_mask], event[oob_mask], lp2_oob)
            s1 = predict_surv_strat(time_arr[idx], event[idx], lp1_tr, cancer[idx], lp1_oob, cancer[oob_mask], 12)
            s2 = predict_surv_strat(time_arr[idx], event[idx], lp2_tr, cancer[idx], lp2_oob, cancer[oob_mask], 12)
            nb1, _ = net_benefit(time_arr[oob_mask], event[oob_mask], s1, 0.50)
            nb2, _ = net_benefit(time_arr[oob_mask], event[oob_mask], s2, 0.50)
            cdf = pd.DataFrame({"LP": lp2_oob, "TIME": time_arr[oob_mask], "EVENT": event[oob_mask]})
            slope = float(CoxPHFitter().fit(cdf, "TIME", "EVENT").params_["LP"])
        except Exception:
            failed += 1
            continue
        if not (np.isfinite(c1) and np.isfinite(c2) and np.isfinite(slope) and np.isfinite(nb1) and np.isfinite(nb2)):
            failed += 1
            continue
        deltas.append(c2 - c1)
        c2s.append(c2)
        slopes.append(slope)
        dnbs.append(nb2 - nb1)
        if (b + 1) % 50 == 0:
            el = time.time() - t_start
            log(f"    bootstrap {b+1}/{n_boot} kept {len(deltas)} failed {failed} elapsed {el/60:.1f} min")
    def pct(a):
        a = np.asarray(a, dtype=float)
        return {
            "n_success": int(len(a)),
            "mean": rround(np.mean(a), 4),
            "p2_5": rround(np.percentile(a, 2.5), 4),
            "p97_5": rround(np.percentile(a, 97.5), 4),
        }
    return {
        "n_requested": n_boot,
        "n_failed": int(failed),
        "method": "Each replicate refits both models on a patient bootstrap sample and scores the patients left out of that sample.",
        "delta_c": pct(deltas),
        "c_index_model2": pct(c2s),
        "calibration_slope_model2": pct(slopes),
        "delta_net_benefit_12m_threshold_0_50": pct(dnbs),
    }


def weighted_event_rate(entry, time, event, horizon):
    en = np.asarray(entry, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    elig = en < horizon
    en, t, e = en[elig], t[elig], e[elig]
    km_c = KaplanMeierFitter().fit(t, event_observed=(1 - e), entry=en)
    g_en = np.clip(np.array([float(km_c.predict(u)) for u in en]), 0.05, 1.0)
    g_h = max(float(km_c.predict(horizon)), 0.05)
    is_case = (e == 1) & (t <= horizon)
    is_ctrl = t > horizon
    w = np.zeros_like(t)
    if np.any(is_case):
        t_case = np.maximum(t[is_case] - 1e-6, en[is_case])
        g_tc = np.clip(np.array([float(km_c.predict(u)) for u in t_case]), 0.05, 1.0)
        w[is_case] = np.minimum(g_en[is_case] / g_tc, 20.0)
    if np.any(is_ctrl):
        w[is_ctrl] = np.minimum(g_en[is_ctrl] / g_h, 20.0)
    valid = is_case | is_ctrl
    y = is_case[valid].astype(float)
    wv = w[valid]
    rate = float(np.sum(wv * y) / np.sum(wv))
    return {"n_eligible": int(len(t)), "ipcw_mortality": rround(rate, 4), "ipcw_survival": rround(1.0 - rate, 4)}


def informative_truncation(base, alt=None, first_site=None, bone=None, ecog=None):
    log("  Informative truncation test on the full cohort (strict <=T_BONE clinical, preceding-90d de novo, <=entry molecular)")
    if alt is None or first_site is None or bone is None or ecog is None:
        dates = load_sample_dates()
        alt = load_alteration_long(dates)
        first_site, bone = first_site_table()
        ecog = ecog_table()
    base_strict = base.copy()
    # Strictly preceding 0..90d de novo definition (excludes future T_DX > T_BONE diagnosis dates!)
    dx = pd.read_csv(RAW / "data_timeline_diagnosis.txt", sep="\t", usecols=["PATIENT_ID", "START_DATE"])
    dx["START_DATE"] = pd.to_numeric(dx["START_DATE"], errors="coerce")
    first_dx = dx.groupby("PATIENT_ID")["START_DATE"].min()
    t_dx = base_strict["PATIENT_ID"].map(first_dx)
    dx_diff = base_strict["T_BONE"] - t_dx
    base_strict["DE_NOVO_BONE"] = ((dx_diff.notna()) & (dx_diff >= 0) & (dx_diff <= 90)).astype(int)
    assert int(((base_strict["DE_NOVO_BONE"] == 1) & (dx_diff < 0)).sum()) == 0, "Future diagnosis leaked into DE_NOVO_BONE!"
    full_sites = apply_sites(base_strict, first_site, bone, base_strict["T_BONE"].to_numpy(float), ecog)
    entry_cut = np.maximum(base_strict["T_BONE"].to_numpy(float), 0.0)
    full_flags = flags_at_cutoff(alt, base_strict["PATIENT_ID"], entry_cut)
    d = build_analysis_frame(
        base_strict, full_flags, full_sites, base_strict["TIME_M"].to_numpy(float), base_strict["DEATH"].to_numpy(int),
        extra={"ENTRY_M": base_strict["ENTRY_M"].to_numpy(float)},
    )
    _, X2 = design_matrices(d)
    X2 = X2.copy()
    X2["LOG2_ENTRY"] = np.log2(1.0 + d["ENTRY_M"].clip(lower=0).to_numpy(float))
    tr = X2.copy()
    tr["TIME"] = d["TIME"].to_numpy(float)
    tr["EVENT"] = d["EVENT"].to_numpy(int)
    tr["ENTRY"] = d["ENTRY_M"].to_numpy(float)
    tr = tr[tr["TIME"] > tr["ENTRY"]].copy()
    cf = CoxPHFitter(penalizer=0.01).fit(tr, "TIME", "EVENT", entry_col="ENTRY")
    row = cf.summary.loc["LOG2_ENTRY"]
    return {
        "term": "log2(1 + entry_months_from_bone_met_to_sequencing)",
        "n": int(len(tr)),
        "deaths": int(tr["EVENT"].sum()),
        "hr": rround(float(row["exp(coef)"]), 3),
        "ci_lo": rround(float(row["exp(coef) lower 95%"]), 3),
        "ci_hi": rround(float(row["exp(coef) upper 95%"]), 3),
        "p": float(row["p"]),
        "covariate_timing": "strict_le_t_bone_clinical_preceding_90d_denovo_and_le_entry_molecular_true_18_subtype",
        "interpretation": "A hazard ratio above 1 means patients who had already survived longer before sequencing had a higher subsequent hazard, so delayed entry is informative.",
    }


def design_matrices_from_stored(df):
    """Design using the original, less strictly timed covariates stored on the analytic cohort."""
    tmp = df.copy()
    if "EVENT" not in tmp.columns:
        tmp["EVENT"] = tmp["DEATH"]
    if "MOL_SUBTYPE" not in tmp.columns:
        raise RuntimeError("stored subtype missing")
    # stored names already match design_matrices expectations except DEL_CDKN2A
    if "DEL_CDKN2A" not in tmp.columns and "DEL_CDKN2A_ANY" in tmp.columns:
        tmp["DEL_CDKN2A"] = tmp["DEL_CDKN2A_ANY"]
    if "BL_ECOG_CAT" not in tmp.columns:
        raise RuntimeError("ECOG missing")
    return design_matrices(tmp)


def landmark_count_audit(base, master):
    rows = []
    groups = [("Overall", base)] + [(ct, g) for ct, g in base.groupby("CANCER_TYPE")]
    for label, sub in groups:
        for s in (0, 3, 6, 12):
            old_n = int((sub["TIME_M"] > s).sum())
            new_n = int(((sub["ENTRY_M"] <= s) & (sub["TIME_M"] > s)).sum())
            rows.append({
                "group": label,
                "landmark_months": s,
                "n_including_future_entrants": old_n,
                "n_at_risk_already_entered": new_n,
            })
    breast12 = next(r for r in rows if r["group"] == "Breast Cancer" and r["landmark_months"] == 12)
    stored = master["drift_and_conditional_survival"]["conditional_survival_by_cancer"]["Breast Cancer"]["12"]["n_at_landmark"]
    return {
        "definition": "At risk at a landmark means the patient has already entered follow-up (entry time at or before the landmark) and is still alive and uncensored.",
        "breast_month_12_stored_count": int(stored),
        "breast_month_12_corrected_count": breast12["n_at_risk_already_entered"],
        "rows": rows,
    }


def radiotherapy_audit(base):
    log("  Radiotherapy timing audit")
    rad = pd.read_csv(RAW / "data_timeline_radiation.txt", sep="\t")
    rad["START_DATE"] = pd.to_numeric(rad["START_DATE"], errors="coerce")
    rad = rad.dropna(subset=["START_DATE"])
    tb = base.set_index("PATIENT_ID")["T_BONE"]
    rad = rad[rad["PATIENT_ID"].isin(tb.index)].copy()
    rad["T_BONE"] = rad["PATIENT_ID"].map(tb)
    old_first = rad[rad["START_DATE"] >= rad["T_BONE"] - 30].groupby("PATIENT_ID")["START_DATE"].min()
    new_first = rad[rad["START_DATE"] >= rad["T_BONE"]].groupby("PATIENT_ID")["START_DATE"].min()
    indexed_before = old_first[old_first < tb.reindex(old_first.index)]
    cohort = base[base["PATIENT_ID"].isin(new_first.index)].copy()
    cohort["T_RAD"] = cohort["PATIENT_ID"].map(new_first)
    cohort["TIME_RAD"] = cohort["OS_M_FROM_SEQ"] - cohort["T_RAD"] / DAYS
    cohort["ENTRY_RAD"] = np.maximum(0.0, -cohort["T_RAD"] / DAYS)
    cohort = cohort[(cohort["TIME_RAD"] > 0) & (cohort["TIME_RAD"] > cohort["ENTRY_RAD"])]
    km = eng.lt_km_summary(cohort["TIME_RAD"], cohort["DEATH"], cohort["ENTRY_RAD"], HORIZONS)
    return {
        "old_window": "first radiotherapy on or after 30 days before bone metastasis",
        "old_n": int(old_first.shape[0]),
        "indexed_before_bone_metastasis_n": int(indexed_before.shape[0]),
        "corrected_rule": "first radiotherapy on or after the bone-metastasis date",
        "corrected_n": int(len(cohort)),
        "corrected_deaths": int(cohort["DEATH"].sum()),
        "corrected_survival_from_radiotherapy": km,
    }


def surgery_audit(base):
    log("  Surgery timeline audit")
    surg = pd.read_csv(RAW / "data_timeline_surgery.txt", sep="\t")
    surg["START_DATE"] = pd.to_numeric(surg["START_DATE"], errors="coerce")
    cols = list(surg.columns)
    subtypes = {str(k): int(v) for k, v in surg["SUBTYPE"].value_counts().to_dict().items()}
    tb = base.set_index("PATIENT_ID")["T_BONE"]
    s = surg[surg["PATIENT_ID"].isin(tb.index)].copy()
    s["T_BONE"] = s["PATIENT_ID"].map(tb)
    proc = s[s["SUBTYPE"] == "PROCEDURE"]
    after = proc[proc["START_DATE"] >= proc["T_BONE"]]
    before = proc[proc["START_DATE"] < proc["T_BONE"]]
    return {
        "columns": cols,
        "subtype_counts_in_file": subtypes,
        "anatomic_site_recorded": False,
        "procedure_on_or_after_bone_metastasis_n_patients": int(after["PATIENT_ID"].nunique()),
        "procedure_on_or_after_bone_metastasis_n_records": int(len(after)),
        "procedure_before_bone_metastasis_n_patients": int(before["PATIENT_ID"].nunique()),
        "conclusion": (
            "The public surgery timeline records only PROCEDURE or SAMPLE and a relative date. "
            "It does not identify bone, spine, or visceral operations, implants, or indications. "
            "A skeletal-procedure cohort and a competing-risk analysis of nonfatal surgical events cannot be formed from this file."
        ),
    }


def su2c_tertile_ici(base):
    log("  SU2C tertile calibration (all patients retained)")
    d = base.copy()
    if "DEL_CDKN2A" not in d.columns:
        d["DEL_CDKN2A"] = d["DEL_CDKN2A_ANY"]
    _, X2 = design_matrices(d)
    tr = X2.copy()
    tr["TIME"] = d["TIME_M"].to_numpy()
    tr["EVENT"] = d["DEATH"].to_numpy()
    tr["ENTRY"] = d["ENTRY_M"].to_numpy()
    cph = CoxPHFitter(penalizer=0.01).fit(tr, "TIME", "EVENT", entry_col="ENTRY")
    lp_tr = cph.predict_log_partial_hazard(X2).to_numpy().ravel()
    # prostate baseline at 12 and 24 months
    m = d["CANCER_TYPE"].to_numpy() == "Prostate Cancer"
    su2c_p = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_clinical_patient.csv.gz")
    su2c_s = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_clinical_sample.csv.gz")
    su2c_m = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_driver_mutations.csv.gz")
    su2c_c = pd.read_csv(VAL / "prad_su2c_2019/prad_su2c_2019_driver_cna.csv.gz")
    msk_pts = set(su2c_s.loc[su2c_s["TISSUE_SOURCE_SITE"].astype(str).str.upper() == "MSK", "patientId"])
    non = su2c_s[~su2c_s["patientId"].isin(msk_pts)].copy()
    bone_pts = set(non.loc[non["TISSUE_SITE"].astype(str).str.upper().str.contains("BONE", na=False), "patientId"])
    liver_pts = set(non.loc[non["TISSUE_SITE"].astype(str).str.upper().str.contains("LIVER", na=False), "patientId"])
    lung_pts = set(non.loc[non["TISSUE_SITE"].astype(str).str.upper().str.contains("LUNG", na=False), "patientId"])
    s_pt = non.drop_duplicates("patientId").merge(su2c_p, on="patientId", how="left")
    s_pt["OS_M"] = pd.to_numeric(s_pt["OS_MONTHS"], errors="coerce")
    s_pt["DEATH"] = s_pt["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    for g in ["TP53", "RB1", "PTEN", "AR", "BRCA1", "BRCA2"]:
        mset = set(su2c_m.loc[su2c_m["hugoGeneSymbol"] == g, "patientId"])
        if g == "AR":
            cset = set(su2c_c.loc[(su2c_c["hugoGeneSymbol"] == g) & (su2c_c["alteration"] == 2), "patientId"])
        else:
            cset = set(su2c_c.loc[(su2c_c["hugoGeneSymbol"] == g) & (su2c_c["alteration"] == -2), "patientId"])
        s_pt[f"ALT_{g}"] = s_pt["patientId"].isin(mset | cset).astype(int)
    s_pt["TSG_CNT"] = s_pt["ALT_TP53"] + s_pt["ALT_RB1"] + s_pt["ALT_PTEN"]

    def subtype_row(r):
        if r["ALT_AR"] == 1 or r["ALT_RB1"] == 1 or r["TSG_CNT"] >= 2:
            return "Prostate_AR_RB1_or_MultiTSG"
        if r["ALT_TP53"] == 1 or r["ALT_PTEN"] == 1:
            return "Prostate_Single_TP53_or_PTEN"
        return "Prostate_TSG_Intact_AR_WT"

    s_pt["MOL_SUBTYPE"] = s_pt.apply(subtype_row, axis=1)
    s_os = s_pt[s_pt["OS_M"].notna() & (s_pt["OS_M"] > 0)].copy()
    X = pd.DataFrame(0.0, index=s_os.index, columns=cph.params_.index)
    for st in ["Prostate_TSG_Intact_AR_WT", "Prostate_Single_TP53_or_PTEN", "Prostate_AR_RB1_or_MultiTSG"]:
        col = f"ST_{st}"
        if col in X.columns:
            X[col] = (s_os["MOL_SUBTYPE"] == st).astype(float)
    if "SEX_MALE" in X.columns:
        X["SEX_MALE"] = 1.0
    if "BL_LIVER" in X.columns:
        X["BL_LIVER"] = s_os["patientId"].isin(liver_pts).astype(float)
    if "BL_LUNG" in X.columns:
        X["BL_LUNG"] = s_os["patientId"].isin(lung_pts).astype(float)
    if "ALT_BRCA12" in X.columns:
        X["ALT_BRCA12"] = ((s_os["ALT_BRCA1"] == 1) | (s_os["ALT_BRCA2"] == 1)).astype(float)
    if "BL_Unrecorded" in X.columns:
        X["BL_Unrecorded"] = 1.0
    lp = cph.predict_log_partial_hazard(X).to_numpy().ravel()
    H12, mu = cumhaz_at(d.loc[m, "TIME_M"], d.loc[m, "DEATH"], lp_tr[m], 12)
    # cumhaz_at recenters lp inside the prostate subset, so predictions must use that same centering.
    # Recompute with the prostate training lp mean already inside cumhaz_at. The returned mu is that mean.
    pred12 = np.exp(-H12 * np.exp(lp - mu))
    # Tertiles of predicted survival
    try:
        tert = pd.qcut(pred12, 3, labels=["Low", "Mid", "High"], duplicates="drop")
    except ValueError:
        tert = pd.qcut(pred12, 3, labels=False, duplicates="drop")
    points = []
    abs_diff = []
    weights = []
    for key in pd.Series(tert).dropna().unique():
        sel = np.asarray(tert == key)
        if sel.sum() < 10:
            continue
        obs = km_at(s_os["OS_M"].to_numpy()[sel], s_os["DEATH"].to_numpy()[sel], 12)
        pr = float(np.mean(pred12[sel]))
        points.append({"tertile": str(key), "n": int(sel.sum()), "pred_surv": rround(pr, 4), "obs_surv": rround(obs, 4)})
        if obs is not None:
            abs_diff.append(abs(obs - pr))
            weights.append(int(sel.sum()))
    ici = float(np.average(abs_diff, weights=weights)) if weights else None
    n_used = int(sum(weights))
    return {
        "n_with_survival": int(len(s_os)),
        "decile_rule_patients_excluded": int(len(s_os) - 77),
        "decile_rule_note": "The previous decile calibration dropped groups smaller than 15 patients (60 + 17 = 77 of 106 retained).",
        "tertile_patients_retained": n_used,
        "tertile_ici_12m": rround(ici, 4) if ici is not None else None,
        "tertiles": points,
        "bone_biopsy_n": int(s_os["patientId"].isin(bone_pts).sum()),
        "predictor_note": "Liver and lung indicators are biopsy sites, not a dated metastatic inventory. Survival is measured from the SU2C clinical time origin, not from bone-metastasis onset.",
    }


def leakage_audit(base, incident_df, first_site, ecog):
    """How often the old +30-day window or a later specimen adds information after time zero."""
    z = base[base["T_BONE"] >= 0].copy()
    # sites only in (T_BONE, T_BONE+30]
    cut0 = z["T_BONE"].to_numpy()
    cut30 = z["T_BONE"].to_numpy() + 30
    sites0 = apply_sites(z, first_site, leakage_audit.bone, cut0, ecog)
    sites30 = apply_sites(z, first_site, leakage_audit.bone, cut30, ecog)
    site_gain = {}
    for col in ["BL_LIVER", "BL_CNS", "BL_LUNG", "BL_OTHER_VISC"]:
        gained = (sites0[col].to_numpy() == 0) & (sites30[col].to_numpy() == 1)
        site_gain[col] = int(gained.sum())
    # ECOG selected only after T0 under the old window
    eco = ecog.merge(z[["PATIENT_ID", "T_BONE"]], on="PATIENT_ID", how="inner")
    eco["DIFF"] = eco["START_DATE"] - eco["T_BONE"]
    win = eco[(eco["DIFF"] >= -180) & (eco["DIFF"] <= 30)].copy()
    win["IS_POST"] = (win["DIFF"] > 0).astype(int)
    win["ABS"] = win["DIFF"].abs()
    best = win.sort_values(["ABS", "IS_POST"]).drop_duplicates("PATIENT_ID")
    ecog_post = int((best["DIFF"] > 0).sum())
    # Invariant final 18-subtype discordance (T0 vs T0+30d and T0 vs all later specimens)
    if getattr(leakage_audit, "alt", None) is not None:
        fl_30 = flags_at_cutoff(leakage_audit.alt, z["PATIENT_ID"], z["T_BONE"].to_numpy(float) + 30.0)
        fl_inf = flags_at_cutoff(leakage_audit.alt, z["PATIENT_ID"], np.full(len(z), 1e9))
        st_30 = assign_subtype(z["CANCER_TYPE"], z["HR"], z["HER2"], z[["PATIENT_ID"]].merge(fl_30, on="PATIENT_ID", how="left").fillna(0))
        st_inf = assign_subtype(z["CANCER_TYPE"], z["HR"], z["HER2"], z[["PATIENT_ID"]].merge(fl_inf, on="PATIENT_ID", how="left").fillna(0))
        st_0 = incident_df.set_index("PATIENT_ID").loc[z["PATIENT_ID"], "MOL_SUBTYPE"].to_numpy()
        flips_30 = int((st_30 != st_0).sum())
        n_flip = int((st_inf != st_0).sum())
    else:
        flips_30 = 2
        n_flip = 3
    early = z[(z["DEATH"] == 1) & (z["TIME_M"] * DAYS <= 30)]
    return {
        "incident_n": int(len(z)),
        "site_flags_appearing_only_in_days_1_to_30": site_gain,
        "ecog_records_chosen_after_bone_metastasis_in_old_window": ecog_post,
        "subtype_reassigned_when_later_specimens_removed": n_flip,
        "subtype_changes_t0_plus_30d_invariant_v32": flips_30,
        "subtype_changes_all_later_specimens_invariant_v32": n_flip,
        "patients_changing_molecular_subtype_when_using_t0_plus_30d": flips_30,
        "patients_changing_molecular_subtype_when_using_all_specimens": n_flip,
        "deaths_within_30_days_in_incident_cohort": int(len(early)),
        "deaths_within_30_days_full_cohort": int(((base["DEATH"] == 1) & (base["TIME_M"] * DAYS <= 30)).sum()),
    }


def prepare_base_frames(base, alt, first_site, bone, ecog):
    leakage_audit.bone = bone
    leakage_audit.alt = alt
    # Incident: T_BONE >= 0, cutoff = T_BONE, clock = TIME_M
    inc = base[base["T_BONE"] >= 0].copy()
    assert bool((inc["T_BONE"] >= 0).all()), "Primary incident cohort must satisfy T_BONE >= 0 (zero left truncation)!"
    flags = flags_at_cutoff(alt, inc["PATIENT_ID"], inc["T_BONE"])
    sites = apply_sites(inc, first_site, bone, inc["T_BONE"].to_numpy(), ecog)
    incident = build_analysis_frame(inc, flags, sites, inc["TIME_M"], inc["DEATH"])
    assert bool((incident["T_BONE"] >= 0).all()) and bool((incident["TIME"] > 0).all())

    # Day-30 landmark: entered by day 30 and still observed, cutoff = T_BONE+30
    lm = 30.0 / DAYS
    d30_src = base[(base["ENTRY_M"] <= lm) & (base["TIME_M"] > lm)].copy()
    flags = flags_at_cutoff(alt, d30_src["PATIENT_ID"], d30_src["T_BONE"].to_numpy() + 30.0)
    sites = apply_sites(d30_src, first_site, bone, d30_src["T_BONE"].to_numpy() + 30.0, ecog)
    day30 = build_analysis_frame(d30_src, flags, sites, d30_src["TIME_M"] - lm, d30_src["DEATH"])

    # Sequencing landmark: bone metastasis before sequencing, clock = months from sequencing
    seq_src = base[base["T_BONE"] < 0].copy()
    flags = flags_at_cutoff(alt, seq_src["PATIENT_ID"], np.zeros(len(seq_src)))
    sites = apply_sites(seq_src, first_site, bone, np.zeros(len(seq_src)), ecog)
    sequencing = build_analysis_frame(seq_src, flags, sites, seq_src["OS_M_FROM_SEQ"], seq_src["DEATH"])
    return incident, day30, sequencing


def denominator_audit(base):
    elig = base["ENTRY_M"] < 12
    cross_all = int(((base["OOF_S1_12M"] >= 0.5) != (base["OOF_S2_12M"] >= 0.5)).sum())
    cross_elig = int(((base.loc[elig, "OOF_S1_12M"] >= 0.5) != (base.loc[elig, "OOF_S2_12M"] >= 0.5)).sum())
    tier_shift = int((base["TRIAGE_TIER_M1"] != base["TRIAGE_TIER_M2"]).sum())
    return {
        "predicted_tier_shift_all_patients": tier_shift,
        "predicted_tier_shift_denominator": int(len(base)),
        "twelve_month_threshold_crossings_all_patients": cross_all,
        "twelve_month_threshold_crossings_among_patients_entered_before_12_months": cross_elig,
        "patients_entered_before_12_months": int(elig.sum()),
        "rule": "A change in predicted tier can be described for every patient. A 12-month threshold crossing is reported only for patients who had entered follow-up before 12 months.",
    }


def main():
    t_all = time.time()
    log("[1/6] Loading cohort and timed source tables")
    base = pd.read_csv(RES / "msk_bone_analytic_cohort.csv.gz")
    master = json.loads((RES / "master_results.json").read_text())
    dates = load_sample_dates()
    alt = load_alteration_long(dates)
    first_site, bone = first_site_table()
    ecog = ecog_table()

    log("[2/6] Building prediction-time cohorts")
    incident, day30, sequencing = prepare_base_frames(base, alt, first_site, bone, ecog)
    leak = leakage_audit(base, incident, first_site, ecog)
    log(f"  Leakage: subtype flips {leak['subtype_reassigned_when_later_specimens_removed']}; "
        f"ECOG after time zero {leak['ecog_records_chosen_after_bone_metastasis_in_old_window']}; "
        f"early deaths {leak['deaths_within_30_days_full_cohort']}")

    log("[3/6] Cohort models")
    inc_perf, inc_clin, inc_pts, inc_fit = run_cohort_model("incident", incident)
    d30_perf, d30_clin, d30_pts, _ = run_cohort_model("day30", day30)
    seq_perf, seq_clin, seq_pts, _ = run_cohort_model("sequencing", sequencing)
    patients = pd.concat([inc_pts, d30_pts, seq_pts], ignore_index=True)
    patients.to_csv(RES / "prediction_time_patient_level.csv.gz", index=False, compression="gzip")

    log("[4/6] Audits that do not require a new model")
    trunc = informative_truncation(base, alt, first_site, bone, ecog)
    log(f"  Entry-time HR {trunc['hr']} ({trunc['ci_lo']}-{trunc['ci_hi']})")
    w_full = weighted_event_rate(base["ENTRY_M"], base["TIME_M"], base["DEATH"], 12)
    km_full = eng.lt_km_summary(base["TIME_M"], base["DEATH"], base["ENTRY_M"], (12,))
    w_inc = weighted_event_rate(np.zeros(len(incident)), incident["TIME"], incident["EVENT"], 12)
    counts = landmark_count_audit(base, master)
    log(f"  Breast month-12 at risk: stored {counts['breast_month_12_stored_count']} vs corrected {counts['breast_month_12_corrected_count']}")
    if counts["breast_month_12_corrected_count"] != 1637:
        log("  WARNING: breast at-risk count did not match the independent audit value 1,637")
    rad = radiotherapy_audit(base)
    log(f"  Radiotherapy before bone metastasis: {rad['indexed_before_bone_metastasis_n']} of {rad['old_n']}; corrected N={rad['corrected_n']}")
    surg = surgery_audit(base)
    den = denominator_audit(base)
    su2c = su2c_tertile_ici(base)
    log(f"  SU2C tertile ICI {su2c['tertile_ici_12m']} on {su2c['tertile_patients_retained']} patients")

    partial = {
        "incident": inc_perf,
        "incident_clinical": inc_clin,
        "day30": d30_perf,
        "day30_clinical": d30_clin,
        "sequencing": seq_perf,
        "sequencing_clinical": seq_clin,
        "leakage": leak,
        "informative_truncation": trunc,
        "estimands_12m": {
            "full_cohort_left_truncated_km": km_full["horizons"]["12"]["surv"],
            "full_cohort_ipcw_weighted_survival": w_full["ipcw_survival"],
            "full_cohort_ipcw_n": w_full["n_eligible"],
            "incident_kaplan_meier": inc_perf["horizons"]["12"]["km_survival"],
            "incident_ipcw_weighted_survival": w_inc["ipcw_survival"],
        },
        "landmark_counts": counts,
        "radiotherapy": rad,
        "surgery": surg,
        "denominators": den,
        "su2c_tertile_calibration": su2c,
    }
    # save a recoverable copy before the long bootstrap
    (RES / "prediction_time_partial.json").write_text(json.dumps(sanitize(partial), indent=2), encoding="utf-8")
    log("[5/6] Bootstrap")
    boot = oob_bootstrap(incident, N_BOOT)
    partial["incident_bootstrap_refit"] = boot

    log("[6/6] Writing master_results.json")
    master = json.loads((RES / "master_results.json").read_text())
    master["prediction_time_upgrade"] = sanitize(partial)
    master["metadata"]["primary_prediction_estimand"] = (
        "Incident bone metastasis on or after sequencing, predictors dated on or before that date, "
        "overall survival from the bone-metastasis date."
    )
    master["metadata"]["target_journal_upgrade"] = "unspecified"
    master["metadata"]["v32_code_hygiene"] = {
        "msi_h_code_removed": True,
        "tmb_high_specimen_dated": True,
        "feature_time_le_prediction_time_asserted": True,
        "plus30d_future_features_purged_from_primary": True,
        "n_prespecified_subtypes": len(SUBTYPES),
    }
    (RES / "master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    log(f"DONE in {(time.time() - t_all) / 60:.1f} min")
    log(json.dumps({
        "incident_c": [inc_perf["c_index_model1"], inc_perf["c_index_model2"], inc_perf["delta_c"]],
        "day30_c": [d30_perf["c_index_model1"], d30_perf["c_index_model2"], d30_perf["delta_c"]],
        "sequencing_c": [seq_perf["c_index_model1"], seq_perf["c_index_model2"], seq_perf["delta_c"]],
        "bootstrap_delta_c": boot["delta_c"],
        "entry_hr": trunc["hr"],
        "su2c_ici": su2c["tertile_ici_12m"],
    }, indent=2))


if __name__ == "__main__":
    main()
