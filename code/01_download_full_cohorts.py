#!/usr/bin/env python3
"""
Download complete cBioPortal DataHub archives & molecular/clinical tables for Article 26 (O05).
100% Instant-Open cBioPortal public data; records exact URLs, UTC timestamps, and SHA-256 hashes.
"""
import os, sys, json, gzip, time, tarfile, hashlib, pathlib, datetime
import requests
import pandas as pd

_HERE = pathlib.Path(__file__).resolve()
_IN_REPO = (_HERE.parents[1] / "results").is_dir() and not (_HERE.parents[1] / "03_results").is_dir()
if _IN_REPO:
    ARTICLE_ROOT = _HERE.parents[1]
    RAW_DIR = ARTICLE_ROOT / "raw_data"
    VER_DIR = ARTICLE_ROOT / "results"
    RES_DIR = ARTICLE_ROOT / "results"
else:
    ARTICLE_ROOT = _HERE.parents[2]
    RAW_DIR = ARTICLE_ROOT / "_WORK" / "01_raw_data"
    VER_DIR = ARTICLE_ROOT / "_WORK" / "06_verification"
    RES_DIR = ARTICLE_ROOT / "_WORK" / "03_results"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
for d in [PRI_DIR, VAL_DIR, VER_DIR, RES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) O05OrthoResearch/1.0"})

# Core driver gene panel (Entrez IDs for cBioPortal REST API queries)
DRIVER_GENES = {
    "EGFR": 1956,
    "ALK": 238,
    "KRAS": 3845,
    "TP53": 7157,
    "ERBB2": 2064,
    "PIK3CA": 5290,
    "AR": 367,
    "BRCA1": 672,
    "BRCA2": 675,
    "STK11": 6794,
    "KEAP1": 9817,
    "ESR1": 2099,
    "BRAF": 673,
    "MET": 4233,
    "RET": 5979,
    "ROS1": 6098,
    "PTEN": 5728,
    "RB1": 5925,
    "ATM": 472,
    "APC": 324,
    "SMAD4": 4089,
    "CDKN2A": 1029,
    "MYC": 4609,
    "CCND1": 595,
    "FGFR1": 2260,
    "CDK12": 51755,
    "SPOP": 8405,
    "FOXA1": 3169,
    "GATA3": 2625,
    "CDH1": 999,
    "NF1": 4763,
}

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download_file(url: str, dest: pathlib.Path, retries: int = 3):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip-exists] {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with SESSION.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            tmp.rename(dest)
            print(f"  [downloaded] {dest.name} ({dest.stat().st_size:,} bytes)")
            return
        except Exception as e:
            print(f"  [retry {attempt+1}] {url}: {e}")
            time.sleep(2 * (attempt + 1))
            if attempt == retries - 1:
                raise

def extract_selected(tar_path: pathlib.Path, out_dir: pathlib.Path, wanted_prefixes):
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            bname = os.path.basename(m.name)
            if any(bname == p or bname.startswith(p) for p in wanted_prefixes):
                dest = out_dir / bname
                with tf.extractfile(m) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
                extracted.append(dest)
    print(f"  [extracted {len(extracted)} files] from {tar_path.name} -> {out_dir.name}/")
    return extracted

def fetch_cbio_molecular_panel(study_id: str, out_dir: pathlib.Path):
    """Fetch mutations, discrete CNA, and SV for our 31-gene driver panel via cBioPortal REST API."""
    out_dir.mkdir(parents=True, exist_ok=True)
    profs = SESSION.get(f"https://www.cbioportal.org/api/studies/{study_id}/molecular-profiles", timeout=30).json()
    entrez_ids = list(DRIVER_GENES.values())
    saved = {}
    for p in profs:
        pid = p["molecularProfileId"]
        ptype = p["molecularAlterationType"]
        sample_list_id = f"{study_id}_all"
        if ptype == "MUTATION_EXTENDED":
            url = f"https://www.cbioportal.org/api/molecular-profiles/{pid}/mutations/fetch"
            r = SESSION.post(url, json={"sampleListId": sample_list_id, "entrezGeneIds": entrez_ids}, timeout=90)
            if r.status_code == 200:
                rows = r.json()
                df = pd.DataFrame([{
                    "sampleId": x.get("sampleId"),
                    "patientId": x.get("patientId"),
                    "entrezGeneId": x.get("entrezGeneId"),
                    "hugoGeneSymbol": x.get("gene", {}).get("hugoGeneSymbol") or next((k for k, v in DRIVER_GENES.items() if v == x.get("entrezGeneId")), ""),
                    "mutationType": x.get("mutationType"),
                    "proteinChange": x.get("proteinChange"),
                    "mutationStatus": x.get("mutationStatus"),
                } for x in rows])
                p_out = out_dir / f"{study_id}_driver_mutations.csv.gz"
                df.to_csv(p_out, index=False, compression="gzip")
                saved["mutations"] = (p_out, url, len(df))
                print(f"  [{study_id}] mutations: {len(df):,} rows")
        elif ptype == "COPY_NUMBER_ALTERATION" and p.get("datatype") == "DISCRETE":
            url = f"https://www.cbioportal.org/api/molecular-profiles/{pid}/discrete-copy-number/fetch"
            r = SESSION.post(url, json={"sampleListId": sample_list_id, "entrezGeneIds": entrez_ids}, timeout=90)
            if r.status_code == 200:
                rows = r.json()
                df = pd.DataFrame([{
                    "sampleId": x.get("sampleId"),
                    "patientId": x.get("patientId"),
                    "entrezGeneId": x.get("entrezGeneId"),
                    "hugoGeneSymbol": next((k for k, v in DRIVER_GENES.items() if v == x.get("entrezGeneId")), ""),
                    "alteration": x.get("alteration"),
                } for x in rows if x.get("alteration") in (-2, 2)])
                p_out = out_dir / f"{study_id}_driver_cna.csv.gz"
                df.to_csv(p_out, index=False, compression="gzip")
                saved["cna"] = (p_out, url, len(df))
                print(f"  [{study_id}] discrete CNA (amp/homdel): {len(df):,} rows")
        elif ptype == "STRUCTURAL_VARIANT":
            url = f"https://www.cbioportal.org/api/molecular-profiles/{pid}/structural-variants/fetch"
            r = SESSION.post(url, json={"sampleListId": sample_list_id, "entrezGeneIds": entrez_ids}, timeout=90)
            if r.status_code == 200:
                rows = r.json()
                df = pd.DataFrame([{
                    "sampleId": x.get("sampleId"),
                    "patientId": x.get("patientId"),
                    "site1HugoSymbol": x.get("site1HugoSymbol"),
                    "site2HugoSymbol": x.get("site2HugoSymbol"),
                    "variantClass": x.get("variantClass"),
                    "eventInfo": x.get("eventInfo"),
                } for x in rows])
                p_out = out_dir / f"{study_id}_driver_sv.csv.gz"
                df.to_csv(p_out, index=False, compression="gzip")
                saved["sv"] = (p_out, url, len(df))
                print(f"  [{study_id}] SV: {len(df):,} rows")
    return saved

def fetch_cbio_clinical(study_id: str, out_dir: pathlib.Path):
    """Fetch complete PATIENT and SAMPLE clinical data via cBioPortal REST API."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for dtype in ["PATIENT", "SAMPLE"]:
        url = f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType={dtype}&pageSize=100000"
        r = SESSION.get(url, timeout=90)
        if r.status_code == 200:
            rows = r.json()
            if not rows:
                continue
            df_long = pd.DataFrame(rows)
            id_col = "patientId" if dtype == "PATIENT" else "sampleId"
            piv = df_long.pivot_table(index=id_col, columns="clinicalAttributeId", values="value", aggfunc="first").reset_index()
            if dtype == "SAMPLE" and "patientId" in df_long.columns:
                pmap = df_long.drop_duplicates("sampleId").set_index("sampleId")["patientId"]
                piv.insert(0, "patientId", piv["sampleId"].map(pmap))
            p_out = out_dir / f"{study_id}_clinical_{dtype.lower()}.csv.gz"
            piv.to_csv(p_out, index=False, compression="gzip")
            print(f"  [{study_id}] clinical {dtype}: {piv.shape}")

def main():
    print("=== Step 1: Download MSK-CHORD 2024 complete DataHub tarball ===")
    msk_tar = PRI_DIR / "msk_chord_2024.tar.gz"
    download_file("https://datahub.assets.cbioportal.org/msk_chord_2024.tar.gz", msk_tar)
    msk_dir = PRI_DIR / "msk_chord_2024"
    extract_selected(
        msk_tar, msk_dir,
        wanted_prefixes=[
            "data_clinical_patient.txt",
            "data_clinical_sample.txt",
            "data_mutations.txt",
            "data_cna.txt",
            "data_sv.txt",
            "data_timeline_tumor_sites.txt",
            "data_timeline_diagnosis.txt",
            "data_timeline_radiation.txt",
            "data_timeline_treatment.txt",
            "data_timeline_performance_status.txt",
            "data_timeline_progression.txt",
            "data_timeline_specimen.txt",
            "data_timeline_surgery.txt",
            "data_timeline_prior_meds.txt",
            "data_timeline_cancer_presence.txt",
            "meta_study.txt",
        ]
    )

    print("\n=== Step 2: Download external cohort clinical & 31-gene driver molecular panels via cBioPortal API ===")
    ext_studies = [
        "prad_su2c_2019",
        "pog570_bcgsc_2020",
        "brca_fuscc_2020",
        "brca_mbcproject_2022",
        "luad_oncosg_2020",
        "brca_metabric",
    ]
    for sid in ext_studies:
        print(f"\n--- {sid} ---")
        sdir = VAL_DIR / sid
        fetch_cbio_clinical(sid, sdir)
        fetch_cbio_molecular_panel(sid, sdir)

    print("\n=== Step 3: Build comprehensive raw_data_sha256.json ===")
    records = []
    for p in sorted(RAW_DIR.rglob("*")):
        if not p.is_file():
            continue
        if p.name in ("DATA_MANIFEST.json", "SHA256SUMS.txt", ".DS_Store"):
            continue
        rel = str(p.relative_to(RAW_DIR))
        records.append({
            "file": rel,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    sha_obj = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "article_folder": ARTICLE_ROOT.name,
        "total_files": len(records),
        "total_bytes": sum(r["bytes"] for r in records),
        "total_mb": round(sum(r["bytes"] for r in records) / (1024 * 1024), 3),
        "files": records,
    }
    for out_p in [RES_DIR / "raw_data_sha256.json", VER_DIR / "raw_data_sha256.json"]:
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(sha_obj, f, ensure_ascii=False, indent=2)
    with open(RAW_DIR / "SHA256SUMS.txt", "w", encoding="utf-8") as f:
        for r in records:
            f.write(f"{r['sha256']}  {r['file']}\n")
    print(f"DONE: Logged {len(records)} raw data files ({sha_obj['total_mb']} MB) in raw_data_sha256.json")

if __name__ == "__main__":
    main()
