import glob
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

ESSENTIA_EXE = "tools/essentia/essentia-extractors-v2.1_beta2/streaming_extractor_music.exe"
CHORUS_DIR = "data/pmemo/PMEmo2019/chorus"
JSON_DIR = "data/processed/pmemo_essentia/json"
OUT_CSV = "data/processed/pmemo_essentia/pmemo_essentia_features.csv"
OUT_COLS = "data/processed/pmemo_essentia/aligned_feature_columns.json"
MCUD_XLSX = "data/mcud/Song_Acoustic_Features.xlsx"

os.makedirs(JSON_DIR, exist_ok=True)


def flatten_essentia(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_essentia(v, key))
        elif isinstance(v, list):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def extract_one(mp3_path):
    mid = os.path.splitext(os.path.basename(mp3_path))[0]
    out_json = os.path.join(JSON_DIR, f"{mid}.json")
    if os.path.exists(out_json) and os.path.getsize(out_json) > 1000:
        try:
            with open(out_json, encoding="utf-8") as f:
                json.load(f)
            return "SKIP", mid
        except Exception:
            pass
    res = subprocess.run(
        [ESSENTIA_EXE, mp3_path, out_json],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode == 0 and os.path.exists(out_json) and os.path.getsize(out_json) > 1000:
        return "OK", mid
    return f"ERR({res.returncode})", mid


def run_extraction():
    mp3s = sorted(glob.glob(os.path.join(CHORUS_DIR, "*.mp3")))
    print(f"Queued {len(mp3s)} MP3 files for Essentia v2.1_beta2 extraction...")
    ok_cnt, skip_cnt, errs = 0, 0, []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(extract_one, p): p for p in mp3s}
        for i, fut in enumerate(as_completed(futs), 1):
            st, mid = fut.result()
            if st == "OK":
                ok_cnt += 1
            elif st == "SKIP":
                skip_cnt += 1
            else:
                errs.append((mid, st))
            if i % 100 == 0 or i == len(mp3s):
                print(f"  Progress: {i}/{len(mp3s)} | OK={ok_cnt}, SKIP={skip_cnt}, ERR={len(errs)}")
    if errs:
        print("Extraction errors:", errs[:10])
    return len(mp3s), ok_cnt + skip_cnt, errs


def build_and_align():
    json_files = sorted(glob.glob(os.path.join(JSON_DIR, "*.json")))
    records = []
    for jp in json_files:
        mid = int(os.path.splitext(os.path.basename(jp))[0])
        with open(jp, encoding="utf-8") as f:
            j = json.load(f)
        flat = flatten_essentia(j)
        flat["musicId"] = mid
        records.append(flat)

    pdf = pd.DataFrame(records).sort_values("musicId").reset_index(drop=True)
    # Put musicId first
    cols = ["musicId"] + [c for c in pdf.columns if c != "musicId"]
    pdf = pdf[cols]
    pdf.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV}: shape={pdf.shape}")

    mcud = pd.read_excel(MCUD_XLSX)
    mcud_num = set(mcud.select_dtypes("number").columns)
    pm_num = set(pdf.select_dtypes("number").columns)
    shared = sorted((mcud_num & pm_num) - {"musicId", "Song ID"})

    # Keep acoustic features (exclude metadata.*), check <=5% NaN & non-zero variance in both
    aligned_acoustic = []
    dropped_meta = 0
    dropped_const_nan = 0
    for c in shared:
        if c.startswith("metadata."):
            dropped_meta += 1
            continue
        s_pm = pdf[c].astype(float)
        s_mc = mcud[c].astype(float)
        if s_pm.isna().mean() > 0.05 or s_mc.isna().mean() > 0.05:
            dropped_const_nan += 1
            continue
        if s_pm.std(ddof=0) <= 1e-12 or s_mc.std(ddof=0) <= 1e-12:
            dropped_const_nan += 1
            continue
        aligned_acoustic.append(c)

    with open(OUT_COLS, "w", encoding="utf-8") as f:
        json.dump(aligned_acoustic, f, indent=2)

    print(f"Shared numerical cols with MCUD: {len(shared)} (dropped metadata.*={dropped_meta}, const/NaN={dropped_const_nan})")
    print(f"Final aligned acoustic feature count: {len(aligned_acoustic)} -> saved to {OUT_COLS}")

    print("\nDomain Comparison (Medians: PMEmo Popular Chorus vs MCUD 1.0 Clinical Tracks):")
    check_cols = [
        "rhythm.bpm",
        "lowlevel.average_loudness",
        "lowlevel.spectral_centroid.mean",
        "lowlevel.dissonance.mean",
        "lowlevel.dynamic_complexity",
    ]
    for c in check_cols:
        if c in pdf.columns and c in mcud.columns:
            pm_med = float(pdf[c].median())
            mc_med = float(mcud[c].median())
            print(f"  {c:34s} | PMEmo med={pm_med:8.3f} | MCUD med={mc_med:8.3f}")


if __name__ == "__main__":
    run_extraction()
    build_and_align()
