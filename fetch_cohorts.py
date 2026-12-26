import hashlib
import json
import os
import urllib.request
import h5py
import numpy as np
import pandas as pd

BASE_DIR = r"C:\Users\theoj\Desktop\GiroDev\competitions-cleanroom\clinical-survival-prism"
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

SOURCES = {
    "METABRIC": {
        "url": "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/metabric/metabric_IHC4_clinical_train_test.h5",
        "filename": "metabric_IHC4_clinical_train_test.h5",
        "format": "h5",
    },
    "GBSG": {
        "url": "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/gbsg/gbsg_cancer_train_test.h5",
        "filename": "gbsg_cancer_train_test.h5",
        "format": "h5",
    },
    "SUPPORT": {
        "url": "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/support/support_train_test.h5",
        "filename": "support_train_test.h5",
        "format": "h5",
    },
    "WHAS": {
        "url": "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/whas/whas_train_test.h5",
        "filename": "whas_train_test.h5",
        "format": "h5",
    },
    "FLCHAIN": {
        "url": "https://vincentarelbundock.github.io/Rdatasets/csv/survival/flchain.csv",
        "filename": "flchain.csv",
        "format": "csv",
    },
}

manifest = {"cohorts": {}}
tot_n, tot_e = 0, 0
for name, cfg in SOURCES.items():
    p = os.path.join(DATA_DIR, cfg["filename"])
    if not os.path.exists(p):
        print(f"Downloading {name} from {cfg['url']} ...", flush=True)
        urllib.request.urlretrieve(cfg["url"], p)
    raw = open(p, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    if cfg["format"] == "h5":
        frames = []
        with h5py.File(p, "r") as f:
            for sp in ("train", "test"):
                if sp not in f:
                    continue
                g = f[sp]
                d = pd.DataFrame(g["x"][:], columns=[f"x{k}" for k in range(g["x"].shape[1])])
                d["duration"] = g["t"][:]
                d["event"] = g["e"][:]
                frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        t_col, e_col = "duration", "event"
    else:
        df = pd.read_csv(p)
        df = df.drop(columns=["rownames", "Unnamed: 0", "chapter"], errors="ignore")
        # Canonical pycox FLCHAIN filtering: drop missing flc/creatinine? Standard Rdatasets has 7,874 rows (6,524 complete-case with creatinine)
        t_col, e_col = "futime", "death"
        df = df[df[t_col].notna() & df[e_col].notna()].reset_index(drop=True)

    # Also verify WHAS500 vs DeepSurv WHAS row count!
    T = np.maximum(df[t_col].to_numpy(dtype=np.float64), 1e-4)
    E = (df[e_col].to_numpy(dtype=np.float64) > 0).astype(np.int32)
    n_feat = df.shape[1] - 2
    tot_n += len(T)
    tot_e += int(E.sum())
    manifest["cohorts"][name] = {
        "url": cfg["url"],
        "filename": cfg["filename"],
        "bytes": len(raw),
        "sha256": sha,
        "n_patients": int(len(T)),
        "n_events": int(E.sum()),
        "event_rate": round(float(E.mean()), 4),
        "n_features": int(n_feat),
    }
    print(f"{name:10s}: N={len(T):5d}, events={int(E.sum()):4d} ({100*E.mean():.1f}%), feat={n_feat:2d}, sha256={sha[:16]}...")

# Also check official scikit-survival WHAS500 (n=500) directly from github.com/sebp/scikit-survival!
whas500_url = "https://raw.githubusercontent.com/sebp/scikit-survival/master/sksurv/datasets/data/whas500.arff"
whas500_p = os.path.join(DATA_DIR, "whas500.arff")
try:
    if not os.path.exists(whas500_p):
        urllib.request.urlretrieve(whas500_url, whas500_p)
    from scipy.io import arff
    data_a, meta_a = arff.loadarff(whas500_p)
    df_w500 = pd.DataFrame(data_a)
    raw_w500 = open(whas500_p, "rb").read()
    sha_w500 = hashlib.sha256(raw_w500).hexdigest()
    e_w500 = (df_w500["fstat"].astype(str).str.replace("b'", "").str.replace("'", "") == "1").astype(int)
    manifest["cohorts"]["WHAS500"] = {
        "url": whas500_url,
        "filename": "whas500.arff",
        "bytes": len(raw_w500),
        "sha256": sha_w500,
        "n_patients": int(len(df_w500)),
        "n_events": int(e_w500.sum()),
        "event_rate": round(float(e_w500.mean()), 4),
        "n_features": int(df_w500.shape[1] - 2),
    }
    print(f"WHAS500   : N={len(df_w500):5d}, events={int(e_w500.sum()):4d} ({100*e_w500.mean():.1f}%), feat={df_w500.shape[1]-2:2d}, sha256={sha_w500[:16]}...")
except Exception as exc:
    print("WHAS500 fetch note:", exc)

with open(os.path.join(DATA_DIR, "manifest_clinical_survival_sha256.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print("Saved manifest_clinical_survival_sha256.json")
