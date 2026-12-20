"""Chargement et prétraitement de NSL-KDD (P1).

Usage dans un notebook (situé dans notebooks/) :

    import sys; sys.path.append("..")
    from src.data import load_data
    X_train, X_val, y_val, X_test, y_test = load_data()
"""
import json
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
NPZ_PATH = PROCESSED_DIR / "nslkdd_processed.npz"
SCALER_PATH = PROCESSED_DIR / "scaler.joblib"
FEATURES_PATH = PROCESSED_DIR / "feature_names.json"

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
RAW_FILES = ["KDDTrain+.txt", "KDDTest+.txt"]

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

ATTACK_FAMILY = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "sendmail": "R2L", "named": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "httptunnel": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}

DROP_COLS = ["difficulty", "num_outbound_cmds"]   # inutile / constante
META_COLS = ["label", "y", "famille"]             # jamais en entrée du modèle
CAT_COLS = ["protocol_type", "service", "flag"]
LOG_COLS = ["src_bytes", "dst_bytes"]


# --------------------------------------------------------------------------- #
# Chargement des fichiers bruts
# --------------------------------------------------------------------------- #
def download_raw():
    """Télécharge KDDTrain+ et KDDTest+ dans data/raw/ s'ils sont absents."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname in RAW_FILES:
        dest = RAW_DIR / fname
        if not dest.exists():
            print("Téléchargement de", fname)
            urllib.request.urlretrieve(BASE_URL + fname, dest)


def load_raw():
    """Retourne df_train, df_test avec les colonnes y (0/1) et famille."""
    download_raw()
    df_train = pd.read_csv(RAW_DIR / "KDDTrain+.txt", names=COLUMNS)
    df_test = pd.read_csv(RAW_DIR / "KDDTest+.txt", names=COLUMNS)
    for df in (df_train, df_test):
        df["y"] = (df["label"] != "normal").astype(int)
        df["famille"] = df["label"].map(ATTACK_FAMILY)
        assert df["famille"].notna().all(), "Attaque absente de ATTACK_FAMILY"
    return df_train, df_test


# --------------------------------------------------------------------------- #
# Prétraitement
# --------------------------------------------------------------------------- #
def preprocess(df_train, df_test, seed=SEED):
    """One-hot, log1p, MinMaxScaler (fit sur le train normal uniquement).

    Retourne : X_train_all, X_test_all, idx_train, idx_val_normal, scaler, feature_names
    (X_train_all = tout KDDTrain+ prétraité ; idx_* = indices de lignes dans KDDTrain+)
    """
    X_tr = df_train.drop(columns=DROP_COLS + META_COLS)
    X_te = df_test.drop(columns=DROP_COLS + META_COLS)

    X_tr = pd.get_dummies(X_tr, columns=CAT_COLS, dtype=float).astype(float)
    X_te = (pd.get_dummies(X_te, columns=CAT_COLS, dtype=float)
              .reindex(columns=X_tr.columns, fill_value=0.0).astype(float))

    X_tr[LOG_COLS] = np.log1p(X_tr[LOG_COLS])
    X_te[LOG_COLS] = np.log1p(X_te[LOG_COLS])

    idx_normal = np.where(df_train["y"].values == 0)[0]
    idx_train, idx_val_normal = train_test_split(
        idx_normal, test_size=0.2, random_state=seed
    )

    scaler = MinMaxScaler().fit(X_tr.iloc[idx_train])   # fit : train normal seulement
    return (scaler.transform(X_tr).astype("float32"),
            scaler.transform(X_te).astype("float32"),
            idx_train, idx_val_normal, scaler, list(X_tr.columns))


def build_splits(seed=SEED):
    """Construit train / validation (50 % normaux, 50 % attaques) / test."""
    df_train, df_test = load_raw()
    A, B, idx_train, idx_val_normal, scaler, names = preprocess(df_train, df_test, seed)

    idx_attack = np.where(df_train["y"].values == 1)[0]
    idx_val_attack, _ = train_test_split(
        idx_attack,
        train_size=len(idx_val_normal),
        stratify=df_train["famille"].values[idx_attack],
        random_state=seed,
    )
    idx_val = np.random.default_rng(seed).permutation(
        np.concatenate([idx_val_normal, idx_val_attack])
    )
    assert len(set(idx_train) & set(idx_val)) == 0, "Fuite train / validation"

    data = {
        "X_train": A[idx_train],
        "X_val": A[idx_val],
        "y_val": df_train["y"].values[idx_val],
        "fam_val": np.array(df_train["famille"].values[idx_val].tolist(), dtype="U6"),
        "X_test": B,
        "y_test": df_test["y"].values,
        "fam_test": np.array(df_test["famille"].values.tolist(), dtype="U6"),
    }
    return data, scaler, names


# --------------------------------------------------------------------------- #
# Sauvegarde / chargement (fonction utilisée par toute l'équipe)
# --------------------------------------------------------------------------- #
def save_processed(data, scaler, names):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ_PATH, **data)
    joblib.dump(scaler, SCALER_PATH)
    FEATURES_PATH.write_text(json.dumps(names))


def load_data(with_families=False, rebuild=False):
    """Retourne X_train, X_val, y_val, X_test, y_test (+ fam_val, fam_test).

    Lit data/processed/ ; si les fichiers manquent (ou rebuild=True), les
    reconstruit à partir des données brutes (SEED = 42, résultat identique).
    """
    if rebuild or not NPZ_PATH.exists():
        print("Construction des données prétraitées...")
        data, scaler, names = build_splits(SEED)
        save_processed(data, scaler, names)
    else:
        with np.load(NPZ_PATH) as f:
            data = {k: f[k] for k in f.files}

    out = (data["X_train"], data["X_val"], data["y_val"], data["X_test"], data["y_test"])
    if with_families:
        out += (data["fam_val"], data["fam_test"])
    return out


def load_scaler():
    return joblib.load(SCALER_PATH)


def load_feature_names():
    return json.loads(FEATURES_PATH.read_text())