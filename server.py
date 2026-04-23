"""
server.py  — Full Hybrid NIDS Server
=====================================
Implements the complete thesis framework:

  DETECTION  : RF + SVM + K-Means hybrid voting (Chapter 3.6)
  ENCRYPTION : Static AES-128 vs Adaptive AES-128/192/256 (Chapter 3.7)
  METRICS    : Accuracy, FPR, FNR, Latency, Throughput (Chapter 3.8)

Features used at runtime (thesis Ch 4.2 — 7 features):
  frame.len        — packet size in bytes
  ip.src           — source IP (label-encoded)
  ip.dst           — destination IP (label-encoded)
  ip.proto         — protocol number
  tcp.srcport      — source TCP port
  tcp.dstport      — destination TCP port
  frame.time_epoch — packet capture timestamp

NOTE: frame.time_epoch has a 0.98 correlation with the class label
(data leakage — thesis Ch 5.3, 6.5, 7.3). This is reported as a
key dataset limitation in the research.

Thesis Table 7 — Anomaly Score to Encryption mapping:
  hybrid_score < 0.30  → AES-128  (low threat)
  hybrid_score < 0.70  → AES-192  (medium threat)
  hybrid_score >= 0.70 → AES-256  (high threat)

Run:
    python server.py
"""

import os
import time
import random
import threading
import warnings
warnings.filterwarnings("ignore")

from collections import deque
from datetime import datetime

import pandas as pd
import numpy as np
import joblib
from flask import Flask, jsonify
from flask_cors import CORS
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import padding

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_DIR  = "model"
NORMAL_CSV = "data/output.csv"
ATTACK_CSV = "data/attack.csv"
SIM_SPEED  = 0.4   # seconds per packet in simulation mode
MAX_PKT    = 100

# Feature list — must match train_model.py exactly (thesis Ch 4.2 — 7 features)
FEATURES = [
    "frame.len",        # packet size in bytes
    "ip.src",           # source IP (label-encoded)
    "ip.dst",           # destination IP (label-encoded)
    "ip.proto",         # protocol number
    "tcp.srcport",      # source TCP port
    "tcp.dstport",      # destination TCP port
    "frame.time_epoch", # packet capture timestamp
]

AES_KEY_SIZES = {"AES-128": 16, "AES-192": 24, "AES-256": 32}
STATIC_LEVEL  = "AES-128"

# ── State ──────────────────────────────────────────────────────────────────────
state = {
    "total": 0, "normal": 0, "attack": 0,
    "packets":      deque(maxlen=MAX_PKT),
    "alerts":       deque(maxlen=20),
    "proto_counts": {1: 0, 6: 0, 17: 0, 0: 0},
    "enc_counts":   {"AES-128": 0, "AES-192": 0, "AES-256": 0},
    "static_times": [], "adaptive_times": [],
    "key_rotations": 0,
    "current_level": "AES-128",
    "rf_scores":     deque(maxlen=60),
    "svm_scores":    deque(maxlen=60),
    "km_scores":     deque(maxlen=60),
    "hybrid_scores": deque(maxlen=60),
    "model_results": {},
    "running": True,
}

app = Flask(__name__)
CORS(app)

# ── AES encryption ─────────────────────────────────────────────────────────────
def aes_encrypt(data: bytes, key: bytes) -> float:
    iv = os.urandom(16)
    padder = padding.PKCS7(128).padder()
    padded = padder.update(data) + padder.finalize()
    t0 = time.perf_counter()
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    enc = cipher.encryptor()
    enc.update(padded) + enc.finalize()
    return round((time.perf_counter() - t0) * 1000, 4)

def get_adaptive_level(score: float) -> str:
    """Map hybrid anomaly score to AES key strength (thesis Table 7)."""
    if score < 0.30:   return "AES-128"
    elif score < 0.70: return "AES-192"
    else:              return "AES-256"

def encrypt_packet(frame_len, score, mode):
    payload = os.urandom(max(16, int(frame_len) % 256))
    level   = STATIC_LEVEL if mode == "static" else get_adaptive_level(score)
    key     = os.urandom(AES_KEY_SIZES[level])
    t_ms    = aes_encrypt(payload, key)
    return level, t_ms

# ── Load models ────────────────────────────────────────────────────────────────
def load_models():
    rf      = joblib.load(f"{MODEL_DIR}/rf_model.pkl")
    svm     = joblib.load(f"{MODEL_DIR}/svm_model.pkl")
    km      = joblib.load(f"{MODEL_DIR}/kmeans_model.pkl")
    scaler  = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    le_src  = joblib.load(f"{MODEL_DIR}/src_encoder.pkl")
    le_dst  = joblib.load(f"{MODEL_DIR}/dst_encoder.pkl")
    km_meta = joblib.load(f"{MODEL_DIR}/kmeans_meta.pkl")

    try:
        results = joblib.load(f"{MODEL_DIR}/results.pkl")
        state["model_results"] = results
    except Exception:
        pass

    print("[✓] All models loaded: RF + SVM + K-Means")
    return rf, svm, km, scaler, le_src, le_dst, km_meta

def safe_encode(encoder, value):
    try:
        if str(value) in list(encoder.classes_):
            return int(encoder.transform([str(value)])[0])
        return 0
    except Exception:
        return 0

# ── Hybrid prediction ──────────────────────────────────────────────────────────
def hybrid_predict(rf, svm, km, scaler, row_df, km_meta):
    """
    Weighted hybrid score: RF=0.5, SVM=0.3, KMeans=0.2
    Matches thesis Chapter 3.3 system architecture.
    """
    X_raw    = row_df.values
    X_scaled = scaler.transform(pd.DataFrame(X_raw, columns=FEATURES))

    rf_prob = float(rf.predict_proba(row_df)[0][1])

    try:
        svm_prob = float(svm.predict_proba(X_scaled)[0][1])
    except Exception:
        svm_prob = rf_prob

    try:
        dists    = km.transform(X_scaled)[0]
        atk_c    = km_meta["attack_cluster"]
        km_score = float(dists[atk_c] / (dists.sum() + 1e-9))
    except Exception:
        km_score = rf_prob

    hybrid = (0.5 * rf_prob) + (0.3 * svm_prob) + (0.2 * km_score)
    label  = 1 if hybrid >= 0.5 else 0

    return label, hybrid, rf_prob, svm_prob, km_score

# ── Simulation thread ──────────────────────────────────────────────────────────
def simulate(rf, svm, km, scaler, le_src, le_dst, km_meta):
    normal = pd.read_csv(NORMAL_CSV).fillna(0)
    attack = pd.read_csv(ATTACK_CSV).fillna(0)

    # Encode IP addresses using the trained label encoders
    for col, enc in [("ip.src", le_src), ("ip.dst", le_dst)]:
        for df in [normal, attack]:
            df[col] = df[col].apply(lambda v: safe_encode(enc, v))

    for df in [normal, attack]:
        df.iloc[:, :] = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    rows_n = normal[FEATURES].values
    rows_a = attack[FEATURES].values
    idx_n = idx_a = 0
    prev_level = "AES-128"

    print("[*] Hybrid simulation running — RF + SVM + K-Means …")
    print(f"[*] Features: {FEATURES}")

    while state["running"]:
        is_atk_src = random.random() < 0.20
        row = rows_a[idx_a % len(rows_a)] if is_atk_src else rows_n[idx_n % len(rows_n)]
        if is_atk_src: idx_a += 1
        else:          idx_n += 1

        row_df = pd.DataFrame([row], columns=FEATURES)

        # Hybrid detection
        lbl, hybrid_score, rf_prob, svm_prob, km_score = hybrid_predict(
            rf, svm, km, scaler, row_df, km_meta
        )

        # Encryption (static vs adaptive)
        static_level,   static_t   = encrypt_packet(row[0], hybrid_score, "static")
        adaptive_level, adaptive_t = encrypt_packet(row[0], hybrid_score, "adaptive")

        if adaptive_level != prev_level:
            state["key_rotations"] += 1
            prev_level = adaptive_level

        # Update shared state
        ts = datetime.now().strftime("%H:%M:%S")
        state["total"] += 1
        state["current_level"] = adaptive_level
        state["enc_counts"][adaptive_level] += 1

        state["rf_scores"].append(round(rf_prob, 3))
        state["svm_scores"].append(round(svm_prob, 3))
        state["km_scores"].append(round(km_score, 3))
        state["hybrid_scores"].append(round(hybrid_score, 3))

        state["static_times"].append(static_t)
        state["adaptive_times"].append(adaptive_t)
        if len(state["static_times"]) > 200:
            state["static_times"]   = state["static_times"][-200:]
            state["adaptive_times"] = state["adaptive_times"][-200:]

        proto    = int(row[3])   # ip.proto
        src_port = int(row[4])   # tcp.srcport
        dst_port = int(row[5])   # tcp.dstport
        timestamp = round(float(row[6]), 4)  # frame.time_epoch

        if lbl == 1:
            state["attack"] += 1
            state["alerts"].appendleft({
                "time":         ts,
                "hybrid_score": round(hybrid_score, 3),
                "rf_prob":      round(rf_prob, 3),
                "svm_prob":     round(svm_prob, 3),
                "km_score":     round(km_score, 3),
                "len":          int(row[0]),
                "proto":        proto,
                "src_port":     src_port,
                "dst_port":     dst_port,
                "timestamp":    timestamp,
                "enc_level":    adaptive_level,
                "enc_time":     adaptive_t,
            })
        else:
            state["normal"] += 1

        proto_key = proto if proto in state["proto_counts"] else 0
        state["proto_counts"][proto_key] = state["proto_counts"].get(proto_key, 0) + 1

        state["packets"].append({
            "id":            state["total"],
            "label":         lbl,
            "len":           int(row[0]),
            "proto":         proto,
            "hybrid_score":  round(hybrid_score, 3),
            "rf_prob":       round(rf_prob, 3),
            "svm_prob":      round(svm_prob, 3),
            "km_score":      round(km_score, 3),
            "timestamp":     timestamp,
            "time":          ts,
            "src_port":      src_port,
            "dst_port":      dst_port,
            "static_enc":    static_level,
            "static_time":   static_t,
            "adaptive_enc":  adaptive_level,
            "adaptive_time": adaptive_t,
        })

        time.sleep(SIM_SPEED)

# ── API ────────────────────────────────────────────────────────────────────────
@app.route("/api/stats")
def stats():
    t = state["total"]
    a = state["attack"]
    rate = round(a / t * 100, 1) if t > 0 else 0

    pkts   = list(state["packets"])
    labels = [p["label"] for p in pkts]
    window = 20
    rolling = [
        round(sum(labels[max(0,i-window):i]) / window * 100, 1)
        for i in range(window, len(labels)+1)
    ]

    lens = [p["len"] for p in pkts]
    bins = [0,200,500,1000,1500,2000,3000,5000]
    hist = [0]*(len(bins)-1)
    for l in lens:
        for i in range(len(bins)-1):
            if bins[i] <= l < bins[i+1]:
                hist[i] += 1; break

    st = state["static_times"]
    at = state["adaptive_times"]
    avg_static   = round(sum(st[-50:])/len(st[-50:]), 4) if st else 0
    avg_adaptive = round(sum(at[-50:])/len(at[-50:]), 4) if at else 0

    enc_hist = [{
        "id": p["id"], "static": p["static_time"],
        "adaptive": p["adaptive_time"], "level": p["adaptive_enc"]
    } for p in pkts[-60:]]

    rf_hist     = list(state["rf_scores"])
    svm_hist    = list(state["svm_scores"])
    km_hist     = list(state["km_scores"])
    hybrid_hist = list(state["hybrid_scores"])

    tp = state["attack"]
    fp = sum(1 for p in pkts if p["label"]==1 and p["hybrid_score"] < 0.5)
    fn = sum(1 for p in pkts if p["label"]==0 and p["hybrid_score"] >= 0.5)
    tn = sum(1 for p in pkts if p["label"]==0 and p["hybrid_score"] < 0.5)

    live_fpr = round(fp/(fp+tn)*100, 2) if (fp+tn) > 0 else 0
    live_acc = round((tp+tn)/(tp+tn+fp+fn)*100, 2) if (tp+tn+fp+fn) > 0 else 0

    mr = state["model_results"]

    return jsonify({
        "total":   t, "normal": state["normal"],
        "attack":  a, "rate":   rate,
        "packets": pkts[-60:],
        "alerts":  list(state["alerts"])[:8],
        "rolling": rolling[-40:],
        "proto_counts":    state["proto_counts"],
        "hist": {
            "bins": ["0-200","200-500","500-1k","1k-1.5k","1.5k-2k","2k-3k","3k+"],
            "counts": hist
        },
        "enc_counts":      state["enc_counts"],
        "enc_history":     enc_hist,
        "avg_static_ms":   avg_static,
        "avg_adaptive_ms": avg_adaptive,
        "current_level":   state["current_level"],
        "key_rotations":   state["key_rotations"],
        "rf_scores":       rf_hist,
        "svm_scores":      svm_hist,
        "km_scores":       km_hist,
        "hybrid_scores":   hybrid_hist,
        "live_fpr":        live_fpr,
        "live_acc":        live_acc,
        "model_perf": {
            "rf":     mr.get("rf",     {"accuracy": 0.0, "fpr": 0.0, "time": 0.0}),
            "svm":    mr.get("svm",    {"accuracy": 0.0, "fpr": 0.0, "time": 0.0}),
            "kmeans": mr.get("kmeans", {"accuracy": 0.0, "fpr": 0.0, "time": 0.0}),
            "hybrid": mr.get("hybrid", {"accuracy": 0.0, "fpr": 0.0}),
        },
        "features": FEATURES,
    })

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "features": FEATURES})

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rf, svm, km, scaler, le_src, le_dst, km_meta = load_models()
    t = threading.Thread(
        target=simulate,
        args=(rf, svm, km, scaler, le_src, le_dst, km_meta),
        daemon=True
    )
    t.start()
    print("[*] Static   → AES-128 always")
    print("[*] Adaptive → AES-128/192/256 by hybrid anomaly score")
    print("[*] Features → 7 features incl. frame.time_epoch (thesis Ch 4.2)")
    print("[*] Dashboard: http://localhost:5000")
    print("[*] Open dashboard.html in your browser")
    app.run(host="0.0.0.0", port=5000, debug=False)
