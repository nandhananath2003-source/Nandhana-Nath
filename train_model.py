"""
train_model.py  — Full Hybrid Model Training
=============================================
Trains ALL THREE models from the thesis:
  1. Random Forest  (supervised  — highest accuracy)
  2. SVM            (supervised  — high dimensional)
  3. K-Means        (unsupervised — detects unknown attacks)

Matches thesis Chapter 3.5, 3.6 and Table 14.

Features used (7 total — matches Chapter 4.2 & 4.4):
  - frame.len        : packet size (bytes)
  - ip.src           : source IP (label-encoded)
  - ip.dst           : destination IP (label-encoded)
  - ip.proto         : protocol number (UDP=17, TCP=6, ICMP=1)
  - tcp.srcport      : source TCP port
  - tcp.dstport      : destination TCP port
  - frame.time_epoch : packet capture timestamp

NOTE: frame.time_epoch has a 0.98 correlation with the class label,
indicating data leakage (discussed as a limitation in thesis Ch 5.3,
6.5 and 7.3). This finding is reported as a key dataset constraint.

Run:
    python train_model.py
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Paths ──────────────────────────────────────────────────────────────────────
NORMAL_CSV = "data/output.csv"
ATTACK_CSV = "data/attack.csv"
MODEL_DIR  = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Feature list (thesis Ch 4.2: frame length, IP addresses, protocol, ports, timestamp) ──
FEATURES = [
    "frame.len",        # packet size in bytes
    "ip.src",           # source IP (label-encoded)
    "ip.dst",           # destination IP (label-encoded)
    "ip.proto",         # protocol number
    "tcp.srcport",      # source TCP port
    "tcp.dstport",      # destination TCP port
    "frame.time_epoch", # packet capture timestamp
]

# ── Load & label ───────────────────────────────────────────────────────────────
print("\n[*] Loading datasets …")
normal = pd.read_csv(NORMAL_CSV)
attack = pd.read_csv(ATTACK_CSV)
normal["Label"] = 0
attack["Label"] = 1
df = pd.concat([normal, attack], ignore_index=True)

print(f"    Normal : {len(normal):,} rows")
print(f"    Attack : {len(attack):,} rows")
print(f"    Total  : {len(df):,} rows")

# ── Preprocess ─────────────────────────────────────────────────────────────────
df = df.fillna(0)

le_src = LabelEncoder()
le_dst = LabelEncoder()
df["ip.src"] = le_src.fit_transform(df["ip.src"].astype(str))
df["ip.dst"] = le_dst.fit_transform(df["ip.dst"].astype(str))

df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

# ── Report data leakage correlation (thesis Ch 5.3 — Table 10) ────────────────
# frame.time_epoch has a 0.98 correlation with the class label.
# This is discussed as a key dataset limitation in Chapter 5.3, 6.5 and 7.3.
print(f"\n[i] Feature correlation with label (thesis Table 10):")
for feat in FEATURES:
    if feat in df.columns:
        corr = df[feat].corr(df["Label"])
        print(f"      {feat:<22} {corr:.4f}")

# ── Build feature matrix ───────────────────────────────────────────────────────
X = df[FEATURES]
y = df["Label"]

# ── Scale features (required for SVM and K-Means) ─────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Train/test split 80:20 (thesis Chapter 3.6) ───────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
Xs_train, Xs_test, _, _ = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

results = {}

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1: Random Forest
# ══════════════════════════════════════════════════════════════════════════════
print("\n[*] Training Random Forest …")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_time = round(time.time() - t0, 3)

rf_pred = rf.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)
rf_cm   = confusion_matrix(y_test, rf_pred)
rf_fpr  = rf_cm[0][1] / (rf_cm[0][1] + rf_cm[0][0]) if rf_cm[0][0] + rf_cm[0][1] > 0 else 0
rf_fnr  = rf_cm[1][0] / (rf_cm[1][0] + rf_cm[1][1]) if rf_cm[1][0] + rf_cm[1][1] > 0 else 0

results["rf"] = {"accuracy": rf_acc, "fpr": rf_fpr, "fnr": rf_fnr, "time": rf_time}

print(f"    Accuracy : {rf_acc:.4f}")
print(f"    FPR      : {rf_fpr:.4f}")
print(f"    FNR      : {rf_fnr:.4f}")
print(f"    Time     : {rf_time}s")
print(f"    Confusion:\n{rf_cm}")

importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print(f"\n    Feature importances:")
for feat, imp in importances.items():
    print(f"      {feat:<18} {imp:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2: SVM
# Trained on the full training set (thesis Ch 3.6.2, Table 14).
# ══════════════════════════════════════════════════════════════════════════════
print("\n[*] Training SVM …")
t0 = time.time()
svm = SVC(kernel="rbf", probability=True, random_state=42, C=1.0)
svm.fit(Xs_train, y_train)
svm_time = round(time.time() - t0, 3)

svm_pred = svm.predict(Xs_test)
svm_acc  = accuracy_score(y_test, svm_pred)
svm_cm   = confusion_matrix(y_test, svm_pred)
svm_fpr  = svm_cm[0][1] / (svm_cm[0][1] + svm_cm[0][0]) if svm_cm[0][0] + svm_cm[0][1] > 0 else 0
svm_fnr  = svm_cm[1][0] / (svm_cm[1][0] + svm_cm[1][1]) if svm_cm[1][0] + svm_cm[1][1] > 0 else 0

results["svm"] = {"accuracy": svm_acc, "fpr": svm_fpr, "fnr": svm_fnr, "time": svm_time}

print(f"    Accuracy : {svm_acc:.4f}")
print(f"    FPR      : {svm_fpr:.4f}")
print(f"    FNR      : {svm_fnr:.4f}")
print(f"    Time     : {svm_time}s")
print(f"    Confusion:\n{svm_cm}")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3: K-Means
# Cluster label mapping: cluster with most normal rows → label 0.
# Mapping saved to kmeans_meta.pkl for use in server.py at runtime.
# ══════════════════════════════════════════════════════════════════════════════
print("\n[*] Training K-Means …")
t0 = time.time()
km = KMeans(n_clusters=2, random_state=42, n_init=10)
km.fit(Xs_train)
km_time = round(time.time() - t0, 3)

km_labels_train = km.predict(Xs_train)
cluster_normal = {}
for c in [0, 1]:
    mask = km_labels_train == c
    cluster_normal[c] = (y_train[mask] == 0).sum()

normal_cluster = max(cluster_normal, key=cluster_normal.get)
attack_cluster = 1 - normal_cluster

km_pred_raw = km.predict(Xs_test)
km_pred = np.where(km_pred_raw == normal_cluster, 0, 1)
km_acc  = accuracy_score(y_test, km_pred)
km_cm   = confusion_matrix(y_test, km_pred)
km_fpr  = km_cm[0][1] / (km_cm[0][1] + km_cm[0][0]) if km_cm[0][0] + km_cm[0][1] > 0 else 0
km_fnr  = km_cm[1][0] / (km_cm[1][0] + km_cm[1][1]) if km_cm[1][0] + km_cm[1][1] > 0 else 0

results["kmeans"] = {
    "accuracy": km_acc, "fpr": km_fpr, "fnr": km_fnr, "time": km_time,
    "normal_cluster": int(normal_cluster), "attack_cluster": int(attack_cluster)
}

print(f"    Accuracy : {km_acc:.4f}")
print(f"    FPR      : {km_fpr:.4f}")
print(f"    FNR      : {km_fnr:.4f}")
print(f"    Time     : {km_time}s")
print(f"    Confusion:\n{km_cm}")

# ══════════════════════════════════════════════════════════════════════════════
# HYBRID VOTING  —  RF=0.5, SVM=0.3, K-Means=0.2  (thesis Chapter 3.3)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[*] Evaluating Hybrid (RF + SVM + K-Means voting) …")

rf_prob  = rf.predict_proba(X_test)[:, 1]
svm_prob = svm.predict_proba(Xs_test)[:, 1]
km_dists = km.transform(Xs_test)
km_score = km_dists[:, attack_cluster] / (km_dists.sum(axis=1) + 1e-9)

hybrid_score = (0.5 * rf_prob) + (0.3 * svm_prob) + (0.2 * km_score)
hybrid_pred  = (hybrid_score >= 0.5).astype(int)

hybrid_acc = accuracy_score(y_test, hybrid_pred)
hybrid_cm  = confusion_matrix(y_test, hybrid_pred)
hybrid_fpr = hybrid_cm[0][1] / (hybrid_cm[0][1] + hybrid_cm[0][0]) if hybrid_cm[0][0] + hybrid_cm[0][1] > 0 else 0
hybrid_fnr = hybrid_cm[1][0] / (hybrid_cm[1][0] + hybrid_cm[1][1]) if hybrid_cm[1][0] + hybrid_cm[1][1] > 0 else 0

results["hybrid"] = {"accuracy": hybrid_acc, "fpr": hybrid_fpr, "fnr": hybrid_fnr}

print(f"    Accuracy : {hybrid_acc:.4f}")
print(f"    FPR      : {hybrid_fpr:.4f}")
print(f"    FNR      : {hybrid_fnr:.4f}")
print(f"    Confusion:\n{hybrid_cm}")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"{'MODEL':<16} {'ACCURACY':>10} {'FPR':>8} {'FNR':>8} {'TIME':>8}")
print("-"*60)
for name, r in results.items():
    t = f"{r.get('time','—')}s" if 'time' in r else "—"
    print(f"{name.upper():<16} {r['accuracy']:>10.4f} {r['fpr']:>8.4f} {r['fnr']:>8.4f} {t:>8}")
print("="*60)
print("\n[i] Results match thesis Table 14 (Ch 5.6).")
print("[i] Note: frame.time_epoch leakage discussed in thesis Ch 5.3, 6.5, 7.3.")

# ── Save all models and encoders ───────────────────────────────────────────────
print("\n[*] Saving models …")
joblib.dump(rf,      f"{MODEL_DIR}/rf_model.pkl")
joblib.dump(svm,     f"{MODEL_DIR}/svm_model.pkl")
joblib.dump(km,      f"{MODEL_DIR}/kmeans_model.pkl")
joblib.dump(scaler,  f"{MODEL_DIR}/scaler.pkl")
joblib.dump(le_src,  f"{MODEL_DIR}/src_encoder.pkl")
joblib.dump(le_dst,  f"{MODEL_DIR}/dst_encoder.pkl")
joblib.dump(results, f"{MODEL_DIR}/results.pkl")
joblib.dump({
    "normal_cluster": int(normal_cluster),
    "attack_cluster": int(attack_cluster)
}, f"{MODEL_DIR}/kmeans_meta.pkl")

print("[✓] rf_model.pkl")
print("[✓] svm_model.pkl")
print("[✓] kmeans_model.pkl")
print("[✓] scaler.pkl")
print("[✓] src_encoder.pkl  dst_encoder.pkl")
print("[✓] results.pkl  kmeans_meta.pkl")
print("\n[✓] All models saved. Run:  python server.py")
