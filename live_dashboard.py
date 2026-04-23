"""
live_dashboard.py
=================
Live IDS dashboard with real-time packet capture OR CSV simulation mode.

Usage (pick one):
    python live_dashboard.py --mode simulate     # replay CSVs like a live feed
    python live_dashboard.py --mode live         # real PCAP capture (needs root/admin)
    python live_dashboard.py --mode live --iface eth0   # specify network interface

Press  Ctrl+C  to stop.
"""

import argparse
import time
import threading
import queue
import os
import sys
import random
from collections import deque
from datetime import datetime

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("TkAgg")           # works in VS Code terminal / detached window
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH  = "model/rf_model.pkl"
ENCODER_SRC = "model/src_encoder.pkl"
ENCODER_DST = "model/dst_encoder.pkl"
NORMAL_CSV  = "data/output.csv"
ATTACK_CSV  = "data/attack.csv"
WINDOW      = 60          # rolling window size for charts
INTERVAL_MS = 800         # chart refresh rate (ms)
SIM_SPEED   = 0.3         # seconds between simulated packets

FEATURES = ["frame.len", "ip.src", "ip.dst", "ip.proto",
            "tcp.srcport", "tcp.dstport", "frame.time_epoch"]
# NOTE: frame.time_epoch is retained as the 7th feature to match the thesis
# (Chapter 4.6 states seven features). Its high correlation with the class
# label (0.98) is acknowledged as a data-leakage limitation in the thesis
# and discussed in Chapters 5.3, 6.5, and 7.3.

# ── Globals ───────────────────────────────────────────────────────────────────
packet_queue: queue.Queue = queue.Queue()
stop_event   = threading.Event()

# Rolling buffers
timestamps   = deque(maxlen=WINDOW)
labels_buf   = deque(maxlen=WINDOW)        # 0 = Normal, 1 = Attack
frame_lens   = deque(maxlen=WINDOW)
normal_count = [0]
attack_count = [0]
total_count  = [0]
alert_log    = deque(maxlen=8)             # last 8 alert messages

# ── Load model ────────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        sys.exit("[✗] Model not found. Run  python train_model.py  first.")
    rf     = joblib.load(MODEL_PATH)
    le_src = joblib.load(ENCODER_SRC)
    le_dst = joblib.load(ENCODER_DST)
    print("[✓] Model loaded")
    return rf, le_src, le_dst

# ── Feature extraction helpers ────────────────────────────────────────────────
def safe_encode(encoder, value):
    """Encode an IP string; unknown IPs get class -1 treated as 0."""
    try:
        classes = list(encoder.classes_)
        if str(value) in classes:
            return encoder.transform([str(value)])[0]
        return 0
    except Exception:
        return 0

def extract_features(row: dict) -> np.ndarray:
    return np.array([[
        float(row.get("frame.len",        0)),
        float(row.get("ip.src",           0)),
        float(row.get("ip.dst",           0)),
        float(row.get("ip.proto",         0)),
        float(row.get("tcp.srcport",      0)),
        float(row.get("tcp.dstport",      0)),
        float(row.get("frame.time_epoch", time.time())),  # 7th feature — matches thesis Ch 4.6
    ]])

# ── Simulate mode: replay CSVs ────────────────────────────────────────────────
def simulate_packets(le_src, le_dst):
    normal = pd.read_csv(NORMAL_CSV).fillna(0)
    attack = pd.read_csv(ATTACK_CSV).fillna(0)

    # Encode IPs
    for col, enc in [("ip.src", le_src), ("ip.dst", le_dst)]:
        for df in [normal, attack]:
            df[col] = df[col].apply(lambda v: safe_encode(enc, v))

    normal = normal.apply(pd.to_numeric, errors="coerce").fillna(0)
    attack = attack.apply(pd.to_numeric, errors="coerce").fillna(0)

    rows_n = normal[FEATURES].values
    rows_a = attack[FEATURES].values

    idx_n = idx_a = 0
    print("[*] Simulating packets from CSV (press Ctrl+C to stop) …")

    while not stop_event.is_set():
        # Weight 80 % normal / 20 % attack to simulate realistic traffic
        is_attack = random.random() < 0.20
        if is_attack:
            row = rows_a[idx_a % len(rows_a)]
            idx_a += 1
        else:
            row = rows_n[idx_n % len(rows_n)]
            idx_n += 1

        packet_queue.put(dict(zip(FEATURES, row.tolist())))
        time.sleep(SIM_SPEED)

# ── Live mode: capture real packets ──────────────────────────────────────────
def live_capture(iface, le_src, le_dst):
    try:
        from scapy.all import sniff, IP, TCP, UDP
    except ImportError:
        sys.exit("[✗] scapy not installed. Run: pip install scapy")

    print(f"[*] Capturing live packets on {iface or 'default iface'} …")

    def process_pkt(pkt):
        if stop_event.is_set():
            return
        if IP not in pkt:
            return
        row = {
            "frame.len":       len(pkt),
            "ip.src":          safe_encode(le_src, pkt[IP].src),
            "ip.dst":          safe_encode(le_dst, pkt[IP].dst),
            "ip.proto":        pkt[IP].proto,
            "tcp.srcport":     pkt[TCP].sport if TCP in pkt else (pkt[UDP].sport if UDP in pkt else 0),
            "tcp.dstport":     pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0),
            "frame.time_epoch": time.time(),
        }
        packet_queue.put(row)

    sniff(iface=iface, prn=process_pkt, store=False,
          stop_filter=lambda _: stop_event.is_set())

# ── Prediction thread ─────────────────────────────────────────────────────────
def predict_loop(rf):
    while not stop_event.is_set():
        try:
            row = packet_queue.get(timeout=1)
        except queue.Empty:
            continue

        X   = extract_features(row)
        lbl = int(rf.predict(X)[0])
        prob = rf.predict_proba(X)[0][1]      # P(attack)

        ts  = datetime.now().strftime("%H:%M:%S")
        total_count[0] += 1
        timestamps.append(total_count[0])
        labels_buf.append(lbl)
        frame_lens.append(row.get("frame.len", 0))

        if lbl == 1:
            attack_count[0] += 1
            alert_log.appendleft(
                f"[{ts}]  ⚠ ATTACK  P={prob:.2f}  len={row.get('frame.len',0):.0f}"
            )
        else:
            normal_count[0] += 1

# ── Dashboard ─────────────────────────────────────────────────────────────────
def build_dashboard():
    fig = plt.figure(figsize=(14, 8), facecolor="#0d1117")
    fig.canvas.manager.set_window_title("Live IDS Dashboard")

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.55, wspace=0.38,
                           left=0.07, right=0.97, top=0.93, bottom=0.07)

    ax_stream  = fig.add_subplot(gs[0, :])   # top:  full-width traffic stream
    ax_pie     = fig.add_subplot(gs[1, 0])   # mid-left: normal/attack pie
    ax_hist    = fig.add_subplot(gs[1, 1])   # mid-centre: frame-len histogram
    ax_rate    = fig.add_subplot(gs[1, 2])   # mid-right: rolling attack rate
    ax_alert   = fig.add_subplot(gs[2, :])   # bottom: alert log

    DARK  = "#0d1117"
    GREEN = "#3fb950"
    RED   = "#f85149"
    BLUE  = "#58a6ff"
    TEXT  = "#c9d1d9"

    for ax in [ax_stream, ax_pie, ax_hist, ax_rate, ax_alert]:
        ax.set_facecolor(DARK)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.tick_params(colors=TEXT, labelsize=7)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)

    # ── Counters strip ────────────────────────────────────────────────────────
    stats_ax = fig.add_axes([0.0, 0.96, 1.0, 0.04])
    stats_ax.set_facecolor("#161b22")
    stats_ax.axis("off")
    stats_text = stats_ax.text(0.5, 0.5, "", color=TEXT, fontsize=9,
                               ha="center", va="center", transform=stats_ax.transAxes,
                               fontfamily="monospace")

    def animate(_frame):
        # ── stats strip ───────────────────────────────────────────────────────
        t   = total_count[0]
        n   = normal_count[0]
        a   = attack_count[0]
        fpr = (a / t * 100) if t > 0 else 0
        stats_text.set_text(
            f"  TOTAL: {t:,}   |   NORMAL: {n:,}   |   ATTACK: {a:,}   |   ATTACK RATE: {fpr:.1f}%"
        )

        if not labels_buf:
            return

        xs     = list(timestamps)
        lbs    = list(labels_buf)
        fl     = list(frame_lens)
        colors = [RED if l == 1 else GREEN for l in lbs]

        # ── Traffic stream (bar) ──────────────────────────────────────────────
        ax_stream.cla()
        ax_stream.set_facecolor(DARK)
        ax_stream.bar(range(len(lbs)), fl, color=colors, width=1.0)
        ax_stream.set_title("Live Traffic Stream  (green = Normal | red = Attack)",
                            fontsize=8)
        ax_stream.set_xlabel("Packet #", fontsize=7)
        ax_stream.set_ylabel("Frame length", fontsize=7)
        ax_stream.tick_params(colors=TEXT, labelsize=6)
        for sp in ax_stream.spines.values():
            sp.set_edgecolor("#30363d")

        # ── Pie ───────────────────────────────────────────────────────────────
        ax_pie.cla()
        ax_pie.set_facecolor(DARK)
        if attack_count[0] + normal_count[0] > 0:
            ax_pie.pie(
                [normal_count[0], attack_count[0]],
                labels=["Normal", "Attack"],
                colors=[GREEN, RED],
                autopct="%1.1f%%",
                textprops={"color": TEXT, "fontsize": 7},
                startangle=90,
            )
        ax_pie.set_title("Traffic Mix", fontsize=8)

        # ── Histogram ─────────────────────────────────────────────────────────
        ax_hist.cla()
        ax_hist.set_facecolor(DARK)
        if fl:
            ax_hist.hist(fl, bins=20, color=BLUE, edgecolor=DARK)
        ax_hist.set_title("Packet Size Distribution", fontsize=8)
        ax_hist.set_xlabel("Frame length", fontsize=7)
        ax_hist.tick_params(colors=TEXT, labelsize=6)
        for sp in ax_hist.spines.values():
            sp.set_edgecolor("#30363d")

        # ── Rolling attack rate ───────────────────────────────────────────────
        ax_rate.cla()
        ax_rate.set_facecolor(DARK)
        window = 20
        if len(lbs) >= window:
            rates = [
                sum(lbs[max(0, i - window):i]) / window * 100
                for i in range(window, len(lbs) + 1)
            ]
            ax_rate.plot(rates, color=RED, linewidth=1.5)
            ax_rate.axhline(50, color="#f0e68c", linestyle="--", linewidth=0.8)
            ax_rate.set_ylim(0, 100)
        ax_rate.set_title(f"Rolling Attack Rate (last {window} pkts)", fontsize=8)
        ax_rate.set_ylabel("%", fontsize=7)
        ax_rate.tick_params(colors=TEXT, labelsize=6)
        for sp in ax_rate.spines.values():
            sp.set_edgecolor("#30363d")

        # ── Alert log ─────────────────────────────────────────────────────────
        ax_alert.cla()
        ax_alert.set_facecolor("#161b22")
        ax_alert.axis("off")
        ax_alert.set_title("Alert Log", fontsize=8, loc="left")
        lines = list(alert_log) or ["No attacks detected yet …"]
        ax_alert.text(0.01, 0.95, "\n".join(lines),
                      transform=ax_alert.transAxes,
                      color=RED if alert_log else GREEN,
                      fontsize=7.5, va="top", fontfamily="monospace")

    ani = animation.FuncAnimation(fig, animate, interval=INTERVAL_MS, cache_frame_data=False)
    plt.suptitle("Network Intrusion Detection System — Live Monitor",
                 color=TEXT, fontsize=11, y=1.0)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass

    stop_event.set()
    return ani   # keep reference alive

# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",  choices=["simulate", "live"], default="simulate")
    parser.add_argument("--iface", default=None, help="Network interface for live mode")
    args = parser.parse_args()

    rf, le_src, le_dst = load_model()

    # Start capture / simulation thread
    if args.mode == "simulate":
        t = threading.Thread(target=simulate_packets, args=(le_src, le_dst), daemon=True)
    else:
        t = threading.Thread(target=live_capture, args=(args.iface, le_src, le_dst), daemon=True)
    t.start()

    # Start prediction thread
    pred_t = threading.Thread(target=predict_loop, args=(rf,), daemon=True)
    pred_t.start()

    # Launch dashboard (blocks until window closed)
    build_dashboard()

if __name__ == "__main__":
    main()
