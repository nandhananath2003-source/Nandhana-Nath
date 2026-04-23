# Live IDS Dashboard — VS Code Setup Guide

## What this does
Converts your Google Colab notebook into a **real-time intrusion detection dashboard** 
that runs locally in VS Code. It trains a Random Forest on your CSVs and then shows 
live classified traffic in a matplotlib window.

---

## Folder Structure
```
ids_live/
├── data/
│   ├── output.csv          ← your normal traffic CSV
│   └── attack.csv          ← your attack traffic CSV
├── model/                  ← auto-created when you train
│   ├── rf_model.pkl
│   ├── src_encoder.pkl
│   └── dst_encoder.pkl
├── train_model.py          ← Step 1: run this once
├── live_dashboard.py       ← Step 2: run this for live view
├── requirements.txt
└── .vscode/
    └── launch.json         ← VS Code run configs
```

---

## Setup Steps

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Put your data files in the `data/` folder
```
data/output.csv   ← normal traffic
data/attack.csv   ← attack traffic
```

### 3. Train the model (run once)
```bash
python train_model.py
```
This prints accuracy + saves model files to `model/`.

### 4. Launch the live dashboard

**Option A — Simulate mode** (replay your CSVs as if live, no root needed):
```bash
python live_dashboard.py --mode simulate
```

**Option B — Live capture** (real network packets, needs admin/root):
```bash
# Windows (run VS Code as Administrator):
python live_dashboard.py --mode live

# Linux/Mac:
sudo python live_dashboard.py --mode live

# Specific interface:
python live_dashboard.py --mode live --iface eth0
```

### 5. In VS Code
Open the `ids_live/` folder → press **F5** → choose a run config from the dropdown.

---

## Dashboard Panels

| Panel | Description |
|-------|-------------|
| **Traffic Stream** | Every packet as a bar — green = Normal, red = Attack |
| **Traffic Mix** | Pie chart of normal vs attack ratio |
| **Packet Size Distribution** | Histogram of frame lengths |
| **Rolling Attack Rate** | % of attacks in last 20 packets |
| **Alert Log** | Last 8 attack detections with timestamp & confidence |

---

## Tuning

| Setting | Location | Default |
|---------|----------|---------|
| Simulation speed | `live_dashboard.py → SIM_SPEED` | 0.3 sec/packet |
| Chart refresh rate | `live_dashboard.py → INTERVAL_MS` | 800 ms |
| Rolling window size | `live_dashboard.py → WINDOW` | 60 packets |
| Attack %, simulate | `live_dashboard.py → simulate_packets()` | 20 % |

---

## Troubleshooting

- **`matplotlib` window doesn't open** → Make sure `TkAgg` backend works:  
  `pip install tk` or change `matplotlib.use("TkAgg")` to `"Qt5Agg"` if Qt is installed.

- **`Model not found` error** → Run `python train_model.py` first.

- **`scapy` errors in live mode** → Run as admin/root, and make sure scapy is installed:  
  `pip install scapy`

- **Interface not found** → List interfaces with:  
  `python -c "from scapy.all import get_if_list; print(get_if_list())"`
