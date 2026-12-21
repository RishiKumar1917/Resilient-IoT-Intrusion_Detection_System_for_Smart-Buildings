# Resilient IoT Intrusion Detection System for Smart Buildings

A real-time hybrid intrusion detection system (IDS) built to protect smart-building HVAC and environmental sensors from network reconnaissance and semantic payload tampering.

We tested live ARP spoofing and MQTT reconnaissance against three physical ESP8266 nodes streaming temperature and humidity telemetry, monitored network traffic with custom **Snort 3** rules, and fed multi-sensor time-series data through a 3-tier detection engine combining a **PyTorch LSTM Autoencoder**, **Scikit-learn** classifiers, and deterministic physics/statistical rules.

## Why Encryption Alone Is Not Enough

Modern building automation uses **BACnet Secure Connect (BACnet/SC, ASHRAE 135)** with TLS 1.3 and X.509 certificates to encrypt traffic in transit. TLS protects the pipe, not the truthfulness of the payload: if a sensor is physically tampered with or a gateway is compromised, BACnet/SC faithfully encrypts and delivers fake readings.

This project provides the payload-level behavioral monitoring layer aligned with **ISA/IEC 62443-4-2**, detecting slow drift, stuck values, replays, and sudden injections directly at the building edge without relying on constant cloud connectivity.

## Detection Output and Baseline Matrix

![Attack Highlight Timeline](IDS_Codebase/demo_outputs/attack_highlight.png)

![Normalized Confusion Matrix](IDS_Codebase/demo_outputs/confusion_matrix_normalized.png)

## 3-Tier Hybrid Architecture

No single model handles both known spikes and subtle zero-day deviations cleanly, so the engine combines three layers inside a sliding window (`window_size = 30`):

```mermaid
graph TD
    A[IoT Sensor Stream] --> B[Sliding Window Feature Extraction]
    B --> C[3-Tier Detection Engine]
    subgraph C [3-Tier Hybrid Engine]
        C1[Tier 1: PyTorch LSTM Autoencoder<br>Unsupervised Anomaly Flagging]
        C2[Tier 2: ML Ensembles<br>Random Forest & Isolation Forest]
        C3[Tier 3: Deterministic Rule Engine<br>Statistical Boundary Checks]
    end
    C1 --> D[Anomaly Flag]
    C2 --> E[Pattern Classification]
    C3 --> F[Bounds Check]
    D & E & F --> G[Hybrid Decision Engine]
    G --> H[Predict Attack Type]
    H --> I[Human-in-the-Loop Override]
    I --> J[(feedbackmemory.json)]
    J -->|Continuous Adaptation| G
```

Extracted window features target distinct tampering behaviors:
- **`temp_slope`:** Captures gradual shifts (drift attacks).
- **`temp_std`:** Separates flat stuck streams (drop/freeze) from noisy fluctuations.
- **`temp_range`:** Captures peak-to-peak swings (injection attacks).
- **`temp_entropy`:** Flags high-frequency randomness (noise attacks).
- **`temp_max_jump` and `temp_spike`:** Detects sudden step deviations.

### Layer Breakdown

1. **Tier 1 — Unsupervised LSTM Autoencoder (PyTorch):** Configured with `64 -> 32` LSTM units and trained only on normal baseline data. Anomalies are flagged when reconstruction MSE crosses a dynamic `mean + 3 * std` threshold.
2. **Tier 2 — Supervised and Unsupervised ML (Scikit-learn):** `Random Forest` classifies sequence feature vectors into attack categories, while `Isolation Forest` runs in parallel for novel distributions. (A `Gradient Boosting` model is trained offline but currently bypassed in the online decision path.)
3. **Tier 3 — Deterministic Rule Engine:** Catches clear physical bounds and repeats:
   - Injection: `max_jump > 5.0 C` or `zscore_max > 5.0`
   - Replay: cosine similarity (`0.94`) against historical windows, skipping the 5 most recent windows to reduce self-match false positives
   - Drift: `abs(slope) > 0.05`
   - Drop / Freeze: `std < 0.1` and `range < 0.2` (updated from a single `std` check to cut false alarms)
   - Noise: `std > 2.0` and `entropy > 1.5`

### Human-in-the-Loop Feedback

Operators can review flagged windows in the Streamlit dashboard and override false positives. Corrected feature vectors and labels are persisted to `IDS_Codebase/feedbackmemory.json` so similar future patterns automatically use the corrected label.

## Baseline Performance Evaluation

Current evaluated baseline across the multi-sensor dataset (honest figures, including weak classes):

| Metric / Class | Baseline Result |
| :--- | :---: |
| Overall Accuracy | 78.10% |
| Normal Recall (Precision) | 90.16% (94.03%) |
| Noise Attack Recall (Precision) | 93.85% (64.21%) |
| Drift Attack Recall (Precision) | 43.80% (55.21%) |
| Drop Attack Recall (Precision) | 13.41% (100.00%) |
| Replay Attack Recall (Precision) | 3.33% (100.00%) |

The gap on slow drift and replay attacks shows the main limitation of fixed 30-step sliding windows and a short replay history buffer.

## Hardware Testbed and Network IDS (Snort 3)

### ESP8266 Nodes and MQTT Broker

Three physical microcontrollers stream JSON payloads every 5 seconds to an MQTT broker on port `1883`:
- `Device_01`: ESP8266 + DHT11 (GPIO4 / D4)
- `Device_02`: ESP8266 + DHT11 (GPIO4 / D4)
- `Device_03`: ESP8266 + DHT22 (GPIO4 / D4)

Arduino firmware lives in [`hardware/`](hardware/).

### Custom Snort 3 Rules

Snort 3 passively monitors gateway traffic on `eth0` alongside the semantic ML layer:

```bash
sudo snort -i eth0 -A alert_fast -c /etc/snort/snort.lua
```

| Rule | Snort 3 Definition | Purpose |
| :--- | :--- | :--- |
| MQTT Connection | `alert tcp any any -> any 1883 (msg:"[IoT] MQTT Connection Attempt"; sid:2000001; rev:1;)` | Logs broker connections |
| SYN Port Scan | `alert tcp any any -> any 1883 (flags:S; msg:"[IoT] MQTT SYN Packet (Possible Scan)"; sid:2000002; rev:1;)` | Flags Nmap SYN probes |
| High MQTT Traffic | `alert tcp any any -> any 1883 (msg:"[IoT] High MQTT Traffic"; detection_filter:track by_src, count 20, seconds 5; sid:2000003; rev:1;)` | Detects DoS message floods (>20 packets / 5s) |
| Recon Ping | `alert icmp any any -> any any (msg:"[IoT] Ping Detected"; sid:2000004; rev:1;)` | Flags ICMP discovery sweeps |

Tested scenarios included `ping` sweeps, `nmap -p 1883` SYN scans, MQTT publish floods (`mosquitto_pub`), and ARP-spoofing traffic injection.

## Repository Structure

```text
Resilient-IoT-Intrusion_Detection_System_for_Smart-Buildings/
├── IDS_Codebase/              # Active hybrid IDS codebase
│   ├── app.py                 # Streamlit + Plotly monitoring dashboard
│   ├── hybrid_iot_ids.py      # 3-tier PyTorch/Scikit-learn/rule decision engine
│   ├── feedback_engine.py     # Feedback memory manager
│   ├── feedbackmemory.json    # Saved operator overrides
│   ├── run_hybrid_demo.py     # End-to-end simulation pipeline
│   ├── test_hybrid_iot_ids.py # Unit tests (7/7 passing)
│   ├── detection/             # Replay and threshold submodules
│   ├── features/              # Sliding-window feature extraction
│   └── DataSet Gen/           # Synthetic attack and multi-sensor dataset builders
├── hardware/                  # ESP8266 C++ firmware (Device_01..03.ino)
├── Snort_Rules/               # Attack simulation and Snort helper scripts
├── Datasets/                  # Historical and cleaned sensor datasets
├── plots_and_diagrams/        # Architecture diagrams and evaluation plots
├── archive/                   # Earlier notebooks and prototypes
├── README.md
└── SECURITY.md
```

## Getting Started

### Prerequisites
- Python 3.11+ (tested with `torch` and `uv` in `IDS_Codebase/pyproject.toml`)

### Install and Run

```bash
git clone https://github.com/RishiKumar1917/Resilient-IoT-Intrusion_Detection_System_for_Smart-Buildings.git
cd Resilient-IoT-Intrusion_Detection_System_for_Smart-Buildings/IDS_Codebase

pip install pandas numpy scikit-learn torch streamlit plotly matplotlib paho-mqtt

# Launch the interactive dashboard at http://localhost:8501
streamlit run app.py

# Run the automated hybrid demo
python run_hybrid_demo.py

# Run unit tests
python -m unittest test_hybrid_iot_ids.py
```

## Planned Improvements

- **Constant-Time Replay Search (LSH):** Replace the limited sliding history buffer with Locality-Sensitive Hashing to catch long-horizon replays.
- **Multi-Modal Sensor Fusion:** Combine temperature with CO2, PIR motion, and HVAC power draw so single-channel spoofing fails physics cross-checks.
- **Seasonal / Diurnal Baselines:** Replace static drift thresholds with time-of-day and weather-aware adaptive baselines.
- **Edge Deployment:** Quantize the PyTorch autoencoder and export to ONNX Runtime for Raspberry Pi / Jetson gateways; move window feature extraction to C++/Rust.
- **Ensemble Voting:** Wire the already-trained Gradient Boosting classifier into the online decision chain.

## References

- *Cybersecure Intelligent Sensor Framework for Smart Buildings* (Sensors, Dec 2025)
- *Physics-Informed LLMs/Models for HVAC Anomaly Detection* (NeurIPS 2025 Workshop on UrbanAI)
- *Real-Time Adaptive Anomaly Detection in IIoT Environments* (IEEE TNSM, 2024/2026)

## Team

UPES Minor Project — **Rishi Kumar** (System Architecture), **Pranav Venkatraman** (IoT Integration), **Aman Rajpoot** (Attack Simulation & Defense), **Amalkrishnan Ajay** (Python Encoder & ML).

See [SECURITY.md](SECURITY.md) for reporting guidelines.
