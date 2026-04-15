# PLC Fake Detection via Electrical Fingerprint + Dual‑Modal Attention Fusion (DMAF)

This repository provides **partial datasets** and **preprocessing code** for the paper:  
*"Detecting Counterfeit Programmable Logic Controllers via Electrical Fingerprint"* (IEEE TII, 2026).

The core method **DMAF** (Dual‑Modal Attention Fusion) combines:

- Transition phase → Gramian Angular Field (GAF) → SpectFormer
- Stable phase → Time‑domain histogram + Frequency‑domain wavelet packet energy → Transformer + Cross‑Attention

## 📁 Repository Structure

plc_fake_detection_ef_dmaf/  
├── preprocess/  
│ └── segmentation.py # Algorithm 1: transition/stable phase segmentation  
├── features/  
│ ├── gaf.py # GAF for transition phase  
│ ├── histogram.py # Probability histogram for stable phase  
│ └── wavelet_packet.py # Wavelet packet energy for stable phase  
├── mian.py
├── requirements.txt  
└── README.md