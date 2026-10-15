<div align="center">

# 🛡️ GeoShield

### AI-Powered Road Network Resilience Analysis from Satellite Imagery

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=for-the-badge)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph%20Analysis-green?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-blueviolet?style=for-the-badge)

</div>

---

## Overview

GeoShield combines deep-learning road segmentation and graph analysis to explore road-network connectivity and disruption scenarios. It provides a Streamlit dashboard for uploading satellite imagery, viewing predicted road masks, and inspecting network-analysis outputs.

Two segmentation architectures are implemented: **U-Net** and **Attention U-Net**. Both are implemented in PyTorch.

## Problem

Floods, earthquakes, and landslides can disrupt roads and complicate emergency response. GeoShield explores how satellite imagery and graph analysis can help identify network structure and examine the effects of simulated road failures.

## Key Features

- Road segmentation with U-Net and Attention U-Net
- Road-mask skeletonization
- Road graph construction with NetworkX
- Junction ranking using betweenness centrality
- Graph connectivity and resilience analysis
- Simulated road-failure scenarios
- Interactive Streamlit dashboard visualizations

## System Workflow

```text
Satellite Image
       │
       ▼
Road Segmentation
(U-Net or Attention U-Net)
       │
       ▼
Road-Mask Thresholding
       │
       ▼
Skeletonization
       │
       ▼
Road Graph Construction
       │
       ▼
Centrality and Connectivity Analysis
       │
       ▼
Failure Scenario Simulation
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application and evaluation code |
| PyTorch | Segmentation models and inference |
| Streamlit | Interactive dashboard |
| OpenCV | Image loading and processing |
| NetworkX | Road graph analysis |
| NumPy | Numerical operations |
| scikit-image | Image processing and skeletonization |
| Matplotlib | Plots and visualizations |

## Project Structure

```text
GeoShield/
├── app/          # Streamlit dashboard and application utilities
├── models/       # U-Net and Attention U-Net implementations/checkpoints
├── src/          # Training, prediction, evaluation, and graph logic
├── tests/        # Application tests
├── evaluation/   # Evaluation scripts, tests, and reports
├── data/         # Dataset files (not included)
├── requirements.txt
└── README.md
```

## Installation and Run

Clone the repository and install its dependencies:

```bash
git clone https://github.com/chetnareddy-2005/GeoShield-RouteResilienceAI.git
cd GeoShield-RouteResilienceAI
python -m venv .venv
```

Activate the environment, then install the requirements and start the dashboard.

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/dashboard.py
```

**macOS / Linux**

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

The dataset and trained checkpoints are not bundled with the repository. Add the required files in the locations expected by the application before running model prediction. The project uses the DeepGlobe Road Extraction Dataset.

## Evaluation Results

### Segmentation Metrics

These results are **in-sample training diagnostics**, not independent test-set performance. Each model was evaluated on the same **100 paired training images**, selected with seed 42. A predicted pixel was classified as road when its probability was **strictly greater than 0.2**. All 100 images were evaluated for each model, with no failed samples.

Micro metrics aggregate pixel counts across the images. Macro metrics average the per-image scores. For these binary masks, F1-score equals Dice.

| Model | Micro IoU | Micro Dice / F1 | Micro Precision | Micro Recall | Macro IoU | Macro Dice / F1 | Macro Precision | Macro Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 0.180030 | 0.305128 | 0.421632 | 0.239070 | 0.201255 | 0.317008 | 0.434065 | 0.301348 |
| Attention U-Net | 0.341706 | 0.509360 | 0.570136 | 0.460293 | 0.340154 | 0.493429 | 0.549702 | 0.513287 |

### Road Graph Diagnostics

These are means over **10 predicted graphs per model**. In this evaluation, graph nodes represent skeleton pixels; they do not necessarily correspond to geographic road junctions or road segments. Connectivity-retention values are graph-removal diagnostics, not real-world disaster forecasts.

| Model | Mean Nodes | Mean Edges | Mean Components | Largest-Component Fraction | Mean Maximum Betweenness | Connectivity Retained After Critical-Node Removal | Connectivity Retained After Random 10% Node Removal |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 645.0 | 542.3 | 115.7 | 0.1168 | 0.010108 | 84.79% | 63.28% |
| Attention U-Net | 611.4 | 588.0 | 39.7 | 0.2899 | 0.058747 | 68.47% | 35.78% |

### CPU Inference Latency

| Model | Mean Forward-Pass Time |
|---|---:|
| U-Net | 0.4750 seconds/image |
| Attention U-Net | 0.5485 seconds/image |

Latency measures the **CPU model forward pass only**. It excludes image decoding, preprocessing, graph construction, and checkpoint loading. It is not an end-to-end dashboard response-time benchmark.

## Data Limitation

The available validation and test splits contain satellite images but **do not have corresponding ground-truth masks**. Independent validation and test segmentation metrics are therefore unavailable. The metrics above use training images and should not be presented as held-out generalization performance. Independent evaluation requires correctly paired ground-truth masks for a validation or test split.

## Tests and Reproducibility

The evaluation-specific synthetic test suite passed: **10 tests passed**. The evaluation code compiled successfully, and a one-image smoke evaluation completed for both models. The saved CSV and JSON metric reports were cross-checked for consistency.

Run the evaluation tests from the repository root:

```bash
python -m pytest -q evaluation/tests
```

Reproduce the training-set diagnostic with the required data and checkpoints:

```bash
python evaluation/evaluate.py --split train --limit 100 --graph-limit 10 --seed 42 --threshold 0.2
```

Repository-wide pytest collection currently encounters a naming collision between `src/test_graph.py` and `tests/test_graph.py`. The passing test count above refers specifically to `evaluation/tests`.

## Dashboard Modules

### Upload and Prediction

- Upload satellite imagery
- Generate a road-segmentation prediction
- View the predicted road mask

### Road Network

- Skeletonize the predicted road mask
- Build a graph representation
- Explore road connectivity

### Critical Junction Analysis

- Rank graph nodes using betweenness centrality
- Inspect important nodes in the visualization

### Resilience and Failure Scenarios

- Review graph connectivity measures
- Simulate node or road-network disruptions
- Explore resulting graph changes

## Future Enhancements

- Multi-class road segmentation
- GIS integration
- Multi-city network comparisons
- Explainable analysis of model predictions
- Route analysis under simulated disruptions

## Author

**C Y Chetna Reddy**  
B.Tech — Computer Science & Engineering  
[GitHub](https://github.com/chetnareddy-2005)

## License

This project is intended for educational and research purposes.

© 2026 C Y Chetna Reddy
