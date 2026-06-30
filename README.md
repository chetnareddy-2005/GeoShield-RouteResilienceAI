<div align="center">

# 🛡️ GeoShield

### AI-Powered Road Network Resilience Analysis using Satellite Imagery, Deep Learning, and Graph Analytics

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=for-the-badge)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph%20Analytics-green?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-blueviolet?style=for-the-badge)

</div>

---


# 🚨 Problem Statement

During natural disasters such as floods, earthquakes, or landslides, road infrastructure is often disrupted, making rescue operations and emergency response significantly more challenging. Identifying vulnerable road segments and critical junctions in advance is essential for improving transportation resilience and disaster preparedness.

Traditional manual analysis of road networks is time-consuming and difficult to scale for large geographic regions. GeoShield addresses this challenge by combining deep learning and graph analytics to automatically extract road networks from satellite imagery, identify the most critical junctions, evaluate network resilience, and simulate disaster scenarios through an interactive dashboard.



# 📖 Overview

GeoShield is an AI-powered geospatial analysis system that evaluates road network resilience using satellite imagery, deep learning, and graph analytics.

The application automatically extracts roads using a U-Net segmentation model, constructs a graph representation of the road network, identifies critical junctions, measures resilience, and simulates disaster scenarios through an interactive Streamlit dashboard.

---

# 🎥 Demo Video

Watch the complete project demonstration here:

**https://github.com/chetnareddy-2005/GeoShield-RouteResilienceAI/releases/tag/v1.0**

---

# ✨ Key Features

- 🛰️ AI-based Road Segmentation using U-Net
- 🛣️ Automatic Road Skeleton Generation
- 🌐 Road Graph Construction using NetworkX
- 📍 Critical Junction Detection using Betweenness Centrality
- 📊 Road Network Resilience Analysis
- 🌍 Disaster Impact Simulation
- 🔍 Interactive Zoomable Visualization
- 📈 Modern Streamlit Dashboard
- ⚡ Graph-based Infrastructure Analysis

---

# 🏗️ System Workflow

```text
Satellite Image
       │
       ▼
Road Segmentation (U-Net)
       │
       ▼
Skeletonization
       │
       ▼
Road Graph Construction
       │
       ▼
Critical Junction Detection
       │
       ▼
Resilience Analysis
       │
       ▼
Disaster Simulation
```

---

# 📂 Project Structure

```text
GeoShield/
│
├── app/                  # Streamlit dashboard
├── assets/               # Images and project assets
├── models/               # Trained U-Net model
├── src/                  # Core modules
├── tests/                # Test files
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🛠️ Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning |
| Streamlit | Interactive Dashboard |
| OpenCV | Image Processing |
| NetworkX | Graph Analysis |
| Plotly | Interactive Visualization |
| NumPy | Numerical Computing |
| Pandas | Data Processing |
| Matplotlib | Visualization |
| Scikit-Image | Skeletonization |

---

# 🚀 Installation

## Clone the repository

```bash
git clone https://github.com/chetnareddy-2005/GeoShield-RouteResilienceAI.git
```

## Navigate to the project

```bash
cd GeoShield-RouteResilienceAI
```

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run the dashboard

```bash
streamlit run app/dashboard.py
```

---

# 📊 Dashboard Modules

### 🛰️ Upload & Prediction

- Upload satellite imagery
- Generate AI-based road segmentation
- Display predicted road masks

### 🛣️ Road Network

- Skeletonize extracted roads
- Build graph representation
- Visualize road connectivity

### 📍 Critical Junction Detection

- Detect high-impact road junctions
- Rank junctions using Betweenness Centrality
- Interactive zoom, pan, and hover information

### 📊 Resilience Analysis

- Calculate network resilience score
- Evaluate infrastructure robustness
- Display resilience metrics

### 🌍 Future Disaster Simulation

- Simulate road failures
- Analyze network degradation
- Visualize disaster impact

---

# 📂 Dataset

This project was developed using the **DeepGlobe Road Extraction Dataset**.

The dataset is not included in this repository because of GitHub storage limitations.

---

# 📈 Output

GeoShield provides:

- AI-generated road segmentation
- Road skeleton extraction
- Graph-based road network
- Critical junction identification
- Network resilience assessment
- Disaster impact simulation
- Interactive dashboard visualization

---

# 🔮 Future Enhancements

- Multi-class road segmentation
- Real-time satellite imagery support
- GIS integration
- Cloud deployment
- Multi-city resilience comparison
- Explainable AI for infrastructure analysis
- Route optimization under disaster conditions

---

# 👨‍💻 Author

**C Y Chetna Reddy**

B.Tech – Computer Science & Engineering

GitHub: **https://github.com/chetnareddy-2005**

---

# 📜 License

This project is intended for educational and research purposes.

© 2026 C Y Chetna Reddy
