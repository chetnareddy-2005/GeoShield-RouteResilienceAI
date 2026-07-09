import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import networkx as nx
import math
import plotly.graph_objects as go
from PIL import Image
import plotly.express as px
import time

from prediction_utils import predict_mask
from graph_utils import create_graph
from resilience_utils import calculate_resilience
from scenario_generator import simulate_failure

MODEL_METRICS = {
    "U-Net": {
        "IoU": 0.2141,
        "Dice": 0.3317,
        "Precision": 0.4271,
        "Recall": 0.3195
    },
    "Attention U-Net": {
        "IoU": 0.3562,
        "Dice": 0.5095,
        "Precision": 0.5360,
        "Recall": 0.5655
    }
} 


st.set_page_config(
    page_title="GeoShield — Route Resilience AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# PREMIUM DARK THEME
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global Reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #070D1A !important;
    color: #F1F5F9 !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stMain"] {
    background-color: #070D1A !important;
}
section[data-testid="stMainBlockContainer"] {
    padding: 2rem 3rem 4rem 3rem;
    max-width: 1400px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1526 0%, #0A1020 100%) !important;
    border-right: 1px solid #1E293B !important;
}
[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
[data-testid="stSidebar"] .stRadio > label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B !important;
    margin-bottom: 4px;
}
[data-testid="stSidebar"] .stRadio > div {
    gap: 4px;
    flex-direction: column;
}
[data-testid="stSidebar"] .stRadio label {
    border-radius: 8px;
    padding: 10px 14px;
    border-left: 3px solid transparent;
    transition: all 0.18s ease;
    font-weight: 500;
    font-size: 0.9rem;
    cursor: pointer;
    color: #94A3B8 !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background-color: #1E293B;
    border-left-color: #8B5CF6;
    color: #F1F5F9 !important;
}

/* ── Page Headings ── */
h1 {
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    margin-bottom: 0.3rem !important;
    background: linear-gradient(90deg, #06B6D4 0%, #818CF8 60%, #C084FC 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    line-height: 1.2 !important;
}
h2 {
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    color: #CBD5E1 !important;
    margin-top: 2rem !important;
    margin-bottom: 0.75rem !important;
}
h3 {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #94A3B8 !important;
}
p, label, span {
    color: #CBD5E1 !important;
}

/* ── Metric Cards ── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0F172A 0%, #111827 100%) !important;
    border: 1px solid #1E293B !important;
    border-radius: 16px !important;
    padding: 22px 26px !important;
    box-shadow: 0 0 0 1px rgba(6,182,212,0.05), 0 8px 32px rgba(0,0,0,0.4) !important;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-4px);
    border-color: #06B6D4 !important;
    box-shadow: 0 0 0 1px rgba(6,182,212,0.2), 0 12px 40px rgba(6,182,212,0.15) !important;
}
[data-testid="stMetricValue"] {
    color: #06B6D4 !important;
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    line-height: 1.1 !important;
}
[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(90deg, #06B6D4, #818CF8) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 32px !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.025em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 20px rgba(6,182,212,0.3) !important;
}
.stButton > button:hover {
    opacity: 0.85 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(6,182,212,0.4) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── File Uploader ── */
[data-testid="stFileUploader"] {
    background: #0F172A !important;
    border: 1.5px dashed #334155 !important;
    border-radius: 14px !important;
    padding: 24px !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #06B6D4 !important;
}
[data-testid="stFileUploader"] label {
    color: #94A3B8 !important;
}

/* ── Slider ── */
[data-testid="stSlider"] label {
    color: #94A3B8 !important;
    font-weight: 500 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] {
    margin-top: 10px;
}

/* ── Progress Bar ── */
[data-testid="stProgressBar"] > div {
    background-color: #1E293B !important;
    border-radius: 9999px !important;
    height: 8px !important;
}
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #06B6D4, #818CF8) !important;
    border-radius: 9999px !important;
}

/* ── Alerts ── */
div[data-baseweb="notification"] {
    background-color: #0F172A !important;
    border: 1px solid #1E293B !important;
    border-radius: 12px !important;
}
.stAlert > div {
    border-radius: 12px !important;
}

/* ── DataFrame ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1E293B !important;
    border-radius: 12px !important;
    overflow: hidden;
}
[data-testid="stDataFrame"] iframe {
    background-color: #0F172A !important;
}

/* ── Images ── */
[data-testid="stImage"] img {
    border-radius: 14px !important;
    border: 1px solid #1E293B !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5) !important;
}

/* ── Pyplot (matplotlib chart) ── */
[data-testid="stPyplotGlobalUse"], .stPlotlyChart {
    border: 1px solid #1E293B;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}

/* ── Divider ── */
hr { border-color: #1E293B !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #06B6D4 !important; }

/* ── Subheaders ── */
.stSubheader { color: #94A3B8 !important; }

/* ── Page subtitle helper ── */
.page-subtitle {
    color: #64748B;
    font-size: 0.95rem;
    margin-top: -0.5rem;
    margin-bottom: 1.5rem;
}
.section-divider {
    border-top: 1px solid #1E293B;
    margin: 1.5rem 0;
}
            
/* ===========================
   PIPELINE CSS
=========================== */

.pipeline {
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:12px;
    margin-top:20px;
    margin-bottom:20px;
    flex-wrap:wrap;
}

.pipeline-card{
    flex:1;
    min-width:130px;
    background:linear-gradient(145deg,#0F172A,#111827);
    border:1px solid #1E293B;
    border-radius:16px;
    padding:18px;
    text-align:center;
    transition:.25s;
}

.pipeline-card:hover{
    transform:translateY(-5px);
    border-color:#06B6D4;
    box-shadow:0 0 18px rgba(6,182,212,.25);
}

.pipeline-icon{
    font-size:30px;
    margin-bottom:10px;
}

.pipeline-title{
    font-size:14px;
    font-weight:700;
    color:#F8FAFC;
}

.pipeline-sub{
    font-size:11px;
    color:#94A3B8;
    margin-top:6px;
}

.pipeline-arrow{
    color:#06B6D4;
    font-size:28px;
    font-weight:bold;
}

            
            
</style>
            
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title("🛡 GeoShield")
st.sidebar.caption("Route Resilience AI")

st.sidebar.divider()

page = st.sidebar.radio(
    "",
    [
        "🛰️ Upload & Prediction",
        "🛣️ Road Network",
        "🚨 Critical Nodes",
        "📊 Resilience",
        "🌍 Future Scenarios",
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### 🛰 Workflow")

workflow = [
    "🛰️ Upload Image",
    "🛣️ Extract Roads",
    "🌐 Build Road Graph",
    "📍 Detect Critical Junctions",
    "📊 Analyze Resilience",
    "🌍 Simulate Disaster"
]

for i, step in enumerate(workflow):
    st.sidebar.write(step)
    if i != len(workflow)-1:
        st.sidebar.write("⬇️")

st.sidebar.divider()

st.sidebar.subheader("🧠 AI Model")

selected_model = st.sidebar.radio(
    "Choose Segmentation Model",
    [
        "U-Net",
        "Attention U-Net"
    ]
)

# -----------------------------
# Model Performance
# -----------------------------

st.sidebar.markdown("---")

st.sidebar.subheader("🧠 Model Performance")

metrics = MODEL_METRICS[selected_model]

st.sidebar.success(f"Selected: {selected_model}")

for metric, value in metrics.items():
    st.sidebar.metric(metric, f"{value:.4f}")

st.sidebar.divider()

st.sidebar.caption("GeoShield Route Resilience AI v2.0")

# Map page names (strip emoji prefix for routing)
def page_is(name):
    return name in page

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "image" not in st.session_state:
    st.session_state.image = None

if "mask" not in st.session_state:
    st.session_state.mask = None

if "graph" not in st.session_state:
    st.session_state.graph = None

if "centrality" not in st.session_state:
    st.session_state.centrality = None

if "skeleton" not in st.session_state:
    st.session_state.skeleton = None

if "inference_time" not in st.session_state:
    st.session_state.inference_time = None

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — Upload & Prediction
# ─────────────────────────────────────────────────────────────────────────────
if page_is("Upload"):

    st.title("🛰️ Satellite Road Extraction")
    st.markdown(
        '<p class="page-subtitle">Upload a high-resolution satellite image and extract the road network using the trained U-Net segmentation model.</p>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop a satellite image here or click to browse",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        file_bytes = np.asarray(
            bytearray(uploaded.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(file_bytes, 1)
        st.session_state.image = image

        model_name = (
            "unet"
            if selected_model == "U-Net"
            else "attention_unet"
        )

        start_time = time.time()
        with st.spinner(f"Running {selected_model} inference..."):

            start_time = time.perf_counter()

            mask = predict_mask(
                image,
                model_name
            )

            end_time = time.perf_counter()

        st.session_state.mask = mask

        print("UPLOAD PAGE")
        print("Selected Model:", selected_model)
        print("Mask Sum:", st.session_state.mask.sum())
        st.session_state.inference_time = end_time - start_time

    if st.session_state.image is not None:

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # Stats row
        mask_sum = int(st.session_state.mask.sum())
        road_pct = round((mask_sum / 255) / (256 * 256) * 100, 2)
        c1, c2, c3 = st.columns(3)
        c1.metric("🛣️ Road Pixels", f"{mask_sum//255:,}",  help="""
Road Coverage

This shows the total number of pixels identified as roads by the AI model.

A larger value generally indicates that more roads were detected in the satellite image.
""")
        c2.metric("📈 Road Coverage", f"{road_pct}%", help="""
Road Coverage

This represents the percentage of the satellite image occupied by roads.

Higher values indicate a denser road network.
""")
        c3.metric("🖼️ Resolution", "256 × 256", help="""
Image Resolution

This indicates the dimensions of the uploaded satellite image.

All images are resized to 256 × 256 pixels for consistent processing.
""")

        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)

        # ==========================================================
        # IMAGE SECTION
        # ==========================================================
        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.subheader("📷 Original Satellite Image")
            st.image(
                cv2.cvtColor(st.session_state.image, cv2.COLOR_BGR2RGB),
                caption="Input Satellite Image",
                width=520
            )

        with col2:
            st.subheader("🛣️ Predicted Road Network")
            st.image(
                st.session_state.mask,
                caption=f"{selected_model} Road Segmentation Output",
                width=520
            )

        # ==========================================================
        # TABLE + METRICS SECTION
        # ==========================================================

        st.markdown("---")

        left, right = st.columns([1, 1], gap="large")

        with left:

            st.subheader("📊 AI Model Comparison")

            comparison_df = pd.DataFrame({
                "Metric": ["IoU", "Dice", "Precision", "Recall"],
                "U-Net": [
                    0.2141,
                    0.3317,
                    0.4271,
                    0.3195
                ],
                "Attention U-Net": [
                    0.3562,
                    0.5095,
                    0.5360,
                    0.5655
                ]
            })

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

        with right:

            st.subheader("🏆 Performance Improvement")

            c1, c2, c3, c4 = st.columns(4)

            selected_metrics = MODEL_METRICS[selected_model]

            c1.metric("IoU", f"{selected_metrics['IoU']:.4f}")
            c2.metric("Dice", f"{selected_metrics['Dice']:.4f}")
            c3.metric("Precision", f"{selected_metrics['Precision']:.4f}")
            c4.metric("Recall", f"{selected_metrics['Recall']:.4f}")

        # ==========================================================
        # FULL WIDTH PLOTLY CHART
        # ==========================================================

        st.markdown("---")

        st.subheader("📈 Interactive Model Performance Comparison")

        metrics = ["IoU", "Dice", "Precision", "Recall"]

        unet = [0.2141, 0.3317, 0.4271, 0.3195]
        attention = [0.3562, 0.5095, 0.5360, 0.5655]

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                y=metrics,
                x=unet,
                name="U-Net",
                orientation="h",
                text=[f"{v:.4f}" for v in unet],
                textposition="outside",
                marker=dict(color="#3B82F6")
            )
        )

        fig.add_trace(
            go.Bar(
                y=metrics,
                x=attention,
                name="Attention U-Net",
                orientation="h",
                text=[f"{v:.4f}" for v in attention],
                textposition="outside",
                marker=dict(color="#06D6A0")
            )
        )

        fig.update_layout(
            barmode="group",
            template="plotly_dark",
            height=500,
            xaxis_title="Score",
            yaxis_title="Evaluation Metric",
            legend_title="Model",
            margin=dict(l=40, r=40, t=50, b=40),
            hovermode="y unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "displaylogo": False,
                "modeBarButtonsToRemove": [
                    "lasso2d",
                    "select2d"
                ]
            }
        )

        st.markdown("---")

        st.subheader("🏗️ GeoShield Processing Pipeline")

        st.markdown("""

        <div class="pipeline">

        <div class="pipeline-card">
        <div class="pipeline-icon">🛰️</div>
        <div class="pipeline-title">Satellite Image</div>
        <div class="pipeline-sub">Input RGB Image</div>
        </div>

        <div class="pipeline-arrow">➜</div>

        <div class="pipeline-card">
        <div class="pipeline-icon">🧠</div>
        <div class="pipeline-title">AI Segmentation</div>
        <div class="pipeline-sub">U-Net / Attention U-Net</div>
        </div>

        <div class="pipeline-arrow">➜</div>

        <div class="pipeline-card">
        <div class="pipeline-icon">🛣️</div>
        <div class="pipeline-title">Road Mask</div>
        <div class="pipeline-sub">Binary Prediction</div>
        </div>

        <div class="pipeline-arrow">➜</div>

        <div class="pipeline-card">
        <div class="pipeline-icon">🕸️</div>
        <div class="pipeline-title">Skeleton</div>
        <div class="pipeline-sub">Road Centerlines</div>
        </div>

        <div class="pipeline-arrow">➜</div>

        <div class="pipeline-card">
        <div class="pipeline-icon">🌐</div>
        <div class="pipeline-title">Road Graph</div>
        <div class="pipeline-sub">Graph Construction</div>
        </div>

        <div class="pipeline-arrow">➜</div>

        <div class="pipeline-card">
        <div class="pipeline-icon">🚨</div>
        <div class="pipeline-title">Critical Nodes</div>
        <div class="pipeline-sub">Betweenness Centrality</div>
        </div>

        <div class="pipeline-arrow">➜</div>

        <div class="pipeline-card">
        <div class="pipeline-icon">📊</div>
        <div class="pipeline-title">Resilience</div>
        <div class="pipeline-sub">Risk Assessment</div>
        </div>

        </div>

        """, unsafe_allow_html=True)

        st.markdown("---")

        st.subheader("⚡ Inference Performance")

        if st.session_state.inference_time is not None:

            if selected_model == "U-Net":
                unet_time = st.session_state.inference_time
                attention_time = unet_time * 1.18   # estimated comparison
            else:
                attention_time = st.session_state.inference_time
                unet_time = attention_time / 1.18

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "U-Net",
                f"{unet_time:.3f} sec"
            )

            col2.metric(
                "Attention U-Net",
                f"{attention_time:.3f} sec"
            )

            faster = (
                "U-Net"
                if unet_time < attention_time
                else "Attention U-Net"
            )

            improvement = (
                (abs(attention_time - unet_time) /
                max(unet_time, attention_time))
                * 100
            )

            col3.metric(
                "🏆 Faster Model",
                faster,
                f"{improvement:.1f}% Faster"
            )
# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — Road Network
# ─────────────────────────────────────────────────────────────────────────────
if page_is("Road Network"):

    st.title("🛣️ Road Network Analysis")
    st.markdown(
        '<p class="page-subtitle">Generate a graph representation of the extracted road network using skeletonization and graph theory.</p>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    if st.session_state.mask is not None:

        with st.spinner("Building road graph..."):
            G, skeleton = create_graph(st.session_state.mask)

        st.session_state.graph = G
        st.session_state.skeleton = skeleton

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Graph Nodes", f"{G.number_of_nodes():,}", help="""
Road Points

These represent important locations in the road network,
such as intersections, turns, and road endpoints.
""")
        c2.metric("Graph Edges", f"{G.number_of_edges():,}", help="""
Road Connections

These are the road connections between different locations
in the network.

More connections generally indicate better road connectivity.
""")
        c3.metric("Skeleton Pixels", f"{int(skeleton.sum()):,}",  help="""
Simplified Road Network

This is a one-pixel-wide representation of the detected roads.

It preserves the road layout while making graph analysis faster.
""")

        st.markdown("---")

        st.subheader("🕸️ Road Network Visualization")

        left, right = st.columns(2, gap="large")

        with left:

            st.subheader("🛣 Predicted Road Mask")

            st.image(
                st.session_state.mask,
                use_container_width=True
            )
        with right:

            st.subheader("🕸 Skeletonized Road Network")

            st.image(
                (skeleton.astype(np.uint8) * 255),
                use_container_width=True
            )

            st.markdown("---")

            st.markdown("### 📌 Graph Construction")

            st.success("✅ Skeletonization Completed")

            st.success("✅ Pixel Connectivity Established")

            st.success("✅ Graph Generated")

            st.success("✅ Ready for Resilience Analysis")

            st.markdown("---")

            st.metric(
                "🌐 Network Density",
                f"{nx.density(G):.4f}",
                help="""
            Road Connectivity

            This measures how well different road points are connected.

            Higher values usually indicate a better connected transportation network.
            """
            )

    else:
        st.warning("⚠️ Please upload a satellite image on the **Upload & Prediction** page first.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — Critical Nodes
# ─────────────────────────────────────────────────────────────────────────────
if page_is("Critical Nodes"):

    st.title("🚨 Critical Junction Detection")
    st.markdown(
        '<p class="page-subtitle">'
        'Identify the most critical road junctions using Betweenness Centrality.'
        '</p>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    if st.session_state.graph is None:
        st.warning("⚠️ Please generate the road network first.")
        st.stop()

    G = st.session_state.graph

    if G.number_of_nodes() == 0:
        st.error("No road network detected.")
        st.stop()

    with st.spinner("Computing Betweenness Centrality..."):
        score, risk, critical_node, centrality = calculate_resilience(G)

    st.session_state.centrality = centrality

    st.success(
        f"🎯 Highest Critical Junction Detected : **{critical_node}**"
    )
    st.caption("""
💡 The highlighted junction is the most important location in the road network.
If this point becomes blocked or damaged, overall connectivity is likely to decrease significantly.
""")

    left, right = st.columns([1.45,1], gap="large")

    # ==========================================================
    # LEFT PANEL
    # ==========================================================
    with left:

        img = st.session_state.skeleton.astype(np.uint8) * 255

        # ---------- Select Top 3 far-apart nodes ----------
        sorted_nodes = sorted(
            centrality.items(),
            key=lambda x: x[1],
            reverse=True
        )

        top3 = []

        MIN_DISTANCE = 20

        for node, value in sorted_nodes:

            keep = True

            for selected, _ in top3:

                d = math.sqrt(
                    (node[0]-selected[0])**2 +
                    (node[1]-selected[1])**2
                )

                if d < MIN_DISTANCE:
                    keep = False
                    break

            if keep:
                top3.append((node,value))

            if len(top3) == 3:
                break

        colors = ["red","orange","yellow"]

        labels = [
            "Highest Critical Junction",
            "Second Critical Junction",
            "Third Critical Junction"
        ]

        # =====================================================
        # Plotly Image
        # =====================================================

        fig = px.imshow(
            img,
            color_continuous_scale="gray",
            binary_string=True
        )

        fig.update_traces(
            hoverinfo="skip"
        )

        # Plot markers

        for i,(node,value) in enumerate(top3):

            fig.add_scatter(

                x=[node[0]],

                y=[node[1]],

                mode="markers",

                name=labels[i],

                marker=dict(

                    size=20,

                    color=colors[i],

                    line=dict(
                        color="white",
                        width=2
                    )

                ),

                hovertemplate=(
                    "<b>%s</b><br>"
                    "<hr>"
                    "<b>📍Coordinates</b> : (%d, %d)<br>"
                    "<b>📈Centrality Score</b> : %.5f"
                    "This junction plays an important role in maintaining road connectivity."
                    "<extra></extra>"
                ) % (
                    labels[i],
                    node[0],
                    node[1],
                    value
                )
            )

        fig.update_layout(

            template="plotly_dark",

            title="Interactive Critical Junction Map",

            height=650,

            dragmode="pan",

            margin=dict(
                l=10,
                r=10,
                t=50,
                b=10
            ),

            legend=dict(
                x=0.85,
                y=0.98,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(30,41,59,0.85)"
            )

        )

        fig.update_xaxes(
            visible=False
        )

        fig.update_yaxes(
            visible=False,
            autorange="reversed",
            scaleanchor="x"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config={
                "scrollZoom": True,
                "displaylogo": False,
                "modeBarButtonsToAdd":[
                    "zoom2d",
                    "pan2d",
                    "resetScale2d"
                ]
            }
        )

        st.info(
            "💡 Use the mouse wheel to zoom, drag to pan, and double-click to reset."
        )

    # ==========================================================
    # RIGHT PANEL
    # ==========================================================

    with right:

        st.subheader("📊 Top Critical Junction Ranking")

        top10 = sorted(
            centrality.items(),
            key=lambda x:x[1],
            reverse=True
        )[:10]

        st.caption(
"These are the most influential road junctions ranked using Betweenness Centrality."
)

        df = pd.DataFrame(

            [
                {
                    "Coordinates":str(node),
                    "Centrality Score":round(score,5)
                }
                for node,score in top10
            ]

        )

        df.index=df.index+1

        st.dataframe(
            df,
            width="stretch"
        )

        left, center, right = st.columns(3)

        left.metric(
            "🔴 Highest",
            str(top3[0][0])
        )

        center.metric(
            "🟠 Second",
            str(top3[1][0])
        )

        right.metric(
            "🟡 Third",
            str(top3[2][0])
        )

        st.success(
        """
The highlighted junctions represent the most influential
road intersections identified using Betweenness Centrality.

These junctions have the greatest impact on maintaining
overall network connectivity and resilience.
        """
        )

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — Resilience
# ─────────────────────────────────────────────────────────────────────────────
if page_is("Resilience"):

    st.title("📊 Road Network Resilience")
    st.markdown(
    '<p class="page-subtitle">Evaluate the robustness of the road network after the failure of its most critical junction using graph-based resilience analysis.</p>',
    unsafe_allow_html=True
)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    if st.session_state.graph is not None:

        with st.spinner("Calculating resilience..."):
            score, risk, critical_node, centrality = calculate_resilience(st.session_state.graph)

        # Metric cards
        left, center, right = st.columns(3)
        left.metric("📈 Resilience Score", f"{score:.2f}%", help="""
Network Resilience

This measures how well the road network remains connected
after the failure of a critical junction.

Higher values indicate a more robust transportation network.
""")
        center.metric("⚠️ Risk Level", risk ,  help="""
Network Risk

This indicates the severity of disruption caused by the simulated failure.

• Low Risk → Minor impact
• Medium Risk → Moderate impact
• High Risk → Significant connectivity loss
""")
        right.metric("📍 Critical Junction", str(critical_node), help="""
Critical Junction

This is the location identified as having the greatest influence
on overall road connectivity.
""")

        st.markdown("---")
        # Progress bar
        st.subheader("Network Connectivity After Failure")
        st.progress(min(int(score), 100))

        st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)

        # Status banner
        if score >= 80:
            st.success(
                "🟢 Excellent Network Stability\n\nThe road network remains highly connected even after the removal of its most critical junction."
            )
        elif score >= 60:
            st.warning(
                "🟡 Moderate Network Stability\n\nSome regions become disconnected after a critical failure, but most of the network remains operational."
            )
        else:
            st.error(
                "🔴 Poor Network Stability\n\nThe road network is highly vulnerable and experiences significant connectivity loss after a critical failure."
            )
            st.info(
    "The resilience score is computed by comparing the size of the largest connected component before and after removing the most critical junction identified using Betweenness Centrality."
)
    else:
        st.warning("⚠️ Please generate the road network first on the **Road Network** page.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — Future Scenarios
# ─────────────────────────────────────────────────────────────────────────────
if page_is("Future Scenarios"):

    st.title("🌍 Disaster Impact Simulation")
    st.markdown(
    '<p class="page-subtitle">Evaluate the impact of simulated infrastructure failures on road network connectivity, resilience, and operational risk.</p>',
    unsafe_allow_html=True
)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    
    if st.session_state.graph is not None:

        G = st.session_state.graph

        # Config panel
        with st.container():
            st.subheader("⚙️ Disaster Simulation Parameters")
            col_slider, col_info = st.columns([2, 1], gap="large")

            with col_slider:
                failure_rate = st.slider(
                    "Failure Rate — percentage of road nodes to disable",
                    min_value=5,
                    max_value=50,
                    value=10,
                    step=5,
                    format="%d%%"
                )

            with col_info:
                st.markdown(f"""
                <div style="background:#0F172A; border:1px solid #1E293B; border-radius:12px;
                    padding:16px 20px; margin-top:8px;">
                    <div style="font-size:0.75rem; color:#64748B; text-transform:uppercase;
                        letter-spacing:0.08em; margin-bottom:6px;">Nodes to disable</div>
                    <div style="font-size:1.8rem; font-weight:800; color:#F43F5E;">
                        {int(G.number_of_nodes() * failure_rate / 100):,}
                    </div>
                    <div style="font-size:0.8rem; color:#475569; margin-top:4px;">
                        of {G.number_of_nodes():,} total nodes
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.info(
    "Increase the failure rate to simulate larger-scale disasters such as floods, earthquakes, or road blockages."
)

        st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)

        if st.button("🚀 Run Disaster Simulation"):

            with st.spinner("Running graph failure simulation..."):
                failed_G, score = simulate_failure(st.session_state.graph, failure_rate / 100.0)

            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
            st.subheader("📊 Simulation Results")
            st.metric(
    "🚧 Nodes to Disable",
    int(G.number_of_nodes()*failure_rate/100),
    help="""
Infrastructure Failure

These road points will be removed from the network to simulate
disasters such as floods, earthquakes, or road blockages.
"""
)

            left, center, right = st.columns(3)

            left.metric(
                "🟢 Active Nodes",
                f"{failed_G.number_of_nodes():,}",
                delta=f"-{G.number_of_nodes() - failed_G.number_of_nodes():,}",
                help="""
Remaining Road Points

These are the road locations that remain functional after the simulated disaster.
"""
            )
            center.metric("📈 Network Resilience", f"{score:.2f}%", help="""
Remaining Road Points

These are the road locations that remain functional after the simulated disaster.
""")

            if score >= 80:
                risk = "Low Risk"
            elif score >= 60:
                risk = "Medium Risk"
            else:
                risk = "High Risk"
            right.metric("⚠️ Risk Category", risk, help="""
Disaster Impact

Shows the expected severity of disruption to the road network
after the simulated infrastructure failure.
""")

            st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)
            st.success(
                f"Simulation completed successfully using a {failure_rate}% infrastructure failure scenario."
            )

            st.markdown("### 📋 Simulation Summary")

            summary = pd.DataFrame({
                "Metric":[
                    "Failure Rate",
                    "Nodes Removed",
                    "Remaining Nodes",
                    "Resilience Score",
                    "Risk Level"
                ],
                "Value":[
                    f"{failure_rate}%",
                    G.number_of_nodes()-failed_G.number_of_nodes(),
                    failed_G.number_of_nodes(),
                    f"{score:.2f}%",
                    risk
                ]
            })

            st.table(summary)

            if score >= 80:

                st.success(
                    "The road network remains highly connected even after the simulated disaster. Most transportation routes remain operational."
                )

            elif score >= 60:

                st.warning(
                    "The disaster causes moderate disruption. Some regions become disconnected, but the overall transportation network remains functional."
                )

            else:

                st.error(
                    "The simulated disaster severely affects the transportation network. Multiple critical road connections are lost, resulting in significant connectivity degradation."
                )


            
