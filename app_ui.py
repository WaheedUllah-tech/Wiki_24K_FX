"""
Streamlit UI for Wiki_24K_FX.

Mobile-responsive dark theme trading dashboard with:
- Local Keras model chart analyzer (upload/camera)
- Signal history & logs (interactive table, Plotly charts, detail view)
- JSON/CSV Exporter for MT5 Bridge
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from loguru import logger
from PIL import Image

# =====================================================================
# Page Configuration
# =====================================================================

st.set_page_config(
    page_title="Wiki_24K_FX",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# Custom CSS - Dark Theme, Mobile Responsive
# =====================================================================

DARK_CSS = """
<style>
/* =====================================================================
   CSS Variables - Dark Theme
   ===================================================================== */
:root {
    --bg-primary: #0e1117;
    --bg-secondary: #161b22;
    --bg-tertiary: #21262d;
    --bg-card: #1c2128;
    --border-color: #30363d;
    --text-primary: #e6edf3;
    --text-secondary: #8b949e;
    --text-muted: #6e7681;
    --accent-green: #00FF7F;
    --accent-green-dim: #00cc66;
    --accent-red: #FF4444;
    --accent-amber: #FFB800;
    --accent-blue: #58A6FF;
    --accent-purple: #A371F7;
    --font-mono: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
    --shadow-md: 0 4px 6px rgba(0,0,0,0.4);
    --shadow-lg: 0 10px 25px rgba(0,0,0,0.5);
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 16px;
}

/* =====================================================================
   Global Styles
   ===================================================================== */
.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
    font-family: var(--font-sans);
}

.main .block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* =====================================================================
   Typography
   ===================================================================== */
h1, h2, h3, h4, h5, h6 {
    font-family: var(--font-sans);
    font-weight: 600;
    color: var(--text-primary);
}

code, .stCode, pre {
    font-family: var(--font-mono) !important;
    font-size: 0.85rem;
}

.signal-metric {
    font-family: var(--font-mono);
    font-size: 1.1rem;
    font-weight: 600;
}

/* =====================================================================
   Top Bar
   ===================================================================== */
.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 1rem;
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border-color);
    border-radius: var(--radius-md) var(--radius-md) 0 0;
    margin: -1rem -1rem 1rem -1rem;
    position: sticky;
    top: 0;
    z-index: 100;
}

.top-bar-title {
    font-family: var(--font-mono);
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent-green);
    letter-spacing: 0.5px;
}

.status-indicators {
    display: flex;
    gap: 1rem;
    align-items: center;
}

.status-dot {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.8rem;
    font-family: var(--font-mono);
    padding: 0.25rem 0.6rem;
    border-radius: 999px;
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
}

.status-dot.online { border-color: var(--accent-green); color: var(--accent-green); }
.status-dot.offline { border-color: var(--accent-red); color: var(--accent-red); }
.status-dot.degraded { border-color: var(--accent-amber); color: var(--accent-amber); }

.status-dot::before {
    content: '';
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
}

/* =====================================================================
   Cards & Containers
   ===================================================================== */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 1.25rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow-sm);
}

.card-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* =====================================================================
   Buttons
   ===================================================================== */
.stButton > button {
    background: var(--bg-tertiary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    font-family: var(--font-sans) !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.25rem !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    border-color: var(--accent-green) !important;
    color: var(--accent-green) !important;
    box-shadow: 0 0 15px rgba(0, 255, 127, 0.2) !important;
}

.stButton > button[kind="primary"] {
    background: var(--accent-green) !important;
    color: var(--bg-primary) !important;
    border-color: var(--accent-green) !important;
    font-weight: 600 !important;
}

.stButton > button[kind="primary"]:hover {
    background: var(--accent-green-dim) !important;
    box-shadow: 0 0 20px rgba(0, 255, 127, 0.4) !important;
}

/* =====================================================================
   Inputs
   ===================================================================== */
.stSelectbox > div > div,
.stTextInput > div > div,
.stTextArea > div > div,
.stNumberInput > div > div {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

.stSelectbox > div > div:focus-within,
.stTextInput > div > div:focus-within,
.stTextArea > div > div:focus-within {
    border-color: var(--accent-green) !important;
    box-shadow: 0 0 0 2px rgba(0, 255, 127, 0.15) !important;
}

label, .stMarkdown label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
}

/* =====================================================================
   Progress Steps
   ===================================================================== */
.progress-steps {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0;
    margin: 1rem 0;
    position: relative;
}

.progress-steps::before {
    content: '';
    position: absolute;
    top: 50%;
    left: 10%;
    right: 10%;
    height: 2px;
    background: var(--border-color);
    transform: translateY(-50%);
    z-index: 0;
}

.progress-step {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.35rem;
    position: relative;
    z-index: 1;
    flex: 1;
}

.step-circle {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--font-mono);
    font-size: 0.85rem;
    font-weight: 600;
    background: var(--bg-tertiary);
    border: 2px solid var(--border-color);
    color: var(--text-muted);
    transition: all 0.3s ease;
}

.progress-step.active .step-circle {
    background: var(--accent-green);
    border-color: var(--accent-green);
    color: var(--bg-primary);
    box-shadow: 0 0 15px rgba(0, 255, 127, 0.5);
}

.progress-step.completed .step-circle {
    background: var(--accent-green);
    border-color: var(--accent-green);
    color: var(--bg-primary);
}

.progress-step-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-align: center;
    white-space: nowrap;
}

.progress-step.active .progress-step-label,
.progress-step.completed .progress-step-label {
    color: var(--accent-green);
    font-weight: 500;
}

/* =====================================================================
   Signal Card
   ===================================================================== */
.signal-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin: 1rem 0;
}

.signal-card.buy { border-left: 4px solid var(--accent-green); }
.signal-card.sell { border-left: 4px solid var(--accent-red); }
.signal-card.wait { border-left: 4px solid var(--accent-amber); }

.signal-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border-color);
}

.signal-action {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.35rem 1rem;
    border-radius: var(--radius-md);
    font-family: var(--font-mono);
    font-weight: 600;
    font-size: 0.9rem;
}

.signal-action.buy { background: rgba(0, 255, 127, 0.15); color: var(--accent-green); }
.signal-action.sell { background: rgba(255, 68, 68, 0.15); color: var(--accent-red); }
.signal-action.wait { background: rgba(255, 184, 0, 0.15); color: var(--accent-amber); }

.signal-meta {
    display: flex;
    gap: 1.5rem;
    font-family: var(--font-mono);
    font-size: 0.8rem;
    color: var(--text-secondary);
}

.signal-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 1rem;
    margin-bottom: 1rem;
}

.signal-field {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 0.75rem;
}

.signal-field-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.25rem;
}

.signal-field-value {
    font-family: var(--font-mono);
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
}

.signal-rationale {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 1rem;
    font-size: 0.85rem;
    line-height: 1.6;
    color: var(--text-secondary);
    white-space: pre-wrap;
}

.risk-warning {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 1rem;
    background: rgba(255, 68, 68, 0.1);
    border: 1px solid rgba(255, 68, 68, 0.3);
    border-radius: var(--radius-md);
    color: var(--accent-red);
    font-size: 0.8rem;
    font-weight: 500;
    margin-top: 1rem;
}

.prob-breakdown {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 0.75rem;
    margin: 1rem 0;
}

.prob-bar {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 0.75rem;
}

.prob-bar-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.5rem;
}

.prob-bar-track {
    height: 8px;
    background: var(--border-color);
    border-radius: 4px;
    overflow: hidden;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.3s ease;
}

.prob-bar-fill.buy { background: var(--accent-green); }
.prob-bar-fill.sell { background: var(--accent-red); }
.prob-bar-fill.wait { background: var(--accent-amber); }

.prob-bar-value {
    font-family: var(--font-mono);
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 0.35rem;
    text-align: right;
}

/* =====================================================================
   Tables
   ===================================================================== */
.dataframe {
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
}

.dataframe th {
    background: var(--bg-tertiary) !important;
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
    border-bottom: 2px solid var(--border-color) !important;
}

.dataframe td {
    border-bottom: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
}

.dataframe tr:hover td {
    background: var(--bg-tertiary) !important;
}

/* =====================================================================
   Tabs
   ===================================================================== */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: var(--bg-secondary);
    border-radius: var(--radius-md);
    padding: 0.25rem;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: var(--radius-sm) !important;
    font-family: var(--font-sans) !important;
    font-weight: 500 !important;
    padding: 0.5rem 1rem !important;
}

.stTabs [aria-selected="true"] {
    background: var(--bg-tertiary) !important;
    color: var(--accent-green) !important;
    box-shadow: var(--shadow-sm) !important;
}

/* =====================================================================
   Expanders
   ===================================================================== */
.streamlit-expanderHeader {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}

.streamlit-expanderContent {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius-md) var(--radius-md) !important;
}

/* =====================================================================
   Mobile Responsive
   ===================================================================== */
@media (max-width: 768px) {
    .main .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }

    .top-bar {
        padding: 0.5rem 0.75rem;
        margin: -1rem -0.75rem 1rem -0.75rem;
    }

    .top-bar-title {
        font-size: 1rem;
    }

    .status-indicators {
        gap: 0.5rem;
    }

    .status-dot {
        font-size: 0.7rem;
        padding: 0.2rem 0.5rem;
    }

    .card {
        padding: 1rem;
    }

    .signal-grid {
        grid-template-columns: 1fr 1fr;
    }

    .progress-step-label {
        font-size: 0.6rem;
    }

    .step-circle {
        width: 28px;
        height: 28px;
        font-size: 0.75rem;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0.4rem 0.75rem !important;
        font-size: 0.85rem !important;
    }
}

@media (max-width: 480px) {
    .signal-grid {
        grid-template-columns: 1fr;
    }

    .signal-meta {
        flex-direction: column;
        gap: 0.5rem;
    }
}

/* =====================================================================
   Animations
   ===================================================================== */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

@keyframes spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

.loading-spinner {
    display: inline-block;
    width: 16px;
    height: 16px;
    border: 2px solid var(--border-color);
    border-top-color: var(--accent-green);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
}

.scan-animation {
    position: relative;
    overflow: hidden;
}

.scan-animation::after {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: linear-gradient(
        to bottom,
        transparent 40%,
        rgba(0, 255, 127, 0.1) 50%,
        transparent 60%
    );
    animation: scan 2s linear infinite;
    pointer-events: none;
}

@keyframes scan {
    0% { transform: translateY(-100%); }
    100% { transform: translateY(100%); }
}

/* =====================================================================
   JSON Viewer
   ===================================================================== */
.json-viewer {
    background: #0d1117;
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 1rem;
    font-family: var(--font-mono);
    font-size: 0.8rem;
    max-height: 500px;
    overflow: auto;
    color: #e6edf3;
}

.json-key { color: #79c0ff; }
.json-string { color: #a5d6ff; }
.json-number { color: #00FF7F; }
.json-boolean { color: #ff7b72; }
.json-null { color: #8b949e; }

/* =====================================================================
   Camera Input
   ===================================================================== */
.stCameraInput > div {
    border-radius: var(--radius-lg) !important;
    border: 2px dashed var(--border-color) !important;
}

.stCameraInput > div:hover {
    border-color: var(--accent-green) !important;
}

/* =====================================================================
   Checklist
   ===================================================================== */
.checklist {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 1rem;
    margin: 1rem 0;
}

.checklist-item {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.5rem 0;
    font-size: 0.9rem;
    color: var(--text-secondary);
}

.checklist-item input[type="checkbox"] {
    width: 18px;
    height: 18px;
    accent-color: var(--accent-green);
}

.checklist-item.valid {
    color: var(--accent-green);
}
</style>
"""

st.markdown(DARK_CSS, unsafe_allow_html=True)


# =====================================================================
# Session State Initialization
# =====================================================================

def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "model": None,
        "model_metadata": None,
        "model_load_error": None,
        "analysis_result": None,
        "analysis_error": None,
        "analysis_in_progress": False,
        "progress_step": 0,
        "scan_animation": False,
        "logs_cache": [],
        "selected_log": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# =====================================================================
# Model Loading (Cached)
# =====================================================================

@st.cache_resource
def load_model_and_metadata():
    """Load Keras model and metadata from models/ directory."""
    model_path = Path("models/wiki_apex_chart_model.keras")
    metadata_path = Path("models/model_metadata.json")

    model = None
    metadata = None
    error = None

    # Check if model file exists
    if not model_path.exists():
        error = f"Model file not found: {model_path}. Please place 'wiki_apex_chart_model.keras' in the models/ folder."
        return model, metadata, error

    # Check if metadata file exists
    if not metadata_path.exists():
        error = f"Metadata file not found: {metadata_path}. Please place 'model_metadata.json' in the models/ folder."
        return model, metadata, error

    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(model_path))
        logger.info(f"Model loaded from {model_path}")
    except Exception as e:
        error = f"Failed to load Keras model: {e}"
        logger.error(error)
        return model, metadata, error

    try:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        logger.info(f"Metadata loaded from {metadata_path}")
    except Exception as e:
        error = f"Failed to load model metadata: {e}"
        logger.error(error)
        return model, metadata, error

    return model, metadata, None


def get_model():
    """Get or load model and metadata."""
    if st.session_state.model is None or st.session_state.model_metadata is None:
        with st.spinner("Loading local Keras model..."):
            model, metadata, error = load_model_and_metadata()
            st.session_state.model = model
            st.session_state.model_metadata = metadata
            st.session_state.model_load_error = error
    return st.session_state.model, st.session_state.model_metadata, st.session_state.model_load_error


# =====================================================================
# Utility Functions
# =====================================================================

def render_top_bar():
    """Render top status bar."""
    model, metadata, error = get_model()
    model_loaded = model is not None

    model_status = "online" if model_loaded else "offline"
    model_name = metadata.get("model_name", "Wiki Apex Chart Model") if metadata else "Not Loaded"

    st.markdown(f"""
    <div class="top-bar">
        <div class="top-bar-title">Wiki_24K_FX</div>
        <div class="status-indicators">
            <span class="status-dot {model_status}">LOCAL MODEL</span>
            <span class="status-dot {model_status}">{model_name}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_progress_steps(current_step: int):
    """Render 4-step progress pipeline."""
    steps = [
        ("1", "Image\nProcessing"),
        ("2", "Preprocess\n& Resize"),
        ("3", "Model\nInference"),
        ("4", "Signal\nOutput"),
    ]

    html = '<div class="progress-steps">'
    for i, (num, label) in enumerate(steps):
        status = ""
        if i < current_step:
            status = "completed"
        elif i == current_step:
            status = "active"
        html += f"""<div
             class="progress-step {status}"><div
             class="step-circle">{num}</div><div
             class="progress-step-label">{label}</
        div></div>"""
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_signal_card(analysis: Dict[str, Any], metadata: Dict[str, Any]):
    """Render signal card with trade setup."""
    action = analysis.get("action", "No_Trade_Wait")
    confidence = analysis.get("confidence", 0.0)
    probabilities = analysis.get("probabilities", {})
    entry_price = analysis.get("entry_price", 0.0)
    stop_loss = analysis.get("stop_loss", 0.0)
    take_profit = analysis.get("take_profit", 0.0)
    risk_reward = analysis.get("risk_reward", 0.0)
    rationale = analysis.get("rationale", "No rationale provided.")
    symbol = analysis.get("symbol", "XAUUSD")
    timeframe = analysis.get("timeframe", "H4")

    # Determine classes
    if action == "Strong_Buy":
        action_label = "📈 STRONG BUY"
        action_class = "buy"
        trend_emoji = "📈"
        trend_text = "BULLISH"
    elif action == "Strong_Sell":
        action_label = "📉 STRONG SELL"
        action_class = "sell"
        trend_emoji = "📉"
        trend_text = "BEARISH"
    else:
        action_label = "⏸ NO TRADE / WAIT"
        action_class = "wait"
        trend_emoji = "↔️"
        trend_text = "NEUTRAL"

    html = f"""
    <div class="signal-card {action_class}">
        <div class="signal-header">
            <div class="signal-action {action_class}">{action_label}</div>
            <div class="signal-meta">
                <span>{symbol} | {timeframe}</span>
                <span>{trend_emoji} {trend_text}</span>
                <span>Confidence: {confidence:.1%}</span>
            </div>
        </div>

        <div class="signal-grid">
            <div class="signal-field">
                <div class="signal-field-label">Entry Price</div>
                <div class="signal-field-value">{entry_price:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Stop Loss</div>
                <div class="signal-field-value">{stop_loss:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Take Profit (1:3)</div>
                <div class="signal-field-value">{take_profit:.5f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Risk:Reward</div>
                <div class="signal-field-value">1:{risk_reward:.1f}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Confidence</div>
                <div class="signal-field-value">{confidence:.1%}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Model</div>
                <div class="signal-field-value">{metadata.get('model_name', 'Wiki Apex')}</div>
            </div>
        </div>

        <div class="signal-rationale">{rationale}</div>

        <!-- Class Probability Breakdown -->
        <div class="prob-breakdown">
    """

    # Add probability bars
    class_names = metadata.get("class_names", ["Strong_Buy", "Strong_Sell", "No_Trade_Wait"])
    for class_name in class_names:
        prob = probabilities.get(class_name, 0.0)
        prob_class = "buy" if "Buy" in class_name else ("sell" if "Sell" in class_name else "wait")
        display_name = class_name.replace("_", " ")
        html += f"""
            <div class="prob-bar">
                <div class="prob-bar-label">{display_name}</div>
                <div class="prob-bar-track">
                    <div class="prob-bar-fill {prob_class}" style="width: {prob*100:.1f}%"></div>
                </div>
                <div class="prob-bar-value">{prob:.1%}</div>
            </div>
        """

    html += f"""
        </div>

        <!-- 1:3 Risk-to-Reward Execution Checklist -->
        <div class="checklist">
            <div style="font-weight: 600; margin-bottom: 0.75rem; color: var(--text-primary);">
                ✅ 1:3 Risk-to-Reward Execution Checklist
            </div>
            <label class="checklist-item">
                <input type="checkbox" disabled>
                <span>Entry at {entry_price:.5f} confirmed</span>
            </label>
            <label class="checklist-item">
                <input type="checkbox" disabled>
                <span>Stop Loss at {stop_loss:.5f} set (risk defined)</span>
            </label>
            <label class="checklist-item">
                <input type="checkbox" disabled>
                <span>Take Profit at {take_profit:.5f} targets 1:3 R:R</span>
            </label>
            <label class="checklist-item">
                <input type="checkbox" disabled>
                <span>Position size calculated for 1-2% account risk</span>
            </label>
            <label class="checklist-item">
                <input type="checkbox" disabled>
                <span>Signal aligns with H4 trend + M15 confirmation</span>
            </label>
        </div>

        <div class="risk-warning">
            ⚠️ This is AI-generated analysis for educational purposes. Not financial advice.
            Always verify with your own analysis and risk management.
        </div>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)


def image_to_bytes(image: Image.Image, max_dim: int = 2048) -> bytes:
    """Convert PIL image to optimized PNG bytes."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if max(image.size) > max_dim:
        ratio = max_dim / max(image.size)
        new_size = (int(image.width * ratio), int(image.height * ratio))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Preprocess uploaded image for model inference.
    Resize to 224x224, convert to RGB float32 array (1, 224, 224, 3).
    Pass [0, 255] pixel values directly (preprocess_input built into model).
    """
    # Resize to model input size
    image = image.resize((224, 224), Image.Resampling.LANCZOS)

    # Convert to RGB if not already
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Convert to numpy array with float32, shape (1, 224, 224, 3)
    img_array = np.array(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    return img_array


def run_local_inference(image: Image.Image, symbol: str, timeframe: str) -> Dict[str, Any]:
    """Run inference using local Keras model."""
    model, metadata, error = get_model()

    if error:
        raise RuntimeError(error)

    if model is None:
        raise RuntimeError("Model not loaded. Check models/ folder.")

    # Preprocess image
    img_array = preprocess_image(image)

    # Run inference
    predictions = model.predict(img_array, verbose=0)
    probs = predictions[0]  # Shape: (num_classes,)

    # Get class names from metadata
    class_names = metadata.get("class_names", ["Strong_Buy", "Strong_Sell", "No_Trade_Wait"])

    # Build probability dict
    probabilities = {class_names[i]: float(probs[i]) for i in range(len(class_names))}

    # Get predicted class
    pred_idx = int(np.argmax(probs))
    action = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    # Calculate trade levels based on action (simplified - in production use your logic)
    # For demo, we'll use placeholder logic. Replace with your actual level calculation.
    current_price = 2350.0  # Placeholder - in real use, extract from chart or use ticker

    if action == "Strong_Buy":
        entry_price = current_price
        stop_loss = current_price * 0.995  # 0.5% below
        take_profit = current_price * 1.015  # 1.5% above (1:3 R:R)
        risk_reward = 3.0
        rationale = (
            f"Model predicts Strong_Buy with {confidence:.1%} confidence. "
            f"Bullish structure detected on {timeframe}. "
            f"Enter near {entry_price:.2f}, SL at {stop_loss:.2f}, TP at {take_profit:.2f}."
        )
    elif action == "Strong_Sell":
        entry_price = current_price
        stop_loss = current_price * 1.005  # 0.5% above
        take_profit = current_price * 0.985  # 1.5% below (1:3 R:R)
        risk_reward = 3.0
        rationale = (
            f"Model predicts Strong_Sell with {confidence:.1%} confidence. "
            f"Bearish structure detected on {timeframe}. "
            f"Enter near {entry_price:.2f}, SL at {stop_loss:.2f}, TP at {take_profit:.2f}."
        )
    else:
        entry_price = current_price
        stop_loss = current_price
        take_profit = current_price
        risk_reward = 0.0
        rationale = (
            f"Model predicts No_Trade_Wait with {confidence:.1%} confidence. "
            f"No clear directional bias on {timeframe}. "
            f"Wait for clearer setup or lower timeframe confirmation."
        )

    return {
        "action": action,
        "confidence": confidence,
        "probabilities": probabilities,
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "risk_reward": risk_reward,
        "rationale": rationale,
        "symbol": symbol,
        "timeframe": timeframe,
        "model_name": metadata.get("model_name", "Wiki Apex Chart Model"),
    }


def fetch_logs(limit=100, symbol=None, action=None, min_confidence=0.0):
    """Fetch analysis logs from local analysis_logs/ directory."""
    logs_dir = Path("analysis_logs")
    if not logs_dir.exists():
        return []

    log_files = sorted(logs_dir.glob("*.json"), reverse=True)
    logs = []

    for log_file in log_files[:limit]:
        try:
            with open(log_file, "r") as f:
                log = json.load(f)

            # Apply filters
            if symbol and log.get("symbol") != symbol:
                continue
            if action and log.get("action") != action:
                continue
            if log.get("confidence", 0) < min_confidence:
                continue

            logs.append(log)
        except Exception:
            continue

    return logs


# =====================================================================
# Tab 1: Live Chart Analyzer
# =====================================================================

def tab_live_analyzer():
    """Tab 1: Live Chart Analyzer with Local Model."""
    model, metadata, error = get_model()

    # Show warning if model not loaded
    if error:
        st.warning(f"⚠️ {error}")
        st.info("The UI will work once you place the model files in the models/ folder:")
        st.code("models/\n  ├── wiki_apex_chart_model.keras\n  └── model_metadata.json")
        st.markdown("---")

    # Symbol & Timeframe Selectors
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        symbol = st.selectbox(
            "Symbol",
            options=["XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "BTCUSD"],
            index=0,
            help="Trading instrument"
        )
    with col2:
        timeframe = st.selectbox(
            "Timeframe",
            options=["D1", "H4", "H1", "M30", "M15", "M5", "M1"],
            index=1,  # Default H4
        )
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        if model:
            st.success("✅ Model Ready")
        else:
            st.error("❌ Model Not Loaded")

    st.divider()

    # Image Input: Camera + Upload
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="card-title">📷 Chart Input</div>', unsafe_allow_html=True)

        # Camera input
        camera_img = st.camera_input("Take chart photo", key="camera_input")

        # File uploader
        uploaded_file = st.file_uploader(
            "Or upload chart image",
            type=["png", "jpg", "jpeg", "webp"],
            key="file_uploader"
        )

        # Preview
        input_image = None
        if camera_img:
            input_image = Image.open(camera_img)
        elif uploaded_file:
            input_image = Image.open(uploaded_file)

        if input_image:
            st.image(input_image, caption=f"{symbol} {timeframe}", use_container_width=True)

            # Image info
            st.caption(f"📐 {input_image.size[0]}×{input_image.size[1]} • {input_image.mode} • {len(image_to_bytes(input_image))/1024:.1f} KB")

    with col_right:
        st.markdown('<div class="card-title">📊 Analysis Output</div>', unsafe_allow_html=True)

        # Progress steps
        if st.session_state.analysis_in_progress:
            render_progress_steps(st.session_state.progress_step)

        # Analyze button
        analyze_disabled = st.session_state.analysis_in_progress or input_image is None or model is None
        if st.button(
            "🔍 Analyze Chart",
            type="primary",
            disabled=analyze_disabled,
            use_container_width=True,
        ):
            if input_image and model:
                run_analysis(input_image, symbol, timeframe)

        # Results
        if st.session_state.analysis_result:
            render_signal_card(st.session_state.analysis_result, metadata or {})

        if st.session_state.analysis_error:
            st.error(f"❌ Analysis failed: {st.session_state.analysis_error}")

        # Clear button
        if st.session_state.analysis_result or st.session_state.analysis_error:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.analysis_result = None
                st.session_state.analysis_error = None
                st.session_state.progress_step = 0
                st.rerun()


def run_analysis(image: Image.Image, symbol: str, timeframe: str):
    """Run chart analysis using local model."""
    st.session_state.analysis_in_progress = True
    st.session_state.analysis_error = None
    st.session_state.progress_step = 0

    try:
        # Step 1: Image processing
        st.session_state.progress_step = 0

        # Step 2: Preprocess & Resize
        st.session_state.progress_step = 1

        # Step 3: Model inference
        st.session_state.progress_step = 2

        # Run local inference
        analysis = run_local_inference(image, symbol, timeframe)

        # Step 4: Signal output
        st.session_state.progress_step = 3

        st.session_state.analysis_result = analysis
        st.session_state.analysis_in_progress = False

        # Log the analysis
        log_analysis(analysis)

        st.rerun()

    except Exception as e:
        logger.error(f"Analysis error: {e}")
        st.session_state.analysis_error = str(e)
        st.session_state.analysis_in_progress = False
        st.rerun()


def log_analysis(analysis: Dict[str, Any]):
    """Save analysis to local logs."""
    logs_dir = Path("analysis_logs")
    logs_dir.mkdir(exist_ok=True)

    log_entry = {
        "log_id": f"{datetime.utcnow().strftime('%Y-%m-%dT%H-%M-%S')}_{os.urandom(4).hex()}",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "symbol": analysis["symbol"],
        "timeframe": analysis["timeframe"],
        "model": analysis["model_name"],
        "action": analysis["action"].lower().replace("_", ""),
        "entry_price": analysis["entry_price"],
        "stop_loss": analysis["stop_loss"],
        "take_profit": analysis["take_profit"],
        "risk_reward": analysis["risk_reward"],
        "confidence": analysis["confidence"],
        "probabilities": analysis["probabilities"],
        "rationale": analysis["rationale"],
    }

    log_file = logs_dir / f"{log_entry['log_id']}.json"
    with open(log_file, "w") as f:
        json.dump(log_entry, f, indent=2)


# =====================================================================
# Tab 2: Signal History & Logs
# =====================================================================

def tab_signal_history():
    """Tab 2: Signal History & Logs."""
    st.markdown('<div class="card-title">📜 Signal History</div>', unsafe_allow_html=True)

    # Filters
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        symbol_filter = st.selectbox(
            "Symbol",
            options=["All", "XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "BTCUSD"],
            index=0,
        )
    with col2:
        action_filter = st.selectbox(
            "Action",
            options=["All", "strongbuy", "strongsell", "notradewait"],
            index=0,
        )
    with col3:
        min_conf = st.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05)
    with col4:
        limit = st.number_input("Limit", 10, 500, 100, 10)

    # Fetch logs
    logs = fetch_logs(
        limit=limit,
        symbol=symbol_filter if symbol_filter != "All" else None,
        action=action_filter if action_filter != "All" else None,
        min_confidence=min_conf,
    )

    if not logs:
        st.info("No analysis logs found. Run an analysis first.")
        return

    # Prepare dataframe
    rows = []
    for log in logs:
        rows.append({
            "Log ID": log.get("log_id", "")[:20],
            "Time": log.get("timestamp", "")[:19].replace("T", " "),
            "Symbol": log.get("symbol", ""),
            "TF": log.get("timeframe", ""),
            "Model": log.get("model", "")[:30],
            "Action": log.get("action", "").upper(),
            "Entry": f"{log.get('entry_price', 0):.5f}",
            "SL": f"{log.get('stop_loss', 0):.5f}",
            "TP": f"{log.get('take_profit', 0):.5f}",
            "R:R": f"{log.get('risk_reward', 0):.2f}",
            "Conf": f"{log.get('confidence', 0):.0%}",
        })

    df = pd.DataFrame(rows)

    # Style
    def style_action(val):
        colors = {"STRONGBUY": "#00FF7F", "STRONGSELL": "#FF4444", "NOTRADEWAIT": "#FFB800"}
        return f"color: {colors.get(val, '#8b949e')}; font-weight: 600;"

    styled = df.style.map(style_action, subset=["Action"])
    st.dataframe(styled, use_container_width=True, hide_index=True, height=400)

    # Action distribution chart
    if len(df) > 0:
        st.markdown('<div class="card-title">📊 Action Distribution</div>', unsafe_allow_html=True)
        action_counts = df["Action"].value_counts().reset_index()
        action_counts.columns = ["Action", "Count"]

        color_map = {"STRONGBUY": "#00FF7F", "STRONGSELL": "#FF4444", "NOTRADEWAIT": "#FFB800"}
        fig = px.pie(
            action_counts,
            values="Count",
            names="Action",
            color="Action",
            color_discrete_map=color_map,
            hole=0.4,
        )
        fig.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="#e6edf3",
            showlegend=True,
            margin=dict(t=0, b=0, l=0, r=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Detail view
    st.markdown('<div class="card-title">🔍 Log Detail</div>', unsafe_allow_html=True)
    log_options = [f"{r['Log ID']} | {r['Symbol']} {r['TF']} | {r['Action']} | {r['Conf']}" for _, r in df.iterrows()]
    selected_idx = st.selectbox("Select log", range(len(log_options)), format_func=lambda i: log_options[i])

    if selected_idx is not None and selected_idx < len(logs):
        log = logs[selected_idx]
        with st.expander("📄 Full JSON", expanded=False):
            st.json(log)


# =====================================================================
# Tab 3: JSON/CSV Exporter & MT5 Bridge
# =====================================================================

def tab_json_exporter():
    """Tab 3: JSON/CSV Exporter & MT5 Bridge."""
    st.markdown('<div class="card-title">📤 Export Signals for MT5 EA</div>', unsafe_allow_html=True)

    # Export filters
    col1, col2, col3 = st.columns(3)
    with col1:
        exp_symbol = st.selectbox("Symbol", ["All", "XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "BTCUSD"], key="exp_symbol")
    with col2:
        exp_action = st.selectbox("Action", ["All", "strongbuy", "strongsell", "notradewait"], key="exp_action")
    with col3:
        exp_conf = st.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05, key="exp_conf")

    col4, col5 = st.columns(2)
    with col4:
        exp_limit = st.number_input("Limit", 10, 1000, 100, 10, key="exp_limit")
    with col5:
        exp_format = st.selectbox("Format", ["JSON", "CSV"], key="exp_format")

    if st.button("📥 Generate Export", type="primary", use_container_width=True):
        logs = fetch_logs(
            limit=exp_limit,
            symbol=exp_symbol if exp_symbol != "All" else None,
            action=exp_action if exp_action != "All" else None,
            min_confidence=exp_conf,
        )

        if not logs:
            st.warning("No signals match the filters")
            return

        # Generate export
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        exports_dir = Path("exports")
        exports_dir.mkdir(exist_ok=True)

        if exp_format == "JSON":
            export_data = {
                "exported_at": datetime.utcnow().isoformat() + "Z",
                "count": len(logs),
                "filters": {
                    "symbol": exp_symbol if exp_symbol != "All" else None,
                    "action": exp_action if exp_action != "All" else None,
                    "min_confidence": exp_conf,
                    "limit": exp_limit,
                },
                "signals": []
            }
            for log in logs:
                export_data["signals"].append({
                    "log_id": log.get("log_id"),
                    "symbol": log.get("symbol"),
                    "timeframe": log.get("timeframe"),
                    "model": log.get("model"),
                    "timestamp": log.get("timestamp"),
                    "action": log.get("action"),
                    "entry_price": log.get("entry_price"),
                    "stop_loss": log.get("stop_loss"),
                    "take_profit": log.get("take_profit"),
                    "risk_reward": log.get("risk_reward"),
                    "confidence": log.get("confidence"),
                    "probabilities": log.get("probabilities"),
                    "rationale": log.get("rationale"),
                })

            json_str = json.dumps(export_data, indent=2, default=str)

            # Save to exports folder
            export_file = exports_dir / f"signals_{timestamp}.json"
            with open(export_file, "w") as f:
                f.write(json_str)

            st.download_button(
                "💾 Download JSON",
                data=json_str,
                file_name=f"signals_{timestamp}.json",
                mime="application/json",
                use_container_width=True,
            )

            # Preview
            with st.expander("📄 Preview JSON", expanded=True):
                st.code(json_str[:5000] + ("..." if len(json_str) > 5000 else ""), language="json")

        else:
            # CSV
            import csv
            output = io.StringIO()
            fieldnames = [
                "log_id", "symbol", "timeframe", "model", "timestamp",
                "action", "entry_price", "stop_loss", "take_profit",
                "risk_reward", "confidence", "rationale"
            ]
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()

            for log in logs:
                writer.writerow({
                    "log_id": log.get("log_id"),
                    "symbol": log.get("symbol"),
                    "timeframe": log.get("timeframe"),
                    "model": log.get("model"),
                    "timestamp": log.get("timestamp"),
                    "action": log.get("action"),
                    "entry_price": log.get("entry_price", 0),
                    "stop_loss": log.get("stop_loss", 0),
                    "take_profit": log.get("take_profit", 0),
                    "risk_reward": log.get("risk_reward", 0),
                    "confidence": log.get("confidence", 0),
                    "rationale": log.get("rationale", ""),
                })

            csv_str = output.getvalue()

            # Save to exports folder
            export_file = exports_dir / f"signals_{timestamp}.csv"
            with open(export_file, "w") as f:
                f.write(csv_str)

            st.download_button(
                "💾 Download CSV",
                data=csv_str,
                file_name=f"signals_{timestamp}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            with st.expander("📄 Preview CSV", expanded=True):
                st.code(csv_str[:3000] + ("..." if len(csv_str) > 3000 else ""))

        st.success(f"✅ Export ready: {len(logs)} signals saved to exports/")

    st.divider()

    # MT5 Bridge Documentation
    st.markdown('<div class="card-title">🔌 MT5 Bridge Integration</div>', unsafe_allow_html=True)

    st.markdown("""
    ### File-based Export (Local)
    - JSON: `./exports/signals_YYYYMMDD_HHMMSS.json`
    - CSV: `./exports/signals_YYYYMMDD_HHMMSS.csv`

    ### JSON Signal Schema
    ```json
    {
      "log_id": "2024-01-15T10-30-00_abc12345",
      "symbol": "XAUUSD",
      "timeframe": "H4",
      "model": "Wiki Apex Chart Model",
      "timestamp": "2024-01-15T10:30:00Z",
      "action": "strongbuy",
      "entry_price": 2350.25,
      "stop_loss": 2345.00,
      "take_profit": 2360.00,
      "risk_reward": 3.0,
      "confidence": 0.82,
      "probabilities": {
        "Strong_Buy": 0.82,
        "Strong_Sell": 0.10,
        "No_Trade_Wait": 0.08
      },
      "rationale": "Model predicts Strong_Buy with 82% confidence..."
    }
    ```

    ### MQL5 Integration Example
    ```cpp
    // Wiki_24K_FX Signal Consumer (File-based)
    #include <Json.mqh>

    struct Signal {
        string symbol;
        string timeframe;
        ENUM_ORDER_TYPE action;  // ORDER_TYPE_BUY / ORDER_TYPE_SELL
        double entry_price;
        double stop_loss;
        double take_profit;
        double risk_reward;
        double confidence;
        datetime timestamp;
    };

    void FetchSignalsFromFile() {
        string filePath = TerminalInfoString(TERMINAL_DATA_PATH) + "\\MQL5\\Files\\signals_latest.json";
        int handle = FileOpen(filePath, FILE_READ | FILE_TXT | FILE_ANSI);
        if (handle != INVALID_HANDLE) {
            string content = FileReadString(handle, FileSize(handle));
            FileClose(handle);

            CJsonParser parser;
            if (parser.Parse(content)) {
                // Parse signals array and execute trades
            }
        }
    }
    ```
    """)


# =====================================================================
# Main App
# =====================================================================

def main():
    """Main Streamlit application."""
    init_session_state()

    # Initialize model on first load
    if st.session_state.model is None:
        with st.spinner("Loading local Keras model..."):
            get_model()

    # Top bar
    render_top_bar()

    # Tabs
    tabs = st.tabs([
        "📈 Live Analyzer",
        "📜 Signal History",
        "📤 JSON/CSV Exporter & MT5",
    ])

    with tabs[0]:
        tab_live_analyzer()

    with tabs[1]:
        tab_signal_history()

    with tabs[2]:
        tab_json_exporter()

    # Footer
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: var(--text-muted); font-size: 0.8rem;">
        Wiki_24K_FX • Local Keras Chart Vision • Not financial advice
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
