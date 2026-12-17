"""
Streamlit UI for Wiki_24K_FX.

Mobile-responsive dark theme trading dashboard with:
- Local Keras model chart analyzer (upload/camera)
- Offline OCR price extraction from chart screenshots (rapidocr-onnxruntime)
- Signal history & logs (interactive table, Plotly charts, detail view)
- JSON/CSV Exporter for MT5 Bridge
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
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
    initial_sidebar_state="expanded",
)

# =====================================================================
# Custom CSS - Dark Theme, Mobile Responsive, Glassmorphic
# =====================================================================

DARK_CSS = """
<style>
/* =====================================================================
   CSS Variables - Dark Theme
   ===================================================================== */
:root {
    --bg-primary: #0a0d12;
    --bg-secondary: #11161d;
    --bg-tertiary: #1a2028;
    --bg-card: #161b22;
    --border-color: #2a3038;
    --border-glow: #00ff7f33;
    --text-primary: #e6edf3;
    --text-secondary: #8b949e;
    --text-muted: #6e7681;
    --accent-green: #00FF7F;
    --accent-green-dim: #00cc66;
    --accent-green-glow: #00ff7f44;
    --accent-red: #FF4444;
    --accent-red-glow: #ff444444;
    --accent-amber: #FFB800;
    --accent-amber-glow: #ffb80044;
    --accent-blue: #58A6FF;
    --accent-purple: #A371F7;
    --font-mono: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
    --shadow-md: 0 4px 12px rgba(0,0,0,0.4);
    --shadow-lg: 0 10px 30px rgba(0,0,0,0.5);
    --shadow-glow: 0 0 20px rgba(0, 255, 127, 0.15);
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 16px;
    --transition-fast: 0.15s ease;
    --transition-normal: 0.25s ease;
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
   Sidebar Styling
   ===================================================================== */
section[data-testid="stSidebar"] {
    background: var(--bg-secondary);
    border-right: 1px solid var(--border-color);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

.sidebar-brand {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
    padding: 1rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--border-color);
}

.sidebar-brand-title {
    font-family: var(--font-mono);
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--accent-green);
    letter-spacing: 0.5px;
}

.sidebar-brand-subtitle {
    font-size: 0.7rem;
    color: var(--accent-green);
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 500;
}

.sidebar-rr-status {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.4rem 0.8rem;
    background: var(--accent-green-glow);
    border: 1px solid var(--border-glow);
    border-radius: 999px;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--accent-green);
}

.sidebar-nav-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
    margin: 1rem 0 0.5rem 0.5rem;
}

/* =====================================================================
   Top Bar - Clean, No Badges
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

.top-bar-status {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--text-secondary);
}

/* =====================================================================
   Cards & Containers - Glassmorphic
   ===================================================================== */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 1.25rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow-sm);
    transition: border-color var(--transition-normal), box-shadow var(--transition-normal);
}

.card:hover {
    border-color: var(--border-glow);
    box-shadow: var(--shadow-md), var(--shadow-glow);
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
   Buttons - Interactive
   ===================================================================== */
.stButton > button {
    background: var(--bg-tertiary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    font-family: var(--font-sans) !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.25rem !important;
    transition: all var(--transition-fast) !important;
}

.stButton > button:hover {
    border-color: var(--accent-green) !important;
    color: var(--accent-green) !important;
    box-shadow: 0 0 15px rgba(0, 255, 127, 0.2) !important;
    transform: translateY(-1px);
}

.stButton > button:active {
    transform: translateY(0);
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
    transition: border-color var(--transition-fast), box-shadow var(--transition-fast);
}

.stSelectbox > div > div:focus-within,
.stTextInput > div > div:focus-within,
.stTextArea > div > div:focus-within,
.stNumberInput > div > div:focus-within {
    border-color: var(--accent-green) !important;
    box-shadow: 0 0 0 2px rgba(0, 255, 127, 0.15) !important;
}

label, .stMarkdown label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
}

/* =====================================================================
   Radio Navigation (Sidebar)
   ===================================================================== */
.stRadio > div {
    background: transparent !important;
}

.stRadio [role="radiogroup"] {
    gap: 0.25rem !important;
}

.stRadio [role="radio"] {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.75rem 1rem !important;
    margin-bottom: 0.25rem !important;
    transition: all var(--transition-fast) !important;
    color: var(--text-secondary) !important;
}

.stRadio [role="radio"]:hover {
    border-color: var(--accent-green) !important;
    color: var(--accent-green) !important;
    background: var(--accent-green-glow) !important;
}

.stRadio [aria-checked="true"] {
    background: var(--accent-green-glow) !important;
    border-color: var(--accent-green) !important;
    color: var(--accent-green) !important;
    box-shadow: var(--shadow-glow) !important;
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
    transition: all var(--transition-normal);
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
   Signal Card - Glassmorphic
   ===================================================================== */
.signal-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin: 1rem 0;
    transition: border-color var(--transition-normal), box-shadow var(--transition-normal);
}

.signal-card:hover {
    border-color: var(--border-glow);
    box-shadow: var(--shadow-md), var(--shadow-glow);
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
    transition: border-color var(--transition-fast), background var(--transition-fast);
}

.signal-field:hover {
    border-color: var(--border-glow);
    background: var(--bg-secondary);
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

.signal-field-value.null-value {
    color: var(--text-muted);
    font-style: italic;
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
    transition: border-color var(--transition-fast);
}

.prob-bar:hover {
    border-color: var(--border-glow);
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
    animation: spin 0.8s linear infinite.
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
        "current_price": 0.0,
        "ocr_price": None,
        "ocr_engine": None,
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
# OCR Engine (Cached) - rapidocr-onnxruntime
# =====================================================================

@st.cache_resource
def get_ocr_engine():
    """Initialize RapidOCR engine (offline, CPU, fast)."""
    try:
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR()
        logger.info("RapidOCR engine initialized successfully")
        return engine, None
    except ImportError:
        error = "rapidocr-onnxruntime not installed. Run: pip install rapidocr-onnxruntime==1.2.3"
        logger.error(error)
        return None, error
    except Exception as e:
        error = f"Failed to initialize OCR engine: {e}"
        logger.error(error)
        return None, error


def extract_live_price_from_chart(image: Image.Image, symbol: str) -> Optional[float]:
    """
    Extract current market price from chart screenshot using OCR.
    
    Strategy:
    1. Crop the rightmost 15-20% of the image (price axis area)
    2. Enhance contrast for price digits
    3. Run OCR and extract numeric price values
    4. Filter for valid price based on symbol's typical range
    5. Return the most likely current price (rightmost/highest confidence)
    """
    ocr_engine, ocr_error = get_ocr_engine()
    
    if ocr_error or ocr_engine is None:
        logger.warning(f"OCR unavailable: {ocr_error}")
        return None
    
    try:
        # Convert PIL to numpy array
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # Crop right-side price axis (rightmost 18% of width)
        # This is where TradingView/MT5 charts display the price scale
        crop_left = int(w * 0.82)
        price_axis = img_array[:, crop_left:]
        
        # Enhance: convert to grayscale, increase contrast
        if len(price_axis.shape) == 3:
            gray = np.mean(price_axis, axis=2).astype(np.uint8)
        else:
            gray = price_axis
        
        # Normalize contrast
        gray = cv2_equalize_hist(gray) if 'cv2' in globals() else gray
        
        # Run OCR on the price axis crop
        # RapidOCR returns list of (box, text, confidence)
        result, _ = ocr_engine(gray)
        
        if not result:
            logger.debug("OCR found no text in price axis")
            return None
        
        # Extract numeric values that look like prices
        price_candidates = []
        symbol_price_ranges = {
            "XAUUSD": (1000, 5000),    # Gold ~$1000-$5000
            "XAGUSD": (10, 50),        # Silver ~$10-$50
            "EURUSD": (0.8, 1.5),      # EUR/USD
            "GBPUSD": (1.0, 1.5),      # GBP/USD
            "USDJPY": (80, 200),       # USD/JPY
            "USDCAD": (1.0, 1.5),      # USD/CAD
            "BTCUSD": (10000, 200000), # Bitcoin
        }
        
        min_price, max_price = symbol_price_ranges.get(symbol, (0.01, 1000000))
        
        for box, text, conf in result:
            # Clean text: keep only digits, dots, commas
            cleaned = re.sub(r'[^0-9.,]', '', text)
            if not cleaned:
                continue
            
            # Handle comma as thousands separator
            cleaned = cleaned.replace(',', '')
            
            try:
                price_val = float(cleaned)
                # Validate against symbol's expected range
                if min_price <= price_val <= max_price and conf > 0.5:
                    price_candidates.append((price_val, conf, box))
            except ValueError:
                continue
        
        if not price_candidates:
            logger.debug("No valid price candidates found in OCR results")
            return None
        
        # Sort by confidence (descending) and prefer rightmost (higher x-coord = current price)
        price_candidates.sort(key=lambda x: (x[1], x[2][0][0] if x[2] else 0), reverse=True)
        
        best_price = price_candidates[0][0]
        logger.info(f"OCR extracted price for {symbol}: {best_price} (conf: {price_candidates[0][1]:.2f})")
        
        return best_price
        
    except Exception as e:
        logger.error(f"OCR price extraction failed: {e}")
        return None


def cv2_equalize_hist(gray: np.ndarray) -> np.ndarray:
    """Simple histogram equalization without OpenCV dependency."""
    # Simple contrast stretching
    p2, p98 = np.percentile(gray, (2, 98))
    if p98 > p2:
        stretched = np.clip((gray - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
        return stretched
    return gray


# =====================================================================
# Utility Functions
# =====================================================================

def calculate_atr_offset(symbol: str, timeframe: str, price: float) -> float:
    """Calculate ATR-scaled offset based on symbol and timeframe."""
    # Base ATR percentage for XAUUSD on H4
    base_atr_pct = 0.0045  # ~0.45%
    
    # Symbol multipliers
    symbol_multipliers = {
        "XAUUSD": 1.0,
        "XAGUSD": 1.2,
        "EURUSD": 0.3,
        "GBPUSD": 0.35,
        "USDJPY": 0.25,
        "USDCAD": 0.3,
        "BTCUSD": 2.0,
    }
    
    # Timeframe multipliers (relative to H4)
    tf_multipliers = {
        "D1": 2.0,
        "H4": 1.0,
        "H1": 0.5,
        "M30": 0.35,
        "M15": 0.25,
        "M5": 0.15,
        "M1": 0.08,
    }
    
    symbol_mult = symbol_multipliers.get(symbol, 1.0)
    tf_mult = tf_multipliers.get(timeframe, 1.0)
    
    atr_pct = base_atr_pct * symbol_mult * tf_mult
    return price * atr_pct


def render_top_bar():
    """Render clean top status bar without badges."""
    model, metadata, error = get_model()
    model_loaded = model is not None

    model_status = "online" if model_loaded else "offline"
    model_name = metadata.get("model_name", "Wiki Apex Chart Model") if metadata else "Not Loaded"

    st.markdown(f"""
    <div class="top-bar">
        <div class="top-bar-title">Wiki_24K_FX</div>
        <div class="top-bar-status">
            <span>Model: <span style="color: {'var(--accent-green)' if model_loaded else 'var(--accent-red)'}">{model_status.upper()}</span></span>
            <span style="color: var(--text-muted);">|</span>
            <span>{model_name}</span>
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
    entry_price = analysis.get("entry_price")
    stop_loss = analysis.get("stop_loss")
    take_profit = analysis.get("take_profit")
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
        prob_class = "buy"
    elif action == "Strong_Sell":
        action_label = "📉 STRONG SELL"
        action_class = "sell"
        trend_emoji = "📉"
        trend_text = "BEARISH"
        prob_class = "sell"
    else:
        action_label = "⏸ NO TRADE / WAIT"
        action_class = "wait"
        trend_emoji = "↔️"
        trend_text = "NEUTRAL"
        prob_class = "wait"

    # Format price values - show "Enter Current Price" when null/zero
    def fmt_price(val):
        if val is None or val == 0:
            return '<span class="null-value">Enter Current Price</span>'
        return f"{val:.5f}"

    entry_str = fmt_price(entry_price)
    sl_str = fmt_price(stop_loss)
    tp_str = fmt_price(take_profit)
    rr_str = f"{risk_reward:.1f}" if risk_reward > 0 else "—"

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
                <div class="signal-field-value">{entry_str}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Stop Loss</div>
                <div class="signal-field-value">{sl_str}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Take Profit (1:3)</div>
                <div class="signal-field-value">{tp_str}</div>
            </div>
            <div class="signal-field">
                <div class="signal-field-label">Risk:Reward</div>
                <div class="signal-field-value">1:{rr_str}</div>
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
        if "Buy" in class_name:
            bar_class = "buy"
        elif "Sell" in class_name:
            bar_class = "sell"
        else:
            bar_class = "wait"
        display_name = class_name.replace("_", " ")
        html += f"""
            <div class="prob-bar">
                <div class="prob-bar-label">{display_name}</div>
                <div class="prob-bar-track">
                    <div class="prob-bar-fill {bar_class}" style="width: {prob*100:.1f}%"></div>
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
                <span>Entry at {entry_str} confirmed</span>
            </label>
            <label class="checklist-item">
                <input type="checkbox" disabled>
                <span>Stop Loss at {sl_str} set (risk defined)</span>
            </label>
            <label class="checklist-item">
                <input type="checkbox" disabled>
                <span>Take Profit at {tp_str} targets 1:3 R:R</span>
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


def run_local_inference(image: Image.Image, symbol: str, timeframe: str, current_price: float) -> Dict[str, Any]:
    """Run inference using local Keras model with dynamic price-based levels."""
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

    # Calculate trade levels based on current_price
    if current_price > 0:
        offset = calculate_atr_offset(symbol, timeframe, current_price)
        
        if action == "Strong_Buy":
            entry_price = current_price
            stop_loss = current_price - offset
            take_profit = current_price + 3 * offset
            risk_reward = 3.0
            rationale = (
                f"Model predicts Strong_Buy with {confidence:.1%} confidence. "
                f"Bullish structure detected on {timeframe}. "
                f"Entry at {entry_price:.2f}, SL at {stop_loss:.2f} ({offset:.2f} pts risk), "
                f"TP at {take_profit:.2f} ({3*offset:.2f} pts reward) — strict 1:3 R:R."
            )
        elif action == "Strong_Sell":
            entry_price = current_price
            stop_loss = current_price + offset
            take_profit = current_price - 3 * offset
            risk_reward = 3.0
            rationale = (
                f"Model predicts Strong_Sell with {confidence:.1%} confidence. "
                f"Bearish structure detected on {timeframe}. "
                f"Entry at {entry_price:.2f}, SL at {stop_loss:.2f} ({offset:.2f} pts risk), "
                f"TP at {take_profit:.2f} ({3*offset:.2f} pts reward) — strict 1:3 R:R."
            )
        else:
            entry_price = None
            stop_loss = None
            take_profit = None
            risk_reward = 0.0
            rationale = (
                f"Model predicts No_Trade_Wait with {confidence:.1%} confidence. "
                f"No clear directional bias on {timeframe}. "
                f"Wait for clearer setup or lower timeframe confirmation."
            )
    else:
        # Price not entered - all levels null
        entry_price = None
        stop_loss = None
        take_profit = None
        risk_reward = 0.0
        if action == "Strong_Buy":
            rationale = (
                f"Model predicts Strong_Buy with {confidence:.1%} confidence. "
                f"Bullish structure detected on {timeframe}. "
                f"Enter Current Market Price to calculate 1:3 R:R levels."
            )
        elif action == "Strong_Sell":
            rationale = (
                f"Model predicts Strong_Sell with {confidence:.1%} confidence. "
                f"Bearish structure detected on {timeframe}. "
                f"Enter Current Market Price to calculate 1:3 R:R levels."
            )
        else:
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


def render_json_output(analysis: Dict[str, Any]):
    """Render structured JSON output block for copy-paste."""
    signal_payload = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "symbol": analysis.get("symbol", "XAUUSD"),
        "timeframe": analysis.get("timeframe", "H4"),
        "action": analysis.get("action", "No_Trade_Wait"),
        "confidence_pct": round(analysis.get("confidence", 0.0) * 100, 1),
        "entry_price": analysis.get("entry_price"),
        "stop_loss": analysis.get("stop_loss"),
        "take_profit": analysis.get("take_profit"),
        "risk_reward": "1:3",
        "probabilities": analysis.get("probabilities", {}),
    }
    
    json_str = json.dumps(signal_payload, indent=2)
    st.code(json_str, language="json")
    
    # Copy button hint
    st.caption("💡 Click the copy icon (top-right of code block) to copy JSON for MT5 EA")


# =====================================================================
# Sidebar Navigation
# =====================================================================

def render_sidebar():
    """Render left sidebar with navigation and branding."""
    with st.sidebar:
        # Branding
        st.markdown("""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Wiki_24K_FX</div>
            <div class="sidebar-brand-subtitle">Local Keras Vision</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 1:3 R:R Status
        st.markdown("""
        <div class="sidebar-rr-status">
            ✅ 1:3 Risk-to-Reward Active
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<div class="sidebar-nav-label">Navigation</div>', unsafe_allow_html=True)
        
        # Navigation radio
        nav = st.radio(
            "Navigation",
            options=[
                "📈 Live Analyzer",
                "📜 Signal History",
                "📤 JSON/CSV Exporter & MT5",
            ],
            label_visibility="collapsed",
            key="nav_radio",
        )
        
        # Model status in sidebar
        st.divider()
        model, metadata, error = get_model()
        if model:
            st.success("✅ Model Loaded")
            st.caption(f"{metadata.get('model_name', 'Wiki Apex Chart Model')}")
        else:
            st.error("❌ Model Not Loaded")
            if error:
                st.caption(error)
        
        # OCR status
        ocr_engine, ocr_error = get_ocr_engine()
        if ocr_engine:
            st.success("✅ OCR Engine Ready")
        else:
            st.warning("⚠️ OCR Unavailable")
            if ocr_error:
                st.caption(ocr_error)
        
        # Current price display in sidebar
        if st.session_state.current_price > 0:
            src = " (OCR)" if st.session_state.ocr_price and abs(st.session_state.current_price - st.session_state.ocr_price) < 0.01 else ""
            st.info(f"📊 Current Price{src}: {st.session_state.current_price:.2f}")
        
        return nav


# =====================================================================
# Tab 1: Live Chart Analyzer
# =====================================================================

def tab_live_analyzer():
    """Tab 1: Live Chart Analyzer with Local Model + OCR Price Extraction."""
    model, metadata, error = get_model()

    # Show warning if model not loaded
    if error:
        st.warning(f"⚠️ {error}")
        st.info("The UI will work once you place the model files in the models/ folder:")
        st.code("models/\n  ├── wiki_apex_chart_model.keras\n  └── model_metadata.json")
        st.markdown("---")

    # Symbol, Timeframe & Current Price Selectors
    col1, col2, col3 = st.columns([2, 1, 2])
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
        current_price = st.number_input(
            "Current Market Price",
            min_value=0.0,
            value=st.session_state.current_price,
            step=0.10,
            format="%.2f",
            help="Enter current market price to calculate 1:3 R:R levels (0 = levels will be null). Auto-filled from OCR if chart uploaded."
        )
        # Update session state
        if current_price != st.session_state.current_price:
            st.session_state.current_price = current_price

    # Show model status
    col_status1, col_status2 = st.columns([3, 1])
    with col_status2:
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
            
            # OCR Price Extraction - Auto-run when image loaded
            ocr_engine, ocr_error = get_ocr_engine()
            if ocr_engine and not ocr_error:
                with st.spinner("🔍 Extracting price from chart..."):
                    ocr_price = extract_live_price_from_chart(input_image, symbol)
                    if ocr_price:
                        st.session_state.ocr_price = ocr_price
                        # Auto-fill current_price if user hasn't manually entered one
                        if st.session_state.current_price == 0.0:
                            st.session_state.current_price = ocr_price
                            st.success(f"✅ OCR detected price: {ocr_price:.2f}")
                            st.rerun()
                        else:
                            st.info(f"🔍 OCR detected: {ocr_price:.2f} (using manual: {st.session_state.current_price:.2f})")
                    else:
                        st.warning("⚠️ OCR could not extract price from chart. Enter manually.")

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
                run_analysis(input_image, symbol, timeframe, current_price)

        # Results
        if st.session_state.analysis_result:
            render_signal_card(st.session_state.analysis_result, metadata or {})
            
            # JSON Output Block
            st.markdown('<div class="card-title">📋 Structured JSON Output</div>', unsafe_allow_html=True)
            render_json_output(st.session_state.analysis_result)

        if st.session_state.analysis_error:
            st.error(f"❌ Analysis failed: {st.session_state.analysis_error}")

        # Clear button
        if st.session_state.analysis_result or st.session_state.analysis_error:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.analysis_result = None
                st.session_state.analysis_error = None
                st.session_state.progress_step = 0
                st.rerun()


def run_analysis(image: Image.Image, symbol: str, timeframe: str, current_price: float):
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

        # Run local inference with current_price
        analysis = run_local_inference(image, symbol, timeframe, current_price)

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
        entry_price = log.get('entry_price', 0)
        stop_loss = log.get('stop_loss', 0)
        take_profit = log.get('take_profit', 0)
        rows.append({
            "Log ID": log.get("log_id", "")[:20],
            "Time": log.get("timestamp", "")[:19].replace("T", " "),
            "Symbol": log.get("symbol", ""),
            "TF": log.get("timeframe", ""),
            "Model": log.get("model", "")[:30],
            "Action": log.get("action", "").upper(),
            "Entry": f"{entry_price:.5f}" if entry_price else "—",
            "SL": f"{stop_loss:.5f}" if stop_loss else "—",
            "TP": f"{take_profit:.5f}" if take_profit else "—",
            "R:R": f"{log.get('risk_reward', 0):.2f}" if log.get('risk_reward', 0) > 0 else "—",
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
            paper_bgcolor="#0a0d12",
            plot_bgcolor="#0a0d12",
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
    string filePath = TerminalInfoString(TERMINAL_DATA_PATH) + "\\\\MQL5\\\\Files\\\\signals_latest.json";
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

    # Render sidebar navigation
    nav = render_sidebar()

    # Top bar (clean, no badges)
    render_top_bar()

    # Route to selected tab
    if nav == "📈 Live Analyzer":
        tab_live_analyzer()
    elif nav == "📜 Signal History":
        tab_signal_history()
    elif nav == "📤 JSON/CSV Exporter & MT5":
        tab_json_exporter()

    # Footer
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: var(--text-muted); font-size: 0.8rem;">
        Wiki_24K_FX • Local Keras Chart Vision • Not financial advice
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
