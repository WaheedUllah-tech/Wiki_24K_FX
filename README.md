# Wiki_24K_FX

**Local Keras Chart Vision for Trading**

A production-ready Python trading chart analysis web application with Streamlit UI, powered by a local trained Keras model (`wiki_apex_chart_model.keras`). Runs fully offline — no external API keys, no cloud dependencies.

## Features

- **Local Model Inference**: Loads `wiki_apex_chart_model.keras` from `models/` directory
- **Multi-Timeframe Analysis**: D1, H4, H1, M30, M15, M5, M1
- **Supported Instruments**: XAUUSD, XAGUSD, EURUSD, GBPUSD, USDJPY, USDCAD, BTCUSD
- **Three-Class Output**: `Strong_Buy`, `Strong_Sell`, `No_Trade_Wait` with confidence percentages
- **Class Probability Breakdown**: Visual bars for all three classes
- **Structured Trade Setup**: Entry price, Stop Loss, Take Profit (1:3 R:R), Risk:Reward ratio
- **1:3 Risk-to-Reward Execution Checklist**: Visual confirmation checklist for trade discipline
- **Streamlit UI**: Dark theme, mobile-responsive, camera capture, scan animation, 3-tab layout
- **Signal History & Logs**: Local JSON logs in `analysis_logs/`, filterable table, Plotly charts
- **JSON/CSV Exporter**: Export filtered signals for MT5 EA integration
- **Friendly Model Missing Warning**: UI never crashes if model files not yet placed

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Add Model Files

Place your trained model files in the `models/` directory:

```
models/
├── wiki_apex_chart_model.keras   # Your trained Keras model
└── model_metadata.json           # Model metadata (class names, etc.)
```

**Required `model_metadata.json` format:**
```json
{
  "model_name": "Wiki Apex Chart Model",
  "class_names": ["Strong_Buy", "Strong_Sell", "No_Trade_Wait"],
  "input_shape": [224, 224, 3],
  "description": "Trained on candlestick chart images for 3-class signal classification"
}
```

### 3. Run Application

```bash
streamlit run app_ui.py
```

Streamlit runs at `http://localhost:8501`

Press `Ctrl+C` to stop.

## Project Structure

```
wiki_24k_fx/
├── app_ui.py                   # Streamlit UI (3 tabs)
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── .gitignore                  # Git ignore rules
├── models/                     # Place model files here
│   ├── wiki_apex_chart_model.keras
│   └── model_metadata.json
├── analysis_logs/              # Auto-generated analysis logs (JSON)
└── exports/                    # Auto-generated JSON/CSV exports
```

## Usage

### Streamlit UI (3 Tabs)

1. **📈 Live Analyzer**: Upload chart or use camera, select symbol/timeframe, get instant local model analysis
2. **📜 Signal History**: View past analyses with filters, Plotly action distribution chart, detail view
3. **📤 JSON/CSV Exporter & MT5 Bridge**: Export filtered signals as JSON/CSV, MQL5 integration docs

### Model Requirements

- **Input**: 224×224 RGB images (float32, [0, 255] range)
- **Preprocessing**: `preprocess_input` must be built into the model layers
- **Output**: 3-class softmax probabilities for `Strong_Buy`, `Strong_Sell`, `No_Trade_Wait`
- **Framework**: TensorFlow/Keras (.keras format)

### Image Preprocessing Pipeline

```python
# In app_ui.py (preprocess_image function)
image = image.resize((224, 224), Image.Resampling.LANCZOS)
if image.mode != "RGB":
    image = image.convert("RGB")
img_array = np.array(image, dtype=np.float32)  # [0, 255] range
img_array = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)
predictions = model.predict(img_array, verbose=0)
```

## MT5 Bridge Integration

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

## Architecture

```
┌─────────────────┐
│   Streamlit     │
│   (Port 8501)   │
└────────┬────────┘
         │
         ▼
┌──────────────────────────────────────┐
│        Local Keras Model             │
│  models/wiki_apex_chart_model.keras  │
│  - 224x224 RGB input                 │
│  - 3-class softmax output            │
│  - Built-in preprocess_input         │
└──────────────────────────────────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────────┐
│ analysis_logs/  │     │     exports/     │
│  (JSON logs)    │     │  (JSON/CSV)      │
└─────────────────┘     └──────────────────┘
```

## Error Handling

The application follows strict engineering rules:

1. **Safe Model Loading**: `@st.cache_resource` with graceful error handling
2. **Friendly Missing Model Warning**: UI shows actionable guidance if `models/` files absent
3. **Structured Output**: Validated dict schema, clear error banners
4. **No External Dependencies**: Fully offline after model files placed
5. **Clean Startup**: No API keys, no `.env`, no cloud services

## Requirements

- Python 3.11+
- TensorFlow 2.15+
- 4GB+ RAM recommended
- Windows/Linux/macOS
- Trained `wiki_apex_chart_model.keras` + `model_metadata.json` in `models/`

## License

MIT License - See LICENSE file for details.

## Disclaimer

**This software is for educational and research purposes only. Not financial advice. Trading involves substantial risk of loss. Always verify signals with your own analysis and apply proper risk management.**