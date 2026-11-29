# ZeroTrace

> A local-first carbon footprint tracker for electricity, device usage, and transport. Runs entirely on your machine — no API keys, no accounts, no data sent anywhere.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-black?logo=flask)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

ZeroTrace estimates CO₂ emissions across three everyday activities — **electricity consumption**, **device usage**, and **transport** — and charts them over time.

Everything runs on your own machine. Your usage history is stored in local files and is never transmitted.

**Status: working side project, actively being hardened.** The [Roadmap](#roadmap) lists what is deliberately not built yet, and [Known Limitations](#known-limitations) is honest about where the current numbers are weak. Read both before trusting an estimate.

---

## Features

| Feature | Description |
|---|---|
| **Electricity Bill Scanner** | Upload a bill image; OCR reads the units consumed, with manual entry as a fallback |
| **Manual Bill Entry** | Enter units directly — estimates kWh, an indicative ₹ bill, and CO₂ |
| **Device Carbon Analyser** | CO₂ from any device given wattage and daily usage hours, with rule-based reduction tips |
| **Transport Calculator** | Emissions by mode (petrol/diesel/electric car, bus, train, plane) and distance |
| **Dashboard & History** | Chart.js trends across all three modules, with CSV export |
| **Statistical Analysis** | Forecasting, anomaly detection, and trend analysis over your history (`scikit-learn`) |

---

## Tech Stack

**Backend** — Python 3.10+, Flask, EasyOCR (bill text extraction), OpenCV + NumPy (image preprocessing)

**Analysis** — scikit-learn (RandomForest / LinearRegression forecasting, IsolationForest anomaly detection)

**Frontend** — HTML5, CSS3, vanilla JavaScript, Chart.js

**Storage** — append-only JSON-lines files under `static/`, one per module

> **No LLM is used anywhere in this application.** Earlier versions of this README described a local Ollama integration; that code never shipped in working form and the claim has been removed. Grounded, cited estimates are the top item on the [Roadmap](#roadmap).

---

## Project Structure

```
ZeroTrace/
├── app.py                      # Flask routes, electricity OCR, history I/O
├── device.py                   # Device emission calculations + rule-based tips
├── transport.py                # Transport emission factors + calculator
├── ocr.py                      # Grocery receipt OCR + parsing (experimental)
├── ml_model.py                 # Forecasting, anomaly detection, trend analysis
├── static/
│   ├── index.html              # Landing page
│   ├── dashboard.html          # Charts, history tables, CSV export
│   ├── bill.html               # Electricity bill upload + manual entry
│   ├── device_carbon_analyzer.html
│   ├── transport_emissions.html
│   ├── receipt_ocr_page.html   # Experimental, see Known Limitations
│   ├── features.html
│   ├── how-it-works.html
│   ├── device_emissions_history.json
│   ├── transport_emissions.json
│   └── electricity_history.json
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- ~2 GB disk space (EasyOCR downloads model weights on first run)

### 1. Clone and install

```bash
git clone https://github.com/Bhavishya-Chaturvedi/ZeroTrace.git
cd ZeroTrace
pip install -r requirements.txt
```

### 2. Run

```bash
python app.py
```

Open `http://localhost:10000`.

> On the first bill upload, EasyOCR downloads its detection and recognition models. This takes a minute and needs internet **once**; afterwards the app runs fully offline.

---

## API Reference

**Pages**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Landing page |
| `GET` | `/dashboard` | Charts and history |
| `GET` | `/electricity` | Bill upload page |
| `GET` | `/device` | Device analyser page |
| `GET` | `/transport` | Transport calculator page |
| `GET` | `/ocr` | Receipt scanner page (experimental) |

**Data**

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/electricity/upload` | Upload a bill image; OCR extracts units. Returns `units_not_detected` to trigger manual entry |
| `POST` | `/electricity/save_manual` | Save manually entered units |
| `GET` | `/electricity/history` | Electricity history, newest first |
| `POST` | `/device/calculate` | Analyse device emissions; returns breakdown, projections, and rule-based `tips[]` |
| `GET` | `/device/history` | Device history, oldest first |
| `POST` | `/transport/calculate` | Trip emissions by mode and distance |
| `GET` | `/transport/history` | Transport history |
| `POST` | `/upload` | Grocery receipt → itemised food emissions (experimental) |

**Analysis**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/ml/insights` | Combined forecast + anomalies + trends across all sources |
| `POST` | `/api/ml/predict` | Forecast future emissions (`{"days": 7}`); needs ≥5 records |
| `GET` | `/api/ml/anomalies` | Flag unusual emission days; needs ≥10 records |
| `GET` | `/api/ml/timeseries` | Moving averages, trend direction, volatility, weekly pattern |

---

## Known Limitations

Documented deliberately — these are real and are what the roadmap addresses.

**1. Emission factors are hardcoded and uncited.** No coefficient in this codebase traces to a published source, and some disagree with each other. Grid intensity is `0.82 kg/kWh` on the electricity path ([app.py](app.py)) but defaults to `475 g/kWh` on the device path ([device.py](device.py)) — so the same 100 kWh yields a different answer depending on which page you use. Transport factors ([transport.py](transport.py)) resemble DEFRA values but carry no attribution or year. **Treat all output as indicative, not authoritative.** This is the top roadmap item.

**2. Bill OCR is tuned to one layout.** `process_electricity_bill()` crops a **fixed pixel rectangle** and reads the first number it finds. It works on the bill format it was built against and degrades badly on any other layout, resolution, or camera angle. There is no plausibility check, so a misread can be stored silently — the committed history contains a 300,000 kWh artefact from exactly this. Manual entry is the reliable path.

**3. The ₹ bill estimate uses hardcoded Delhi tariff slabs** with no effective date. Tariff orders change; this figure will drift.

**4. The grocery receipt module is experimental.** Its parser matches item names by substring against a small food table, so `chicken` and `chicken breast` collide, and unit handling treats `kg` as grams. Reachable at `/ocr`, but not trustworthy and not linked from the main navigation.

**5. No tests.** There is currently no test suite. Numeric code without property tests is where silent wrongness lives.

**6. Storage is append-only JSON-lines with no schema or locking.** Fine for one user on one machine; it will interleave under concurrent writes.

**7. The frontend loads Chart.js, Font Awesome, and Google Fonts from CDNs**, so pages do not render correctly offline and each load contacts three third parties. No usage data is sent, but this undercuts the local-first claim and is on the roadmap.

---

## Roadmap

Not yet built. Listed so the direction is clear and the gap between plan and reality stays visible.

- **Cited emission factor registry** — every coefficient resolved from a versioned table carrying source, publisher, page, and validity period, starting with the CEA CO₂ Baseline Database for India. Numbers in the UI show where they came from. Resolves limitations 1 and 3.
- **Retrieval layer over methodology documents** — local embeddings and a local vector store, used to *explain* factors, never to produce them. Arithmetic stays deterministic.
- **Layered test suite** — property-based tests for emission math and unit conversions, integration tests against synthetic bill fixtures, and a retrieval eval with a recall target.
- **Frontend hardening** — vendored assets so the app truly works offline, real loading/empty/error states, and WCAG 2.1 AA accessibility.
- **Operational baseline** — config module, health endpoint, upload limits, SQLite storage, and container setup.

---

## Contributing

Contributions are welcome. Please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "add: your feature description"`
4. Push and open a pull request

---

## License

MIT. See [LICENSE](LICENSE).

---

## Acknowledgements

- [EasyOCR](https://github.com/JaidedAI/EasyOCR) for the OCR pipeline
- [Chart.js](https://www.chartjs.org/) for the dashboard visualisations
