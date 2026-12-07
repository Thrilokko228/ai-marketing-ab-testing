---
title: AI Marketing A/B Testing Platform
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# AI Marketing A/B Testing Platform

An independent marketing experimentation, analytics, and statistical A/B testing platform built with **Python 3.11+**, **Google Gemini API (`google-genai`)**, **Gradio 6**, **Plotly**, **Pandas**, **NumPy**, **SciPy**, **Pillow**, and **SQLite**.

> **Note:** Standalone application — independent from the AI Image Generation Studio and AI Prompt Score Tester.

---

## Features

- **A/B Experiment Lifecycle Management**
  - Create, edit, activate, pause, complete, and delete experiments across 7 comparison types (*Image advertisement*, *Marketing headline*, *Promotional copy*, *Social media post*, *Product description*, *Call-to-action*, *Landing-page copy*).
  - Supports text creatives and image uploads, plus clearly labelled synthetic demo data (`[SAMPLE DATA]`).
- **Gemini Marketing Assistant**
  - Generates Creative A & Creative B variations across 6 copy types, highlights text differences, and provides qualitative feedback on clarity, messaging, audience relevance, and brand consistency (never presented as actual performance metrics).
- **Performance Tracking & Zero-Denominator Safety**
  - Tracks Impressions, Clicks, Conversions, Engagements, Spend, and Revenue.
  - Calculates CTR, Conversion Rate, CPC, CPA, and ROAS safely, distinguishing unavailable (`0` denominator) values from actual `0.0`.
- **Statistical Analysis Engine (SciPy)**
  - Two-proportion z-test for CTR and Conversion Rate differences, 95% confidence intervals, Minimum Detectable Effect (MDE), sample-size warnings, duration guidance, and clear non-overclaiming verdicts (*A is performing better*, *B is performing better*, *Insufficient evidence*, *More data is required*).
- **CSV Import/Export & Reporting**
  - Strictly validates CSVs (`experiment_id, variant, date, impressions, clicks, conversions, spend, revenue`), rejects malformed files, and exports Markdown reports and CSV campaign summaries.

---

## Project Structure

```text
ai-marketing-ab-testing/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── modules/
│   ├── __init__.py
│   ├── experiment_manager.py
│   ├── marketing_generator.py
│   ├── performance_metrics.py
│   ├── statistical_analysis.py
│   ├── analytics.py
│   └── report_generator.py
├── services/
│   ├── __init__.py
│   └── gemini_client.py
├── database/
│   ├── __init__.py
│   └── db.py
├── utils/
│   ├── __init__.py
│   ├── csv_handler.py
│   └── validators.py
└── tests/
```

---

## Local Installation & Execution

```bash
cd ai-marketing-ab-testing
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Add your key to `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```
Run locally:
```bash
python app.py
```

---

## Testing

```bash
pytest tests -v
```

---

## GitHub Setup & Push Commands

Target repository: `https://github.com/Thrilokko228/ai-marketing-ab-testing`

```bash
cd ai-marketing-ab-testing
git init
git branch -M main
git add .
git commit -m "Initial commit: AI Marketing A/B Testing Platform"
git remote add origin https://github.com/Thrilokko228/ai-marketing-ab-testing.git
git push -u origin main
```

---

## Hugging Face Spaces Deployment

Target Space: `https://huggingface.co/spaces/thrilokkotapati/ai-marketing-ab-testing`

1. Create a new **Gradio** Space named `ai-marketing-ab-testing` at `https://huggingface.co/thrilokkotapati`.
2. Push this repository:
```bash
git remote add hf https://huggingface.co/spaces/thrilokkotapati/ai-marketing-ab-testing
git push hf main
```
3. Add Secret `GEMINI_API_KEY` in **Space Settings → Variables and secrets**.
4. *(Optional)* Enable **Persistent Storage** (`/data`) so SQLite experiments, metrics, daily performance, and uploaded images persist across container restarts.
5. Verify API connectivity in **Settings → Test Gemini API & Discover Models**.
