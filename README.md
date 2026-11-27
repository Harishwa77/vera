# VERA

[![CI](https://github.com/Harishwa77/vera/actions/workflows/ci.yml/badge.svg)](https://github.com/Harishwa77/vera/actions/workflows/ci.yml)

Verified Evidence-grounded Reasoning Assistant. Compares multiple model answers against retrieved evidence using NLI, learned ranking, calibration, and a contextual router.

Run locally:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tests/smoke_test.py
streamlit run src/ui/app.py
```
