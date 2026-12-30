# Smart-Disaster

AI-assisted disaster relief and triage mini project built with Python, Flask, and scikit-learn.

## Features
- Benchmark dataset generation and CSV upload (`/api/regenerate`, upload route)
- ML-powered severity evaluation and resource allocation (`ml_engine.py`, `metrics.py`)
- Interactive web dashboard served via Flask (`app.py`, `templates/index.html`)

## Project Structure
```text
Smart-Disaster/
├── app.py
├── ml_engine.py
├── metrics.py
├── generate_dataset.py
├── disaster_relief_dataset.csv
├── requirements.txt
├── templates/
│   └── index.html
└── Dashboard/
