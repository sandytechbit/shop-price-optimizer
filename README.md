Shop Price Optimizer
====================

Optimize retail prices using demand models and MILP, with a Plotly Dash app for what-if analysis.

Quickstart
----------
1) Create venv and install deps:
```
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```
2) Run the demo app:
```
python app.py
```

Notes
-----
- Uses a public Superstore dataset (cached to data/superstore.csv), with synthetic fallback.
- OR-Tools is the default MILP solver via PuLP; Gurobi optional.

