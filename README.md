# Project 03 - Supply Chain Disruption Risk

Identify high-risk suppliers and distribution lanes with **unsupervised
learning** (PCA + KMeans): there is no "risky" label in the data, so structure
in the performance metrics does the grouping.

MIT Professional Education "Applied AI and Data Science Program" capstone topic.

## What this project answers

1. Can suppliers be segmented into risk profiles from performance data alone?
2. Which dimensions actually drive the performance variance?
3. Which trade lanes deserve mitigation (dual-sourcing, buffer stock, audits)?

## Assumptions

- No real ERP/TMS extract was available, so `data/supply_chain_performance.csv`
  was generated as **synthetic demo data** (250 supplier-lane records, seed 42)
  with two hidden generating factors (reliability, premium positioning).
- One row = one supplier delivering on one lane (origin -> destination) in 2024.
- Disruption counts assume disciplined incident reporting.

## Folder structure

```
project_03_supply_chain_disruption_risk/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py                   # runs the full pipeline + saves charts
│   ├── generate_data.py          # recreates the synthetic datasource
│   └── supply_chain_analysis.py  # scaling, PCA, KMeans, lane aggregation
├── data/
│   ├── supply_chain_performance.csv
│   └── DATA_DOCUMENTATION.md
├── notebook/
│   └── supply_chain_disruption_risk.ipynb
└── outputs/                      # charts created by main.py
```

## Install prerequisites

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Python program

```bash
python src/main.py
```

Console output shows the explained variance per component, the elbow/silhouette
table, cluster profiles, and the lane risk ranking - each followed by an
observation. Four charts are saved into `outputs/`:
`pca_scree.png`, `k_selection.png`, `supplier_clusters.png`, `lane_risk.png`.

## Run the notebook

```bash
jupyter notebook notebook/supply_chain_disruption_risk.ipynb
```

## Optional: recreate the data

```bash
python src/generate_data.py
```

## Key observations (what the output means)

- The eight metrics are strongly collinear: one "reliability" factor drives
  on-time delivery, defects, lead-time variability, and disruptions at once.
  The first principal component alone captures ~49% of the variance. PCA
  decorrelates the data before clustering so the reliability signal is not
  counted multiple times.
- Metrics are standardized first - clustering is distance-based, and unscaled
  km values would dominate the math.
- K is chosen with two independent criteria (elbow flattening + silhouette
  peak); here the silhouette peaks at K=2 with a modest 0.27, so the split is
  read as reliable vs. at-risk (152 vs 98 supplier-lanes): the at-risk profile
  means ~79% on-time and ~6-day lead-time swings vs ~92% on-time for the
  reliable group.
- Four lanes run below 87% average on-time (worst: North America -> Asia at
  83.9%), pairing long transit with unreliable supplier pools - the mitigation
  shortlist is short.

## Improvements / next steps

- Refit quarterly and track supplier movement between clusters as a leading
  indicator.
- Join warehouse/inventory data to size safety stock per lane.
- Once incident post-mortems accumulate labels, graduate to a supervised risk
  score and validate the unsupervised profiles against it.
- Privacy note: real supplier performance data is commercially sensitive and
  requires contractual usage rights and restricted access.
