# BOD-Free Water Quality Classification

**Quantifying the accuracy–turnaround trade-off in ML-based water quality decision support**

Itmum Sadiq Rahman — ID 251014016
Department of Computer Science and Engineering
University of Liberal Arts Bangladesh, Dhaka, Bangladesh
CSE 3202 — Artificial Intelligence and Machine Learning Lab · Summer 2026

---

## The problem

The CCME Water Quality Index is computed from eight parameters. One of them —
five-day Biochemical Oxygen Demand (BOD₅) — requires a **five-day incubation by
definition**. Every other parameter returns the same day. Monitoring agencies must
therefore either wait five days for an accurate classification, by which point a
pollution event has already dispersed, or act immediately on incomplete data with no
quantified idea of how wrong they might be.

**This project quantifies exactly what is lost by skipping the BOD₅ test.**

## Headline result

| Feature set | Turnaround | Best macro-F1 | Best model |
|---|---|---|---|
| All 8 parameters | 5 days | 0.9924 | Decision Tree |
| **7 parameters, no BOD₅** | **Same day** | **0.9424** | **Random Forest** |

**Cost of eliminating the five-day wait: 4.99 percentage points of macro-F1.**

The result is stable to within ~0.5 pp across random, site-wise (48,642 distinct
monitoring sites) and temporal splits, so it is not an artefact of test-set leakage.

## Repository contents

```
water-quality-dss/
├── app.py                     Streamlit decision-support prototype
├── WQ_experiments.ipynb       Full reproducible experiment notebook (Colab-ready)
├── requirements.txt           Pinned dependencies
├── model/
│   ├── wqi_nobod_xgb.json     Trained XGBoost classifier (7 features)
│   └── model_meta.json        Feature names, class labels, metrics, defaults
└── results/
    ├── figures/               8 publication-quality figures (350 dpi)
    └── tables/                12 result tables (CSV)
```

## Dataset

Karim, M. E. et al. (2025). *A Comprehensive Dataset of Surface Water Quality
Spanning 1940–2023 for Empirical and ML Adopted Research.* **Scientific Data**.
<https://doi.org/10.6084/m9.figshare.27800394>

The CSV files are **not** committed to this repository (they total ~640 MB).
Download them from Figshare and place the country files in `data/`, or upload them
to Google Drive in a folder named `wqi_data/` if running the notebook in Colab.

## Reproducing the experiments

**Google Colab (recommended)**

1. Upload `WQ_experiments.ipynb` to Colab.
2. Upload the country CSVs to Google Drive in a folder named `wqi_data/`.
3. `Runtime → Run all`. Total runtime is roughly 15–25 minutes on a free CPU
   instance.

**Locally**

```bash
pip install -r requirements.txt
mkdir data                       # place the country CSVs here
jupyter notebook WQ_experiments.ipynb
```

## Running the prototype locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

## Deploying to Streamlit Community Cloud

1. Create a GitHub repository named `water-quality-dss` and push this folder:

   ```bash
   cd water-quality-dss
   git init
   git add .
   git commit -m "BOD-free water quality decision support system"
   git branch -M main
   git remote add origin https://github.com/<your-username>/water-quality-dss.git
   git push -u origin main
   ```

   The `data/` directory is excluded by `.gitignore`; the trained model
   (`model/wqi_nobod_xgb.json`, ~11 MB) **is** committed and is required for the
   app to run.

2. Go to <https://share.streamlit.io> and sign in with GitHub.

3. Click **New app**, then select:
   - Repository: `<your-username>/water-quality-dss`
   - Branch: `main`
   - Main file path: `app.py`

4. Click **Deploy**. The first build takes 3–5 minutes.

5. Copy the resulting `https://<app-name>.streamlit.app` URL into the report.

## Experiments

| # | Experiment | Purpose |
|---|---|---|
| E0 | Data audit | Country selection, class balance, imputation audit |
| E1 | 6 algorithms × 8 parameters | Circular upper bound |
| E2 | 6 algorithms × 7 parameters | Core result |
| E3 | Split-strategy ablation | Rule out test-set leakage |
| E4 | Cross-country transfer | Generalisation and domain shift |
| E5 | BOD₅ soft-sensor regression | Why BOD₅ cannot simply be predicted |

Algorithms compared: Logistic Regression, K-Nearest Neighbours, Decision Tree,
Random Forest, XGBoost, and a Multi-Layer Perceptron.

## Limitations

- Trained on English waterbodies only; untested on tropical and monsoon-driven
  systems such as those of Bangladesh.
- The source dataset was median-imputed by its original authors — only **20.1%** of
  England records are fully observed, and 41.8% of dissolved oxygen values are a
  single repeated constant.
- Ground-truth labels are CCME model outputs, not independent laboratory
  determinations of water quality class.
- The system is a screening aid. It does not replace accredited laboratory analysis.

## Licence

Academic coursework. The underlying dataset is distributed under its own Figshare
licence terms.
