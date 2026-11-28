# AI-Assisted Kidney Evaluation & NMP Monitoring

A dual-pronged clinical decision-support system for deceased-donor kidney transplantation: a calibrated risk classifier that flags marginal kidneys for re-evaluation instead of default discard, paired with a real-time monitoring engine for organs under normothermic machine perfusion (NMP).

> **Project history.** This started as a prototype at **BioHack OSU 2026** and was extended into an integrated research pipeline during the **COE-SURE Summer Research Program** (College of Engineering, The Ohio State University), presented at the COE-SURE Research Symposium.

---

## The problem

- Over 100,000 U.S. patients are waiting for an organ transplant.
- Roughly 18–20% of recovered deceased-donor organs go unused — kidneys especially, at about 25%.
- Over 23% of recovered DCD kidneys are discarded, largely because static cold storage cannot assess or mitigate existing warm-ischemic damage.

NMP changes this. Instead of passive ice storage, it keeps the kidney functioning ex vivo at 37°C with active oxygenation and perfusion, so a marginal organ can be re-evaluated in real time before transplant. The catch: NMP runs cost ~$10k–$45k+ per case and require a dedicated 24/7 specialist team.

**This project targets both pain points:**
1. **Pre-perfusion risk scoring** — decide which kidneys actually warrant an expensive NMP run.
2. **Real-time NMP monitoring** — reduce the bedside burden of watching an organ under active preservation.

---

## System architecture

```
┌─────────────────────────────────────────────────────────────┐
│  PRONG 1 · Pre-Perfusion Graft Risk Scoring                   │
│  Calibrated XGBoost on aggregated donor features              │
│  Safety threshold: FPR ≤ 0.10  →  LOW / MODERATE / HIGH tier  │
└───────────────────────────────┬───────────────────────────────┘
                                │  HIGH-risk grafts triaged into ↓
┌───────────────────────────────▼───────────────────────────────┐
│  PRONG 2 · Real-Time NMP Monitoring & Alerting (NMPulse)       │
│  Rolling sensor windows → personalized homeostasis baseline H₀ │
│  Absolute bounds + relative velocity → NOMINAL / DRIFT / ALERT │
└─────────────────────────────────────────────────────────────┘
```

HIGH-risk grafts flagged by Prong 1 are routed directly into Prong 2 for ex vivo re-evaluation under NMP.

---

## Prong 1 — Pre-perfusion risk scoring

Estimates the risk that a donor kidney will *not* be transplanted, using donor demographics and lab-derived features, so clinicians can fast-track clearly viable organs and reserve costly NMP for borderline ones.

- **Separate calibrated classifiers** for left and right kidney outcomes — the renal veins differ anatomically between sides, and the models reflect that.
- Continuous donor/lab vitals are summarized as `min` / `max` / `mean`; **missing values are kept raw and unfilled** so XGBoost can use missingness as signal rather than imputing it away.
- Trained over **10 iterative boosting cycles** with early stopping; probabilities are calibrated by whichever of **isotonic** or **sigmoid** gives the lower Brier score.
- Operating threshold is chosen from the ROC curve under a **false-positive-rate constraint (`max_fpr = 0.10`)** — the model should rarely call a discarded organ transplantable.

**Risk score** = `1 − P(transplanted)`, mapped to clinical tiers:

| Tier | Risk score | Meaning |
|------|-----------|---------|
| **LOW (Ideal)** | `< 0.30` | High-confidence viable graft → standard allocation |
| **MODERATE** | `0.30 – 0.70` | Borderline → secondary clinical review |
| **HIGH (Critical)** | `≥ 0.70` | Marginal → triage directly to ex vivo NMP re-evaluation |

### Results

Metrics are reported as *first iteration ➔ final iteration* (step 10).

| Metric | Left kidney | Right kidney |
|--------|-------------|--------------|
| AUC | 0.846 ➔ 0.855 | 0.831 ➔ 0.840 |
| Accuracy | 0.646 ➔ 0.684 | 0.611 ➔ 0.616 |
| **Precision** | **0.963 ➔ 0.963** | **0.956 ➔ 0.956** |
| Recall | 0.583 ➔ 0.631 | 0.539 ➔ 0.545 |
| F1 | 0.726 ➔ 0.762 | 0.689 ➔ 0.694 |
| Brier score | 0.1115 ➔ 0.1104 | 0.1181 ➔ 0.1154 |

Precision stays above **95.5%** at the conservative FPR ≤ 0.10 threshold, so the model rarely mislabels a non-viable organ as transplantable. Recall of 55–63% means some viable organs are still missed — exactly the cases worth a second look via NMP.

---

## Prong 2 — Real-time NMP monitoring (NMPulse)

Fixed clinical cutoffs fail during NMP: a hypertensive older donor has a completely different "normal" range than a young trauma donor. NMPulse learns a baseline *per organ* instead.

- Uses **rolling time windows** over live sensor streams (flow, resistance, clearance, chemistry) to learn each organ's internal feature relationships and set a personalized **homeostasis profile (H₀)**.
- Blends **demographic-filtered population baselines** with the donor's own rolling statistics into a hybrid target range.
- Alerting combines **absolute bounds** (universal survival limits) with **relative velocity** (rate of change) to catch rapid trajectory shifts before a critical limit is breached.
- Classifies organ state into **NOMINAL** (background logging), **DRIFT WARNING** (silent flag for review), or **CRITICAL ANOMALY** (immediate bedside alert), with suggested action prompts.
- Logs NMP trajectories back to the dataset to refine baseline profiles for future runs.

This turns high-touch, 24/7 "watch-and-wait" supervision into an event-driven monitoring pipeline.

---

## Data — the ORCHID dataset

[ORCHID](https://physionet.org/content/orchid/) (Adam et al., 2025) is the first open, multi-center Organ Procurement Organization dataset: ten years of records from six OPOs, covering **133,101 deceased-donor referrals** and **8,972 organ donations** across 13 states, with HIPAA-compliant de-identification.

The training pipeline uses these tables:

| File | Features used |
|------|---------------|
| `OPOReferrals.csv` | Demographics, BMI, cause of death |
| `HemoEvents.csv` | BP, MAP, heart rate, CVP |
| `ChemistryEvents.csv` | Creatinine, BUN, Na, K, glucose, LFTs |
| `ABGEvents.csv` | pH, pCO₂, pO₂, HCO₃, lactate |
| `CBCEvents.csv` | Hemoglobin, hematocrit, platelets, WBC |
| `FluidBalanceEvents.csv` | Urine output, net fluid balance |

> **The dataset is not included in this repo** (it is access-controlled via PhysioNet). Place the ORCHID zip in `data/` named `ORCHID_data.zip` (case-sensitive); the training script extracts the required CSVs automatically.

---

## Quick start

```bash
# 1) One-command setup: creates venv/, installs deps, extracts data/ORCHID_data.zip,
#    trains both kidney models, writes artifacts to models/
python setup

# 2) Launch the pre-perfusion risk dashboard
streamlit run app/streamlit_app.py

# 3) Launch the NMPulse monitoring dashboard
streamlit run app/streamlit_app_nmp.py
```

---

## Repository structure

```text
biohack-osu-2026/
├── app/
│   ├── streamlit_app.py          # Prong 1 — kidney risk dashboard
│   ├── streamlit_app_nmp.py      # Prong 2 — NMPulse monitoring dashboard
│   └── images/
├── data/
│   └── ORCHID_data.zip           # expected raw dataset zip (not committed)
├── models/
│   ├── train_kidney_models.py    # training + calibration pipeline
│   ├── left_kidney_model.pkl     # generated artifact
│   ├── right_kidney_model.pkl    # generated artifact
│   └── effective_features.json   # generated top features
├── setup                         # one-command environment + training script
└── README.md
```

---

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Streamlit · Plotly · joblib

---

## Limitations

- Trained and evaluated on a single dataset split with research-time defaults; no formal external validation or prospective deployment.
- Monitoring logic has not been validated against live NMP hardware streams or post-transplant outcomes.
- **Research and prototyping artifact — not clinical software.**

## Future work

Validate the models against live hardware streams and post-transplant outcomes, moving toward automated, portable organ preservation where the system can execute micro-corrections (perfusate flow, gas balance) rather than only alerting.

## References

- Adam, H., et al. (2025). *Organ Retrieval and Collection of Health Information for Donation (ORCHID).* Scientific Data, 13, 120.
- Lindemann, J., Yu, J., & Doyle, M. (2024). *Normothermic machine perfusion for liver transplantation.* Current Opinion in Organ Transplantation, 29(3), 186–194.
- Tingle, S. J., et al. (2024). *Normothermic and hypothermic machine perfusion preservation versus static cold storage for deceased donor kidney transplantation.* Cochrane Database of Systematic Reviews.

## License

No license file is currently included. Add one before any open-source distribution.
