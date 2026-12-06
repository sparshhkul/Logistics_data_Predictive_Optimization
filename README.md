![Logistics Predictive Modeling & Optimization](assets/logistics-model-evaluation-v6.svg)

# Logistics Predictive Modeling & Optimization

A shipping-duration prediction case study comparing regression models on a chronological holdout. Developed during YuvaIntern Week 4 to explore how machine learning can support logistics planning.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit-learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-2563EB?style=flat-square&logo=python&logoColor=white)

## Model performance

**Random Forest** achieved the lowest observed holdout RMSE across the compared models.

| Model | MAE (days) | RMSE (days) | R² |
|---|---:|---:|---:|
| **Random Forest** | **0.986** | **1.267** | **0.386** |
| Tuned Decision Tree | 1.004 | 1.285 | 0.368 |
| Decision Tree | 1.009 | 1.303 | 0.350 |
| Linear Regression | 1.038 | 1.327 | 0.325 |
| Median baseline | 1.393 | 1.690 | -0.094 |

Random Forest's observed RMSE was approximately **25% lower than the median baseline** on this holdout. These are retrospective results, not a forecast of live performance.

[Model comparison CSV](reports/model_comparison.csv) · [Experiment summary](reports/model_summary.json) · [Full project report](Week4_Logistics_Predictive_Optimization_Report.docx)

## Evaluation visuals

| Model comparison | Actual vs. predicted |
|---|---|
| ![RMSE comparison](outputs/figures/01_model_comparison_rmse.png) | ![Actual versus predicted shipping duration](outputs/figures/02_actual_vs_predicted.png) |
| Residual distribution | Feature importance |
| ![Residual distribution](outputs/figures/03_residual_distribution.png) | ![Feature importance](outputs/figures/04_feature_importance.png) |

## Experimental design

| Component | Details |
|---|---|
| Dataset | DataCo Logistics; 180,519 records, 45 columns |
| Target | Actual shipping duration in days |
| Split | 144,415 earlier records; 36,104 later holdout records |
| Fit sample | 60,000 evenly spaced records from the earlier period |
| Tuning | Decision Tree with time-series cross-validation |
| Leakage control | Excludes delivery status, shipping date, late-delivery risk, delay and delayed flag |

The chronological split better reflects forecasting from earlier observations than a random split. Scheduled shipping duration is retained as a generally known order-time feature; real deployment requires confirming availability of all features.

## Repository guide

| Location | Purpose |
|---|---|
| [src/train_model.py](src/train_model.py) | Training and evaluation workflow |
| [reports/](reports/) | Metrics, feature importance and shipping-mode summaries |
| [outputs/](outputs/) | Evaluation plots and predictions |
| [models/](models/) | Saved preprocessing/model pipeline |
| [requirements.txt](requirements.txt) | Python dependencies |

## Run locally

Use Python 3.10 or newer.

```bash
git clone https://github.com/sparshhkul/Logistics_data_Predictive_Optimization.git
cd Logistics_data_Predictive_Optimization
python -m venv .venv
# Activate .venv (Windows: .venv\\Scripts\\activate; macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/train_model.py
```

## Business application and limitations

Use predictions as a decision-support signal for workload planning and prioritizing manual reviews. Monitor errors across shipment modes and regions. The final holdout was used to compare and select models; an independent future test would be needed for unbiased deployment evaluation. Actual route and cost optimization requires road distances, traffic, carrier pricing, vehicle capacity and delivery constraints. No real cost savings or causal impact are claimed.

## Related work

[Logistics intelligence](https://github.com/sparshhkul/Logistics_Analysis) · [Exploratory visual analytics](https://github.com/sparshhkul/Logistic_EDA_-_visualization)

---

**Sparsh Kulshrestha** · MCA · Applied data & AI

[GitHub profile](https://github.com/sparshhkul) · [LinkedIn](https://www.linkedin.com/in/sparsh-kulshrestha-95555124a)
