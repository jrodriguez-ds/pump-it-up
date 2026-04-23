# 💧 Pump it Up: Data Mining the Water Table

Predicting the operational status of water pumps in Tanzania — [DrivenData](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/) competition.

## Result

| Metric | Value |
|---|---|
| **Official score (best)** | **0.8264** |
| **Best submission** | S28 — Stacking RF + LightGBM (meta: Logistic Regression) |
| **Total submissions** | 30 documented iterations |

---

## Problem

Multiclass classification with three categories:

- `functional` — working pump (54.3% of dataset)
- `non functional` — broken pump (38.4%)
- `functional needs repair` — working but needs attention (7.3%)

The dataset contains ~59,400 records with approximately 40 variables covering geographic location, installation type, management structure, water quality and payment conditions.

---

## Process and key decisions

### 1. Exploration and data quality
- Detection of **zeros masking missing values** in critical variables: `construction_year`, `longitude`, `latitude`, `gps_height`, `population`
- Cardinality analysis and redundant variable identification (e.g. `payment` and `payment_type` with identical counts)
- Single-value variable detection (`recorded_by`) eliminated before modeling
- Interaction analysis between categorical variables using functionality rate variance as a proxy for predictive potential

### 2. Preprocessing
- Merging semantically equivalent categories (`rope pump` → `handpump`)
- Median imputation for numerical variables (robust to outliers) and `unknown` category for categoricals
- Binary feature extraction from high-missing columns (`has_name`, `has_scheme`)
- Removal of hierarchically redundant variables through cardinality ratio analysis

### 3. Feature Engineering
- `pump_age`: difference between registration year and construction year
- `qty_wpt`: `quantity_group × waterpoint_type` interaction — 3rd most important variable in final model
- 6 additional interactions evaluated and discarded for not improving official score

### 4. Encoding
- **Double-pass frequency encoding** for high-cardinality variables (`funder`, `installer`, `subvillage`, `ward`, `lga`)
- Alternatives evaluated: Smoothed Bayesian target encoding, sklearn TargetEncoder, native CatBoost encoding
- LabelEncoder for remaining categorical variables

### 5. Class imbalance handling
- `class_weight='balanced'` in Random Forest: improves recall on minority class without hurting overall accuracy
- SMOTEENN evaluated and discarded: `functional needs repair` recall rose to 0.86 but global accuracy dropped to 0.7356

### 6. Models evaluated

| Model | Official score |
|---|---|
| Random Forest (S23) | 0.8197 |
| LightGBM (S26) | 0.8187 |
| XGBoost (S25) | 0.8070 |
| CatBoost (S28) | 0.7817 |
| Extra Trees | 0.7996 |
| MLP | 0.7716 |
| Soft Voting RF+LightGBM (S27) | 0.8257 |
| **Stacking LR meta RF+LightGBM (S28)** | **0.8264** |
| Stacking RF meta (S29) | 0.8242 |

### 7. Final model: RF + LightGBM Stacking

RF and LightGBM have complementary feature importance profiles:
- **RF**: prioritizes local geographic variables (`longitude`, `latitude`)
- **LightGBM**: prioritizes `latitude` and `gps_height` — finer gradient over coordinates

Logistic Regression as meta-model learns when to trust each base learner more, outperforming the mechanical average of soft voting (+0.0007 improvement).

---

## Tech stack

- **Python**: pandas, numpy, scikit-learn, LightGBM
- **Models**: RandomForestClassifier, LGBMClassifier, StackingClassifier, VotingClassifier
- **Validation**: StratifiedKFold (5 folds)
- **Environment**: Jupyter / Google Colab

---

## Repository structure

```
pump-it-up/
├── pump_it_up_jrodriguez.ipynb   # Full notebook with complete process
└── README.md
```

> **Note on data:** Datasets are not included in this repository. They can be downloaded directly from the [competition page](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/data/) (free registration required).

---

## How to run

```bash
# 1. Clone the repository
git clone https://github.com/jrodriguez-ds/pump-it-up
cd pump-it-up

# 2. Install dependencies
pip install pandas numpy scikit-learn lightgbm imbalanced-learn matplotlib seaborn

# 3. Download data from DrivenData and place files in the same directory

# 4. Open the notebook
jupyter notebook pump_it_up_jrodriguez.ipynb
```

---

*Project developed as part of the Master's in Data Science, Big Data & Business Analytics — Universidad Complutense de Madrid.*
