# Tornado Property Damage Prediction

**Team:** Hannah Williamson and Garrett Helms  
**Project:** AAI 3303 - Machine Learning 1, Fall 2026

## Problem statement

Can information available at the onset of a tornado predict whether its reported property damage will reach $100,000? Tornadoes vary substantially in their damage, and identifying historical patterns may help researchers and emergency management professionals understand risk. This is a binary classification study, not an operational warning system or a model that predicts whether a tornado will occur.

## Dataset

The data come from the [NOAA National Centers for Environmental Information (NCEI) Storm Events Database](https://www.ncei.noaa.gov/stormevents/). The cleaned project dataset contains 21,892 tornado records from 2007–2024 and 16 fields. The processed dataset is included at [`data/processed/cleaned.csv`](data/processed/cleaned.csv), so no separate data download is required to reproduce the modeling results.

| Class | Definition | Records | Share |
|---|---|---:|---:|
| Low damage (0) | Below $100,000 | 16,609 | 75.87% |
| High damage (1) | $100,000 or more | 5,283 | 24.13% |

| Field(s) | Description and use |
|---|---|
| `YEAR`, `MONTH_NAME`, `BEGIN_HOUR` | Timing of the tornado; model inputs |
| `STATE`, `WFO` | State and Weather Forecast Office; model inputs |
| `BEGIN_LAT`, `BEGIN_LON` | Starting coordinates; model inputs |
| `TOR_LENGTH`, `TOR_WIDTH`, `DURATION_MINUTES` | Final path length, width and duration; excluded from model inputs |
| `BEGIN_RANGE`, `BEGIN_AZIMUTH` | Recorded beginning range and direction; excluded from model inputs |
| `END_LAT`, `END_LON` | Ending coordinates; excluded from model inputs |
| `PROPERTY_DAMAGE_USD` | Reported property damage in nominal USD; used for label definition, not as a predictor |
| `HIGH_PROPERTY_DAMAGE` | Binary target: 1 if reported property damage is at least $100,000, otherwise 0 |

**Data license and attribution:** NOAA-produced federal data are generally in the U.S. public domain; the Storm Events Database [metadata and use constraints](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc:C00510/html) require source attribution and note that some observations originate from third parties or may be unverified. The source does not assign a separate Creative Commons license to this dataset in its metadata. See the [NCEI Open Data Policy](https://www.ncei.noaa.gov/sites/default/files/2023-12/NCEI%20PD-10-2-02%20-%20Open%20Data%20Policy%20Signed.pdf). The processed CSV is the team's cleaned version of the source data.

## Approach

We investigated class imbalance, outliers, correlations and potential leakage. The final modeling pipeline uses median imputation, standardization, one-hot encoding, cyclical hour features, and the distance to the nearest of a set of reference metropolitan locations as an approximate exposure feature. The fitted preprocessing steps are learned only from training observations within each fold.

The development set contains 16,968 records from 2007–2020; the held-out test set contains 4,924 records from 2021–2024. We compared a majority-class baseline with Logistic Regression, Linear SVM, Random Forest and Histogram Gradient Boosting using chronological, state-grouped and stratified random cross-validation. We selected models using chronological F1 and tuned Random Forest and Linear SVM with grid search. The final Random Forest uses 100 trees, maximum depth 10, minimum leaf size 5, balanced class weights and random seed 42. The original nominal-dollar target was retained after an inflation sensitivity analysis.

## Key results

### Chronological cross-validation (development data)

| Model | Accuracy | Precision | Recall | High-damage F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.7806 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.7701 | 0.4134 | 0.1012 | 0.1476 | 0.6865 |
| Linear SVM | 0.7682 | 0.4071 | 0.1136 | 0.1647 | 0.6835 |
| Random Forest | 0.7643 | 0.3973 | 0.1262 | 0.1881 | 0.6744 |
| Histogram Gradient Boosting | 0.7680 | 0.4000 | 0.0792 | 0.1228 | 0.6914 |
| Tuned Linear SVM | 0.6348 | 0.3240 | 0.6179 | 0.4243 | 0.6858 |
| **Tuned Random Forest** | **0.6140** | **0.3216** | **0.6874** | **0.4374** | **0.6826** |

The tuned Random Forest had the highest mean chronological F1 (standard deviation 0.0528). The majority baseline had high accuracy but identified none of the high-damage cases. Tuning improved minority-class recall and F1, at the cost of precision and accuracy. The tuned cross-validation scores are model-selection estimates, not independent test scores.

![Model comparison by chronological cross-validation F1](reports/figures/model_comparison.png)

### Final held-out test (2021–2024)

| Metric | Tuned Random Forest |
|---|---:|
| Accuracy | 0.62 |
| High-damage precision | 0.31 |
| High-damage recall | 0.56 |
| High-damage F1 | 0.40 |
| ROC-AUC | 0.6490 |

The model detected approximately 56% of the actual high-damage events, but only about 31% of predicted high-damage events were correct. The lower recall on the held-out years suggests limited temporal generalization. Longitude, distance to a reference metropolitan location and latitude were among the strongest geographic predictors, but location alone does not capture intensity or actual property exposure.

![Final holdout confusion matrix](reports/figures/test_confusion_matrix.png)

![Random Forest feature importance](reports/figures/feature_importance.png)

## Reproduce the results

**Python:** 3.14.7. Package versions are listed in [`requirements.txt`](requirements.txt). The full modeling workflow starts from the committed processed CSV; the historical milestone notebooks are not prerequisites.

1. Clone the repository and enter its root:

   ```bash
   git clone https://github.com/will2499/ML-Project.git
   cd ML-Project
   ```

2. Create a virtual environment with the Python version listed above and install dependencies:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output reproduced.ipynb main_notebook.ipynb
   ```

   macOS/Linux:

   ```bash
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output reproduced.ipynb main_notebook.ipynb
   ```

3. Open `reproduced.ipynb` and inspect the final test section. The expected results are an F1 of approximately 0.40 and ROC-AUC of approximately 0.6490 on 4,924 test records. The notebook also generates the trained models in `models/` and the plots in `reports/figures/`. The full workflow performs cross-validation and grid search, so runtime depends on the computer. Small numerical differences across platforms are possible.

Alternatively, open [`main_notebook.ipynb`](main_notebook.ipynb) in VS Code or Jupyter, select the environment created above, and use Restart Kernel and Run All. No manual edits to the dataset path or model settings should be necessary.

**Reproducibility verification:** The final repository was cloned into a separate directory and tested using a newly created Python 3.14.7 virtual environment. All required dependencies were installed from `requirements.txt`, and `main_notebook.ipynb` was executed from beginning to end without manual code modifications. The reproduced results matched the original reported metrics, including a high-damage F1-score of 0.40 and a ROC-AUC of 0.6489562283828683.

## Ethics, risks and limitations

- **Leakage:** Reported damage, final path length, width, duration and ending coordinates were excluded as predictors because they are not fully available at tornado onset. The test years were reserved for final evaluation. Some reported onset coordinates and WFO fields may also be revised after the event; their real-time availability would need verification before deployment.
- **Geographic and reporting bias:** Regional variation in property values, infrastructure, population density and reporting quality may influence the target. The model may generalize poorly to rural or underrepresented locations. State-grouped and chronological validation help assess, but cannot eliminate, these issues.
- **Inflation and exposure:** A fixed nominal damage threshold changes in real value over time. Distance to a set of cities is not a direct measure of population density or property exposure. The model lacks reliable onset-time intensity and exposure features.
- **Consequences of mistakes:** False negatives could underestimate risk; false positives could lead to inefficient resource allocation. The model's low precision and imperfect recall make it inappropriate for independent emergency decisions, warnings, insurance eligibility or public safety decisions. The model's scores have not been established as calibrated probabilities.

## Team contributions

- **Hannah Williamson:** Exploratory data analysis, preprocessing and feature revisions in response to milestone feedback, model comparison and evaluation, and presentation of results and limitations.
- **Garrett Helms:** Initial cleaned dataset, preprocessing revisions, modeling, error analysis and interpretation.
- **Both:** Project decisions, feature selection, model development and validation, documentation and final presentation. Work was shared collaboratively.

## Additional materials

- [Exploratory data analysis](notebooks/01_eda.ipynb)
- [Preprocessing milestone](notebooks/02_preprocessing.ipynb) (historical random split; superseded by final chronological approach)
- [Final modeling and evaluation](notebooks/03_modeling.ipynb)
- [Reusable preprocessing code](src/preprocessing.py)
- [Data documentation](data/README.md)
- [Saved models](models/)
- [Presentation](slides/presentation.pdf)
- [Results figures](reports/figures/)
