# Predictive Inventory Stockout Alerter

CMP-X316-0 AI Implementation and Impact in Software Engineering, Coursework 2 (project option 4).

A machine learning pipeline and web application that predicts whether a product will have a serious stockout
(8 or more hours out of stock between 6am and 10pm) on at least one of the next 3 days, and turns the prediction into a
risk level and reorder recommendation.

## Data

| | Link |
|---|---|
| Original dataset (FreshRetailNet-50K, CC BY 4.0) | https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K |
| Dataset paper | https://arxiv.org/abs/2505.16319 |
| Processed dataset (`train_processed.csv`, `test_processed.csv`) | https://github.com/lybaa786/stockout-alerter/tree/main/data |
| Code repository | https://github.com/lybaa786/stockout-alerter |

The processed CSV files are not inside this ZIP (as the brief asks for links). Either download them into `data/`, or
regenerate them by running `notebooks/data_processing.ipynb`, which downloads the original dataset automatically.

## Folder structure

```
report/      Report (PDF)
notebooks/   data_processing.ipynb  -> cleaning, target, features, visualisation, split, scaling
             model_training.ipynb   -> 3 models, tuning, time-aware k-fold CV, evaluation, extra analysis
app/         api.py (FastAPI model service), app.py (Flask web app), templates/, saved model files
requirements.txt
```

## How to run

1. Create an environment and install the packages (Python 3.12 or newer):
   ```
   python -m venv venv
   venv\Scripts\activate          (Windows)   or   source venv/bin/activate   (Mac/Linux)
   pip install -r requirements.txt
   ```
2. Run the notebooks in order: `data_processing.ipynb`, then `model_training.ipynb` (Run All in each).
   Skip this step if you only want to run the app: the trained model is already in `app/`.
3. Start the model API (first terminal):
   ```
   cd app
   uvicorn api:app --port 8000
   ```
4. Start the web app (second terminal):
   ```
   cd app
   python app.py
   ```
5. Open http://127.0.0.1:5000 and log in with one of the demo accounts:

   | Username | Password |
   |---|---|
   | manager | stock123 |
   | staff | retail123 |

The API's interactive documentation is at http://127.0.0.1:8000/docs.

To run the automated checks (authentication, validation, error handling, business rules, API output), keep the API
running and use a third terminal: `cd app` then `python test_app.py`.

## Results in brief

Time-based test set (28,512 rows, 35.5% positive):

| Model | Precision | Recall | F1 | Test AUC |
|---|---|---|---|---|
| Logistic Regression | 0.443 | 0.473 | 0.458 | 0.609 |
| Random Forest (deployed) | 0.455 | 0.578 | 0.509 | 0.634 |
| Gradient Boosting | 0.403 | 0.818 | 0.540 | 0.629 |

Random Forest was selected on cross-validated AUC. See the report for the full analysis.

## Notes

- Demo passwords and the secret key in `app/app.py` are for demonstration only.
- AI use is declared in the report.
