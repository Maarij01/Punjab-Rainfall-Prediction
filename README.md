# Punjab Rainfall Prediction — Connected Website

This package combines the user's uploaded trained artifacts with a Flask API and an aesthetic HTML/CSS/JavaScript frontend.

## Included real artifacts
- `data/processed/punjab_rainfall_clean.csv`: supplied by the user.
- `models/rain_classifier.joblib` and `models/rain_amount_regressor.joblib`: supplied by the user.
- `reports/model_metrics.json` and `reports/cleaning_report.json`: supplied by the user.
- `data/raw/punjab_rainfall_raw_reconstructed.csv`: raw-format export reconstructed from the supplied cleaned table. The original raw CSV was NOT included in the uploaded artifact ZIP, so this is not claimed to be the untouched original download.
- website : https://ram-see-spectacular-architects.trycloudflare.com

## Run locally (Windows)
1. Install Python 3.10+.
2. Extract the ZIP and open this folder in VS Code.
3. In the terminal:
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python app.py
   ```
4. Open https://ram-see-spectacular-architects.trycloudflare.com

## Deploy to Render
- Push this folder to GitHub.
- Create a Render Web Service connected to the repository.
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`
- Runtime: Python.
- The app binds via Gunicorn; no separate static hosting is needed.

## APIs
- `/api/cities`
- `/api/predict?city=Lahore`
- `/api/history?city=Lahore`
- `/api/metrics`
- `/api/cleaning`

## Model/data notes
The model uses the feature list stored in the user's notebook metrics. The website obtains forecast weather predictors from Open-Meteo and feeds those into the existing models. Forecast inputs are not the same as historical reanalysis training inputs, so live forecast performance should be validated independently. Model results are experimental and not official warnings.

The supplied metrics report:
- Classification accuracy: 0.9024
- Precision: 0.7041
- Recall: 0.7359
- F1: 0.7197
- Rainy-day regression MAE: 4.8641 mm
- Rainy-day regression RMSE: 8.1501 mm

These are the metrics in the uploaded report, not independently reproduced in this packaging step.
