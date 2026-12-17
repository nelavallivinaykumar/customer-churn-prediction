# Customer Churn Predictor

This Streamlit app estimates the probability that a telecom customer will leave. The ZIP includes a trained Gradient Boosting model and the original CSV. You can run the app immediately after installing its dependencies.

## Run on macOS

Extract the ZIP, open Terminal in the extracted `customer_churn` folder and use Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [the local app](http://localhost:8501) if your browser does not open automatically. Choose **Predict Churn** to see the result. Press Control+C in Terminal to stop the app. For later runs, activate the same environment and repeat the final command.

## Update an existing Streamlit deployment

1. Extract the archive. Replace the files in the GitHub repository with the contents of the extracted folder. Keep `app.py`, `churn_model.pkl`, `customer_churn_dataset.csv` and `requirements.txt` together at the repository root.
2. Commit the files together. The old model file is incompatible with the updated app.
3. Use `app.py` as the entry point and Python 3.12 for deployment. Restart the app after the dependencies are installed.

The model and CSV are read from the directory containing `app.py`. Predictions work without a connection to GitHub. The **Explore Dataset** tab needs the CSV. Only load pickle files from a trusted source.

## What changed

The original app tried to open a GitHub webpage as a file. Its prediction form also created one-hot columns, while the model expected nine features with ordinal category codes. The original saved scaler covered only the last numeric column.

The updated training script saves the full preprocessing pipeline, classifier, target encoder and evaluation table together. It fits imputers, category mappings and scalers on the training split. The form sends the raw nine inputs through that same pipeline.

The original CSV has 2,015 rows. After dropping 14 exact duplicates, the 80/20 split used 1,600 training rows and 401 comparison rows. Gradient Boosting had the highest accuracy among eight classifiers at 72.6% on the comparison split. This split was also used to choose the model, so its score is an estimate for this demo.

## Check the app

With the virtual environment active, run the following command from the project folder.

```bash
python -m unittest -v test_app
```

The tests check Streamlit startup, both prediction outcomes, all 72 combinations of categorical inputs, and behavior when an asset is missing.

## Optional retraining

The bundled model is ready to use. To repeat the eight-model comparison and replace `churn_model.pkl`, install the extra training packages and run the script.

```bash
python -m pip install -r requirements-train.txt
python end_to_end_customer_churn.py
```

Add `--plots` to show the exploratory charts and confusion matrices. If macOS reports a missing `libomp.dylib` during training, install OpenMP with `brew install libomp` and retry. Restart Streamlit after rebuilding. If XGBoost or LightGBM wins a future comparison, add its dependency from `requirements-train.txt` to the deployment requirements as well.
