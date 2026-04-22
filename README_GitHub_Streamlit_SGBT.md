# SGBT Streamlit deployment package

## Files
- `app.py`: Streamlit online risk calculator
- `train_export_sgbt.py`: local training and export script
- `requirements.txt`: deployment dependencies
- `sgbt_model_bundle.joblib`: trained deployment model bundle
- `sgbt_training_metrics.json`: internal validation metrics from the Python deployment model
- `sample_input.csv`: batch input template

## Recommended workflow
1. Keep `app.py`, `requirements.txt`, and `sgbt_model_bundle.joblib` in the GitHub repo root.
2. Push the repo to GitHub.
3. Deploy on Streamlit Community Cloud and select `app.py` as the entrypoint.
4. If you need to retrain, run:
   ```bash
   python train_export_sgbt.py --data SGBT_data.csv --outdir .
   ```
   Then commit the updated `sgbt_model_bundle.joblib`.

## Required input columns
`Subtype, ADL, GCS, NIHSS, FIB, Ddimer, CRP, UA, TG, Hcy`
