# Healthcare Disease Analysis & Prediction – Streamlit

## Files
- `app.py`: Streamlit application
- `ML_MODEL_D.pkl`: Your trained Random Forest model
- `scaler_params.json`: Reconstructed StandardScaler parameters from the notebook's training split
- `requirements.txt`: Python dependencies

## Run locally
1. Install Python 3.10 or 3.11.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the app:
   `streamlit run app.py`

## Deployment
Push these four files to a GitHub repository, then deploy the repository from
https://share.streamlit.io/ and choose `app.py` as the main file.

## Important model notes
The scaler parameters were rebuilt by applying the notebook's LabelEncoder mappings,
dropping `patient_id`, using `train_test_split(test_size=0.2, random_state=46)`, and
fitting StandardScaler on the training features. The app applies those saved mean/scale
parameters before calling the saved Random Forest model.

The notebook appears to have saved the Random Forest estimator with scikit-learn
1.7.2, so the requirements pin that version. The notebook also calls
`scaler.fit_transform(x_test)` for test data; this is not appropriate for evaluation.
For deployment, always use the scaler fitted on training data.

Educational use only; not for diagnosis or treatment decisions.

## Final app :- https://healthcare-disease-prediction-app-qbqnuobebrilszgskr9pad.streamlit.app/
