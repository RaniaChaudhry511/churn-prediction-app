# Credit Card Churn Prediction

A small Flask and static web application for predicting credit card customer churn using the supplied scikit-learn pipeline. The frontend collects customer account details and displays the model's churn probability.

## Project structure

```text
api/
  index.py                 Flask app and prediction endpoint
model/
  churn_pipeline.pkl       Trained scikit-learn pipeline (provide this file)
  model_meta.json          Feature order and clipping bounds (provide this file)
public/
  index.html               Prediction form
  script.js                Form submission and result display
  style.css                Responsive styling
requirements.txt
vercel.json
```

The model files are required at `model/churn_pipeline.pkl` and `model/model_meta.json`. They are loaded once when the Flask module starts; the metadata must include `feature_columns` and `clip_bounds`.

## Run locally

From the project root, install the dependencies:

```bash
pip install -r requirements.txt
```

Start the app using either command:

```bash
python api/index.py
```

or:

```bash
flask --app api/index.py run
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The API health check is at `/api/health`.

## Deploy to Vercel from GitHub

1. Commit and push this project to a GitHub repository, including the required model files if your repository and deployment policy permit them.
2. In Vercel, choose **Add New → Project**, import the GitHub repository, and keep the project root set to the repository root.
3. Vercel uses `vercel.json` to deploy the Python function and serve the frontend in `public/`. No build command is required.
4. Deploy, then check `/api/health` and submit the form on the deployed site.

The model files must be present in the deployed repository at the paths above. Do not commit credentials or other sensitive data.
