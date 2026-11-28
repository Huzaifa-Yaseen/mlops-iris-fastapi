# MLOps Class Task — Iris Flower Classification API

A trained Random Forest model served through FastAPI and packaged with Docker for Render. This is a classroom demonstration, not a production service.

## Model
The built-in scikit-learn Iris dataset has 150 samples and four measurements in centimeters. A stratified 80/20 split (seed 42) produces 120 training and 30 testing samples. The held-out accuracy is 90%. See `metrics.json` for the full report. `model.joblib` is already trained; no retraining is required. Only load trusted joblib files.

## Windows local testing (CMD)
Install Python 3.13 first, then open CMD in this folder:

```cmd
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs. In a second CMD in the same folder, activate the environment and run `python test_api.py`.
To retrain optionally: `python train_model.py`.

## Docker (optional local verification)
With Docker Desktop running:

```cmd
docker build -t mlops-iris .
docker run --rm -p 8000:10000 mlops-iris
```
Open http://localhost:8000/docs. The container uses the PORT environment variable or 10000 by default. The Docker build was not run in the preparation environment because Docker was unavailable; the API was tested directly with Uvicorn.

## Deploy on Render
1. Create a GitHub repository and upload the extracted project files at its root (not the ZIP itself). Commit the files.
2. Sign in at https://dashboard.render.com/ with GitHub, choose New > Web Service, connect the repository.
3. Name: mlops-iris-api (or another unique name); branch: main; language/runtime: Docker; instance: Free. Leave root directory blank if files are at the repository root. Dockerfile path: ./Dockerfile. No custom start command needed. Health check path: /health.
4. Deploy and inspect the logs. Copy the actual onrender.com URL when live. Free services sleep after 15 minutes idle; the first request can take about a minute.
5. Open your actual URL with /docs appended, expand POST /predict, click Try it out, paste the sample below, then Execute.
6. Optionally run `python test_api.py https://YOUR-ACTUAL-SERVICE.onrender.com` in your activated local environment.

Official guide: https://render.com/docs/docker

## Sample prediction JSON
```json
{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}
```
Expected HTTP 200 with prediction `setosa`, class_id 0 and confidence 1.0 (model-estimated probability, not a guarantee).

## Submission
- Actual public Render URL
- Actual Swagger URL ending in /docs
- Screenshot of deployed prediction showing HTTP 200
- Optional GitHub repository link

The local_test_results.txt file records real local HTTP tests, not live deployment evidence. Render deployment and final screenshot remain to be completed by the account owner.
