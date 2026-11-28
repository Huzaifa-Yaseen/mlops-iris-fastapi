from pathlib import Path
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

artifact = joblib.load(Path(__file__).resolve().parent / 'model.joblib')
model = artifact['model']
classes = artifact['classes']
app = FastAPI(title='Iris Classification API', version='1.0.0', description='Predict an Iris flower species from four measurements in centimeters.')

class IrisInput(BaseModel):
    model_config = ConfigDict(extra='forbid', json_schema_extra={'example': {'sepal_length': 5.1, 'sepal_width': 3.5, 'petal_length': 1.4, 'petal_width': 0.2}})
    sepal_length: float = Field(gt=0, allow_inf_nan=False)
    sepal_width: float = Field(gt=0, allow_inf_nan=False)
    petal_length: float = Field(gt=0, allow_inf_nan=False)
    petal_width: float = Field(gt=0, allow_inf_nan=False)

@app.get('/')
def home():
    return {'message': 'Iris Classification API is running', 'documentation': '/docs'}

@app.get('/health')
def health():
    return {'status': 'healthy'}

@app.post('/predict')
def predict(data: IrisInput):
    features = [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]]
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    return {'prediction': classes[prediction], 'class_id': prediction, 'confidence': float(probabilities[prediction])}
