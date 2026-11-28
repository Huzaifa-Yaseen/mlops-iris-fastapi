from pathlib import Path
import json
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent

def train():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {'model': 'RandomForestClassifier', 'training_samples': len(X_train), 'test_samples': len(X_test), 'test_accuracy': accuracy_score(y_test, predictions), 'classification_report': classification_report(y_test, predictions, target_names=iris.target_names, output_dict=True)}
    joblib.dump({'model': model, 'classes': iris.target_names.tolist()}, ROOT / 'model.joblib')
    (ROOT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    train()
