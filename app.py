from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
import pickle
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import numpy as np

app = FastAPI()

MODEL_PATH = "model.pkl"

@app.get("/", response_class=HTMLResponse)
def home():
    with open("index.html", "r") as f:
        return f.read()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/train")
def train_model():
    iris = load_iris()
    X, y = iris.data, iris.target

    clf = RandomForestClassifier()
    clf.fit(X, y)

    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(clf, fh)
    return {"message": "Model trained successfully"}

@app.post("/predict")
def predict(data: dict):
    try:
        with open(MODEL_PATH, "rb") as fh:
            model = pickle.load(fh)
    except Exception:
        return {"error": "Model not trained yet"}

    arr = np.array([
        data["sepal_length"],
        data["sepal_width"],
        data["petal_length"],
        data["petal_width"]
    ]).reshape(1, -1)

    pred = model.predict(arr)
    return {"prediction": int(pred[0])}
