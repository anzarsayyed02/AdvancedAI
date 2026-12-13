#P9 : Deploying an ML Model using Containerization and Cloud Services

print("Practical 9 Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import sys
import time
import json
import subprocess
import textwrap
import webbrowser

import joblib
import requests
import sklearn
import numpy as np

from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

print("Scikit-learn Version:", sklearn.__version__)

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# STEP 1: LOAD IRIS DATASET
# ==========================================

print("\n===== LOADING IRIS DATASET =====")

iris = load_iris()

print("Dataset Loaded Successfully!")

print("Total Records:", len(iris.data))

print("Total Features:", len(iris.feature_names))

print("Target Classes:", iris.target_names)

print("\nFeature Names:")

for feature in iris.feature_names:

    print(feature)


# ==========================================
# STEP 2: TRAIN AND TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = (
    train_test_split(

        iris.data,

        iris.target,

        test_size=0.2,

        stratify=iris.target,

        random_state=1

    )
)

print("\n===== DATASET INFORMATION =====")

print("Training Data:", X_train.shape)

print("Testing Data:", X_test.shape)


# ==========================================
# STEP 3: TRAIN RANDOM FOREST MODEL
# ==========================================

print("\n===== TRAINING RANDOM FOREST =====")

model = Pipeline([

    (
        "scale",
        StandardScaler()
    ),

    (
        "clf",

        RandomForestClassifier(

            n_estimators=200,

            random_state=1

        )
    )

])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(

    y_test,

    y_pred

)

print("Model Training Completed!")

print(

    f"Test Accuracy: {accuracy:.4f}"

)

print(

    f"Test Accuracy Percentage: "

    f"{accuracy * 100:.2f}%"

)


# ==========================================
# STEP 4: SAVE TRAINED MODEL
# ==========================================

print("\n===== SAVING TRAINED MODEL =====")

os.makedirs(

    "iris_app",

    exist_ok=True

)

joblib.dump(

    {

        "model": model,

        "classes": list(iris.target_names),

        "version": "1.0.0"

    },

    "iris_app/model.joblib"

)

print("Model Saved Successfully!")

print(

    "Model File Size:",

    os.path.getsize(
        "iris_app/model.joblib"
    ),

    "bytes"

)


# ==========================================
# STEP 5: CREATE FASTAPI APPLICATION
# ==========================================

print("\n===== CREATING FASTAPI APPLICATION =====")

app_code = '''

from contextlib import asynccontextmanager
from typing import List

import joblib
import numpy as np

from fastapi import FastAPI, HTTPException

from pydantic import BaseModel, Field


bundle = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    bundle.update(
        joblib.load("model.joblib")
    )

    yield


app = FastAPI(

    title="Iris Species Classifier",

    version="1.0.0",

    lifespan=lifespan

)


class Flower(BaseModel):

    sepal_length: float = Field(
        ..., gt=0, examples=[5.1]
    )

    sepal_width: float = Field(
        ..., gt=0, examples=[3.5]
    )

    petal_length: float = Field(
        ..., gt=0, examples=[1.4]
    )

    petal_width: float = Field(
        ..., gt=0, examples=[0.2]
    )


class Batch(BaseModel):

    flowers: List[Flower]


@app.get("/health")
def health():

    return {

        "status": "ok",

        "model_version": bundle.get("version")

    }


def _predict(flowers):

    X = np.array([

        [

            f.sepal_length,

            f.sepal_width,

            f.petal_length,

            f.petal_width

        ]

        for f in flowers

    ])

    proba = bundle["model"].predict_proba(X)

    return [

        {

            "species": bundle["classes"][
                int(p.argmax())
            ],

            "confidence": round(
                float(p.max()), 3
            )

        }

        for p in proba

    ]


@app.post("/predict")
def predict(flower: Flower):

    return _predict([flower])[0]


@app.post("/predict_batch")
def predict_batch(batch: Batch):

    if not batch.flowers:

        raise HTTPException(

            status_code=400,

            detail="empty batch"

        )

    return {

        "predictions": _predict(batch.flowers)

    }

'''

with open(

    "iris_app/main.py",

    "w",

    encoding="utf-8"

) as f:

    f.write(

        textwrap.dedent(app_code).lstrip()

    )

print("FastAPI Application Created Successfully!")

print("\nAvailable API Endpoints:")

print("GET  /health")

print("POST /predict")

print("POST /predict_batch")

print("GET  /docs")


# ==========================================
# STEP 6: CREATE REQUIREMENTS FILE
# ==========================================

print("\n===== CREATING REQUIREMENTS FILE =====")

requirements = f"""fastapi>=0.110
uvicorn[standard]>=0.29
scikit-learn=={sklearn.__version__}
joblib>=1.3
numpy>=1.26
"""

with open(

    "iris_app/requirements.txt",

    "w"

) as f:

    f.write(requirements)

print("requirements.txt Created!")

print(requirements)


# ==========================================
# STEP 7: CREATE DOCKERFILE
# ==========================================

print("\n===== CREATING DOCKERFILE =====")

dockerfile = """# Dockerfile

FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY main.py model.joblib ./

ENV PORT=8080

EXPOSE 8080

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
"""

with open(

    "iris_app/Dockerfile",

    "w"

) as f:

    f.write(dockerfile)

print("Dockerfile Created Successfully!")

print(dockerfile)


# Create Docker Ignore File

dockerignore = (
    "__pycache__/\n"
    "*.ipynb\n"
    ".ipynb_checkpoints/\n"
    "*.log\n"
)

with open(

    "iris_app/.dockerignore",

    "w"

) as f:

    f.write(dockerignore)

print(".dockerignore Created!")


# ==========================================
# DISPLAY GENERATED FILES
# ==========================================

print("\n===== GENERATED PROJECT FILES =====")

for filename in sorted(

    os.listdir("iris_app")

):

    print(filename)


# ==========================================
# STEP 8: START LOCAL API SERVER
# ==========================================

print("\n===== STARTING LOCAL API SERVER =====")

BASE = "http://127.0.0.1:8000"

server = subprocess.Popen(

    [

        sys.executable,

        "-m",

        "uvicorn",

        "main:app",

        "--host",

        "127.0.0.1",

        "--port",

        "8000"

    ],

    cwd="iris_app"

)

try:

    ready = False

    for _ in range(60):

        if server.poll() is not None:

            raise RuntimeError(
                "Uvicorn server failed to start."
            )

        try:

            response = requests.get(

                f"{BASE}/health",

                timeout=1

            )

            if response.ok:

                ready = True

                break

        except requests.RequestException:

            pass

        time.sleep(0.5)

    if not ready:

        raise RuntimeError(
            "API server did not become ready."
        )

    print("\nAPI Server Started Successfully!")


    # ======================================
    # STEP 9: HEALTH CHECK
    # ======================================

    print("\n===== API HEALTH CHECK =====")

    health = requests.get(

        f"{BASE}/health",

        timeout=10

    )

    health.raise_for_status()

    print("GET /health ->")

    print(

        json.dumps(

            health.json(),

            indent=4

        )

    )


    # ======================================
    # STEP 10: SINGLE PREDICTION
    # ======================================

    print("\n===== SINGLE FLOWER PREDICTION =====")

    sample = {

        "sepal_length": 6.7,

        "sepal_width": 3.0,

        "petal_length": 5.2,

        "petal_width": 2.3

    }

    print("Input Data:")

    print(json.dumps(sample, indent=4))

    response = requests.post(

        f"{BASE}/predict",

        json=sample,

        timeout=10

    )

    response.raise_for_status()

    print("\nPOST /predict ->")

    print(

        json.dumps(

            response.json(),

            indent=4

        )

    )


    # ======================================
    # STEP 11: BATCH PREDICTION
    # ======================================

    print("\n===== BATCH PREDICTION =====")

    batch = {

        "flowers": [

            {

                "sepal_length": 5.1,

                "sepal_width": 3.5,

                "petal_length": 1.4,

                "petal_width": 0.2

            },

            {

                "sepal_length": 5.9,

                "sepal_width": 2.8,

                "petal_length": 4.4,

                "petal_width": 1.3

            },

            {

                "sepal_length": 7.7,

                "sepal_width": 2.6,

                "petal_length": 6.9,

                "petal_width": 2.3

            }

        ]

    }

    batch_response = requests.post(

        f"{BASE}/predict_batch",

        json=batch,

        timeout=10

    )

    batch_response.raise_for_status()

    print("POST /predict_batch ->")

    for i, p in enumerate(

        batch_response.json()["predictions"],

        start=1

    ):

        print(f"Flower {i}:", p)


    # ======================================
    # STEP 12: INVALID INPUT TEST
    # ======================================

    print("\n===== INVALID INPUT TEST =====")

    bad = requests.post(

        f"{BASE}/predict",

        json={

            "sepal_length": -1,

            "sepal_width": 3

        },

        timeout=10

    )

    print("HTTP Status Code:", bad.status_code)

    print(

        "Error Message:",

        bad.json()["detail"][0]["msg"]

    )


    # ======================================
    # STEP 13: API LATENCY TEST
    # ======================================

    print("\n===== API PERFORMANCE TEST =====")

    print(

        "Sending 200 Prediction Requests...",

        flush=True

    )

    t = time.time()

    for i in range(200):

        result = requests.post(

            f"{BASE}/predict",

            json=sample,

            timeout=10

        )

        result.raise_for_status()

        if (i + 1) % 50 == 0:

            print(

                f"Completed {i + 1}/200 Requests"

            )

    latency = (

        (time.time() - t) / 200 * 1000

    )

    print(

        f"Average API Latency: {latency:.2f} ms"

    )


    # ======================================
    # FINAL LOCAL RESULTS
    # ======================================

    print("\n========== FINAL RESULTS ==========")

    print("Dataset: Iris")

    print("Model: Random Forest")

    print("Total Records:", len(iris.data))

    print(

        f"Test Accuracy: {accuracy * 100:.2f}%"

    )

    print("Model Version: 1.0.0")

    print("API Health Status: OK")

    print("Single Prediction: Successful")

    print("Batch Prediction: Successful")

    print("Invalid Input HTTP Code:", bad.status_code)

    print(

        f"Average Latency: {latency:.2f} ms"

    )

    print("Dockerfile: Created")

    print("Requirements File: Created")

    print("Cloud Deployment: Pending")

    print("\nSwagger UI:", f"{BASE}/docs")

    print("\nOpening Swagger UI in Browser...")

    webbrowser.open(f"{BASE}/docs")

    print("\nLocal API Testing Completed!")

    input(

        "\nTake screenshots and press ENTER "

        "to stop the server..."

    )

finally:

    server.terminate()

    try:

        server.wait(timeout=10)

    except subprocess.TimeoutExpired:

        server.kill()

        server.wait()

    print("\nLocal Server Stopped Successfully!")

print("\nPractical 9 Local Python Steps Completed!")

print("Docker and Cloud Deployment Steps Remaining.")
