#P7 : ML Pipeline with Automated Feature Engineering and Model Selection

print("Practical 7 Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import sklearn

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline

from sklearn.compose import (
    ColumnTransformer,
    make_column_selector
)

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)

from sklearn.impute import SimpleImputer

from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif
)

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.svm import SVC

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    accuracy_score
)

print("Scikit-learn Version:", sklearn.__version__)

os.chdir(os.path.dirname(os.path.abspath(__file__)))

np.random.seed(42)


# ==========================================
# STEP 1: LOAD TITANIC DATASET
# ==========================================

print("\n===== LOADING DATASET =====")

path = "titanic.csv"

url = (
    "https://raw.githubusercontent.com/"
    "datasciencedojo/datasets/master/titanic.csv"
)

if os.path.exists(path):

    print("Loading Local Dataset...")

    df = pd.read_csv(path)

else:

    print("Downloading Titanic Dataset...", flush=True)

    df = pd.read_csv(url)

    df.to_csv(path, index=False)

print("Dataset Loaded Successfully!")

print("\nDataset Shape:", df.shape)

print("\nFirst Five Records:")

print(df.head().to_string())


# ==========================================
# STEP 2: DATASET ANALYSIS
# ==========================================

print("\n===== DATASET ANALYSIS =====")

print("Total Passengers:", len(df))

print("Total Columns:", len(df.columns))

print("\nMissing Values:")

print(
    df.isna().sum()[df.isna().sum() > 0]
)

print(
    "\nSurvival Rate:",
    round(df.Survived.mean(), 3)
)

print(
    "Total Survived:",
    df.Survived.sum()
)

print(
    "Total Died:",
    len(df) - df.Survived.sum()
)


# ==========================================
# STEP 3: TRAIN AND TEST SPLIT
# ==========================================

X = df.drop(
    columns=["Survived", "PassengerId"]
)

y = df["Survived"]

X_train, X_test, y_train, y_test = (
    train_test_split(

        X,

        y,

        test_size=0.2,

        stratify=y,

        random_state=42

    )
)

print("\n===== TRAINING AND TESTING DATA =====")

print("X_train:", X_train.shape)

print("X_test:", X_test.shape)

print("y_train:", y_train.shape)

print("y_test:", y_test.shape)


# ==========================================
# STEP 4: AUTOMATED FEATURE ENGINEERING
# ==========================================

print("\n===== FEATURE ENGINEERING =====")


def engineer_features(d):

    d = d.copy()

    # Extract Passenger Title

    d["Title"] = d["Name"].str.extract(

        r",\s*([^\.]+)\.",

        expand=False

    ).str.strip()

    d["Title"] = d["Title"].replace({

        "Mlle": "Miss",

        "Ms": "Miss",

        "Mme": "Mrs"

    })

    d.loc[

        ~d["Title"].isin(
            ["Mr", "Mrs", "Miss", "Master"]
        ),

        "Title"

    ] = "Rare"


    # Calculate Family Size

    d["FamilySize"] = (

        d["SibSp"] + d["Parch"] + 1

    )


    # Identify Passengers Travelling Alone

    d["IsAlone"] = (

        d["FamilySize"] == 1

    ).astype(int)


    # Calculate Fare Per Person

    d["FarePerPerson"] = (

        d["Fare"] / d["FamilySize"]

    )


    # Identify Cabin Availability

    d["HasCabin"] = (

        d["Cabin"].notna()

    ).astype(int)


    # Extract Deck Information

    d["Deck"] = (

        d["Cabin"].str[0].fillna("U")

    )


    # Extract Ticket Prefix

    d["TicketPrefix"] = (

        d["Ticket"].str.contains(
            r"[A-Za-z]",
            na=False
        )

    ).astype(int)


    # Identify Missing Age

    d["AgeMissing"] = (

        d["Age"].isna()

    ).astype(int)


    # Remove Unnecessary Columns

    return d.drop(

        columns=["Name", "Ticket", "Cabin"]

    )


fe = FunctionTransformer(engineer_features)

engineered_data = fe.fit_transform(X_train)

print("\nEngineered Features:")

print(
    engineered_data.head().to_string()
)

print("\nFeature Engineering Completed!")


# ==========================================
# STEP 5: DATA PREPROCESSING
# ==========================================

print("\n===== DATA PREPROCESSING =====")

numeric = make_column_selector(

    dtype_include=np.number

)

categorical = make_column_selector(

    dtype_exclude=np.number

)


# Numerical Preprocessing

numeric_pipeline = Pipeline([

    (
        "impute",
        SimpleImputer(strategy="median")
    ),

    (
        "scale",
        StandardScaler()
    )

])


# Categorical Preprocessing

categorical_pipeline = Pipeline([

    (
        "impute",
        SimpleImputer(
            strategy="most_frequent"
        )
    ),

    (
        "onehot",
        OneHotEncoder(

            handle_unknown="ignore",

            sparse_output=False

        )
    )

])


# Combine Preprocessing Pipelines

preprocess = ColumnTransformer([

    (
        "num",
        numeric_pipeline,
        numeric
    ),

    (
        "cat",
        categorical_pipeline,
        categorical
    )

])

print("Numerical Preprocessing Ready.")

print("Categorical Preprocessing Ready.")


# ==========================================
# STEP 6: BUILD MACHINE LEARNING PIPELINE
# ==========================================

print("\n===== BUILDING ML PIPELINE =====")

pipe = Pipeline([

    (
        "features",
        fe
    ),

    (
        "preprocess",
        preprocess
    ),

    (
        "select",
        SelectKBest(

            mutual_info_classif,

            k=15

        )
    ),

    (
        "model",
        LogisticRegression(
            max_iter=1000
        )
    )

])

print("ML Pipeline Created Successfully!")

print("\nPipeline Steps:")

for name, step in pipe.steps:

    print(name, ":", type(step).__name__)


# ==========================================
# STEP 7: AUTOMATED MODEL SELECTION
# ==========================================

print("\n===== AUTOMATED MODEL SELECTION =====")

param_grid = [

    # Logistic Regression

    {

        "model": [

            LogisticRegression(
                max_iter=2000
            )

        ],

        "model__C": [0.1, 1, 10],

        "select__k": [10, 15, "all"]

    },


    # Random Forest

    {

        "model": [

            RandomForestClassifier(
                random_state=42
            )

        ],

        "model__n_estimators": [200],

        "model__max_depth": [4, 6, None],

        "select__k": [15, "all"]

    },


    # Histogram Gradient Boosting

    {

        "model": [

            HistGradientBoostingClassifier(
                random_state=42
            )

        ],

        "model__learning_rate": [0.05, 0.1],

        "model__max_depth": [3, None],

        "select__k": [15, "all"]

    },


    # Support Vector Machine

    {

        "model": [

            SVC(

                probability=True,

                random_state=42

            )

        ],

        "model__C": [0.5, 1, 5],

        "model__gamma": ["scale"],

        "select__k": [15, "all"]

    },


    # K-Nearest Neighbors

    {

        "model": [

            KNeighborsClassifier()

        ],

        "model__n_neighbors": [5, 9, 15],

        "select__k": [10, 15]

    }

]


# Stratified 5-Fold Cross Validation

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)


# Grid Search

search = GridSearchCV(

    pipe,

    param_grid,

    cv=cv,

    scoring="accuracy",

    n_jobs=1,

    verbose=2

)

print("\nStarting GridSearchCV...", flush=True)

print("Evaluating 35 Model Configurations.")

print("Total Cross-Validation Fits: 175")

search.fit(X_train, y_train)

print("\nGrid Search Completed Successfully!")


# ==========================================
# STEP 8: DISPLAY BEST MODEL
# ==========================================

print("\n===== BEST MODEL RESULTS =====")

print(

    "Pipelines Evaluated:",

    len(search.cv_results_["params"]),

    "x 5 Folds"

)

print(

    "Best CV Accuracy:",

    round(search.best_score_, 4)

)

best_params = {

    k: (

        type(v).__name__

        if k == "model"

        else v

    )

    for k, v in search.best_params_.items()

}

print("\nBest Pipeline Parameters:")

for key, value in best_params.items():

    print(key, ":", value)


# ==========================================
# STEP 9: COMPARE ALL ALGORITHMS
# ==========================================

res = pd.DataFrame(
    search.cv_results_
)

res["algorithm"] = res["param_model"].apply(

    lambda m: type(m).__name__

)

best_per_algo = (

    res.sort_values(

        "mean_test_score",

        ascending=False

    )

    .groupby("algorithm")

    .head(1)

)

print("\n===== ALGORITHM COMPARISON =====")

print(

    best_per_algo[[

        "algorithm",

        "mean_test_score",

        "std_test_score"

    ]].round(4).to_string(index=False)

)


# Plot Algorithm Comparison

plt.figure(figsize=(9, 4))

plt.barh(

    best_per_algo["algorithm"],

    best_per_algo["mean_test_score"],

    xerr=best_per_algo["std_test_score"],

    color="tab:blue"

)

plt.xlim(0.7, 0.9)

plt.xlabel("5-Fold CV Accuracy")

plt.title(
    "Best Configuration of Each Algorithm"
)

plt.tight_layout()

plt.show()


# ==========================================
# STEP 10: EVALUATE BEST MODEL
# ==========================================

print("\n===== BEST MODEL EVALUATION =====")

best = search.best_estimator_

y_pred = best.predict(X_test)

test_accuracy = accuracy_score(

    y_test,

    y_pred

)

print(

    "Test Accuracy:",

    round(test_accuracy, 4)

)

print("\nClassification Report:")

print(

    classification_report(

        y_test,

        y_pred,

        target_names=["Died", "Survived"]

    )

)


# ==========================================
# STEP 11: CONFUSION MATRIX
# ==========================================

ConfusionMatrixDisplay.from_predictions(

    y_test,

    y_pred,

    display_labels=["Died", "Survived"],

    cmap="Blues"

)

plt.title("Titanic Survival Confusion Matrix")

plt.tight_layout()

plt.show()


# ==========================================
# STEP 12: DISPLAY SELECTED FEATURES
# ==========================================

print("\n===== SELECTED FEATURES =====")

names = (

    best.named_steps["preprocess"]

    .get_feature_names_out()

)

selected = names[

    best.named_steps["select"].get_support()

]

selected_features = [

    s.split("__", 1)[1]

    for s in selected

]

print(

    "Total Selected Features:",

    len(selected_features)

)

for i, feature in enumerate(

    selected_features,

    start=1

):

    print(f"{i}. {feature}")


# ==========================================
# STEP 13: SAVE TRAINED PIPELINE
# ==========================================

print("\n===== SAVING TRAINED PIPELINE =====")

model_path = "titanic_best_pipeline.joblib"

joblib.dump(

    best,

    model_path

)

print("Pipeline Saved Successfully!")

print(

    "Saved Model Path:",

    os.path.abspath(model_path)

)


# ==========================================
# STEP 14: PREDICT NEW PASSENGER
# ==========================================

print("\n===== NEW PASSENGER PREDICTION =====")

new_passenger = pd.DataFrame([{

    "Pclass": 1,

    "Name": "Doe, Mrs. Jane",

    "Sex": "female",

    "Age": 30,

    "SibSp": 1,

    "Parch": 0,

    "Ticket": "PC 17599",

    "Fare": 80.0,

    "Cabin": "C85",

    "Embarked": "C"

}])

print("\nPassenger Information:")

print(

    new_passenger.to_string(index=False)

)


# Load Saved Pipeline

loaded_model = joblib.load(model_path)

prediction = loaded_model.predict(

    new_passenger

)[0]

probability = loaded_model.predict_proba(

    new_passenger

)[0, 1]

print(

    "\nSurvival Probability:",

    round(probability, 3)

)

print(

    f"Survival Percentage: "

    f"{probability * 100:.2f}%"

)

print(

    "Prediction:",

    "Survived" if prediction == 1 else "Died"

)


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("Dataset: Titanic")

print("Total Passengers:", len(df))

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("Algorithms Evaluated: 5")

print(

    "Pipeline Configurations:",

    len(search.cv_results_["params"])

)

print("Cross-Validation Folds: 5")

print(

    "Best Model:",

    type(best.named_steps["model"]).__name__

)

print(

    f"Best CV Accuracy: "

    f"{search.best_score_ * 100:.2f}%"

)

print(

    f"Test Accuracy: "

    f"{test_accuracy * 100:.2f}%"

)

print(

    "Selected Features:",

    len(selected_features)

)

print(

    f"New Passenger Survival Probability: "

    f"{probability * 100:.2f}%"

)

print("Saved Pipeline:", model_path)

print("\n===================================")

print("\nPractical 7 Completed Successfully!")
