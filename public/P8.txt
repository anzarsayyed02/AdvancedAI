#P8 : Hyperparameter Tuning using Bayesian Optimization and Evolutionary Algorithms

print("Practical 8 Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import deap

from deap import base, creator, tools, algorithms

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.ensemble import GradientBoostingClassifier

from scipy.stats import randint, uniform, loguniform

print("Optuna Version:", optuna.__version__)

print("DEAP Version:", deap.__version__)

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)

random.seed(0)
np.random.seed(0)


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

print("\n===== LOADING DATASET =====")

data = load_breast_cancer()

print("Dataset Loaded Successfully!")

print("Dataset: Breast Cancer Wisconsin")

print("Total Records:", len(data.data))

print("Total Features:", len(data.feature_names))

print("Target Classes:", data.target_names)


# ==========================================
# STEP 2: TRAIN AND TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = (
    train_test_split(

        data.data,

        data.target,

        test_size=0.25,

        stratify=data.target,

        random_state=0

    )
)

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=0

)

print("\n===== DATASET INFORMATION =====")

print("Training Data:", X_train.shape)

print("Testing Data:", X_test.shape)

print("Cross-Validation Folds: 5")


# ==========================================
# CROSS-VALIDATION SCORE FUNCTION
# ==========================================

def cv_score(params):

    model = GradientBoostingClassifier(

        random_state=0,

        **params

    )

    return cross_val_score(

        model,

        X_train,

        y_train,

        cv=cv,

        scoring="accuracy",

        n_jobs=1

    ).mean()


# ==========================================
# TEST SCORE FUNCTION
# ==========================================

def test_score(params):

    model = GradientBoostingClassifier(

        random_state=0,

        **params

    )

    model.fit(X_train, y_train)

    return model.score(X_test, y_test)


summary = []


# ==========================================
# STEP 3: DEFAULT MODEL
# ==========================================

print("\n===== DEFAULT MODEL =====")

print("Training Default Model...", flush=True)

default_cv = cv_score({})

default_test = test_score({})

summary.append((

    "Default parameters",

    1,

    default_cv,

    default_test,

    0.0

))

print(

    f"Default CV Accuracy: {default_cv:.4f}"

)

print(

    f"Default Test Accuracy: {default_test:.4f}"

)


# ==========================================
# PART A: GRID SEARCH
# ==========================================

print("\n===== PART A: GRID SEARCH =====")

print("Evaluating 27 Configurations...", flush=True)

t = time.time()

grid = GridSearchCV(

    GradientBoostingClassifier(
        random_state=0
    ),

    {

        "n_estimators": [50, 150, 300],

        "learning_rate": [0.01, 0.1, 0.3],

        "max_depth": [2, 3, 5]

    },

    cv=cv,

    scoring="accuracy",

    n_jobs=1,

    verbose=1

)

grid.fit(X_train, y_train)

grid_time = time.time() - t

grid_test = grid.score(X_test, y_test)

summary.append((

    "Grid search",

    len(grid.cv_results_["params"]),

    grid.best_score_,

    grid_test,

    grid_time

))

print("\nGrid Search Completed!")

print("Best Parameters:", grid.best_params_)

print(

    "Best CV Accuracy:",

    round(grid.best_score_, 4)

)

print(

    "Test Accuracy:",

    round(grid_test, 4)

)

print(

    f"Execution Time: {grid_time:.2f} Seconds"

)


# ==========================================
# RANDOM SEARCH
# ==========================================

print("\n===== RANDOM SEARCH =====")

print("Evaluating 30 Configurations...", flush=True)

t = time.time()

rand = RandomizedSearchCV(

    GradientBoostingClassifier(
        random_state=0
    ),

    {

        "n_estimators": randint(50, 400),

        "learning_rate": loguniform(
            0.005,
            0.5
        ),

        "max_depth": randint(1, 6),

        "subsample": uniform(0.5, 0.5),

        "min_samples_leaf": randint(1, 20)

    },

    n_iter=30,

    cv=cv,

    scoring="accuracy",

    n_jobs=1,

    random_state=0,

    verbose=1

)

rand.fit(X_train, y_train)

rand_time = time.time() - t

rand_test = rand.score(X_test, y_test)

summary.append((

    "Random search",

    30,

    rand.best_score_,

    rand_test,

    rand_time

))

print("\nRandom Search Completed!")

print("\nBest Parameters:")

for k, v in rand.best_params_.items():

    print(k, ":", round(float(v), 4))

print(

    "Best CV Accuracy:",

    round(rand.best_score_, 4)

)

print(

    "Test Accuracy:",

    round(rand_test, 4)

)

print(

    f"Execution Time: {rand_time:.2f} Seconds"

)

print("\nPart A Completed Successfully!")


# ==========================================
# PART B: BAYESIAN OPTIMIZATION
# ==========================================

print("\n===== PART B: BAYESIAN OPTIMIZATION =====")

print("Starting Optuna Optimization...", flush=True)


# Define Objective Function

def objective(trial):

    params = {

        "n_estimators": trial.suggest_int(

            "n_estimators",

            50,

            400

        ),

        "learning_rate": trial.suggest_float(

            "learning_rate",

            0.005,

            0.5,

            log=True

        ),

        "max_depth": trial.suggest_int(

            "max_depth",

            1,

            5

        ),

        "subsample": trial.suggest_float(

            "subsample",

            0.5,

            1.0

        ),

        "min_samples_leaf": trial.suggest_int(

            "min_samples_leaf",

            1,

            20

        )

    }

    score = cv_score(params)

    print(

        f"Trial {trial.number + 1}/30 | "

        f"CV Accuracy: {score:.4f}",

        flush=True

    )

    return score


# Create Optuna Study

t = time.time()

study = optuna.create_study(

    direction="maximize",

    sampler=optuna.samplers.TPESampler(
        seed=0
    )

)

study.optimize(

    objective,

    n_trials=30

)

optuna_time = time.time() - t

optuna_test = test_score(study.best_params)

summary.append((

    "Bayesian optimisation (Optuna TPE)",

    30,

    study.best_value,

    optuna_test,

    optuna_time

))

print("\nOptuna Optimization Completed!")

print(

    "Optuna Best CV Accuracy:",

    round(study.best_value, 4)

)

print("\nOptuna Best Parameters:")

for k, v in study.best_params.items():

    print(

        k,

        ":",

        round(v, 4) if isinstance(v, float) else v

    )

print(

    "Test Accuracy:",

    round(optuna_test, 4)

)

print(

    f"Execution Time: {optuna_time:.2f} Seconds"

)


# ==========================================
# OPTUNA OPTIMIZATION HISTORY GRAPH
# ==========================================

trials = study.trials_dataframe()

plt.figure(figsize=(8, 3.5))

plt.plot(

    trials["number"],

    trials["value"],

    "o",

    alpha=0.5,

    label="Trial"

)

plt.plot(

    trials["number"],

    trials["value"].cummax(),

    "r-",

    label="Best So Far"

)

plt.xlabel("Trial")

plt.ylabel("CV Accuracy")

plt.title("Optuna Optimization History")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# HYPERPARAMETER IMPORTANCE
# ==========================================

print("\n===== HYPERPARAMETER IMPORTANCE =====")

imp = optuna.importance.get_param_importances(

    study

)

for k, v in imp.items():

    print(

        f"{k}: {v:.3f}"

    )


# Plot Hyperparameter Importance

plt.figure(figsize=(8, 4))

plt.barh(

    list(imp.keys()),

    list(imp.values()),

    color="tab:blue"

)

plt.xlabel("Importance")

plt.title("Hyperparameter Importance")

plt.tight_layout()

plt.show()

print("\nPart B Completed Successfully!")


# ==========================================
# PART C: GENETIC ALGORITHM USING DEAP
# ==========================================

print("\n===== PART C: GENETIC ALGORITHM =====")


# Decode Chromosome into Hyperparameters

def decode(ind):

    g = [

        min(max(v, 0.0), 1.0)

        for v in ind

    ]

    return {

        "n_estimators": int(

            50 + g[0] * 350

        ),

        "learning_rate": float(

            10 ** (

                np.log10(0.005) + g[1] * 2

            )

        ),

        "max_depth": int(

            1 + round(g[2] * 4)

        ),

        "subsample": 0.5 + g[3] * 0.5,

        "min_samples_leaf": int(

            1 + g[4] * 19

        )

    }


random.seed(0)

np.random.seed(0)


# ==========================================
# CREATE FITNESS AND INDIVIDUAL
# ==========================================

if not hasattr(creator, "FitnessMax"):

    creator.create(

        "FitnessMax",

        base.Fitness,

        weights=(1.0,)

    )

    creator.create(

        "Individual",

        list,

        fitness=creator.FitnessMax

    )


# Create Genetic Algorithm Toolbox

toolbox = base.Toolbox()


# Register Gene

toolbox.register(

    "gene",

    random.random

)


# Register Individual

toolbox.register(

    "individual",

    tools.initRepeat,

    creator.Individual,

    toolbox.gene,

    n=5

)


# Register Population

toolbox.register(

    "population",

    tools.initRepeat,

    list,

    toolbox.individual

)


# Register Fitness Evaluation

toolbox.register(

    "evaluate",

    lambda ind: (

        cv_score(decode(ind)),

    )

)


# Register Crossover

toolbox.register(

    "mate",

    tools.cxBlend,

    alpha=0.3

)


# Register Mutation

toolbox.register(

    "mutate",

    tools.mutGaussian,

    mu=0,

    sigma=0.15,

    indpb=0.3

)


# Register Tournament Selection

toolbox.register(

    "select",

    tools.selTournament,

    tournsize=3

)


# ==========================================
# RUN GENETIC ALGORITHM
# ==========================================

print("\nStarting Genetic Algorithm...", flush=True)

print("Population Size: 8")

print("Genes Per Individual: 5")

print("Generations: 4")

print("Crossover Probability: 0.6")

print("Mutation Probability: 0.3")

t = time.time()

pop = toolbox.population(n=8)

hof = tools.HallOfFame(1)

stats = tools.Statistics(

    lambda ind: ind.fitness.values[0]

)

stats.register("avg", np.mean)

stats.register("max", np.max)


# Evolve Population

pop, log = algorithms.eaSimple(

    pop,

    toolbox,

    cxpb=0.6,

    mutpb=0.3,

    ngen=4,

    stats=stats,

    halloffame=hof,

    verbose=True

)

ga_time = time.time() - t

evals = sum(

    rec["nevals"]

    for rec in log

)

ga_params = decode(hof[0])

ga_best = hof[0].fitness.values[0]

ga_test = test_score(ga_params)

summary.append((

    "Genetic algorithm (DEAP)",

    evals,

    ga_best,

    ga_test,

    ga_time

))

print("\nGenetic Algorithm Completed!")

print(

    "Total Evaluations:",

    evals

)

print(

    "GA Best CV Accuracy:",

    round(ga_best, 4)

)

print("\nGA Best Parameters:")

for k, v in ga_params.items():

    print(

        k,

        ":",

        round(v, 4) if isinstance(v, float) else v

    )

print(

    "GA Test Accuracy:",

    round(ga_test, 4)

)

print(

    f"Execution Time: {ga_time:.2f} Seconds"

)


# ==========================================
# GENETIC ALGORITHM PROGRESS GRAPH
# ==========================================

plt.figure(figsize=(7, 3.5))

plt.plot(

    log.select("gen"),

    log.select("max"),

    "o-",

    label="Best Accuracy"

)

plt.plot(

    log.select("gen"),

    log.select("avg"),

    "s--",

    label="Average Accuracy"

)

plt.xlabel("Generation")

plt.ylabel("CV Accuracy")

plt.title("Genetic Algorithm Progress")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

print("\nPart C Completed Successfully!")


# ==========================================
# FINAL COMPARISON
# ==========================================

print("\n===== ALL METHODS COMPARISON =====")

cmp = pd.DataFrame(

    summary,

    columns=[

        "Method",

        "Models evaluated",

        "Best CV accuracy",

        "Test accuracy",

        "Time (s)"

    ]

)

print(

    cmp.round(4).to_string(index=False)

)


# ==========================================
# ACCURACY COMPARISON GRAPH
# ==========================================

labels = [

    "Default",

    "Grid Search",

    "Random Search",

    "Optuna",

    "Genetic Algorithm"

]

x = np.arange(len(labels))

width = 0.35

plt.figure(figsize=(10, 5))

plt.bar(

    x - width / 2,

    cmp["Best CV accuracy"],

    width,

    label="CV Accuracy"

)

plt.bar(

    x + width / 2,

    cmp["Test accuracy"],

    width,

    label="Test Accuracy"

)

plt.xticks(

    x,

    labels,

    rotation=15

)

plt.ylim(0.90, 1.0)

plt.ylabel("Accuracy")

plt.title("Hyperparameter Optimization Comparison")

plt.legend()

plt.tight_layout()

plt.show()


# ==========================================
# IDENTIFY BEST METHODS
# ==========================================

best_cv_method = cmp.loc[

    cmp["Best CV accuracy"].idxmax()

]

best_test_method = cmp.loc[

    cmp["Test accuracy"].idxmax()

]


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("Dataset: Breast Cancer Wisconsin")

print("Classifier: Gradient Boosting")

print("Total Records:", len(data.data))

print("Total Features:", len(data.feature_names))

print("Optimization Methods: 4")

print("Cross-Validation Folds: 5")

print(

    "\nBest Cross-Validation Method:",

    best_cv_method["Method"]

)

print(

    f"Best CV Accuracy: "

    f"{best_cv_method['Best CV accuracy'] * 100:.2f}%"

)

print(

    "\nBest Test Accuracy Method:",

    best_test_method["Method"]

)

print(

    f"Best Test Accuracy: "

    f"{best_test_method['Test accuracy'] * 100:.2f}%"

)

print("\n===================================")

print("\nPractical 8 Completed Successfully!")
