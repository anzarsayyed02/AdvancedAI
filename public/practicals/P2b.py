#P2 B : Recommendation System using Collaborative Filtering

print("Practical 2b Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

tf.random.set_seed(42)
np.random.seed(42)

print("All Libraries Loaded Successfully!")
print("TensorFlow Version:", tf.__version__)


# ==========================================
# PART A: TOY RECOMMENDATION SYSTEM
# ==========================================

print("\n===== PART A: TOY RECOMMENDER =====")

ratings = np.array([
    [0, 0, 5.0],
    [0, 1, 3.0],
    [1, 0, 4.0],
    [1, 2, 2.0],
    [2, 1, 4.0],
    [2, 2, 5.0]
])

num_users = int(ratings[:, 0].max()) + 1
num_items = int(ratings[:, 1].max()) + 1

embedding_size = 2

user_input = keras.Input(
    shape=(1,),
    name="user"
)

item_input = keras.Input(
    shape=(1,),
    name="item"
)

user_embedding = layers.Embedding(
    num_users,
    embedding_size
)(user_input)

item_embedding = layers.Embedding(
    num_items,
    embedding_size
)(item_input)

dot_product = layers.Flatten()(
    layers.Dot(axes=2)(
        [user_embedding, item_embedding]
    )
)

toy = keras.Model(
    [user_input, item_input],
    dot_product
)

toy.compile(
    optimizer=keras.optimizers.Adam(0.05),
    loss="mse"
)

X_users = ratings[:, 0].astype("int32")
X_items = ratings[:, 1].astype("int32")
y_ratings = ratings[:, 2].astype("float32")

print("Training Toy Model...", flush=True)

h = toy.fit(
    [X_users, X_items],
    y_ratings,
    epochs=500,
    verbose=0
)

print(
    "Final Training MSE:",
    round(h.history["loss"][-1], 4)
)


# Known Ratings

print("\nKnown Ratings vs Fitted:")

for u, i, r in ratings:

    prediction = toy.predict(
        [
            np.array([int(u)]),
            np.array([int(i)])
        ],
        verbose=0
    ).item()

    print(
        f"User {int(u)} - Item {int(i)}: "
        f"Actual {r:.0f}, Predicted {prediction:.2f}"
    )


# Predict Unrated Items

print("\nPredictions for Unrated Pairs:")

for u, i in [(0, 2), (1, 1), (2, 0)]:

    prediction = toy.predict(
        [np.array([u]), np.array([i])],
        verbose=0
    ).item()

    print(
        f"User {u} - Item {i}: "
        f"Predicted {prediction:.2f}"
    )

print("\nPart A Completed Successfully!")


# ==========================================
# PART B: MOVIELENS 100K RECOMMENDER
# ==========================================

print("\n===== PART B: MOVIELENS 100K =====")


# Load Dataset

path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "u.data"
)

url = (
    "https://files.grouplens.org/"
    "datasets/movielens/ml-100k/u.data"
)

if not os.path.exists(path):

    print("Downloading MovieLens Dataset...", flush=True)

    urllib.request.urlretrieve(url, path)

    print("Dataset Downloaded Successfully!")

df = pd.read_csv(
    path,
    sep="\t",
    names=[
        "user_id",
        "item_id",
        "rating",
        "timestamp"
    ]
)

print("\nDataset Loaded Successfully!")

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nRating Distribution:")
print(df["rating"].value_counts().sort_index())


# Map User and Item IDs

user_ids = df["user_id"].unique()
item_ids = df["item_id"].unique()

user2idx = {
    u: i for i, u in enumerate(user_ids)
}

item2idx = {
    m: i for i, m in enumerate(item_ids)
}

idx2item = {
    i: m for m, i in item2idx.items()
}

df["user"] = df["user_id"].map(user2idx)
df["item"] = df["item_id"].map(item2idx)

num_users = len(user2idx)
num_items = len(item2idx)

sparsity = 1 - len(df) / (
    num_users * num_items
)

print("\nTotal Users:", num_users)
print("Total Movies:", num_items)
print(f"Sparsity: {sparsity:.4f}")


# Split Dataset

train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

train_df, val_df = train_test_split(
    train,
    test_size=0.1,
    random_state=42
)

X_train = [
    train_df["user"].values,
    train_df["item"].values
]

y_train = train_df["rating"].values.astype(
    "float32"
)

X_val = [
    val_df["user"].values,
    val_df["item"].values
]

y_val = val_df["rating"].values.astype(
    "float32"
)

X_test = [
    test["user"].values,
    test["item"].values
]

y_test = test["rating"].values.astype(
    "float32"
)

print("\nTraining Records:", len(train_df))
print("Validation Records:", len(val_df))
print("Testing Records:", len(test))


# Build Recommendation Model

def build_model(
    embedding_size=32,
    l2=1e-4,
    with_bias=True
):

    u_in = keras.Input(
        shape=(1,),
        name="user"
    )

    i_in = keras.Input(
        shape=(1,),
        name="item"
    )

    reg = keras.regularizers.l2(l2)

    u_vec = layers.Flatten()(
        layers.Embedding(
            num_users,
            embedding_size,
            embeddings_initializer="he_normal",
            embeddings_regularizer=reg,
            name="user_embedding"
        )(u_in)
    )

    i_vec = layers.Flatten()(
        layers.Embedding(
            num_items,
            embedding_size,
            embeddings_initializer="he_normal",
            embeddings_regularizer=reg,
            name="item_embedding"
        )(i_in)
    )

    out = layers.Dot(axes=1)(
        [u_vec, i_vec]
    )

    if with_bias:

        u_b = layers.Flatten()(
            layers.Embedding(
                num_users, 1
            )(u_in)
        )

        i_b = layers.Flatten()(
            layers.Embedding(
                num_items, 1
            )(i_in)
        )

        out = layers.Add()(
            [out, u_b, i_b]
        )

        out = layers.Lambda(
            lambda t: t + float(y_train.mean())
        )(out)

    return keras.Model(
        [u_in, i_in],
        out
    )


model = build_model()

model.summary()


# Compile Model

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="mse",
    metrics=[
        keras.metrics.RootMeanSquaredError(
            name="rmse"
        )
    ]
)

early = keras.callbacks.EarlyStopping(
    monitor="val_rmse",
    patience=3,
    restore_best_weights=True
)


# Train MovieLens Model

print("\nTraining MovieLens Model...", flush=True)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=1024,
    callbacks=[early],
    verbose=2
)


# Training and Validation Graph

plt.figure(figsize=(8, 4.5))

plt.plot(
    history.history["rmse"],
    label="Training RMSE"
)

plt.plot(
    history.history["val_rmse"],
    label="Validation RMSE"
)

plt.xlabel("Epoch")
plt.ylabel("RMSE")
plt.title("Training vs Validation RMSE")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()


# Evaluate Model

print("\n===== MODEL EVALUATION =====")

pred_test = model.predict(
    X_test,
    batch_size=4096,
    verbose=0
).ravel().clip(1, 5)

rmse = np.sqrt(
    mean_squared_error(y_test, pred_test)
)

baseline = np.sqrt(
    mean_squared_error(
        y_test,
        np.full_like(y_test, y_train.mean())
    )
)

mae = np.abs(y_test - pred_test).mean()

print(f"Test RMSE: {rmse:.4f}")
print(f"Baseline RMSE: {baseline:.4f}")
print(f"Test MAE: {mae:.4f}")


# Sample Predictions

print("\nSample Predictions:")

sample = pd.DataFrame({
    "user_id": test["user_id"].values[:8],
    "item_id": test["item_id"].values[:8],
    "actual": y_test[:8],
    "predicted": pred_test[:8].round(2)
})

print(sample.to_string(index=False))


# Top 10 Movie Recommendations

def recommend(user_id, n=10):

    u = user2idx[user_id]

    seen = set(
        df.loc[df["user"] == u, "item"]
    )

    candidates = np.array([
        i for i in range(num_items)
        if i not in seen
    ])

    scores = model.predict(
        [
            np.full(len(candidates), u),
            candidates
        ],
        batch_size=4096,
        verbose=0
    ).ravel()

    order = np.argsort(-scores)[:n]

    top = candidates[order]

    return pd.DataFrame({
        "item_id": [
            idx2item[i] for i in top
        ],
        "predicted_rating": scores[order].round(2)
    })


print("\n===== TOP 10 RECOMMENDATIONS =====")

print(
    "User 196 Rated",
    (df.user_id == 196).sum(),
    "Movies"
)

print(recommend(196).to_string(index=False))


# Item Similarity

print("\n===== ITEM SIMILARITY =====")

item_vectors = model.get_layer(
    "item_embedding"
).get_weights()[0]

norm = item_vectors / np.maximum(
    np.linalg.norm(
        item_vectors,
        axis=1,
        keepdims=True
    ),
    1e-8
)

target = item2idx[50]

sims = norm @ norm[target]

nearest = [
    i for i in np.argsort(-sims)
    if i != target
][:5]

print("Movies Similar to Star Wars (Item 50):")

for i in nearest:

    print(
        "Movie ID:", idx2item[i],
        "| Similarity:", round(float(sims[i]), 3)
    )


# Final Results

print("\n========== FINAL RESULTS ==========")

print("Total Ratings:", len(df))
print("Total Users:", num_users)
print("Total Movies:", num_items)
print("Model Parameters:", model.count_params())

print(f"Test RMSE: {rmse:.4f}")
print(f"Baseline RMSE: {baseline:.4f}")
print(f"Test MAE: {mae:.4f}")

improvement = (
    (baseline - rmse) / baseline
) * 100

print(f"RMSE Improvement: {improvement:.2f}%")

print("===================================")

print("\nPractical 2b Completed Successfully!")
