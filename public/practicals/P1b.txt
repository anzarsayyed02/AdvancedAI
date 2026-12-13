
print("Practical 1b Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import re
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

tf.random.set_seed(42)
np.random.seed(42)

print("All Libraries Loaded")
print("TensorFlow Version:", tf.__version__)

# ==========================================
# PART A: TOY SENTIMENT MODEL
# ==========================================

print("\n===== PART A: TOY SENTIMENT MODEL =====")

texts = [
    "I love this product",
    "This is the worst movie",
    "I am so happy",
    "I hate this book",
    "What a great day",
    "I am very disappointed"
]

labels = np.array([1, 0, 1, 0, 1, 0])

# Text Vectorization
vectorizer = layers.TextVectorization(
    output_mode="int",
    output_sequence_length=5
)

vectorizer.adapt(texts)

print("Vocabulary:", vectorizer.get_vocabulary())

padded = vectorizer(tf.constant(texts))

print("\nPadded Sequences:")
print(padded.numpy())

vocab_size = vectorizer.vocabulary_size()

# Build Toy Model
toy = keras.Sequential([
    keras.Input(shape=(5,)),
    layers.Embedding(vocab_size, 8),
    layers.Flatten(),
    layers.Dense(6, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

toy.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

print("\nTraining Toy Model...")

h = toy.fit(
    padded,
    labels,
    epochs=100,
    verbose=0
)

print("Training Accuracy:", h.history["accuracy"][-1])
print("Training Loss:", h.history["loss"][-1])

# Test Sentences
test_texts = [
    "I love this product",
    "worst movie",
    "I am so happy",
    "I hate this book",
    "great day",
    "I am very disappointed",
    "so happy",
    "What a worst day"
]

predictions = toy.predict(
    vectorizer(tf.constant(test_texts)),
    verbose=0
)

print("\nToy Model Predictions:")

for text, p in zip(test_texts, predictions):
    sentiment = "Positive" if p[0] > 0.5 else "Negative"
    print(f"{text} --> {sentiment} ({p[0]:.2f})")


# ==========================================
# PART B: IMDB SENTIMENT ANALYSIS
# ==========================================

print("\n===== PART B: IMDB SENTIMENT ANALYSIS =====")

# Load Dataset
csv = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "IMDB-Dataset.csv"
)

url = (
    "https://raw.githubusercontent.com/"
    "Ankit152/IMDB-sentiment-analysis/"
    "master/IMDB-Dataset.csv"
)

if not os.path.exists(csv):
    print("Downloading IMDB Dataset...", flush=True)
    df = pd.read_csv(url)
    df.to_csv(csv, index=False)
    print("Dataset Downloaded and Saved!")
else:
    df = pd.read_csv(csv)

df["label"] = (
    df["sentiment"] == "positive"
).astype(int)

print("\nDataset Shape:", df.shape)
print(df["sentiment"].value_counts())

print("\nSample Review:")
print(df["review"][1][:400])

# Split Dataset
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_df, val_df = train_test_split(
    train_df,
    test_size=0.125,
    random_state=42,
    stratify=train_df["label"]
)

print("\nTraining Records:", len(train_df))
print("Validation Records:", len(val_df))
print("Testing Records:", len(test_df))

batch_size = 32

# Create TensorFlow Datasets
def make_ds(d, shuffle=False):

    ds = tf.data.Dataset.from_tensor_slices(
        (
            d["review"].astype(str).tolist(),
            d["label"].values
        )
    )

    if shuffle:
        ds = ds.shuffle(10000, seed=42)

    return ds.batch(batch_size)


raw_train_ds = make_ds(train_df, True)
raw_val_ds = make_ds(val_df)
raw_test_ds = make_ds(test_df)

# Text Preprocessing
def custom_standardization(input_data):

    lowercase = tf.strings.lower(input_data)

    stripped_html = tf.strings.regex_replace(
        lowercase, "<br />", " "
    )

    return tf.strings.regex_replace(
        stripped_html,
        "[%s]" % re.escape(string.punctuation),
        ""
    )


max_features = 10000
sequence_length = 250

vectorize_layer = layers.TextVectorization(
    standardize=custom_standardization,
    max_tokens=max_features,
    output_mode="int",
    output_sequence_length=sequence_length
)

print("\nPreparing Vocabulary...", flush=True)

vectorize_layer.adapt(
    raw_train_ds.map(lambda x, y: x)
)

print(
    "Vocabulary Size:",
    vectorize_layer.vocabulary_size()
)

def vectorize_text(text, label):
    return vectorize_layer(text), label


AUTOTUNE = tf.data.AUTOTUNE

train_ds = raw_train_ds.map(
    vectorize_text
).cache().prefetch(AUTOTUNE)

val_ds = raw_val_ds.map(
    vectorize_text
).cache().prefetch(AUTOTUNE)

test_ds = raw_test_ds.map(
    vectorize_text
).cache().prefetch(AUTOTUNE)

# Build Sentiment Analysis Model
model = keras.Sequential([
    keras.Input(shape=(sequence_length,)),
    layers.Embedding(max_features, 16),
    layers.Dropout(0.2),
    layers.GlobalAveragePooling1D(),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid")
])

model.summary()

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

print("\nTraining IMDB Model...", flush=True)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    verbose=2
)

# Evaluate Model
loss, accuracy = model.evaluate(
    test_ds,
    verbose=0
)

print("\nIMDB Test Loss:", round(loss, 4))
print("IMDB Test Accuracy:", round(accuracy, 4))

# Plot Training Results
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ax[0].plot(
    history.history["loss"],
    label="Training Loss"
)

ax[0].plot(
    history.history["val_loss"],
    label="Validation Loss"
)

ax[0].set_title("Training and Validation Loss")
ax[0].set_xlabel("Epochs")
ax[0].legend()

ax[1].plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

ax[1].plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

ax[1].set_title("Training and Validation Accuracy")
ax[1].set_xlabel("Epochs")
ax[1].legend()

plt.tight_layout()
plt.show()

# Export Model for Raw Text Prediction
export_model = keras.Sequential([
    keras.Input(shape=(1,), dtype="string"),
    vectorize_layer,
    model
])

export_model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

raw_test_2d = raw_test_ds.map(
    lambda x, y: (tf.expand_dims(x, -1), y)
)

print("\nExport Model Evaluation:")

print(export_model.evaluate(
    raw_test_2d,
    return_dict=True,
    verbose=0
))

# Predict Movie Reviews
examples = [
    "The movie was great!",
    "The movie was okay.",
    "The movie was terrible...",
    "The movie was worse...",
    "The movie was good...",
    "An absolute masterpiece with brilliant acting",
    "Boring, predictable and far too long"
]

scores = export_model.predict(
    tf.constant([[x] for x in examples]),
    verbose=0
).ravel()

print("\nIMDB Sentiment Predictions:")

for text, score in zip(examples, scores):

    sentiment = (
        "Positive" if score >= 0.5 else "Negative"
    )

    print(f"{text} --> {sentiment} ({score:.3f})")


# ==========================================
# PART C: BIDIRECTIONAL LSTM
# ==========================================

print("\n===== PART C: BIDIRECTIONAL LSTM =====")

lstm_model = keras.Sequential([
    keras.Input(shape=(sequence_length,)),
    layers.Embedding(
        max_features,
        32,
        mask_zero=True
    ),
    layers.Bidirectional(layers.LSTM(32)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

lstm_model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

lstm_model.summary()

print("\nTraining Bidirectional LSTM...", flush=True)

lstm_hist = lstm_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=2,
    verbose=2
)

lstm_loss, lstm_accuracy = lstm_model.evaluate(
    test_ds,
    verbose=0
)

# Final Results
print("\n========== FINAL RESULTS ==========")

print(
    f"Toy Model Accuracy: "
    f"{h.history['accuracy'][-1] * 100:.2f}%"
)

print(
    f"IMDB Model Accuracy: "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Bidirectional LSTM Accuracy: "
    f"{lstm_accuracy * 100:.2f}%"
)

print("===================================")

print("\nPractical 1b Completed Successfully!")
