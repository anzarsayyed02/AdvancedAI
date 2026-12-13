#P6 A : Transfer Learning on a Limited Dataset
# cmd pr yeh cmd run kro # hata denaa start wala 
# Flower photos are downloaded automatically by this practical when needed.

print("Practical 6a Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow Version:", tf.__version__)

tf.random.set_seed(3)
np.random.seed(3)

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# PART A: TRANSFER LEARNING USING MNIST
# ==========================================

print("\n===== PART A: MNIST TRANSFER LEARNING =====")

print("Loading MNIST Dataset...", flush=True)

if os.path.exists("mnist.npz"):

    with np.load("mnist.npz") as data:

        x_train = data["x_train"]
        y_train = data["y_train"]
        x_test = data["x_test"]
        y_test = data["y_test"]

    print("Local MNIST Dataset Loaded!")

else:

    (x_train, y_train), (x_test, y_test) = (
        keras.datasets.mnist.load_data()
    )

    print("MNIST Dataset Loaded Successfully!")


# Normalize Images

x_train = (
    x_train / 255.0
).astype("float32")[..., None]

x_test = (
    x_test / 255.0
).astype("float32")[..., None]


# ==========================================
# PREPARE SOURCE AND TARGET DATASETS
# ==========================================

# Source Task: Digits 0 to 4

src_tr = y_train < 5
src_te = y_test < 5

Xs = x_train[src_tr]
ys = y_train[src_tr]

Xs_te = x_test[src_te]
ys_te = y_test[src_te]


# Target Task: Digits 5 to 9

rng = np.random.default_rng(0)

idx = np.concatenate([

    rng.choice(
        np.where(y_train == d)[0],
        10,
        replace=False
    )

    for d in range(5, 10)

])

Xt = x_train[idx]

yt = y_train[idx] - 5

tgt_te = y_test >= 5

Xt_te = x_test[tgt_te]

yt_te = y_test[tgt_te] - 5

print("\n===== DATASET INFORMATION =====")

print("Source Training:", Xs.shape)

print("Source Testing:", Xs_te.shape)

print("Target Training:", Xt.shape)

print("Target Testing:", Xt_te.shape)

print("Target Images Per Class: 10")


# ==========================================
# BUILD CNN BASE MODEL
# ==========================================

def conv_base():

    return keras.Sequential([

        keras.Input(shape=(28, 28, 1)),

        layers.Conv2D(
            32,
            3,
            activation="relu"
        ),

        layers.MaxPooling2D(),

        layers.Conv2D(
            64,
            3,
            activation="relu"
        ),

        layers.MaxPooling2D(),

        layers.Conv2D(
            64,
            3,
            activation="relu"
        ),

        layers.Flatten()

    ], name="conv_base")


# Classification Head

def head(base, name):

    return keras.Sequential([

        base,

        layers.Dense(
            64,
            activation="relu"
        ),

        layers.Dropout(0.3),

        layers.Dense(
            5,
            activation="softmax"
        )

    ], name=name)


# ==========================================
# STEP 1: PRE-TRAIN SOURCE MODEL
# ==========================================

print("\n===== SOURCE MODEL TRAINING =====")

source_base = conv_base()

source_model = head(
    source_base,
    "source_model"
)

source_model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

source_model.summary()

print("\nTraining Source Model...", flush=True)

source_model.fit(

    Xs,

    ys,

    epochs=3,

    batch_size=128,

    verbose=2

)

source_accuracy = source_model.evaluate(

    Xs_te,

    ys_te,

    verbose=0

)[1]

print(
    "\nSource Task Test Accuracy:",
    round(source_accuracy, 4)
)


# ==========================================
# TARGET MODEL TRAINING FUNCTION
# ==========================================

results = {}


def train_target(
    model,
    name,
    epochs=60,
    lr=1e-3
):

    print(
        f"\nTraining: {name}",
        flush=True
    )

    model.compile(

        optimizer=keras.optimizers.Adam(lr),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    h = model.fit(

        Xt,

        yt,

        epochs=epochs,

        batch_size=10,

        verbose=2,

        validation_data=(Xt_te, yt_te)

    )

    acc = model.evaluate(

        Xt_te,

        yt_te,

        verbose=0

    )[1]

    results[name] = (

        acc,

        h.history["val_accuracy"]

    )

    print(
        f"\n{name} Test Accuracy: {acc:.4f}"
    )


# ==========================================
# STEP 2: TRAIN MODEL FROM SCRATCH
# ==========================================

print("\n===== MODEL 1: FROM SCRATCH =====")

scratch_model = head(

    conv_base(),

    "scratch"

)

train_target(

    scratch_model,

    "From scratch (random weights)"

)


# ==========================================
# STEP 3: FEATURE EXTRACTION
# ==========================================

print("\n===== MODEL 2: FEATURE EXTRACTION =====")

fe_base = conv_base()

fe_base.set_weights(
    source_base.get_weights()
)

# Freeze Pre-trained Layers

fe_base.trainable = False

fe_model = head(

    fe_base,

    "feature_extraction"

)

train_target(

    fe_model,

    "Transfer: feature extraction (frozen)"

)

frozen_parameters = sum(

    np.prod(w.shape)

    for w in fe_model.trainable_weights

)

print(
    "\nTrainable Parameters:",
    frozen_parameters
)

print(
    "Total Parameters:",
    fe_model.count_params()
)


# ==========================================
# STEP 4: FINE-TUNING
# ==========================================

print("\n===== MODEL 3: FINE-TUNING =====")

# Unfreeze Pre-trained Layers

fe_base.trainable = True

train_target(

    fe_model,

    "Transfer: fine-tuned",

    epochs=30,

    lr=1e-4

)


# ==========================================
# COMPARE MODEL ACCURACIES
# ==========================================

print("\n===== MNIST MODEL COMPARISON =====")

for name, (acc, curve) in results.items():

    print(
        f"{name}: {acc * 100:.2f}%"
    )


# Plot Learning Curves

plt.figure(figsize=(9, 4))

for name, (acc, curve) in results.items():

    plt.plot(

        range(1, len(curve) + 1),

        curve,

        label=f"{name} ({acc:.3f})"

    )

plt.xlabel("Epoch")

plt.ylabel("Target Test Accuracy")

plt.title("Learning Digits 5-9 from 50 Images")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# Plot Accuracy Comparison

names = list(results)

accs = [
    results[n][0] for n in names
]

plt.figure(figsize=(8, 3.5))

plt.barh(

    names,

    accs,

    color=[
        "grey",
        "tab:blue",
        "tab:green"
    ]

)

plt.xlim(0, 1)

for i, a in enumerate(accs):

    plt.text(

        a + 0.01,

        i,

        f"{a:.3f}",

        va="center"

    )

plt.title("Target Task Accuracy")

plt.xlabel("Accuracy")

plt.tight_layout()

plt.show()

print("\nPart A Completed Successfully!")


# ==========================================
# PART B: MOBILENETV2 FLOWER CLASSIFICATION
# ==========================================

print("\n===== PART B: FLOWER CLASSIFICATION =====")

print("Downloading Flower Dataset...", flush=True)

url = (
    "https://storage.googleapis.com/"
    "download.tensorflow.org/"
    "example_images/flower_photos.tgz"
)

# Download and Extract Flower Dataset

download_path = pathlib.Path(

    keras.utils.get_file(

        fname="flower_photos",

        origin=url,

        untar=True

    )

)

# Locate Extracted Dataset Directory

possible_paths = [

    download_path / "flower_photos",

    download_path,

    download_path.parent / "flower_photos",

    download_path.parent /
    "flower_photos_extracted" /
    "flower_photos"

]

data_dir = None

for p in possible_paths:

    if (p / "daisy").is_dir():

        data_dir = p

        break

if data_dir is None:

    raise FileNotFoundError(
        "Extracted flower dataset not found."
    )

print("Flower Dataset Loaded Successfully!")

print("Dataset Path:", data_dir)

IMG = (160, 160)

BATCH_SIZE = 32


# ==========================================
# PREPARE TRAINING AND VALIDATION DATA
# ==========================================

train_ds = keras.utils.image_dataset_from_directory(

    data_dir,

    validation_split=0.2,

    subset="training",

    seed=1,

    image_size=IMG,

    batch_size=BATCH_SIZE

)

val_ds = keras.utils.image_dataset_from_directory(

    data_dir,

    validation_split=0.2,

    subset="validation",

    seed=1,

    image_size=IMG,

    batch_size=BATCH_SIZE

)

class_names = train_ds.class_names

print("\nFlower Classes:", class_names)

print("Total Classes:", len(class_names))

train_ds = train_ds.prefetch(
    tf.data.AUTOTUNE
)

val_ds = val_ds.prefetch(
    tf.data.AUTOTUNE
)


# ==========================================
# LOAD PRE-TRAINED MOBILENETV2
# ==========================================

print(
    "\nLoading MobileNetV2 ImageNet Weights...",
    flush=True
)

base = keras.applications.MobileNetV2(

    input_shape=IMG + (3,),

    include_top=False,

    weights="imagenet"

)

base.trainable = False

print("MobileNetV2 Loaded Successfully!")


# ==========================================
# BUILD FLOWER CLASSIFICATION MODEL
# ==========================================

inputs = keras.Input(
    shape=IMG + (3,)
)

# Data Augmentation

x = layers.RandomFlip(
    "horizontal"
)(inputs)

x = layers.RandomRotation(
    0.1
)(x)


# Preprocess Images

x = keras.applications.mobilenet_v2.preprocess_input(
    x
)

x = base(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.2)(x)

outputs = layers.Dense(

    len(class_names),

    activation="softmax"

)(x)

flower_model = keras.Model(

    inputs,

    outputs,

    name="flower_classifier"

)

flower_model.summary()


# ==========================================
# TRAIN FROZEN MOBILENETV2 MODEL
# ==========================================

flower_model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

print(
    "\nTraining Frozen MobileNetV2 Model...",
    flush=True
)

flower_hist = flower_model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=5,

    verbose=2

)

flower_frozen_accuracy = flower_model.evaluate(

    val_ds,

    verbose=0

)[1]

print(

    "\nValidation Accuracy Before Fine-Tuning:",

    round(flower_frozen_accuracy, 4)

)


# ==========================================
# FINE-TUNE MOBILENETV2 MODEL
# ==========================================

print("\nFine-Tuning MobileNetV2 Model...")

base.trainable = True

# Freeze First 100 Layers

for layer in base.layers[:100]:

    layer.trainable = False

flower_model.compile(

    optimizer=keras.optimizers.Adam(1e-5),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

fine_hist = flower_model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=5,

    verbose=2

)

flower_final_accuracy = flower_model.evaluate(

    val_ds,

    verbose=0

)[1]

print(

    "\nValidation Accuracy After Fine-Tuning:",

    round(flower_final_accuracy, 4)

)


# ==========================================
# FLOWER MODEL ACCURACY GRAPH
# ==========================================

train_acc = (

    flower_hist.history["accuracy"]

    + fine_hist.history["accuracy"]

)

val_acc = (

    flower_hist.history["val_accuracy"]

    + fine_hist.history["val_accuracy"]

)

plt.figure(figsize=(8, 4))

plt.plot(

    range(1, 11),

    train_acc,

    label="Training Accuracy"

)

plt.plot(

    range(1, 11),

    val_acc,

    label="Validation Accuracy"

)

plt.axvline(

    5.5,

    color="grey",

    linestyle="--",

    label="Fine-Tuning Starts"

)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.title("MobileNetV2 Flower Classification")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

print("\nPart B Completed Successfully!")


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("\nPART A: MNIST TRANSFER LEARNING")

print("Source Training Images:", len(Xs))

print("Target Training Images:", len(Xt))

print("Target Testing Images:", len(Xt_te))

print(

    f"Source Model Accuracy: "

    f"{source_accuracy * 100:.2f}%"

)

for name, (acc, curve) in results.items():

    print(
        f"{name}: {acc * 100:.2f}%"
    )

print("\nPART B: FLOWER CLASSIFICATION")

print("Model: MobileNetV2")

print("Flower Classes:", class_names)

print(

    f"Before Fine-Tuning: "

    f"{flower_frozen_accuracy * 100:.2f}%"

)

print(

    f"After Fine-Tuning: "

    f"{flower_final_accuracy * 100:.2f}%"

)

print("\n===================================")

print("\nPractical 6a Completed Successfully!")
