#P3 : Computer Vision - Object Detection and Image Segmentation

print("Practical 3 Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow Version:", tf.__version__)
print("OpenCV Version:", cv2.__version__)

rng = np.random.default_rng(0)
tf.random.set_seed(0)

CLASSES = ["circle", "square", "triangle"]
IMG = 64


# ==========================================
# GENERATE SYNTHETIC SHAPES DATASET
# ==========================================

def draw_shape(img, mask, cls, cx, cy, r, colour):

    if cls == 0:

        cv2.circle(img, (cx, cy), r, colour, -1)
        cv2.circle(mask, (cx, cy), r, 1, -1)

    elif cls == 1:

        cv2.rectangle(
            img,
            (cx-r, cy-r),
            (cx+r, cy+r),
            colour,
            -1
        )

        cv2.rectangle(
            mask,
            (cx-r, cy-r),
            (cx+r, cy+r),
            2,
            -1
        )

    else:

        pts = np.array([
            [cx, cy-r],
            [cx-r, cy+r],
            [cx+r, cy+r]
        ], np.int32)

        cv2.fillPoly(img, [pts], colour)
        cv2.fillPoly(mask, [pts], 3)


def background():

    base = rng.integers(0, 80, 3)

    return np.clip(
        base + rng.normal(0, 12, (IMG, IMG, 3)),
        0,
        255
    ).astype(np.uint8)


def colour():

    return tuple(
        int(c) for c in rng.integers(120, 256, 3)
    )


# ==========================================
# PART A: OBJECT DETECTION USING CNN
# ==========================================

print("\n===== PART A: OBJECT DETECTION =====")

def make_detection_data(n):

    X = np.zeros(
        (n, IMG, IMG, 3), np.float32
    )

    cls = np.zeros(n, np.int32)

    box = np.zeros(
        (n, 4), np.float32
    )

    for i in range(n):

        img = background().copy()

        m = np.zeros(
            (IMG, IMG), np.uint8
        )

        c = int(rng.integers(0, 3))
        r = int(rng.integers(6, 16))

        cx = int(rng.integers(r, IMG-r))
        cy = int(rng.integers(r, IMG-r))

        draw_shape(
            img, m, c, cx, cy, r, colour()
        )

        X[i] = img / 255.0

        cls[i] = c

        box[i] = [
            (cx-r)/IMG,
            (cy-r)/IMG,
            (cx+r)/IMG,
            (cy+r)/IMG
        ]

    return X, cls, box


print("Generating Detection Dataset...", flush=True)

Xd_train, cd_train, bd_train = make_detection_data(4000)

Xd_test, cd_test, bd_test = make_detection_data(500)

print("Training Dataset:", Xd_train.shape)
print("Testing Dataset:", Xd_test.shape)


# Display Bounding Boxes

def show_boxes(
    X, cls, boxes,
    pred_cls=None,
    pred_boxes=None,
    n=6,
    title=""
):

    fig, ax = plt.subplots(
        1, n,
        figsize=(2.2*n, 2.6)
    )

    for i in range(n):

        ax[i].imshow(X[i])
        ax[i].axis("off")

        x1, y1, x2, y2 = boxes[i] * IMG

        ax[i].add_patch(
            plt.Rectangle(
                (x1, y1),
                x2-x1,
                y2-y1,
                fill=False,
                ec="lime",
                lw=2
            )
        )

        t = CLASSES[cls[i]]

        if pred_boxes is not None:

            px1, py1, px2, py2 = pred_boxes[i] * IMG

            ax[i].add_patch(
                plt.Rectangle(
                    (px1, py1),
                    px2-px1,
                    py2-py1,
                    fill=False,
                    ec="red",
                    lw=2,
                    ls="--"
                )
            )

            t = (
                f"{CLASSES[pred_cls[i]]} "
                f"(True: {CLASSES[cls[i]]})"
            )

        ax[i].set_title(t, fontsize=8)

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


show_boxes(
    Xd_train,
    cd_train,
    bd_train,
    title="Training Samples with Ground Truth Boxes"
)


# Build CNN Detector

print("\nBuilding CNN Detector...")

inp = keras.Input(
    shape=(IMG, IMG, 3)
)

x = inp

for f in [32, 64, 128]:

    x = layers.Conv2D(
        f,
        3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling2D()(x)

x = layers.Conv2D(
    128,
    3,
    padding="same",
    activation="relu"
)(x)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

class_out = layers.Dense(
    3,
    activation="softmax",
    name="class"
)(x)

box_out = layers.Dense(
    4,
    activation="sigmoid",
    name="box"
)(x)

detector = keras.Model(
    inp,
    [class_out, box_out],
    name="shape_detector"
)

detector.compile(
    optimizer="adam",

    loss={
        "class": "sparse_categorical_crossentropy",
        "box": "mse"
    },

    loss_weights={
        "class": 1.0,
        "box": 10.0
    },

    metrics={
        "class": "accuracy"
    }
)

detector.summary()


# Train CNN Detector

print("\nTraining CNN Detector...", flush=True)

hist = detector.fit(
    Xd_train,

    {
        "class": cd_train,
        "box": bd_train
    },

    validation_split=0.1,
    epochs=12,
    batch_size=64,
    verbose=2
)


# Intersection Over Union

def iou(a, b):

    x1 = np.maximum(a[:, 0], b[:, 0])
    y1 = np.maximum(a[:, 1], b[:, 1])

    x2 = np.minimum(a[:, 2], b[:, 2])
    y2 = np.minimum(a[:, 3], b[:, 3])

    inter = (
        np.clip(x2-x1, 0, None)
        * np.clip(y2-y1, 0, None)
    )

    def area(t):

        return (
            np.clip(t[:, 2]-t[:, 0], 0, None)
            * np.clip(t[:, 3]-t[:, 1], 0, None)
        )

    return inter / np.maximum(
        area(a) + area(b) - inter,
        1e-8
    )


# Evaluate Object Detection

print("\nEvaluating CNN Detector...")

pc, pb = detector.predict(
    Xd_test,
    verbose=0
)

pc = pc.argmax(1)

ious = iou(bd_test, pb)

class_accuracy = (pc == cd_test).mean()

mean_box_iou = ious.mean()

detection_accuracy = (
    (pc == cd_test) & (ious >= 0.5)
).mean()

print("\n===== DETECTION RESULTS =====")

print(
    f"Classification Accuracy: "
    f"{class_accuracy:.4f}"
)

print(
    f"Mean IoU of Boxes: "
    f"{mean_box_iou:.4f}"
)

print(
    f"Detections with IoU >= 0.5: "
    f"{(ious >= 0.5).mean():.4f}"
)

print(
    f"Detection Accuracy @0.5: "
    f"{detection_accuracy:.4f}"
)

show_boxes(
    Xd_test,
    cd_test,
    bd_test,
    pc,
    pb,
    title="Test Predictions (Green=True, Red=Predicted)"
)

print("Part A Completed Successfully!")


# ==========================================
# PART B: IMAGE SEGMENTATION USING U-NET
# ==========================================

print("\n===== PART B: U-NET SEGMENTATION =====")


# Generate Segmentation Dataset

def make_seg_data(n):

    X = np.zeros(
        (n, IMG, IMG, 3), np.float32
    )

    Y = np.zeros(
        (n, IMG, IMG), np.uint8
    )

    for i in range(n):

        img = background().copy()

        m = np.zeros(
            (IMG, IMG), np.uint8
        )

        for _ in range(int(rng.integers(1, 4))):

            r = int(rng.integers(5, 13))

            draw_shape(
                img,
                m,
                int(rng.integers(0, 3)),
                int(rng.integers(r, IMG-r)),
                int(rng.integers(r, IMG-r)),
                r,
                colour()
            )

        X[i] = img / 255.0

        Y[i] = m

    return X, Y


print("Generating Segmentation Dataset...", flush=True)

Xs_train, Ys_train = make_seg_data(3000)

Xs_test, Ys_test = make_seg_data(300)

print("Training Images:", Xs_train.shape)
print("Training Masks:", Ys_train.shape)

print("Classes:")
print("0 = Background")
print("1 = Circle")
print("2 = Square")
print("3 = Triangle")


# Convolution Block

def conv_block(x, f):

    x = layers.Conv2D(
        f,
        3,
        padding="same",
        activation="relu"
    )(x)

    return layers.Conv2D(
        f,
        3,
        padding="same",
        activation="relu"
    )(x)


# Build U-Net Model

def build_unet(n_classes=4):

    inp = keras.Input(
        shape=(IMG, IMG, 3)
    )

    # Encoder

    c1 = conv_block(inp, 16)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 32)
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 64)
    p3 = layers.MaxPooling2D()(c3)

    # Bottleneck

    b = conv_block(p3, 128)

    # Decoder

    u3 = layers.Conv2DTranspose(
        64, 2,
        strides=2,
        padding="same"
    )(b)

    c4 = conv_block(
        layers.Concatenate()([u3, c3]),
        64
    )

    u2 = layers.Conv2DTranspose(
        32, 2,
        strides=2,
        padding="same"
    )(c4)

    c5 = conv_block(
        layers.Concatenate()([u2, c2]),
        32
    )

    u1 = layers.Conv2DTranspose(
        16, 2,
        strides=2,
        padding="same"
    )(c5)

    c6 = conv_block(
        layers.Concatenate()([u1, c1]),
        16
    )

    out = layers.Conv2D(
        n_classes,
        1,
        activation="softmax"
    )(c6)

    return keras.Model(
        inp,
        out,
        name="unet"
    )


print("\nBuilding U-Net Model...")

unet = build_unet()

unet.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("U-Net Parameters:", unet.count_params())


# Train U-Net Model

print("\nTraining U-Net Model...", flush=True)

seg_hist = unet.fit(
    Xs_train,
    Ys_train,
    validation_split=0.1,
    epochs=10,
    batch_size=32,
    verbose=2
)


# Evaluate Segmentation

print("\nEvaluating U-Net Model...")

P = unet.predict(
    Xs_test,
    verbose=0
).argmax(-1)

pixel_accuracy = (P == Ys_test).mean()

print("\n===== SEGMENTATION RESULTS =====")

print(
    f"Pixel Accuracy: {pixel_accuracy:.4f}"
)

seg_classes = [
    "background",
    "circle",
    "square",
    "triangle"
]

seg_ious = []

for c, name in enumerate(seg_classes):

    intersection = np.logical_and(
        P == c,
        Ys_test == c
    ).sum()

    union = np.logical_or(
        P == c,
        Ys_test == c
    ).sum()

    score = intersection / max(union, 1)

    seg_ious.append(score)

    print(f"IoU {name:<12}: {score:.4f}")

mean_seg_iou = np.mean(seg_ious)

print(f"Mean IoU: {mean_seg_iou:.4f}")


# Display Segmentation Results

from matplotlib.colors import ListedColormap

cmap = ListedColormap([
    "black",
    "tab:red",
    "tab:green",
    "tab:blue"
])

fig, ax = plt.subplots(
    3, 5,
    figsize=(11, 7)
)

for j in range(5):

    ax[0, j].imshow(Xs_test[j])

    ax[1, j].imshow(
        Ys_test[j],
        cmap=cmap,
        vmin=0,
        vmax=3
    )

    ax[2, j].imshow(
        P[j],
        cmap=cmap,
        vmin=0,
        vmax=3
    )

    for i in range(3):

        ax[i, j].axis("off")

ax[0, 0].set_title("Original Image")
ax[1, 0].set_title("True Mask")
ax[2, 0].set_title("U-Net Prediction")

plt.suptitle(
    "Image Segmentation: "
    "Red=Circle, Green=Square, Blue=Triangle"
)

plt.tight_layout()
plt.show()

print("Part B Completed Successfully!")


# ==========================================
# PART C: YOLO OBJECT DETECTION
# ==========================================

print("\n===== PART C: YOLO OBJECT DETECTION =====")

from ultralytics import YOLO

os.chdir(
    os.path.dirname(os.path.abspath(__file__))
)

print("Loading YOLO11n Model...", flush=True)

yolo = YOLO("yolo11n.pt")

print("YOLO Model Loaded Successfully!")

print("Detecting Objects in Sample Image...")

bus_image = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bus.jpg")
if not os.path.exists(bus_image):
    bus_image = "https://ultralytics.com/images/bus.jpg"

results = yolo(bus_image)

r = results[0]

print("\n===== YOLO DETECTION RESULTS =====")

for c, conf, b in zip(
    r.boxes.cls,
    r.boxes.conf,
    r.boxes.xyxy
):

    print(
        f"Object: {r.names[int(c)]:<12} "
        f"Confidence: {float(conf):.2f} "
        f"Box: {[round(float(v)) for v in b]}"
    )


# Display YOLO Results

plt.figure(figsize=(7, 9))

plt.imshow(r.plot()[..., ::-1])

plt.axis("off")

plt.title("YOLO11n Object Detection")

plt.tight_layout()

plt.show()

print("Part C Completed Successfully!")


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print(
    f"CNN Classification Accuracy: "
    f"{class_accuracy * 100:.2f}%"
)

print(
    f"CNN Detection Accuracy: "
    f"{detection_accuracy * 100:.2f}%"
)

print(
    f"CNN Mean IoU: "
    f"{mean_box_iou:.4f}"
)

print(
    f"U-Net Pixel Accuracy: "
    f"{pixel_accuracy * 100:.2f}%"
)

print(
    f"U-Net Mean IoU: "
    f"{mean_seg_iou:.4f}"
)

print("YOLO Objects Detected:", len(r.boxes))

print("===================================")

print("\nPractical 3 Completed Successfully!")
