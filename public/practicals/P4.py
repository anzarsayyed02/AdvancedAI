#P4 : GAN for Generating Realistic Images

print("Practical 4 Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow Version:", tf.__version__)
print("Available GPU:", tf.config.list_physical_devices("GPU"))

tf.random.set_seed(1)

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# LOAD FASHION-MNIST DATASET
# ==========================================

print("\nLoading Fashion-MNIST Dataset...", flush=True)

(train_images, train_labels), _ = (
    keras.datasets.fashion_mnist.load_data()
)

train_images = train_images.reshape(
    -1, 28, 28, 1
).astype("float32")

# Normalize Images Between -1 and 1

train_images = (train_images - 127.5) / 127.5

BUFFER_SIZE = 60000
BATCH_SIZE = 128
NOISE_DIM = 100
EPOCHS = 15

dataset = (
    tf.data.Dataset
    .from_tensor_slices(train_images)
    .shuffle(BUFFER_SIZE)
    .batch(BATCH_SIZE, drop_remainder=True)
)

print("Dataset Loaded Successfully!")
print("Training Images:", train_images.shape)
print("Batch Size:", BATCH_SIZE)
print("Total Epochs:", EPOCHS)


# Display Original Fashion Images

fig, ax = plt.subplots(
    1, 10,
    figsize=(13, 1.6)
)

for i in range(10):

    ax[i].imshow(
        train_images[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )

    ax[i].axis("off")

plt.suptitle("Real Fashion-MNIST Images")
plt.tight_layout()
plt.show()


# ==========================================
# BUILD GENERATOR MODEL
# ==========================================

print("\nBuilding Generator Model...", flush=True)

def make_generator():

    return keras.Sequential([

        keras.Input(shape=(NOISE_DIM,)),

        layers.Dense(
            7 * 7 * 256,
            use_bias=False
        ),

        layers.BatchNormalization(),

        layers.LeakyReLU(0.2),

        layers.Reshape((7, 7, 256)),

        layers.Conv2DTranspose(
            128,
            5,
            strides=1,
            padding="same",
            use_bias=False
        ),

        layers.BatchNormalization(),

        layers.LeakyReLU(0.2),

        layers.Conv2DTranspose(
            64,
            5,
            strides=2,
            padding="same",
            use_bias=False
        ),

        layers.BatchNormalization(),

        layers.LeakyReLU(0.2),

        layers.Conv2DTranspose(
            1,
            5,
            strides=2,
            padding="same",
            activation="tanh"
        )

    ], name="generator")


# ==========================================
# BUILD DISCRIMINATOR MODEL
# ==========================================

print("Building Discriminator Model...", flush=True)

def make_discriminator():

    return keras.Sequential([

        keras.Input(shape=(28, 28, 1)),

        layers.Conv2D(
            64,
            5,
            strides=2,
            padding="same"
        ),

        layers.LeakyReLU(0.2),

        layers.Dropout(0.3),

        layers.Conv2D(
            128,
            5,
            strides=2,
            padding="same"
        ),

        layers.LeakyReLU(0.2),

        layers.Dropout(0.3),

        layers.Flatten(),

        layers.Dense(1)

    ], name="discriminator")


generator = make_generator()

discriminator = make_discriminator()

print("\n===== GENERATOR MODEL =====")

generator.summary()

print("\n===== DISCRIMINATOR MODEL =====")

discriminator.summary()

print("\nGenerator Parameters:", generator.count_params())

print(
    "Discriminator Parameters:",
    discriminator.count_params()
)


# ==========================================
# LOSS FUNCTIONS
# ==========================================

cross_entropy = keras.losses.BinaryCrossentropy(
    from_logits=True
)


def discriminator_loss(real_output, fake_output):

    real_loss = cross_entropy(
        tf.ones_like(real_output) * 0.9,
        real_output
    )

    fake_loss = cross_entropy(
        tf.zeros_like(fake_output),
        fake_output
    )

    return real_loss + fake_loss


def generator_loss(fake_output):

    return cross_entropy(
        tf.ones_like(fake_output),
        fake_output
    )


# Optimizers

generator_optimizer = keras.optimizers.Adam(
    learning_rate=2e-4,
    beta_1=0.5
)

discriminator_optimizer = keras.optimizers.Adam(
    learning_rate=2e-4,
    beta_1=0.5
)


# ==========================================
# GAN TRAINING FUNCTION
# ==========================================

@tf.function
def train_step(images):

    noise = tf.random.normal(
        [BATCH_SIZE, NOISE_DIM]
    )

    with tf.GradientTape() as gen_tape, \
         tf.GradientTape() as disc_tape:

        generated_images = generator(
            noise,
            training=True
        )

        real_output = discriminator(
            images,
            training=True
        )

        fake_output = discriminator(
            generated_images,
            training=True
        )

        gen_loss = generator_loss(fake_output)

        disc_loss = discriminator_loss(
            real_output,
            fake_output
        )

    gradients_of_generator = gen_tape.gradient(
        gen_loss,
        generator.trainable_variables
    )

    gradients_of_discriminator = disc_tape.gradient(
        disc_loss,
        discriminator.trainable_variables
    )

    generator_optimizer.apply_gradients(
        zip(
            gradients_of_generator,
            generator.trainable_variables
        )
    )

    discriminator_optimizer.apply_gradients(
        zip(
            gradients_of_discriminator,
            discriminator.trainable_variables
        )
    )

    return gen_loss, disc_loss


# ==========================================
# GENERATE AND DISPLAY SAMPLE IMAGES
# ==========================================

seed = tf.random.normal(
    [25, NOISE_DIM]
)

def show_samples(epoch):

    pred = generator(
        seed,
        training=False
    )

    plt.figure(figsize=(5, 5))

    for i in range(25):

        plt.subplot(5, 5, i + 1)

        plt.imshow(
            pred[i, :, :, 0] * 127.5 + 127.5,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        plt.axis("off")

    plt.suptitle(
        f"Generated Images After Epoch {epoch}"
    )

    plt.tight_layout()

    plt.show()


# ==========================================
# TRAIN GAN MODEL
# ==========================================

print("\n===== GAN TRAINING STARTED =====")

print("Please wait. Training may take time.", flush=True)

g_hist = []
d_hist = []

total_start = time.time()

total_batches = BUFFER_SIZE // BATCH_SIZE

for epoch in range(1, EPOCHS + 1):

    start = time.time()

    gl = []
    dl = []

    print(
        f"\nStarting Epoch {epoch}/{EPOCHS}",
        flush=True
    )

    for batch_no, image_batch in enumerate(
        dataset, start=1
    ):

        g, d = train_step(image_batch)

        gl.append(float(g))
        dl.append(float(d))

        # Display Progress Every 100 Batches

        if batch_no % 100 == 0:

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Batch {batch_no}/{total_batches} | "
                f"G Loss: {np.mean(gl):.4f} | "
                f"D Loss: {np.mean(dl):.4f}",
                flush=True
            )

    g_hist.append(np.mean(gl))

    d_hist.append(np.mean(dl))

    elapsed = time.time() - start

    print(
        f"\nEpoch {epoch:2d}/{EPOCHS} | "
        f"Generator Loss: {g_hist[-1]:.4f} | "
        f"Discriminator Loss: {d_hist[-1]:.4f} | "
        f"Time: {elapsed:.0f}s",
        flush=True
    )

    # Show Images After Epoch 1, 5 and 15

    if epoch in (1, 5, EPOCHS):

        show_samples(epoch)


total_time = time.time() - total_start

print("\nGAN Training Completed Successfully!")


# ==========================================
# PLOT GENERATOR AND DISCRIMINATOR LOSSES
# ==========================================

plt.figure(figsize=(7, 3.5))

plt.plot(
    range(1, EPOCHS + 1),
    g_hist,
    "o-",
    label="Generator"
)

plt.plot(
    range(1, EPOCHS + 1),
    d_hist,
    "o-",
    label="Discriminator"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("GAN Training Losses")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# GENERATE NEW IMAGES
# ==========================================

print("\nGenerating New Fashion Images...")

new = generator(
    tf.random.normal([8, NOISE_DIM]),
    training=False
)

d_fake = tf.sigmoid(
    discriminator(new, training=False)
).numpy().ravel()

d_real = tf.sigmoid(
    discriminator(
        train_images[:8],
        training=False
    )
).numpy().ravel()

print("\n===== DISCRIMINATOR RESULTS =====")

print(
    "Discriminator P(real) for Real Images:",
    d_real.round(2)
)

print(
    "Discriminator P(real) for Generated Images:",
    d_fake.round(2)
)


# Display Newly Generated Images

fig, ax = plt.subplots(
    1, 8,
    figsize=(12, 1.8)
)

for i in range(8):

    ax[i].imshow(
        new[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )

    ax[i].set_title(
        f"{d_fake[i]:.2f}",
        fontsize=8
    )

    ax[i].axis("off")

plt.suptitle(
    "Brand-New Generated Fashion Images"
)

plt.tight_layout()

plt.show()


# ==========================================
# SAVE TRAINED GENERATOR MODEL
# ==========================================

generator.save(
    "fashion_dcgan_generator.keras"
)

print(
    "\nGenerator Saved to "
    "fashion_dcgan_generator.keras"
)


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("Training Images:", len(train_images))

print("Image Size: 28 x 28")

print("Noise Dimension:", NOISE_DIM)

print("Batch Size:", BATCH_SIZE)

print("Total Epochs:", EPOCHS)

print(
    "Generator Parameters:",
    generator.count_params()
)

print(
    "Discriminator Parameters:",
    discriminator.count_params()
)

print(
    f"Final Generator Loss: "
    f"{g_hist[-1]:.4f}"
)

print(
    f"Final Discriminator Loss: "
    f"{d_hist[-1]:.4f}"
)

print(
    f"Total Elapsed Time: "
    f"{total_time / 60:.2f} Minutes"
)

print("Model Saved Successfully!")

print("===================================")

print("\nPractical 4 Completed Successfully!")
