#P10 A : Generative Models for Text (Char-LSTM and GPT-2)
#yeh cmd cmd mei run krna hai # hata denaa

print("Practical 10a Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import time
import gc
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(0)
np.random.seed(0)

print("TensorFlow Version:", tf.__version__)

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# STEP 1: LOAD SHAKESPEARE DATASET
# ==========================================

print("\n===== LOADING DATASET =====")

path = "tinyshakespeare.txt"

url = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)

if not os.path.exists(path):

    print("Downloading Dataset...", flush=True)

    urllib.request.urlretrieve(url, path)

else:

    print("Loading Local Dataset...")

with open(path, encoding="utf-8") as f:

    text = f.read()

print("Dataset Loaded Successfully!")

print("Corpus Length:", len(text), "characters")

print("\n===== SAMPLE TEXT =====")

print(text[:300])


# ==========================================
# PART A: CHARACTER-LEVEL LSTM
# ==========================================

print("\n===== PART A: CHARACTER-LEVEL LSTM =====")


# Create Character Vocabulary

vocab = sorted(set(text))

char2idx = {

    c: i

    for i, c in enumerate(vocab)

}

idx2char = np.array(vocab)

print("Unique Characters:", len(vocab))

print("\nCharacter Vocabulary:")

print(vocab)


# Convert Characters into Integer Values

encoded = np.array(

    [char2idx[c] for c in text],

    dtype=np.int32

)

print("\nEncoded Text Sample:")

print(encoded[:50])


# ==========================================
# STEP 2: PREPARE TRAINING DATA
# ==========================================

SEQ_LEN = 100

BATCH = 64

CORPUS = encoded[:600000]

print("\n===== TRAINING CONFIGURATION =====")

print("Training Characters:", len(CORPUS))

print("Sequence Length:", SEQ_LEN)

print("Batch Size:", BATCH)


# Create Input and Target Sequences

ds = tf.data.Dataset.from_tensor_slices(

    CORPUS

).batch(

    SEQ_LEN + 1,

    drop_remainder=True

)

ds = ds.map(

    lambda chunk: (

        chunk[:-1],

        chunk[1:]

    )

)

ds = ds.shuffle(

    10000,

    seed=0

).batch(

    BATCH,

    drop_remainder=True

).prefetch(

    tf.data.AUTOTUNE

)


# Display Sample Input and Target

print("\n===== INPUT AND TARGET SAMPLE =====")

for x, y in ds.take(1):

    print(

        "Input:",

        repr(

            "".join(

                idx2char[x[0][:40].numpy()]

            )

        )

    )

    print(

        "Target:",

        repr(

            "".join(

                idx2char[y[0][:40].numpy()]

            )

        )

    )


# ==========================================
# STEP 3: BUILD LSTM MODEL
# ==========================================

print("\n===== BUILDING CHAR-LSTM MODEL =====")

model = keras.Sequential([

    keras.Input(shape=(None,)),

    layers.Embedding(

        len(vocab),

        64

    ),

    layers.LSTM(

        384,

        return_sequences=True

    ),

    layers.Dense(

        len(vocab)

    )

], name="char_lstm_shakespeare")

model.compile(

    optimizer=keras.optimizers.Adam(2e-3),

    loss=keras.losses.SparseCategoricalCrossentropy(

        from_logits=True

    )

)

model.summary()

print("\nModel Parameters:", model.count_params())


# ==========================================
# STEP 4: TEXT GENERATION FUNCTION
# ==========================================

def generate(seed, length=400, temperature=0.8):

    ids = [

        char2idx[c]

        for c in seed

    ]

    out = list(seed)

    for _ in range(length):

        logits = model(

            np.array([ids[-SEQ_LEN:]]),

            training=False

        )[0, -1].numpy() / temperature

        nxt = tf.random.categorical(

            logits[None, :],

            1

        )[0, 0].numpy()

        ids.append(int(nxt))

        out.append(idx2char[nxt])

    return "".join(out)


# ==========================================
# STEP 5: TRAIN LSTM MODEL
# ==========================================

print("\n===== TRAINING CHAR-LSTM MODEL =====")

EPOCHS = 8

loss_history = []

training_start = time.time()

for epoch in range(1, EPOCHS + 1):

    t = time.time()

    print(

        f"\nStarting Epoch {epoch}/{EPOCHS}...",

        flush=True

    )

    h = model.fit(

        ds,

        epochs=1,

        verbose=2

    )

    loss = h.history["loss"][0]

    loss_history.append(loss)

    print(

        f"Epoch {epoch}/{EPOCHS} - "

        f"Loss: {loss:.4f} "

        f"({time.time() - t:.0f}s)"

    )

    if epoch in (1, EPOCHS):

        print("\nGenerated Sample:")

        print(

            generate(

                "ROMEO:",

                200,

                0.8

            )

        )

training_time = time.time() - training_start

print("\nLSTM Training Completed!")

print(

    f"Total Training Time: {training_time:.2f} Seconds"

)


# ==========================================
# STEP 6: TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 4))

plt.plot(

    range(1, EPOCHS + 1),

    loss_history,

    marker="o",

    label="Training Loss"

)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Character-Level LSTM Training Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# STEP 7: TEMPERATURE-BASED GENERATION
# ==========================================

print("\n===== TEMPERATURE-BASED GENERATION =====")

for temp in [0.3, 0.8, 1.2]:

    print(f"\n===== Temperature {temp} =====")

    generated_text = generate(

        "JULIET:\n",

        350,

        temp

    )

    print(generated_text)


# ==========================================
# STEP 8: SAVE CHAR-LSTM MODEL
# ==========================================

model.save(

    "char_lstm_shakespeare.keras"

)

print("\nChar-LSTM Model Saved Successfully!")

print("File: char_lstm_shakespeare.keras")

lstm_parameters = model.count_params()

initial_loss = loss_history[0]

final_loss = loss_history[-1]

perplexity = np.exp(final_loss)

print("\n===== PART A RESULTS =====")

print("Vocabulary Size:", len(vocab))

print("Model Parameters:", lstm_parameters)

print("Training Epochs:", EPOCHS)

print(f"Initial Loss: {initial_loss:.4f}")

print(f"Final Loss: {final_loss:.4f}")

print(f"Training Perplexity: {perplexity:.4f}")

print("\nPart A Completed Successfully!")


# Release TensorFlow Model Memory

del model
del ds

keras.backend.clear_session()

gc.collect()


# ==========================================
# PART B: GPT-2 TEXT GENERATION
# ==========================================

print("\n===== PART B: GPT-2 TEXT GENERATION =====")

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed
)

from datasets import Dataset

print("PyTorch Version:", torch.__version__)

set_seed(42)

device = torch.device(

    "cuda" if torch.cuda.is_available() else "cpu"

)

print("Device:", device)

if device.type == "cpu":

    print(

        "WARNING: GPT-2 fine-tuning on CPU "

        "may take a long time."

    )


# ==========================================
# STEP 9: LOAD GPT-2 MODEL
# ==========================================

print("\nLoading GPT-2 Tokenizer...", flush=True)

tok = AutoTokenizer.from_pretrained(

    "gpt2"

)

tok.pad_token = tok.eos_token

print("Tokenizer Loaded Successfully!")

print("\nLoading GPT-2 Model...", flush=True)

gpt2 = AutoModelForCausalLM.from_pretrained(

    "gpt2"

)

gpt2.config.pad_token_id = tok.pad_token_id

gpt2.to(device)

gpt2.eval()

print("GPT-2 Model Loaded Successfully!")

gpt2_parameters = sum(

    p.numel()

    for p in gpt2.parameters()

)

print("GPT-2 Parameters:", gpt2_parameters)

print("GPT-2 Vocabulary Size:", len(tok))


# ==========================================
# STEP 10: GENERATE TEXT USING GPT-2
# ==========================================

prompt = (

    "The future of artificial intelligence "

    "in education"

)

print("\n===== GPT-2 TEXT GENERATION =====")

print("Input Prompt:", prompt)

inputs = tok(

    prompt,

    return_tensors="pt"

).to(device)

with torch.no_grad():

    outputs = gpt2.generate(

        **inputs,

        max_new_tokens=60,

        num_return_sequences=2,

        do_sample=True,

        top_p=0.95,

        pad_token_id=tok.eos_token_id

    )

for i, output in enumerate(outputs, start=1):

    print(f"\n===== GENERATED TEXT {i} =====")

    print(

        tok.decode(

            output,

            skip_special_tokens=True

        )

    )

print("\nGPT-2 Text Generation Completed!")


# ==========================================
# STEP 11: PREPARE FINE-TUNING DATASET
# ==========================================

print("\n===== PREPARING GPT-2 DATASET =====")

blocks = [

    text[i:i + 2000]

    for i in range(0, 400000, 2000)

]

ds_hf = Dataset.from_dict({

    "text": blocks

})

ds_hf = ds_hf.map(

    lambda b: tok(

        b["text"],

        truncation=True,

        max_length=256

    ),

    batched=True,

    remove_columns=["text"]

)

print("Training Characters: 400000")

print("Training Blocks:", len(blocks))

print("Maximum Token Length: 256")

print("Fine-Tuning Dataset Ready!")


# ==========================================
# STEP 12: GPT-2 FINE-TUNING
# ==========================================

print("\n===== GPT-2 FINE-TUNING =====")

print("Training Epochs: 1")

print("Learning Rate: 0.00005")

print("Batch Size: 8")

args = TrainingArguments(

    output_dir="gpt2-shakespeare",

    num_train_epochs=1,

    per_device_train_batch_size=8,

    learning_rate=5e-5,

    logging_steps=20,

    save_strategy="no",

    report_to="none",

    disable_tqdm=True,

    dataloader_num_workers=0,

    dataloader_pin_memory=(device.type == "cuda"),

    fp16=False,

    bf16=False

)

data_collator = DataCollatorForLanguageModeling(

    tokenizer=tok,

    mlm=False

)

trainer = Trainer(

    model=gpt2,

    args=args,

    train_dataset=ds_hf,

    data_collator=data_collator

)

print(

    "\nStarting GPT-2 Fine-Tuning...",

    flush=True

)

t = time.time()

train_result = trainer.train()

gpt2_time = time.time() - t

print("\nGPT-2 Fine-Tuning Completed!")

print(

    f"Training Loss: "

    f"{train_result.training_loss:.4f}"

)

print(

    f"Training Time: {gpt2_time:.2f} Seconds"

)


# ==========================================
# STEP 13: GENERATE FINE-TUNED TEXT
# ==========================================

print("\n===== FINE-TUNED GPT-2 GENERATION =====")

gpt2.eval()

device = next(gpt2.parameters()).device

prompt = "ROMEO:"

inputs = tok(

    prompt,

    return_tensors="pt"

).to(device)

with torch.no_grad():

    output = gpt2.generate(

        **inputs,

        max_new_tokens=120,

        do_sample=True,

        temperature=0.8,

        top_p=0.95,

        pad_token_id=tok.eos_token_id

    )

print(

    tok.decode(

        output[0],

        skip_special_tokens=True

    )

)


# ==========================================
# STEP 14: SAVE FINE-TUNED GPT-2
# ==========================================

print("\nSaving Fine-Tuned GPT-2 Model...")

gpt2.save_pretrained(

    "gpt2-shakespeare-final"

)

tok.save_pretrained(

    "gpt2-shakespeare-final"

)

print("GPT-2 Model Saved Successfully!")

print("\nPart B Completed Successfully!")


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("\nPART A: CHARACTER-LEVEL LSTM")

print("Dataset Characters:", len(text))

print("Vocabulary Size:", len(vocab))

print("Training Characters: 600000")

print("Sequence Length:", SEQ_LEN)

print("Model Parameters:", lstm_parameters)

print("Training Epochs:", EPOCHS)

print(f"Initial Loss: {initial_loss:.4f}")

print(f"Final Loss: {final_loss:.4f}")

print(f"Training Perplexity: {perplexity:.4f}")

print("Model: char_lstm_shakespeare.keras")

print("\nPART B: GPT-2")

print("Model Parameters:", gpt2_parameters)

print("Vocabulary Size:", len(tok))

print("Training Characters: 400000")

print("Training Blocks:", len(blocks))

print("Fine-Tuning Epochs: 1")

print(

    f"Training Loss: "

    f"{train_result.training_loss:.4f}"

)

print("Model: gpt2-shakespeare-final")

print("\n===================================")

print("\nPractical 10a Completed Successfully!")
