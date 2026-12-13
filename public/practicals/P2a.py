#P2 A : Chatbot using Transformer Models

print("Practical 2a Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import json
import random
import numpy as np
import torch

# ==========================================
# PART A: BERT QUESTION ANSWERING CHATBOT
# ==========================================

print("\n===== PART A: BERT CHATBOT =====")

import transformers
from transformers import AutoTokenizer
from transformers import AutoModelForQuestionAnswering

print("Transformers Version:", transformers.__version__)

model_name = "deepset/bert-base-cased-squad2"

print("Loading BERT Model...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(model_name)

qa_model = AutoModelForQuestionAnswering.from_pretrained(
    model_name
)

qa_model.eval()

print("BERT Model Loaded Successfully!")

# Context for Question Answering

context = """
The Bengal tiger was chosen as the national animal
in a meeting of the Indian wildlife board in 1972
and was adopted officially in April 1973.
It was chosen over the Asiatic lion due to the wider
presence of the tiger across India.

Indian peacock was designated as the national bird
of India in February 1963.

Indian elephant is the largest terrestrial mammal
in India and a cultural symbol throughout its range,
appearing in various religious traditions and mythologies.

Indian banyan is a large tree native to the Indian
subcontinent and produces aerial roots from the branches
which grow downwards, eventually becoming trunks.

Mango is a large fruit tree with many varieties,
believed to have originated in northeast India.

Lotus is an aquatic plant adapted to grow in the flood
plains. Lotus seeds can remain dormant and viable
for many years, therefore the plant is regarded
as a symbol of longevity.
"""

questions = [
    "What is the National animal of India?",
    "What is the National bird of India?",
    "What is the largest terrestrial mammal in India?",
    "Which tree produces aerial roots?",
    "Which fruit originated in northeast India?",
    "What is the symbol of longevity?"
]

print("\nEncoded First Question:")
print(tokenizer.encode(questions[0]))


# Updated BERT Chatbot Function

def chatbot(question, context):

    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    context_tokens = inputs.sequence_ids(0)

    with torch.no_grad():
        outputs = qa_model(**inputs)

    start_probs = torch.softmax(
        outputs.start_logits[0], dim=0
    )

    end_probs = torch.softmax(
        outputs.end_logits[0], dim=0
    )

    candidates = [
        (float(start_probs[s] * end_probs[e]), s, e)

        for s in range(len(context_tokens))
        if context_tokens[s] == 1

        for e in range(
            s, min(s + 30, len(context_tokens))
        )
        if context_tokens[e] == 1
    ]

    if not candidates:
        return "Answer not found", 0.0

    score, start, end = max(candidates)

    answer = tokenizer.decode(
        inputs["input_ids"][0][start:end + 1],
        skip_special_tokens=True
    )

    return answer, score


# Display BERT Results

print("\n===== BERT CHATBOT RESULTS =====")

for q in questions:

    ans, score = chatbot(q, context)

    print(f"Question: {q}")
    print(f"Answer: {ans}")
    print(f"Confidence: {score:.2f}\n")

print("Part A Completed Successfully!")


# ==========================================
# PART B: TRANSFORMER INTENT CHATBOT
# ==========================================

print("\n===== PART B: INTENT CHATBOT =====")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(7)
np.random.seed(7)
random.seed(7)

print("TensorFlow Version:", tf.__version__)


# Load Dataset

path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "intents.json"
)

print("Loading Dataset...", flush=True)

if not os.path.exists(path):
    raise FileNotFoundError(
        "Place intents.json inside the AAI folder"
    )

with open(path, encoding="utf-8") as f:
    intents = json.load(f)["intents"]

sentences = []
tags = []

for it in intents:

    for p in it["patterns"]:

        sentences.append(p)
        tags.append(it["tag"])

classes = sorted(set(tags))

tag2id = {
    t: i for i, t in enumerate(classes)
}

y = np.array([
    tag2id[t] for t in tags
])

print("Dataset Loaded Successfully!")
print("\nIntents:", classes)
print("Total Intents:", len(classes))
print("Training Sentences:", len(sentences))


# Text Vectorization

MAX_LEN = 12

vectorizer = layers.TextVectorization(
    max_tokens=1000,
    output_sequence_length=MAX_LEN
)

vectorizer.adapt(tf.constant(sentences))

X = vectorizer(tf.constant(sentences)).numpy()

VOCAB = vectorizer.vocabulary_size()

print("Vocabulary Size:", VOCAB)
print(sentences[0], "->", X[0])


# Token and Position Embedding

class TokenAndPositionEmbedding(layers.Layer):

    def __init__(
        self, maxlen, vocab_size, embed_dim, **kw
    ):

        super().__init__(**kw)

        self.token_emb = layers.Embedding(
            vocab_size, embed_dim
        )

        self.pos_emb = layers.Embedding(
            maxlen, embed_dim
        )

    def call(self, x):

        positions = tf.range(
            start=0,
            limit=tf.shape(x)[-1],
            delta=1
        )

        return (
            self.token_emb(x)
            + self.pos_emb(positions)
        )


# Transformer Block

class TransformerBlock(layers.Layer):

    def __init__(
        self, embed_dim, num_heads,
        ff_dim, rate=0.1, **kw
    ):

        super().__init__(**kw)

        self.att = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])

        self.norm1 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.norm2 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.drop1 = layers.Dropout(rate)
        self.drop2 = layers.Dropout(rate)

    def call(self, x, training=False):

        attn = self.att(x, x)

        x = self.norm1(
            x + self.drop1(
                attn, training=training
            )
        )

        return self.norm2(
            x + self.drop2(
                self.ffn(x),
                training=training
            )
        )


# Build Transformer Model

print("\nBuilding Transformer Model...")

EMBED = 32
HEADS = 2
FF = 64

inputs = keras.Input(
    shape=(MAX_LEN,),
    dtype="int64"
)

x = TokenAndPositionEmbedding(
    MAX_LEN, VOCAB, EMBED
)(inputs)

x = TransformerBlock(
    EMBED, HEADS, FF
)(x)

x = layers.GlobalAveragePooling1D()(x)

x = layers.Dropout(0.2)(x)

x = layers.Dense(
    32, activation="relu"
)(x)

outputs = layers.Dense(
    len(classes),
    activation="softmax"
)(x)

model = keras.Model(
    inputs,
    outputs,
    name="transformer_intent_classifier"
)

model.summary()


# Compile Model

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# Train Model

print("\nTraining Transformer Model...", flush=True)

hist = model.fit(
    X,
    y,
    epochs=150,
    batch_size=16,
    verbose=2
)

print("\nFinal Training Accuracy:",
      round(hist.history["accuracy"][-1], 4))

print("Final Training Loss:",
      round(hist.history["loss"][-1], 4))


# Evaluate on Unseen Questions

test = [
    ("hello there, anybody around?", "greeting"),
    ("how much do I have to pay for the course", "fees"),
    ("what is the procedure to join the college", "admission"),
    ("is data science offered here", "courses"),
    ("at what time does the college start", "timings"),
    ("how long can I keep a library book", "library"),
    ("when is the semester exam", "exam"),
    ("do companies come for campus recruitment", "placement"),
    ("give me your phone number", "contact"),
    ("thanks for helping me", "thanks"),
    ("ok bye", "goodbye"),
    ("where can I download the hall ticket", "exam")
]

probs = model.predict(
    vectorizer(tf.constant([t for t, _ in test])),
    verbose=0
)

correct = 0

print("\n===== UNSEEN QUESTIONS =====")

for (q, true), p in zip(test, probs):

    pred = classes[p.argmax()]

    correct += pred == true

    result = (
        "OK" if pred == true
        else "Expected " + true
    )

    print(
        f"{q:<45} -> {pred:<10} "
        f"({p.max():.2f}) {result}"
    )

print(
    f"\nAccuracy on Unseen Questions: "
    f"{correct}/{len(test)}"
)


# Chatbot Response Function

responses = {
    it["tag"]: it["responses"]
    for it in intents
}

def chat(message, threshold=0.45):

    p = model.predict(
        vectorizer(tf.constant([message])),
        verbose=0
    )[0]

    if p.max() < threshold:

        return (
            "Sorry, I did not understand. "
            "Please ask about admissions, fees, "
            "courses, exams, library or placements."
        )

    return random.choice(
        responses[classes[p.argmax()]]
    )


# Sample Conversation

conversation = [
    "Hi",
    "What courses do you offer?",
    "how much are the fees for MSc IT?",
    "when are the exams held?",
    "what is the weather in Paris?",
    "thank you",
    "bye"
]

print("\n===== SAMPLE CONVERSATION =====")

for m in conversation:

    print("You    :", m)
    print("Chatbot:", chat(m), "\n")


# Final Results

print("\n========== FINAL RESULTS ==========")

print("Total Intents:", len(classes))
print("Training Sentences:", len(sentences))
print("Vocabulary Size:", VOCAB)
print("Model Parameters:", model.count_params())

print(
    f"Training Accuracy: "
    f"{hist.history['accuracy'][-1] * 100:.2f}%"
)

print(
    f"Unseen Questions Accuracy: "
    f"{correct / len(test) * 100:.2f}%"
)

print("===================================")


# Interactive Chatbot

print("\n===== INTERACTIVE CHATBOT =====")
print("Type quit or exit to stop.")

while True:

    msg = input("You: ")

    if msg.lower().strip() in ("quit", "exit"):
        break

    print("Chatbot:", chat(msg))


print("\nThankyou...!")
