import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from datasets import load_dataset
tf.keras.utils.set_random_seed(0)
random.seed(0)
ds_train = load_dataset("fancyzhx/ag_news", split="train[:16000]")
ds_test = load_dataset("fancyzhx/ag_news", split="test")
class_names = ds_train.features["label"].names
train_text, y_train = ds_train["text"], np.array(ds_train["label"])
test_text, y_test = ds_test["text"][::3], np.array(ds_test["label"])[::3]
print("Classes:", class_names)
print("Train", len(train_text), "Test", len(test_text))
print("Example:", train_text[0][:120], "->", class_names[y_train[0]])
def add_typos(text, rate=0.15):
    out = []
    for w in text.split():
        if len(w) > 3 and random.random() < rate:
            i = random.randint(1, len(w) - 3)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return " ".join(out)
noisy_text = [add_typos(t) for t in test_text]
print("Typo example:", noisy_text[0][:120])
vocab_size, seq_len, embed_dim = 15000, 60, 64
vectorizer = layers.TextVectorization(max_tokens=vocab_size, output_sequence_length=seq_len)
vectorizer.adapt(train_text)
x_train = vectorizer(np.array(train_text)).numpy()
x_test = vectorizer(np.array(test_text)).numpy()
x_noisy = vectorizer(np.array(noisy_text)).numpy()
print("Vocabulary size:", len(vectorizer.get_vocabulary()), "| Sequence length:", seq_len)
def baseline():
    inp = keras.Input((seq_len,), dtype="int64")
    x = layers.Embedding(vocab_size, embed_dim)(inp)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    return keras.Model(inp, layers.Dense(4, activation="softmax")(x))
def cnn(kernels, gated):
    inp = keras.Input((seq_len,), dtype="int64")
    x = layers.Embedding(vocab_size, embed_dim)(inp)
    pooled = []
    for k in kernels:
        if gated:
            a = layers.Conv1D(96, k, padding="same")(x)
            g = layers.Conv1D(96, k, padding="same", activation="sigmoid")(x)
            c = layers.Multiply()([a, g])
        else:
            c = layers.Conv1D(96, k, padding="same", activation="relu")(x)
        pooled.append(layers.GlobalMaxPooling1D()(c))
    x = layers.Concatenate()(pooled) if len(pooled) > 1 else pooled[0]
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    return keras.Model(inp, layers.Dense(4, activation="softmax")(x))
builders = {"Mean-pooled embedding baseline": baseline,
            "1D CNN, single kernel (3)": lambda: cnn([3], False),
            "Multi-kernel 1D CNN (2,3,4,5)": lambda: cnn([2, 3, 4, 5], False),
            "Multi-kernel + gated conv (extension)": lambda: cnn([2, 3, 4, 5], True)}
rows, curves, seeds = [], {}, [0, 1, 2]
for name, build in builders.items():
    clean, noisy, times = [], [], []
    for s in seeds:
        tf.keras.utils.set_random_seed(s)
        m = build()
        m.compile(optimizer=keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t = time.time()
        h = m.fit(x_train, y_train, epochs=4, batch_size=128, validation_split=0.1, verbose=0)
        times.append(time.time() - t)
        clean.append(m.evaluate(x_test, y_test, verbose=0)[1])
        noisy.append(m.evaluate(x_noisy, y_test, verbose=0)[1])
        if s == 0:
            curves[name] = h.history["val_accuracy"]
            params = m.count_params()
    print(f"done: {name} | clean {np.mean(clean):.4f} | typos {np.mean(noisy):.4f}", flush=True)
    rows.append([name, params, np.mean(clean), np.mean(noisy), np.std(clean), np.std(noisy), np.mean(times)])
df = pd.DataFrame({"Model": [r[0] for r in rows], "Params": [r[1] for r in rows],
                   "Clean test acc (mean of 3 seeds)": [round(r[2], 4) for r in rows],
                   "Typo test acc (mean of 3 seeds)": [round(r[3], 4) for r in rows],
                   "Std clean": [round(r[4], 4) for r in rows],
                   "Drop from typos": [round(r[2] - r[3], 4) for r in rows],
                   "Time/run (s)": [round(r[6], 1) for r in rows]})
print("\n===== Comparison and ablation of the student-designed extension (gated convolution) =====")
print(df.to_string(index=False))
c = df["Clean test acc (mean of 3 seeds)"].tolist()
n = df["Typo test acc (mean of 3 seeds)"].tolist()
print(f"\nMulti-kernel CNN vs mean-pooled baseline (clean): {c[2] - c[0]:+.4f}")
print(f"Multi-kernel vs single-kernel CNN (clean): {c[2] - c[1]:+.4f}")
print(f"Ablation, contribution of gated convolution: clean {c[3] - c[2]:+.4f} | misspelled text {n[3] - n[2]:+.4f}")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, v in curves.items():
    ax[0].plot(range(1, 5), v, marker="o", label=name)
ax[0].set_title("Validation accuracy (seed 0)")
ax[0].set_xlabel("Epoch")
ax[0].legend(fontsize=6)
w = 0.38
idx = np.arange(len(df))
ax[1].bar(idx - w / 2, c, w, label="Clean")
ax[1].bar(idx + w / 2, n, w, label="With typos")
ax[1].set_xticks(idx)
ax[1].set_xticklabels(["Mean-pool", "CNN k=3", "Multi-kernel", "Gated"], fontsize=8)
ax[1].set_ylim(0.6, 0.95)
ax[1].set_title("Ablation: clean vs misspelled test text")
ax[1].legend()
plt.tight_layout()
plt.savefig("p4_ablation.png", dpi=120)
plt.show()
tf.keras.utils.set_random_seed(0)
m = builders["Multi-kernel + gated conv (extension)"]()
m.compile(optimizer=keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
m.fit(x_train, y_train, epochs=4, batch_size=128, verbose=0)
pred = m.predict(x_test, verbose=0).argmax(1)
cm = np.zeros((4, 4), int)
for t_, p_ in zip(y_test, pred):
    cm[t_, p_] += 1
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(4), class_names, rotation=30, fontsize=8)
plt.yticks(range(4), class_names, fontsize=8)
for i in range(4):
    for j in range(4):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.title("Gated multi-kernel CNN confusion matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("p4_confusion.png", dpi=120)
plt.show()
print("\nPer-class accuracy:", {class_names[i]: round(float(cm[i, i] / cm[i].sum()), 3) for i in range(4)})
for t in ["Stocks rally as oil prices fall and the dollar weakens", "The team won the championship game in overtime", "Scientists discover new planet orbiting a distant star"]:
    p = m.predict(vectorizer(np.array([t])).numpy(), verbose=0)[0]
    print(f"'{t}' ->", class_names[int(p.argmax())], round(float(p.max()), 3))
print("\nProgram 4 complete")
