import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.keras.utils.set_random_seed(0)
rng = np.random.RandomState(0)
T, NC = 50, 4
def memory_task(n):
    x = rng.randint(0, 4, size=(n, T))
    p = rng.randint(0, 10, size=n)
    x[np.arange(n), p] = 4
    return x, x[np.arange(n), p + 1]
xm_tr, ym_tr = memory_task(6000)
xm_te, ym_te = memory_task(1000)
print("Synthetic memory task: a marker token (4) appears in the first 10 steps; the label is the symbol right after it")
print("The sequence has", T, "steps, so the model must remember that symbol across 40+ distractor steps")
print("Example sequence:", xm_tr[0].tolist(), "-> label", ym_tr[0])
def rnn_classifier(cell, units=32, gain=None, activation="tanh"):
    kw = {}
    if gain is not None:
        kw = dict(recurrent_initializer=keras.initializers.Orthogonal(gain=gain))
    inp = keras.Input((T,), dtype="int32")
    x = layers.Embedding(5, 8)(inp)
    if cell == "SimpleRNN":
        x = layers.SimpleRNN(units, activation=activation, **kw)(x)
    else:
        x = {"LSTM": layers.LSTM, "GRU": layers.GRU}[cell](units)(x)
    return keras.Model(inp, layers.Dense(NC, activation="softmax")(x))
print("\n===== PART 1: SimpleRNN vs LSTM vs GRU on the memory task =====")
rows, curves = [], {}
for cell in ["SimpleRNN", "LSTM", "GRU"]:
    tf.keras.utils.set_random_seed(0)
    m = rnn_classifier(cell)
    m.compile(optimizer=keras.optimizers.Adam(5e-3, clipnorm=1.0), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t = time.time()
    h = m.fit(xm_tr, ym_tr, epochs=30, batch_size=128, validation_split=0.1, verbose=0)
    dt = time.time() - t
    acc = m.evaluate(xm_te, ym_te, verbose=0)[1]
    curves[cell] = h.history["val_accuracy"]
    rows.append([cell, m.count_params(), round(h.history["accuracy"][-1], 4), round(acc, 4), round(dt, 1)])
    print(f"done: {cell} test acc {acc:.4f}", flush=True)
print(pd.DataFrame(rows, columns=["Model", "Params", "Train acc", "Test acc (chance 0.25)", "Time (s)"]).to_string(index=False))
plt.figure(figsize=(6, 4))
for k, v in curves.items():
    plt.plot(range(1, 31), v, label=k)
plt.axhline(0.25, color="gray", linestyle=":", label="chance")
plt.xlabel("Epoch")
plt.ylabel("Validation accuracy")
plt.title(f"Memory task (sequence length {T})")
plt.legend()
plt.tight_layout()
plt.savefig("p6_memory_task.png", dpi=120)
plt.show()
print("\n===== PART 2: Vanishing and exploding gradients =====")
def grad_profile(model, x, y):
    with tf.GradientTape() as tape:
        e = model.layers[1](x)
        tape.watch(e)
        out = model.layers[3](model.layers[2](e))
        loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, out))
    g = tape.gradient(loss, e)
    return tf.norm(g, axis=2).numpy().mean(axis=0)
xb, yb = xm_tr[:256], ym_tr[:256]
profiles = {}
for label, cell, gain, act in [("SimpleRNN tanh (vanishing)", "SimpleRNN", 0.9, "tanh"), ("LSTM", "LSTM", None, "tanh"), ("GRU", "GRU", None, "tanh"),
                               ("SimpleRNN relu gain 2.0 (exploding)", "SimpleRNN", 2.0, "relu")]:
    tf.keras.utils.set_random_seed(1)
    profiles[label] = grad_profile(rnn_classifier(cell, gain=gain, activation=act), xb, yb)
rows = [[k, f"{v[0]:.2e}", f"{v[-1]:.2e}", f"{v[0] / (v[-1] + 1e-30):.2e}"] for k, v in profiles.items()]
print("Gradient norm of the loss w.r.t. the input embedding at time step t (untrained models)")
print(pd.DataFrame(rows, columns=["Model", "Norm at t=0 (oldest)", f"Norm at t={T - 1} (newest)", "Ratio oldest/newest"]).to_string(index=False))
plt.figure(figsize=(7, 4.5))
for k, v in profiles.items():
    plt.semilogy(range(T), v + 1e-30, label=k)
plt.xlabel("Time step t")
plt.ylabel("Gradient norm (log scale)")
plt.title("Gradient flow back through time")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig("p6_gradient_flow.png", dpi=120)
plt.show()
print("\nGradient clipping on the exploding configuration (SGD lr=0.05)")
rows, losses = [], {}
for name, kw in [("No clipping", {}), ("clipnorm=1.0", dict(clipnorm=1.0))]:
    tf.keras.utils.set_random_seed(1)
    m = rnn_classifier("SimpleRNN", gain=2.0, activation="relu")
    m.compile(optimizer=keras.optimizers.SGD(0.05, **kw), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(xm_tr, ym_tr, epochs=6, batch_size=64, verbose=0)
    losses[name] = h.history["loss"]
    rows.append([name, [round(float(l), 3) for l in h.history["loss"][:4]], round(float(h.history["loss"][-1]), 4), bool(np.isnan(h.history["loss"][-1])), round(m.evaluate(xm_te, ym_te, verbose=0)[1], 4)])
print(pd.DataFrame(rows, columns=["Setting", "Loss (first 4 epochs)", "Final loss", "Diverged (NaN)", "Test acc"]).to_string(index=False))
plt.figure(figsize=(6, 4))
for k, v in losses.items():
    plt.plot(range(1, 7), v, marker="o", label=k)
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("Exploding gradients: effect of clipping")
plt.legend()
plt.tight_layout()
plt.savefig("p6_clipping.png", dpi=120)
plt.show()
print("\n===== PART 3: Sentiment classifier with stacked / bidirectional layers and masking =====")
vocab, maxlen = 10000, 100
(xs_tr, ys_tr), (xs_te, ys_te) = keras.datasets.imdb.load_data(num_words=vocab)
idx = np.random.RandomState(1).permutation(len(xs_tr))[:6000]
xs_tr, ys_tr = xs_tr[idx], ys_tr[idx]
idt = np.random.RandomState(2).permutation(len(xs_te))[:2000]
xs_te, ys_te = xs_te[idt], ys_te[idt]
xs_tr = keras.utils.pad_sequences(xs_tr, maxlen=maxlen, padding="post", truncating="post")
xs_te = keras.utils.pad_sequences(xs_te, maxlen=maxlen, padding="post", truncating="post")
print("IMDB reviews:", xs_tr.shape, "train |", xs_te.shape, "test | padded with 0 at the end, 0 is masked")
print("Fraction of padded positions in train:", round(float((xs_tr == 0).mean()), 3))
def sentiment(kind, mask=True):
    inp = keras.Input((None,), dtype="int32")
    x = layers.Embedding(vocab, 32, mask_zero=mask)(inp)
    if kind == "SimpleRNN":
        x = layers.SimpleRNN(32)(x)
    elif kind == "GRU":
        x = layers.GRU(32)(x)
    elif kind == "LSTM":
        x = layers.LSTM(32)(x)
    elif kind == "Stacked LSTM (2 layers)":
        x = layers.LSTM(32, return_sequences=True)(x)
        x = layers.LSTM(32)(x)
    elif kind == "Bidirectional LSTM":
        x = layers.Bidirectional(layers.LSTM(32))(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
def fit_eval(m, epochs=4):
    m.compile(optimizer=keras.optimizers.Adam(3e-3, clipnorm=1.0), loss="binary_crossentropy", metrics=["accuracy"])
    t = time.time()
    h = m.fit(xs_tr, ys_tr, epochs=epochs, batch_size=64, validation_split=0.1, verbose=0)
    return h.history, time.time() - t, m.evaluate(xs_te, ys_te, verbose=0)[1]
rows, sent_models = [], {}
for kind in ["SimpleRNN", "GRU", "LSTM", "Stacked LSTM (2 layers)", "Bidirectional LSTM"]:
    tf.keras.utils.set_random_seed(0)
    m = sentiment(kind)
    h, dt, acc = fit_eval(m)
    sent_models[kind] = m
    rows.append([kind, m.count_params(), round(h["accuracy"][-1], 4), round(h["val_accuracy"][-1], 4), round(acc, 4), round(dt, 1), round(dt / 4, 1)])
    print(f"done: {kind} test acc {acc:.4f}", flush=True)
df = pd.DataFrame(rows, columns=["Model", "Params", "Train acc", "Val acc", "Test acc", "Train time (s)", "Sec/epoch"])
print("\nComparison of performance, parameter count and training time")
print(df.to_string(index=False))
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].bar(range(len(df)), df["Test acc"])
ax[0].set_ylim(0.4, 0.9)
ax[0].set_title("Test accuracy")
ax[1].bar(range(len(df)), df["Params"])
ax[1].set_title("Parameter count")
ax[2].bar(range(len(df)), df["Train time (s)"])
ax[2].set_title("Training time (s)")
for a in ax:
    a.set_xticks(range(len(df)))
    a.set_xticklabels(["SimpleRNN", "GRU", "LSTM", "Stacked\nLSTM", "BiLSTM"], fontsize=8)
plt.tight_layout()
plt.savefig("p6_sentiment_comparison.png", dpi=120)
plt.show()
print("\nMasking check for padded sequences")
tf.keras.utils.set_random_seed(0)
nomask = sentiment("Bidirectional LSTM", mask=False)
_, dt, acc_nomask = fit_eval(nomask)
masked = sent_models["Bidirectional LSTM"]
print("Bidirectional LSTM test accuracy WITH masking:", float(df.loc[df.Model == "Bidirectional LSTM", "Test acc"].iloc[0]), "| WITHOUT masking:", round(acc_nomask, 4))
review = next(r for r in xs_te if 20 < (r != 0).sum() < 70)
review = review[review != 0]
print("Same review (", len(review), "real tokens ) padded with zeros to different lengths -> predicted P(positive)")
rows = []
for L in [100, 150, 200, 300]:
    padded = keras.utils.pad_sequences([review], maxlen=L, padding="post")
    rows.append([L, round(float(masked.predict(padded, verbose=0)[0, 0]), 5), round(float(nomask.predict(padded, verbose=0)[0, 0]), 5)])
print(pd.DataFrame(rows, columns=["Padded length", "With masking", "Without masking"]).to_string(index=False))
print("\nProgram 6 complete")
