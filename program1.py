import time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
tf.keras.utils.set_random_seed(42)
(x_all, y_all), (x_te, y_te) = keras.datasets.fashion_mnist.load_data()
x_all = x_all.astype("float32")[..., None] / 255.0
x_te = x_te.astype("float32")[..., None] / 255.0
x_tr, y_tr = x_all[:5000], y_all[:5000]
x_va, y_va = x_all[5000:6000], y_all[5000:6000]
x_te, y_te = x_te[:2000], y_te[:2000]
print("Train", x_tr.shape, "Val", x_va.shape, "Test", x_te.shape)
def mlp(hidden=(128, 128), dropout=0.0, l2=0.0, augment=False, residual=False):
    reg = regularizers.l2(l2) if l2 else None
    inp = keras.Input((28, 28, 1))
    x = inp
    if augment:
        x = layers.RandomTranslation(0.1, 0.1)(x)
        x = layers.RandomRotation(0.05)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(hidden[0], activation="relu", kernel_regularizer=reg)(x)
    for h in hidden[1:]:
        y = layers.Dense(h, activation="relu", kernel_regularizer=reg)(x)
        if dropout:
            y = layers.Dropout(dropout)(y)
        if residual:
            y = layers.Dense(hidden[0], kernel_regularizer=reg)(y) if h != hidden[0] else y
            x = layers.Activation("relu")(layers.Add()([x, y]))
        else:
            x = y
    out = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inp, out)
def train(model, opt, epochs, batch_size, x=x_tr, y=y_tr, callbacks=None):
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t = time.time()
    h = model.fit(x, y, epochs=epochs, batch_size=batch_size, validation_data=(x_va, y_va), verbose=0, callbacks=callbacks)
    return h.history, time.time() - t
def test_acc(model):
    return model.evaluate(x_te, y_te, verbose=0)[1]
print("\n===== PART 1: Batch vs Stochastic vs Mini-batch Gradient Descent =====")
xs, ys = x_tr[:1000], y_tr[:1000]
modes = {"Batch GD (bs=1000)": 1000, "Stochastic GD (bs=1)": 1, "Mini-batch GD (bs=32)": 32}
rows, curves = [], {}
for name, bs in modes.items():
    tf.keras.utils.set_random_seed(1)
    m = mlp()
    h, t = train(m, keras.optimizers.SGD(0.05), 3, bs, xs, ys)
    curves[name] = h["loss"]
    rows.append([name, bs, 1000 // bs, round(h["loss"][-1], 4), round(h["val_accuracy"][-1], 4), round(t, 1)])
df1 = pd.DataFrame(rows, columns=["Method", "Batch size", "Updates/epoch", "Final train loss", "Val acc", "Time (s)"])
print(df1.to_string(index=False))
plt.figure(figsize=(6, 4))
for k, v in curves.items():
    plt.plot(range(1, 4), v, marker="o", label=k)
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("Gradient descent variants (SGD lr=0.05, 1000 samples)")
plt.legend()
plt.tight_layout()
plt.savefig("p1_gd_variants.png", dpi=120)
plt.show()
print("\n===== PART 2: Optimizers with constant vs scheduled learning rate =====")
steps = 5000 // 64 * 8
def make_opt(name, sched):
    lr = 0.01 if name in ("SGD+Momentum", "Nesterov") else 0.001
    if sched == "Cosine decay":
        lr = keras.optimizers.schedules.CosineDecay(lr, steps)
    elif sched == "Exponential decay":
        lr = keras.optimizers.schedules.ExponentialDecay(lr, 78, 0.8)
    return {"SGD+Momentum": lambda: keras.optimizers.SGD(lr, momentum=0.9),
            "Nesterov": lambda: keras.optimizers.SGD(lr, momentum=0.9, nesterov=True),
            "RMSprop": lambda: keras.optimizers.RMSprop(lr),
            "Adam": lambda: keras.optimizers.Adam(lr)}[name]()
rows, hist2 = [], {}
for name in ["SGD+Momentum", "Nesterov", "RMSprop", "Adam"]:
    for sched in ["Constant", "Cosine decay", "Exponential decay"]:
        tf.keras.utils.set_random_seed(2)
        m = mlp()
        h, t = train(m, make_opt(name, sched), 8, 64)
        hist2[(name, sched)] = h["val_accuracy"]
        rows.append([name, sched, round(h["loss"][-1], 4), round(h["val_accuracy"][-1], 4), round(test_acc(m), 4), round(t, 1)])
df2 = pd.DataFrame(rows, columns=["Optimizer", "LR schedule", "Train loss", "Val acc", "Test acc", "Time (s)"])
print(df2.to_string(index=False))
plt.figure(figsize=(8, 4.5))
for (n, s), v in hist2.items():
    plt.plot(range(1, 9), v, label=f"{n} / {s}", linestyle={"Constant": "-", "Cosine decay": "--", "Exponential decay": ":"}[s])
plt.xlabel("Epoch")
plt.ylabel("Validation accuracy")
plt.title("Optimizers and learning-rate schedules")
plt.legend(fontsize=6, ncol=2)
plt.tight_layout()
plt.savefig("p1_optimizers.png", dpi=120)
plt.show()
print("\n===== PART 3: Overfitting, Dropout, L2, Augmentation, Early stopping =====")
xo, yo = x_tr[:800], y_tr[:800]
configs = {"Baseline": dict(hidden=(512, 512)),
           "Dropout 0.5": dict(hidden=(512, 512), dropout=0.5),
           "L2 (1e-3)": dict(hidden=(512, 512), l2=1e-3),
           "Augmentation": dict(hidden=(512, 512), augment=True),
           "Dropout+L2+Aug": dict(hidden=(512, 512), dropout=0.3, l2=5e-4, augment=True)}
rows, hist3 = [], {}
for name, cfg in configs.items():
    tf.keras.utils.set_random_seed(3)
    m = mlp(**cfg)
    h, t = train(m, keras.optimizers.Adam(1e-3), 30, 32, xo, yo)
    hist3[name] = h
    gap = h["accuracy"][-1] - h["val_accuracy"][-1]
    rows.append([name, round(h["accuracy"][-1], 4), round(h["val_accuracy"][-1], 4), round(gap, 4), round(test_acc(m), 4)])
df3 = pd.DataFrame(rows, columns=["Config (800 train samples, 30 epochs)", "Train acc", "Val acc", "Train-Val gap", "Test acc"])
print(df3.to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, h in hist3.items():
    ax[0].plot(h["accuracy"], label=name)
    ax[1].plot(h["val_loss"], label=name)
ax[0].set_title("Training accuracy")
ax[1].set_title("Validation loss")
for a in ax:
    a.set_xlabel("Epoch")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig("p1_overfitting.png", dpi=120)
plt.show()
print("\nEarly stopping (patience=4, restore best weights)")
tf.keras.utils.set_random_seed(3)
m = mlp(hidden=(512, 512))
es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
h, t = train(m, keras.optimizers.Adam(1e-3), 60, 32, xo, yo, [es])
best = int(np.argmin(h["val_loss"])) + 1
print("Epochs run:", len(h["loss"]), "of 60 | Best epoch:", best, "| Best val loss:", round(min(h["val_loss"]), 4))
print("Test accuracy with early stopping:", round(test_acc(m), 4))
plt.figure(figsize=(6, 4))
plt.plot(h["loss"], label="train loss")
plt.plot(h["val_loss"], label="val loss")
plt.axvline(best - 1, color="g", linestyle="--", label="best epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Early stopping")
plt.legend()
plt.tight_layout()
plt.savefig("p1_early_stopping.png", dpi=120)
plt.show()
print("\n===== PART 4: Plain MLP vs Residual MLP (same seed, optimizer, epochs) =====")
rows, hist4 = [], {}
for depth in [4, 8]:
    for res in [False, True]:
        tf.keras.utils.set_random_seed(4)
        m = mlp(hidden=(128,) * depth, residual=res)
        h, t = train(m, keras.optimizers.Adam(1e-3), 10, 64)
        hist4[(depth, res)] = h["val_loss"]
        rows.append([f"{'Residual' if res else 'Plain'} MLP", depth, m.count_params(), round(h["loss"][-1], 4), round(h["val_accuracy"][-1], 4), round(test_acc(m), 4), round(t, 1)])
df4 = pd.DataFrame(rows, columns=["Model", "Hidden layers", "Params", "Train loss", "Val acc", "Test acc", "Time (s)"])
print(df4.to_string(index=False))
plt.figure(figsize=(6, 4))
for (d, r), v in hist4.items():
    plt.plot(v, label=f"{'Residual' if r else 'Plain'} depth {d}")
plt.xlabel("Epoch")
plt.ylabel("Validation loss")
plt.title("Plain vs residual MLP")
plt.legend()
plt.tight_layout()
plt.savefig("p1_residual.png", dpi=120)
plt.show()
print("\nProgram 1 complete")
