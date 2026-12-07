import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from numpy.lib.stride_tricks import sliding_window_view
from datasets import load_dataset
from huggingface_hub import ModelCard, HfApi
tf.keras.utils.set_random_seed(0)
np.random.seed(0)
print("===== PART 1: Hugging Face Hub, dataset loading and model cards =====")
api = HfApi()
info = api.dataset_info("uoft-cs/cifar10")
print("Dataset repo:", info.id, "| downloads:", info.downloads, "| likes:", info.likes)
ds_train = load_dataset("uoft-cs/cifar10", split="train[:10000]")
ds_test = load_dataset("uoft-cs/cifar10", split="test[:2000]")
print(ds_train)
print("Features:", ds_train.features)
class_names = ds_train.features["label"].names
print("Classes:", class_names)
card = ModelCard.load("google/mobilenet_v2_1.0_224")
meta = card.data.to_dict()
print("\nModel card: google/mobilenet_v2_1.0_224")
print("License:", meta.get("license"), "| Tags:", meta.get("tags"), "| Trained on:", meta.get("datasets"))
print("Card excerpt:", card.text.strip().split("\n\n")[1][:300])
def to_arrays(ds):
    x = np.stack([np.array(im) for im in ds["img"]]).astype("float32") / 255.0
    return x, np.array(ds["label"])
x_train, y_train = to_arrays(ds_train)
x_test, y_test = to_arrays(ds_test)
print("\nTrain", x_train.shape, "Test", x_test.shape)
fig, ax = plt.subplots(2, 5, figsize=(9, 4))
for i, a in enumerate(ax.ravel()):
    a.imshow(x_train[i])
    a.set_title(class_names[y_train[i]], fontsize=8)
    a.axis("off")
plt.suptitle("CIFAR-10 samples loaded from the Hugging Face Hub")
plt.tight_layout()
plt.savefig("p2_samples.png", dpi=120)
plt.show()
print("\n===== PART 2: Convolution and max-pooling in NumPy =====")
def conv2d(img, kernel, stride=1, padding=0):
    if padding:
        img = np.pad(img, padding)
    win = sliding_window_view(img, kernel.shape)[::stride, ::stride]
    return np.tensordot(win, kernel, axes=([2, 3], [0, 1]))
def maxpool2d(img, size=2, stride=2):
    win = sliding_window_view(img, (size, size))[::stride, ::stride]
    return win.max(axis=(2, 3))
def conv2d_loops(img, kernel, stride=1, padding=0):
    if padding:
        img = np.pad(img, padding)
    k = kernel.shape[0]
    oh = (img.shape[0] - k) // stride + 1
    ow = (img.shape[1] - k) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.sum(img[i * stride:i * stride + k, j * stride:j * stride + k] * kernel)
    return out
gray = x_train[7].mean(axis=2)
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype="float32")
sobel_y = sobel_x.T
blur = np.ones((3, 3), dtype="float32") / 9
a = conv2d(gray, sobel_x, 1, 1)
b = conv2d_loops(gray, sobel_x, 1, 1)
c = tf.nn.conv2d(gray[None, :, :, None], sobel_x[:, :, None, None], 1, "SAME").numpy()[0, :, :, 0]
print("Vectorised vs loop conv max abs diff:", float(np.abs(a - b).max()))
print("NumPy vs TensorFlow conv2d (SAME) max abs diff:", float(np.abs(a - c).max()))
mp = maxpool2d(gray, 2, 2)
mp_tf = tf.nn.max_pool2d(gray[None, :, :, None], 2, 2, "VALID").numpy()[0, :, :, 0]
print("NumPy vs TensorFlow max-pool max abs diff:", float(np.abs(mp - mp_tf).max()))
edges = np.hypot(conv2d(gray, sobel_x, 1, 1), conv2d(gray, sobel_y, 1, 1))
fig, ax = plt.subplots(1, 5, figsize=(14, 3))
for a_, im, t in zip(ax, [gray, conv2d(gray, blur, 1, 1), conv2d(gray, sobel_x, 1, 1), edges, maxpool2d(edges)],
                     ["Grayscale 32x32", "Blur 3x3", "Sobel-X", "Edge magnitude", "Max-pool 2x2 of edges"]):
    a_.imshow(im, cmap="gray")
    a_.set_title(t, fontsize=9)
    a_.axis("off")
plt.tight_layout()
plt.savefig("p2_numpy_conv_pool.png", dpi=120)
plt.show()
print("\n===== PART 3: Kernel size, stride and padding =====")
rows = []
n = gray.shape[0]
for k in [3, 5, 7]:
    for s in [1, 2]:
        for p in [0, k // 2]:
            out = conv2d(gray, np.ones((k, k), dtype="float32") / (k * k), s, p)
            rows.append([k, s, p, out.shape, (n + 2 * p - k) // s + 1, k * k])
df = pd.DataFrame(rows, columns=["Kernel", "Stride", "Padding", "Output shape (NumPy)", "Formula (N+2P-K)/S+1", "Params/filter"])
print(df.to_string(index=False))
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
for a_, (k, s, p) in zip(ax, [(3, 1, 1), (7, 1, 3), (3, 2, 1), (3, 1, 0)]):
    out = conv2d(gray, np.ones((k, k), dtype="float32") / (k * k), s, p)
    a_.imshow(out, cmap="gray")
    a_.set_title(f"k={k} s={s} p={p}\nout {out.shape}", fontsize=9)
    a_.axis("off")
plt.tight_layout()
plt.savefig("p2_kernel_stride_padding.png", dpi=120)
plt.show()
print("\n===== PART 4: Basic CNN for CIFAR-10 =====")
model = keras.Sequential([
    keras.Input((32, 32, 3)),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")])
model.summary()
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
t = time.time()
hist = model.fit(x_train, y_train, epochs=12, batch_size=64, validation_split=0.1, verbose=2)
print("Training time (s):", round(time.time() - t, 1))
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print("Test loss:", round(loss, 4), "| Test accuracy:", round(acc, 4))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(hist.history["accuracy"], label="train")
ax[0].plot(hist.history["val_accuracy"], label="val")
ax[0].set_title("Accuracy")
ax[1].plot(hist.history["loss"], label="train")
ax[1].plot(hist.history["val_loss"], label="val")
ax[1].set_title("Loss")
for a_ in ax:
    a_.set_xlabel("Epoch")
    a_.legend()
plt.tight_layout()
plt.savefig("p2_cnn_curves.png", dpi=120)
plt.show()
pred = model.predict(x_test, verbose=0).argmax(1)
cm = np.zeros((10, 10), int)
for t_, p_ in zip(y_test, pred):
    cm[t_, p_] += 1
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(10), class_names, rotation=90, fontsize=7)
plt.yticks(range(10), class_names, fontsize=7)
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=6)
plt.title("Confusion matrix (2000 test images)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("p2_confusion.png", dpi=120)
plt.show()
print("\nProgram 2 complete")
