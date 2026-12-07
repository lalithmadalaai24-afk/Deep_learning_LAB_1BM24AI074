import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from datasets import load_dataset
tf.keras.utils.set_random_seed(0)
def to_arrays(ds):
    return np.stack([np.array(im) for im in ds["img"]]).astype("float32") / 255.0, np.array(ds["label"])
ds_train = load_dataset("uoft-cs/cifar10", split="train[:6000]")
ds_test = load_dataset("uoft-cs/cifar10", split="test[:1500]")
class_names = ds_train.features["label"].names
x_train, y_train = to_arrays(ds_train)
x_test, y_test = to_arrays(ds_test)
print("Train", x_train.shape, "Test", x_test.shape)
def block(x, filters, residual, bn, stride=1):
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=not bn)(x)
    if bn:
        y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=not bn)(y)
    if bn:
        y = layers.BatchNormalization()(y)
    if residual:
        s = x
        if stride != 1 or x.shape[-1] != filters:
            s = layers.Conv2D(filters, 1, strides=stride, padding="same")(x)
        y = layers.Add()([y, s])
    return layers.Activation("relu")(y)
def build_cnn(residual, bn, augment):
    inp = keras.Input((32, 32, 3))
    x = inp
    if augment:
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv_stem")(x)
    x = block(x, 32, residual, bn)
    x = block(x, 64, residual, bn, 2)
    x = block(x, 96, residual, bn, 2)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inp, out)
print("\n===== PART 1: Plain vs residual CNN, batch normalization, data augmentation =====")
variants = {"Plain CNN": (False, False, False),
            "Plain CNN + BatchNorm": (False, True, False),
            "Residual CNN + BatchNorm": (True, True, False),
            "Residual CNN + BatchNorm + Augmentation": (True, True, True)}
rows, hists, trained = [], {}, {}
for name, (res, bn, aug) in variants.items():
    tf.keras.utils.set_random_seed(0)
    m = build_cnn(res, bn, aug)
    m.compile(optimizer=keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t = time.time()
    h = m.fit(x_train, y_train, epochs=8, batch_size=64, validation_split=0.1, verbose=0)
    dt = time.time() - t
    acc = m.evaluate(x_test, y_test, verbose=0)[1]
    hists[name] = h.history
    trained[name] = m
    rows.append([name, m.count_params(), round(h.history["accuracy"][-1], 4), round(h.history["val_accuracy"][-1], 4), round(acc, 4), round(dt, 1)])
    print(f"done: {name} test acc {acc:.4f}", flush=True)
print(pd.DataFrame(rows, columns=["Model", "Params", "Train acc", "Val acc", "Test acc", "Time (s)"]).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, h in hists.items():
    ax[0].plot(h["loss"], label=name)
    ax[1].plot(h["val_accuracy"], label=name)
ax[0].set_title("Training loss")
ax[1].set_title("Validation accuracy")
for a in ax:
    a.set_xlabel("Epoch")
ax[1].legend(fontsize=6)
plt.tight_layout()
plt.savefig("p3_plain_vs_residual.png", dpi=120)
plt.show()
print("\n===== PART 2: Pretrained MobileNetV2 - frozen feature extraction vs partial fine-tuning =====")
n_tr, n_te, size = 1500, 600, 96
def make_ds(x, y, shuffle):
    d = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        d = d.shuffle(len(x), seed=0)
    d = d.map(lambda a, b: (tf.image.resize(a, (size, size)) * 2.0 - 1.0, b))
    return d.batch(32).prefetch(1)
train_ds = make_ds(x_train[:n_tr], y_train[:n_tr], True)
test_ds = make_ds(x_test[:n_te], y_test[:n_te], False)
def build_transfer(unfreeze_from):
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights="imagenet")
    for l in base.layers:
        l.trainable = False
    if unfreeze_from is not None:
        for l in base.layers[unfreeze_from:]:
            if not isinstance(l, layers.BatchNormalization):
                l.trainable = True
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return keras.Model(base.input, out)
tl_rows, tl_models = [], {}
for name, unfreeze, lr in [("Frozen feature extraction", None, 1e-3), ("Partial fine-tuning (last 30 layers)", -30, 3e-4)]:
    tf.keras.utils.set_random_seed(0)
    m = build_transfer(unfreeze)
    trainable = int(sum(np.prod(w.shape) for w in m.trainable_weights))
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t = time.time()
    h = m.fit(train_ds, epochs=4, verbose=0)
    dt = time.time() - t
    acc = m.evaluate(test_ds, verbose=0)[1]
    tl_models[name] = m
    tl_rows.append([name, m.count_params(), trainable, round(h.history["accuracy"][-1], 4), round(acc, 4), round(dt, 1)])
    print(f"done: {name} test acc {acc:.4f}", flush=True)
print(pd.DataFrame(tl_rows, columns=["Strategy", "Total params", "Trainable params", "Train acc", "Test acc", "Time (s)"]).to_string(index=False))
print("\n===== PART 3: Feature maps and Grad-CAM =====")
res_model = trained["Residual CNN + BatchNorm"]
probe = keras.Model(res_model.input, res_model.get_layer("conv_stem").output)
img = x_test[3:4]
fmap = probe.predict(img, verbose=0)[0]
fig, ax = plt.subplots(4, 9, figsize=(13, 6))
for a in ax.ravel():
    a.axis("off")
ax[0, 0].imshow(img[0])
ax[0, 0].set_title(class_names[y_test[3]], fontsize=8)
for i in range(1, 32):
    ax.ravel()[i].imshow(fmap[:, :, i - 1], cmap="viridis")
plt.suptitle("Feature maps from the first convolution layer (residual CNN)")
plt.tight_layout()
plt.savefig("p3_feature_maps.png", dpi=120)
plt.show()
ft = tl_models["Partial fine-tuning (last 30 layers)"]
cam_model = keras.Model(ft.input, [ft.get_layer("out_relu").output, ft.output])
def grad_cam(x):
    with tf.GradientTape() as tape:
        fm, pred = cam_model(x[None])
        cls = tf.argmax(pred[0])
        score = pred[:, cls]
    g = tape.gradient(score, fm)
    w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * fm, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8), int(cls)
fig, ax = plt.subplots(2, 6, figsize=(13, 5))
for k in range(6):
    xi = tf.image.resize(x_test[k], (size, size)) * 2.0 - 1.0
    cam, cls = grad_cam(xi)
    cam_up = tf.image.resize(cam[..., None], (size, size)).numpy()[..., 0]
    show = (xi.numpy() + 1) / 2
    ax[0, k].imshow(show)
    ax[0, k].set_title(f"True: {class_names[y_test[k]]}", fontsize=8)
    ax[1, k].imshow(show)
    ax[1, k].imshow(cam_up, cmap="jet", alpha=0.5)
    ax[1, k].set_title(f"Grad-CAM pred: {class_names[cls]}", fontsize=8)
    ax[0, k].axis("off")
    ax[1, k].axis("off")
plt.tight_layout()
plt.savefig("p3_gradcam.png", dpi=120)
plt.show()
print("\nProgram 3 complete")
