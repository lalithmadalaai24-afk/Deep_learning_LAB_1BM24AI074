import os
import wave
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(0)
BASE = "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/"
SPEAKERS = ["jackson", "nicolas", "theo"]
N_PER = 25
os.makedirs("fsdd", exist_ok=True)
def fetch(name):
    path = os.path.join("fsdd", name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(BASE + name, path)
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0, w.getframerate()
def mel_filterbank(n_mels, n_fft, sr):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb
def dct_matrix(n_mfcc, n_mels):
    n = np.arange(n_mels)
    return np.cos(np.pi / n_mels * (n + 0.5)[None, :] * np.arange(n_mfcc)[:, None])
def mfcc(signal, sr, n_mfcc=13, n_mels=24, frame=200, hop=80, n_fft=256):
    signal = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    if len(signal) < frame:
        signal = np.pad(signal, (0, frame - len(signal)))
    n_frames = 1 + (len(signal) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = signal[idx] * np.hamming(frame)
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2 / n_fft
    logmel = np.log(power @ mel_filterbank(n_mels, n_fft, sr).T + 1e-10)
    return logmel @ dct_matrix(n_mfcc, n_mels).T
def fix_length(m, T):
    if len(m) >= T:
        return m[:T]
    return np.vstack([np.zeros((T - len(m), m.shape[1])), m])
def synthetic_digits(n_per_class=60, T=40, D=13):
    rng = np.random.RandomState(0)
    protos = rng.randn(10, 6, D)
    X, y = [], []
    for c in range(10):
        for _ in range(n_per_class):
            seg = np.repeat(protos[c], T // 6 + 1, axis=0)[:T]
            X.append(seg + 0.5 * rng.randn(T, D))
            y.append(c)
    return np.array(X), np.array(y)
T, D = 40, 13
try:
    names = [f"{d}_{s}_{i}.wav" for d in range(10) for s in SPEAKERS for i in range(N_PER)]
    with ThreadPoolExecutor(8) as ex:
        data = list(ex.map(fetch, names))
    X = np.array([fix_length(mfcc(sig, sr), T) for sig, sr in data])
    y = np.array([int(n.split("_")[0]) for n in names])
    print(f"Data source: Free Spoken Digit Dataset (real recordings): {len(X)} clips, speakers {SPEAKERS}, 8 kHz")
except Exception as e:
    X, y = synthetic_digits(T=T, D=D)
    print("NOTE: spoken-digit download failed, using synthetic MFCC-like sequences instead:", type(e).__name__)
mu, sd = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-8
X = (X - mu) / sd
perm = np.random.permutation(len(X))
n_train = int(0.8 * len(X))
tr, te = perm[:n_train], perm[n_train:]
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
print("MFCC sequences:", X.shape, "(clips, time steps, MFCC coefficients) | Train", len(Xtr), "Test", len(Xte))
class RNN:
    def __init__(self, D, H, C, dtype=np.float64, seed=0):
        r = np.random.RandomState(seed)
        self.p = {"Wxh": r.randn(D, H) / np.sqrt(D), "Whh": r.randn(H, H) / np.sqrt(H) * 0.7, "bh": np.zeros(H),
                  "Why": r.randn(H, C) / np.sqrt(H), "by": np.zeros(C)}
        self.p = {k: v.astype(dtype) for k, v in self.p.items()}
    def forward(self, X):
        p = self.p
        hs = [np.zeros((X.shape[0], p["Whh"].shape[0]), dtype=X.dtype)]
        for t in range(X.shape[1]):
            hs.append(np.tanh(X[:, t] @ p["Wxh"] + hs[-1] @ p["Whh"] + p["bh"]))
        logits = hs[-1] @ p["Why"] + p["by"]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return hs, e / e.sum(axis=1, keepdims=True)
    def loss(self, X, y):
        _, pr = self.forward(X)
        return -np.mean(np.log(pr[np.arange(len(y)), y] + 1e-12))
    def backward(self, X, y):
        p = self.p
        hs, pr = self.forward(X)
        B = len(y)
        loss = -np.mean(np.log(pr[np.arange(B), y] + 1e-12))
        dl = pr.copy()
        dl[np.arange(B), y] -= 1
        dl /= B
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Why"] = hs[-1].T @ dl
        g["by"] = dl.sum(0)
        dh = dl @ p["Why"].T
        for t in range(X.shape[1] - 1, -1, -1):
            dz = dh * (1 - hs[t + 1] ** 2)
            g["Wxh"] += X[:, t].T @ dz
            g["Whh"] += hs[t].T @ dz
            g["bh"] += dz.sum(0)
            dh = dz @ p["Whh"].T
        return loss, g
    def predict(self, X):
        return self.forward(X)[1].argmax(1)
print("\n===== PART 1: Numerical gradient check of backpropagation through time =====")
chk = RNN(4, 5, 3, seed=1)
xc = np.random.RandomState(2).randn(6, 7, 4)
yc = np.random.RandomState(3).randint(0, 3, 6)
_, ana = chk.backward(xc, yc)
eps = 1e-6
print(f"{'Param':<8}{'Shape':<10}{'Max abs diff':<16}{'Max rel error':<16}Check")
for k, v in chk.p.items():
    num = np.zeros_like(v)
    it = np.nditer(v, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = v[i]
        v[i] = old + eps
        lp = chk.loss(xc, yc)
        v[i] = old - eps
        lm = chk.loss(xc, yc)
        v[i] = old
        num[i] = (lp - lm) / (2 * eps)
    rel = np.abs(ana[k] - num) / (np.abs(ana[k]) + np.abs(num) + 1e-12)
    print(f"{k:<8}{str(v.shape):<10}{np.abs(ana[k] - num).max():<16.2e}{rel.max():<16.2e}{'PASS' if rel.max() < 1e-5 else 'FAIL'}")
print("\n===== PART 2: Training the NumPy RNN on spoken-digit MFCC sequences =====")
H = 96
model = RNN(D, H, 10, seed=0)
m_ = {k: np.zeros_like(v) for k, v in model.p.items()}
v_ = {k: np.zeros_like(v) for k, v in model.p.items()}
lr, step, epochs, bs, clip = 3e-3, 0, 40, 32, 5.0
hist = {"loss": [], "train": [], "test": []}
for ep in range(1, epochs + 1):
    order = np.random.permutation(len(Xtr))
    losses = []
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        loss, g = model.backward(Xtr[b], ytr[b])
        norm = np.sqrt(sum((v ** 2).sum() for v in g.values()))
        scale = min(1.0, clip / (norm + 1e-12))
        step += 1
        for k in g:
            gk = g[k] * scale
            m_[k] = 0.9 * m_[k] + 0.1 * gk
            v_[k] = 0.999 * v_[k] + 0.001 * gk ** 2
            model.p[k] -= lr * (m_[k] / (1 - 0.9 ** step)) / (np.sqrt(v_[k] / (1 - 0.999 ** step)) + 1e-8)
        losses.append(loss)
    hist["loss"].append(np.mean(losses))
    hist["train"].append((model.predict(Xtr) == ytr).mean())
    hist["test"].append((model.predict(Xte) == yte).mean())
    if ep % 5 == 0 or ep == 1:
        print(f"Epoch {ep:2d}/{epochs} | loss {hist['loss'][-1]:.4f} | train acc {hist['train'][-1]:.4f} | test acc {hist['test'][-1]:.4f}")
pred = model.predict(Xte)
print(f"\nFinal test accuracy: {(pred == yte).mean():.4f} on {len(yte)} held-out clips")
cm = np.zeros((10, 10), int)
for a, b in zip(yte, pred):
    cm[a, b] += 1
print("Per-digit accuracy:", {d: round(float(cm[d, d] / max(cm[d].sum(), 1)), 2) for d in range(10)})
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(hist["loss"])
ax[0].set_title("Training loss")
ax[1].plot(hist["train"], label="train")
ax[1].plot(hist["test"], label="test")
ax[1].set_title("Accuracy")
ax[1].legend()
for a in ax[:2]:
    a.set_xlabel("Epoch")
ax[2].imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        ax[2].text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
ax[2].set_title("Confusion matrix (test)")
ax[2].set_xlabel("Predicted")
ax[2].set_ylabel("True")
plt.tight_layout()
plt.savefig("p5_training.png", dpi=120)
plt.show()
print("\n===== PART 3: Hidden-state evolution =====")
fig, ax = plt.subplots(2, 5, figsize=(16, 6))
for d in range(10):
    i = int(np.where(yte == d)[0][0])
    hs, _ = model.forward(Xte[i:i + 1])
    h = np.array([s[0] for s in hs[1:]]).T
    a = ax.ravel()[d]
    a.imshow(h, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    a.set_title(f"Digit {d}", fontsize=9)
    a.set_xlabel("Time step")
    a.set_ylabel("Hidden unit")
plt.suptitle("Hidden state h_t (96 units) over time for one test clip per digit")
plt.tight_layout()
plt.savefig("p5_hidden_states.png", dpi=120)
plt.show()
i = int(np.where(yte == 3)[0][0])
hs, _ = model.forward(Xte[i:i + 1])
hn = np.array([s[0] for s in hs[1:]])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].imshow(Xte[i].T, aspect="auto", cmap="viridis")
ax[0].set_title("Input MFCC sequence (digit 3)")
ax[0].set_xlabel("Time step")
ax[0].set_ylabel("MFCC coefficient")
for u in range(6):
    ax[1].plot(hn[:, u], label=f"unit {u}")
ax[1].set_title("Hidden unit activations over time")
ax[1].set_xlabel("Time step")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig("p5_input_and_units.png", dpi=120)
plt.show()
print("\nProgram 5 complete")
