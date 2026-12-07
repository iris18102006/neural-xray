"""
Neural Net X-ray: tiny MLP from scratch (NumPy only).
Architecture: 64 -> 16 -> 16 -> 10  (8x8 digit images, small enough to draw in 3D)
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SIZES = [64, 16, 16, 10]


def relu(x):
    return np.maximum(0, x)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Net:
    def __init__(self, sizes=SIZES, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        # He init so ReLU doesn't die immediately
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        # mask per hidden layer: 1 = alive, 0 = killed (sabotage mode)
        self.mask = [np.ones(n) for n in sizes[1:-1]]

    # ---------- forward ----------
    def forward(self, X):
        """Returns list of activations per layer (input included) + probabilities."""
        acts = [X]
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            if i < len(self.W) - 1:
                a = relu(z) * self.mask[i]
            else:
                a = softmax(z)
            acts.append(a)
        return acts

    def predict(self, X):
        return self.forward(X)[-1].argmax(axis=1)

    def accuracy(self, X, y):
        return float((self.predict(X) == y).mean())

    # ---------- training ----------
    def train_step(self, X, y, lr=0.1):
        acts = self.forward(X)
        n = len(X)
        onehot = np.eye(self.sizes[-1])[y]
        delta = (acts[-1] - onehot) / n  # softmax + cross-entropy gradient
        for i in reversed(range(len(self.W))):
            gW = acts[i].T @ delta
            gb = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (acts[i] > 0) * self.mask[i - 1]
            self.W[i] -= lr * gW
            self.b[i] -= lr * gb
        loss = -np.log(acts[-1][np.arange(n), y] + 1e-9).mean()
        return float(loss)

    # ---------- sabotage ----------
    def kill_neuron(self, layer, idx):
        """layer is the hidden layer index (0 or 1)."""
        self.mask[layer][idx] = 0

    def revive_all(self):
        for m in self.mask:
            m[:] = 1

    def add_weight_noise(self, scale=0.5, seed=None):
        rng = np.random.default_rng(seed)
        for W in self.W:
            W += rng.normal(0, scale, W.shape)

    # ---------- save / load ----------
    def save(self, path="weights.npz"):
        np.savez(path, **{f"W{i}": w for i, w in enumerate(self.W)},
                 **{f"b{i}": b for i, b in enumerate(self.b)})

    def load(self, path="weights.npz"):
        d = np.load(path)
        self.W = [d[f"W{i}"] for i in range(len(self.W))]
        self.b = [d[f"b{i}"] for i in range(len(self.b))]


def load_data():
    d = load_digits()
    X = d.data / 16.0  # pixels are 0..16
    y = d.target
    return train_test_split(X, y, test_size=0.2, random_state=0)


def _shift(X, dx, dy):
    """Move each 8x8 image by (dx, dy) pixels, filling the edge with zeros."""
    img = X.reshape(-1, 8, 8)
    out = np.zeros_like(img)
    for k in range(len(img)):
        sy, sx = dy[k], dx[k]
        src = img[k][max(0, -sy):8 - max(0, sy), max(0, -sx):8 - max(0, sx)]
        out[k][max(0, sy):max(0, sy) + src.shape[0], max(0, sx):max(0, sx) + src.shape[1]] = src
    return out.reshape(len(X), -1)


def augment(X, rng, p_shift=0.5, bright=0.7, noise=0.04):
    """Make messy copies: random 1px shifts, fainter strokes, noise (like phone drawings)."""
    n = len(X)
    moved = rng.random(n) < p_shift
    dx = np.where(moved, rng.integers(-1, 2, n), 0)
    dy = np.where(moved, rng.integers(-1, 2, n), 0)
    Xa = _shift(X, dx, dy) * rng.uniform(bright, 1.0, (n, 1)) + rng.normal(0, noise, X.shape)
    return np.clip(Xa, 0, 1)


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = load_data()
    rng = np.random.default_rng(0)
    net = Net()
    for epoch in range(1, 301):
        # every epoch: the clean digits + a freshly messed-up copy of them
        X = np.vstack([Xtr, augment(Xtr, rng)])
        y = np.concatenate([ytr, ytr])
        idx = rng.permutation(len(X))
        for s in range(0, len(X), 64):
            b = idx[s:s + 64]
            loss = net.train_step(X[b], y[b])
        if epoch % 30 == 0:
            print(f"epoch {epoch:3d}  loss {loss:.3f}  test acc {net.accuracy(Xte, yte):.3f}")
    net.save()
    print("saved weights.npz")
