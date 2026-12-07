"""
Neural Net X-ray: tiny MLP from scratch (NumPy only).
Architecture: 784 -> 16 -> 16 -> 10  (28x28 MNIST handwriting)
"""
import numpy as np
import os
import urllib.request

SIZES = [784, 16, 16, 10]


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


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist.npz")


def load_data():
    """Returns Xtr, Xte, ytr, yte. Pixels are flat 784 vectors in 0..1. Downloads MNIST once (~11 MB)."""
    if not os.path.exists(MNIST_FILE):
        print("downloading MNIST (one time, ~11 MB)...")
        urllib.request.urlretrieve(MNIST_URL, MNIST_FILE)
    d = np.load(MNIST_FILE)
    Xtr = d["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
    Xte = d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    return Xtr, Xte, d["y_train"].astype(int), d["y_test"].astype(int)


def shift_batch(X, rng, m=2):
    """Slide a whole batch of 28x28 images by up to m pixels, so the net doesn't depend on exact position."""
    dy, dx = rng.integers(-m, m + 1, 2)
    return np.roll(X.reshape(-1, 28, 28), (dy, dx), axis=(1, 2)).reshape(len(X), -1)


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = load_data()
    rng = np.random.default_rng(0)
    net = Net()
    EPOCHS = 25
    for epoch in range(1, EPOCHS + 1):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64]
            loss = net.train_step(shift_batch(Xtr[b], rng), ytr[b], lr=0.1)
        print(f"epoch {epoch:2d}/{EPOCHS}  loss {loss:.3f}  test acc {net.accuracy(Xte, yte):.3f}")
    net.save()
    print("saved weights.npz")
