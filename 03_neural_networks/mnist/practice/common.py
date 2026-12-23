import numpy as np

def load_data():
    """MNIST(torchvision)를 시도하고, 안 되면 sklearn digits(8x8)로 대체."""
    try:
        from torchvision import datasets
        tr = datasets.MNIST("./data", train=True, download=True)
        te = datasets.MNIST("./data", train=False, download=True)
        Xtr = tr.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        Xte = te.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        return Xtr, tr.targets.numpy(), Xte, te.targets.numpy()
    except Exception as e:
        print("[MNIST 불가 -> sklearn digits 사용]", type(e).__name__)
        from sklearn.datasets import load_digits
        d = load_digits()
        X = (d.data / 16.0).astype(np.float32); y = d.target
        perm = np.random.default_rng(0).permutation(len(X)); X, y = X[perm], y[perm]
        n = int(len(X) * 0.8)
        return X[:n], y[:n], X[n:], y[n:]

def batches(X, y, bs, rng):
    idx = rng.permutation(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        yield X[j], y[j]
