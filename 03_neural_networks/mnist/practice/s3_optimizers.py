"""단계 3: SGD / 모멘텀 / Adam 을 직접 구현하고 같은 모델에서 비교한다."""
import numpy as np
from common import load_data, batches
from s1_numpy_backprop import init_params, forward, backward

class SGD:
    def __init__(self, lr): self.lr = lr
    def step(self, p, g):
        # TODO: 여기를 직접 구현하세요 (정답: solution/s3_optimizers.py)
        raise NotImplementedError

class Momentum:
    def __init__(self, lr, beta=0.9): self.lr, self.beta, self.v = lr, beta, {}
    def step(self, p, g):
        # TODO: 여기를 직접 구현하세요 (정답: solution/s3_optimizers.py)
        raise NotImplementedError

class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.m, self.v, self.t = lr, b1, b2, eps, {}, {}, 0
    def step(self, p, g):
        # TODO: 여기를 직접 구현하세요 (정답: solution/s3_optimizers.py)
        raise NotImplementedError

def train(opt, epochs=10, seed=0, hidden=64, on_epoch=None):
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte = load_data()
    p = init_params(Xtr.shape[1], hidden, 10, rng)
    for ep in range(epochs):
        for xb, yb in batches(Xtr, ytr, 64, rng):
            z2, c = forward(p, xb)
            opt.step(p, backward(p, c, z2, yb))
        if on_epoch: on_epoch(ep, p, Xte, yte)
    return p, (forward(p, Xte)[0].argmax(1) == yte).mean()

if __name__ == "__main__":
    for name, opt in [("SGD lr=0.1", SGD(0.1)), ("Momentum lr=0.05", Momentum(0.05)), ("Adam lr=1e-3", Adam(1e-3))]:
        _, acc = train(opt)
        print(f"{name:18s} test acc {acc:.3f}")
