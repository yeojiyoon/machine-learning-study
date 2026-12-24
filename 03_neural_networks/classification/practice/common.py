"""공용 보조 코드 (직접 구현할 부분 없음)."""
import numpy as np


def load_digits_split(seed=0, test_ratio=0.2):
    """sklearn digits (8x8 손글씨, 10클래스). 픽셀을 0~1로 스케일."""
    from sklearn.datasets import load_digits
    d = load_digits()
    X, y = d.data / 16.0, d.target
    idx = np.random.default_rng(seed).permutation(len(X))
    X, y = X[idx], y[idx]
    n_test = int(len(X) * test_ratio)
    return X[n_test:], y[n_test:], X[:n_test], y[:n_test]


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def numerical_grad(f, x, eps=1e-6):
    """f(x)->스칼라 의 수치 미분. x는 float64 배열."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; fp = f(x)
        x[i] = old - eps; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g
