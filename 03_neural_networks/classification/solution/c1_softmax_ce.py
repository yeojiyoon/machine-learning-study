"""c1. 로짓 -> softmax -> 교차엔트로피, 그리고 그 기울기.

기호: logits z (N,K), 정답 y (N,) 정수 라벨, 확률 p = softmax(z).
  L = -(1/N) * sum_n log p[n, y_n]
핵심 질문 (코드 주석이나 README에 본인 말로 답을 적어 보세요)
  Q1. softmax 출력의 합은 왜 1인가?  Q2. 왜 z에서 max를 빼도 결과가 같은가?
  Q3. 모든 클래스를 똑같이 예측(균등)하면 L은 얼마인가? (K=10이면?)
  Q4. dL/dz 가 왜 (p - onehot)/N 인가? -> README의 유도 참고
"""
import numpy as np
from common import check, numerical_grad


def softmax(z):
    """z: (N,K) -> (N,K), 각 행의 합이 1. 수치 안정성(큰 z에서 overflow) 고려."""
    # >>> SOLUTION
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
    # <<< SOLUTION


def cross_entropy(logits, y):
    """평균 교차엔트로피 (스칼라). log(softmax(z))를 직접 안정적으로 계산할 것:
    log p_k = z_k - max - log(sum(exp(z - max)))"""
    # >>> SOLUTION
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -logp[np.arange(len(y)), y].mean()
    # <<< SOLUTION


def ce_grad(logits, y):
    """dL/dlogits, shape (N,K). 힌트: (softmax - onehot) / N"""
    # >>> SOLUTION
    p = softmax(logits)
    p[np.arange(len(y)), y] -= 1.0
    return p / len(y)
    # <<< SOLUTION


# ---- 이진 분류 버전: 로짓 s (N,), 라벨 y in {0,1} ----
def sigmoid(s):
    """1/(1+exp(-s)). s가 매우 작은/큰 음수에서도 overflow 경고가 없게 해 보세요."""
    # >>> SOLUTION
    out = np.empty_like(s, dtype=np.float64)
    pos = s >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-s[pos]))
    e = np.exp(s[~pos])
    out[~pos] = e / (1.0 + e)
    return out
    # <<< SOLUTION


def bce(s, y):
    """평균 이진 교차엔트로피. 안정 형태: max(s,0) - s*y + log(1+exp(-|s|))"""
    # >>> SOLUTION
    return np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s))))
    # <<< SOLUTION


def bce_grad(s, y):
    """dL/ds, shape (N,). 힌트: (sigmoid(s) - y) / N  <- softmax의 K=2 특수형"""
    # >>> SOLUTION
    return (sigmoid(s) - y) / len(y)
    # <<< SOLUTION


def main():
    rng = np.random.default_rng(0)
    N, K = 6, 4
    z = rng.normal(size=(N, K)); y = rng.integers(0, K, N)
    print("[c1] softmax / cross-entropy")
    p = softmax(z)
    check("softmax 각 행의 합 = 1", np.allclose(p.sum(1), 1))
    check("z에 상수를 더해도 불변", np.allclose(softmax(z), softmax(z + 100)))
    check("큰 로짓(1000)에서도 유한", np.isfinite(softmax(np.array([[1000., 0, -1000]]))).all())
    check("균등 예측이면 L = log K", np.isclose(cross_entropy(np.zeros((N, K)), y), np.log(K)))
    check("큰 로짓에서 CE 유한", np.isfinite(cross_entropy(np.array([[1000., 0., 0.]]), np.array([1]))))
    g = ce_grad(z, y)
    check("기울기 각 행의 합 = 0", np.allclose(g.sum(1), 0))
    gn = numerical_grad(lambda a: cross_entropy(a, y), z.copy())
    check(f"CE 기울기 == 수치 미분 (오차 {np.abs(g-gn).max():.1e})", np.allclose(g, gn, atol=1e-7))
    s = rng.normal(size=8) * 3; yb = rng.integers(0, 2, 8).astype(float)
    check("sigmoid(0)=0.5, 극단값 유한", np.isclose(sigmoid(np.array([0.]))[0], .5)
          and np.isfinite(sigmoid(np.array([-1000., 1000.]))).all())
    naive = -np.mean(yb * np.log(1 / (1 + np.exp(-s))) + (1 - yb) * np.log(1 - 1 / (1 + np.exp(-s))))
    check("BCE == 정의대로 계산한 값", np.isclose(bce(s, yb), naive))
    gb = numerical_grad(lambda a: bce(a, yb), s.copy())
    check("BCE 기울기 == 수치 미분", np.allclose(bce_grad(s, yb), gb, atol=1e-7))
    # K=2 softmax CE 와 BCE 가 같은 값을 주는지 (직접 확인해 보는 실험)
    s2 = np.stack([np.zeros(8), s], 1)
    check("K=2 softmax CE == BCE (로짓 차이 s 사용)", np.isclose(cross_entropy(s2, yb.astype(int)), bce(s, yb)))


if __name__ == "__main__":
    main()
