"""단계 1: numpy로 2층 MLP 역전파를 직접 구현하고, 수치 미분으로 검증한다.
구조: x -> Linear(W1,b1) -> ReLU -> Linear(W2,b2) -> softmax + 교차엔트로피
"""
import numpy as np
from common import load_data, batches

def init_params(d_in, d_h, d_out, rng):
    # He 초기화: ReLU에서 활성값 분산이 층을 지나도 유지되도록 std = sqrt(2/fan_in)
    return {
        "W1": rng.normal(0, np.sqrt(2 / d_in), (d_in, d_h)).astype(np.float32), #W는 He 초기화 (정규분포를 따름)
        "b1": np.zeros(d_h, np.float32), #bias는 0으로 초기화
        "W2": rng.normal(0, np.sqrt(2 / d_h), (d_h, d_out)).astype(np.float32),
        "b2": np.zeros(d_out, np.float32),
    }

def forward(p, X): # X: (N, d_in), p: dict
    """순전파를 수행하고, 은닉층 활성값과 함께 반환한다."""
    z1 = X @ p["W1"] + p["b1"]
    a1 = np.maximum(0, z1) #ReLU 활성화 함수
    z2 = a1 @ p["W2"] + p["b2"]
    return z2, (X, z1, a1)

def loss_fn(z2, y):
    z = z2 - z2.max(axis=1, keepdims=True)           # 수치 안정성
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -logp[np.arange(len(y)), y].mean()

def backward(p, cache, z2, y):
    """loss의 모든 파라미터에 대한 기울기를 dict로 반환."""
    X, z1, a1 = cache
    N = len(y)
    
    z = z2 - z2.max(axis=1, keepdims=True)
    prob = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    dz2 = prob.copy(); dz2[np.arange(N), y] -= 1; dz2 /= N   # softmax+CE의 핵심 결과: (prob - onehot)/N
    gW2 = a1.T @ dz2
    gb2 = dz2.sum(0)
    da1 = dz2 @ p["W2"].T
    dz1 = da1 * (z1 > 0)                                      # ReLU의 미분
    gW1 = X.T @ dz1
    gb1 = dz1.sum(0)
    
    return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}

def numerical_grad_check(p, X, y, eps=1e-4, n_check=5, seed=0):
    """무작위 원소 몇 개만 (f(w+eps)-f(w-eps))/2eps 와 비교."""
    rng = np.random.default_rng(seed)
    p64 = {k: v.astype(np.float64) for k, v in p.items()} #파라미터를 float64로 변환(k), 기존 파라미터는 float32로 되어있음(v)
    X64 = X.astype(np.float64) #입력 데이터를 float64로 변환
    z2, cache = forward(p64, X64) #forward 함수에 파라미터와 입력 데이터를 넣어 cache(중간값)과 z2 도출
    g = backward(p64, cache, z2, y) # 역전파, 파라미터, 캐시, 출력값, 예측값
    worst = 0.0
    for k in p64:
        for _ in range(n_check):
            idx = tuple(rng.integers(0, s) for s in p64[k].shape)
            old = p64[k][idx]
            p64[k][idx] = old + eps; lp = loss_fn(forward(p64, X64)[0], y)
            p64[k][idx] = old - eps; lm = loss_fn(forward(p64, X64)[0], y)
            p64[k][idx] = old
            num = (lp - lm) / (2 * eps)
            rel = abs(num - g[k][idx]) / max(1e-8, abs(num) + abs(g[k][idx]))
            worst = max(worst, rel)
    return worst

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Xtr, ytr, Xte, yte = load_data()    # 데이터 어디서 가져온거지
    p = init_params(Xtr.shape[1], 64, 10, rng) # 파라미터 초기화 (입력차원, 은닉층 차원, 출력차원)
    worst = numerical_grad_check(p, Xtr[:32], ytr[:32])
    print(f"기울기 검사 최대 상대오차: {worst:.2e}  (1e-6 이하면 성공)")
    assert worst < 1e-5, "backward 구현에 오류가 있음"
    lr = 0.1
    for ep in range(10):
        for xb, yb in batches(Xtr, ytr, 64, rng):
            z2, cache = forward(p, xb)
            g = backward(p, cache, z2, yb)
            for k in p: p[k] -= lr * g[k]            # 수동 SGD
        acc = (forward(p, Xte)[0].argmax(1) == yte).mean()
        print(f"epoch {ep+1}: test acc {acc:.3f}")
