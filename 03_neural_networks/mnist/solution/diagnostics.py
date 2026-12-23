import numpy as np

def effective_rank(H, eps=1e-12):
    """Roy & Vetterli 유효 차원: 특이값 분포의 엔트로피를 지수화.
    H: (샘플, 유닛). 모든 유닛이 독립적이면 ~유닛 수, 한 방향으로 붕괴하면 ~1."""
    s = np.linalg.svd(H - H.mean(0, keepdims=True), compute_uv=False)
    p = s / (s.sum() + eps)
    p = p[p > eps]
    return float(np.exp(-(p * np.log(p)).sum()))

def dead_fraction(H):
    """한 번도 활성화되지 않은(항상 0) ReLU 유닛의 비율."""
    return float((H.max(0) <= 0).mean())

def frob(W):
    return float(np.linalg.norm(W))
