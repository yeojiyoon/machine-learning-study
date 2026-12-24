"""c3. 은닉층 없는 분류기(소프트맥스 회귀)를 처음부터 학습.  logits = X @ W + b

MLP(s1)에서 은닉층만 뺀 것입니다. 기울기 계산은 c1의 ce_grad 한 줄 + 선형층의 역전파뿐.
  dz = ce_grad(logits, y)      # (N,K)
  gW = X.T @ dz                # (D,K)    <- s1 의 gW2 = a1.T @ dz2 와 같은 모양
  gb = dz.sum(0)               # (K,)
핵심 질문
  Q1. 은닉층이 없으면 결정 경계는 어떤 모양인가?  Q2. 학습 곡선에서 train/test 정확도 차이는?
  Q3. 학습률을 10배 키우거나 줄이면 loss 곡선이 어떻게 달라지나?
"""
import numpy as np
from common import load_digits_split
from c1_softmax_ce import cross_entropy, ce_grad
from c2_metrics import accuracy, confusion_matrix, per_class_prf, macro_f1


def predict_logits(X, W, b):
    # >>> SOLUTION
    return X @ W + b
    # <<< SOLUTION


def train(X, y, K, lr=0.5, epochs=100, seed=0, verbose=True):
    """전체 배치 경사하강법. (W, b, loss 기록 리스트) 반환."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, size=(X.shape[1], K)); b = np.zeros(K)
    hist = []
    for ep in range(epochs):
        logits = predict_logits(X, W, b)
        loss = cross_entropy(logits, y)
        # >>> SOLUTION
        dz = ce_grad(logits, y)
        gW, gb = X.T @ dz, dz.sum(0)
        W -= lr * gW
        b -= lr * gb
        # <<< SOLUTION
        hist.append(loss)
        if verbose and (ep % 20 == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d}  loss {loss:.4f}  train acc {accuracy(y, logits.argmax(1)):.3f}")
    return W, b, hist


def main():
    Xtr, ytr, Xte, yte = load_digits_split()
    K = 10
    print("[c3] softmax regression on digits")
    W, b, hist = train(Xtr, ytr, K)
    pred = predict_logits(Xte, W, b).argmax(1)
    cm = confusion_matrix(yte, pred, K)
    P, R, F = per_class_prf(cm)
    print(f"  test acc {accuracy(yte, pred):.3f}   macro-F1 {macro_f1(cm):.3f}")
    print("  클래스별 recall:", np.round(R, 2))
    print("  혼동행렬 (행=실제, 열=예측):\n", cm)
    assert hist[-1] < hist[0], "loss가 줄지 않았어요. 부호/학습률을 확인하세요."
    print("  loss 감소 확인 OK")
    try:  # 비교 기준: sklearn
        from sklearn.linear_model import LogisticRegression
        sk = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
        print(f"  (참고) sklearn LogisticRegression test acc {sk.score(Xte, yte):.3f}")
    except Exception as e:
        print("  sklearn 비교 생략:", e)


if __name__ == "__main__":
    main()
