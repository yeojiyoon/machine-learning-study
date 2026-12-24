"""c4 (선택). 이진 분류의 임계값 / ROC / AUC.

점수 s(클수록 양성)를 임계값 t 로 자르면 예측이 정해지고, t를 움직이며
  TPR = TP/(양성 수) = recall,   FPR = FP/(음성 수)
를 그린 것이 ROC 곡선입니다. AUC = 곡선 아래 넓이 = "무작위 양성이 무작위 음성보다 점수가 높을 확률".
"""
import numpy as np
from common import check


def roc_curve(scores, y):
    """(fpr, tpr) 배열 반환. (0,0) 에서 (1,1) 까지. 동점 처리는 생략해도 됨(연속 점수 가정)."""
    # >>> SOLUTION
    order = np.argsort(-scores)
    ys = y[order]
    tp = np.concatenate([[0], np.cumsum(ys)])
    fp = np.concatenate([[0], np.cumsum(1 - ys)])
    return fp / fp[-1], tp / tp[-1]
    # <<< SOLUTION


def auc(fpr, tpr):
    """사다리꼴 적분."""
    # >>> SOLUTION
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
    # <<< SOLUTION


def precision_recall_at(scores, y, t):
    """임계값 t 에서 (precision, recall). 양성 예측이 0개면 precision=0."""
    # >>> SOLUTION
    pred = scores >= t
    tp = np.sum(pred & (y == 1))
    return (tp / pred.sum() if pred.sum() else 0.0), tp / np.sum(y == 1)
    # <<< SOLUTION


def main():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.3).astype(int)
    scores = rng.normal(size=500) + 1.5 * y
    print("[c4] ROC / AUC")
    fpr, tpr = roc_curve(scores, y)
    check("곡선이 (0,0)에서 (1,1)", (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1))
    check(f"AUC == sklearn ({auc(fpr, tpr):.4f})", np.isclose(auc(fpr, tpr), roc_auc_score(y, scores)))
    for t in (-1, 0.5, 1.5, 3):
        p, r = precision_recall_at(scores, y, t)
        print(f"  t={t:>4}: precision {p:.2f}  recall {r:.2f}   <- t를 올리면 precision/recall은 어떻게 변하나?")


if __name__ == "__main__":
    main()
