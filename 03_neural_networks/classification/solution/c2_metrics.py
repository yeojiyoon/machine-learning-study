"""c2. 분류 평가지표를 직접 구현. (sklearn은 '정답 확인용'으로만 사용)

혼동행렬 cm[i, j] = 실제 클래스 i 를 j 로 예측한 샘플 수.
  precision_k = cm[k,k] / (k로 예측한 총수 = 열 합)    "k라고 한 것 중 진짜 k 비율"
  recall_k    = cm[k,k] / (실제 k의 총수 = 행 합)       "진짜 k 중 k라고 맞힌 비율"
  f1_k        = 2PR/(P+R)
핵심 질문
  Q1. 정확도가 높은데 쓸모없는 모델의 예를 들어 보세요. (아래 demo_imbalance 참고)
  Q2. macro 평균과 micro 평균은 무엇이 다른가? 단일 라벨 다중분류에서 micro-F1 은 무엇과 같은가?
"""
import numpy as np
from common import check


def accuracy(y_true, y_pred):
    # >>> SOLUTION
    return float(np.mean(y_true == y_pred))
    # <<< SOLUTION


def confusion_matrix(y_true, y_pred, K):
    """(K,K) 정수 행렬. 행=실제, 열=예측."""
    # >>> SOLUTION
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm
    # <<< SOLUTION


def per_class_prf(cm):
    """클래스별 (precision, recall, f1) 배열 3개. 분모가 0이면 해당 값은 0으로."""
    # >>> SOLUTION
    tp = np.diag(cm).astype(float)
    pred_sum, true_sum = cm.sum(0).astype(float), cm.sum(1).astype(float)
    P = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
    R = np.divide(tp, true_sum, out=np.zeros_like(tp), where=true_sum > 0)
    den = P + R
    F = np.divide(2 * P * R, den, out=np.zeros_like(tp), where=den > 0)
    return P, R, F
    # <<< SOLUTION


def macro_f1(cm):
    """클래스별 F1의 단순 평균."""
    # >>> SOLUTION
    return float(per_class_prf(cm)[2].mean())
    # <<< SOLUTION


def micro_f1(cm):
    """TP, FP, FN 을 모든 클래스에서 합친 뒤 계산한 F1."""
    # >>> SOLUTION
    tp = np.diag(cm).sum()
    fp = cm.sum(0).sum() - tp
    fn = cm.sum(1).sum() - tp
    p, r = tp / (tp + fp), tp / (tp + fn)
    return float(2 * p * r / (p + r))
    # <<< SOLUTION


def top_k_accuracy(logits, y, k):
    """정답이 로짓 상위 k개 안에 있는 비율."""
    # >>> SOLUTION
    topk = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean((topk == y[:, None]).any(axis=1)))
    # <<< SOLUTION


def demo_imbalance():
    """클래스 불균형에서 정확도가 얼마나 속이는지 보는 실험."""
    y = np.array([0] * 95 + [1] * 5)
    pred = np.zeros(100, dtype=int)  # 무조건 '0'이라고 답하는 모델
    cm = confusion_matrix(y, pred, 2)
    P, R, F = per_class_prf(cm)
    print(f"  항상 0 예측: accuracy={accuracy(y, pred):.2f}, 클래스1 recall={R[1]:.2f}, macro-F1={macro_f1(cm):.2f}")


def main():
    from sklearn import metrics as m
    rng = np.random.default_rng(0)
    K, N = 5, 300
    y = rng.integers(0, K, N)
    pred = np.where(rng.random(N) < 0.6, y, rng.integers(0, K, N))
    logits = rng.normal(size=(N, K)); logits[np.arange(N), y] += 1.0
    print("[c2] metrics")
    check("accuracy", np.isclose(accuracy(y, pred), m.accuracy_score(y, pred)))
    cm = confusion_matrix(y, pred, K)
    check("confusion_matrix", (cm == m.confusion_matrix(y, pred, labels=range(K))).all())
    P, R, F = per_class_prf(cm)
    p0, r0, f0, _ = m.precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    check("precision/recall/f1 (클래스별)", np.allclose(P, p0) and np.allclose(R, r0) and np.allclose(F, f0))
    check("macro-F1", np.isclose(macro_f1(cm), m.f1_score(y, pred, average="macro")))
    check("micro-F1 (== accuracy 인 이유를 생각해 보세요)", np.isclose(micro_f1(cm), m.f1_score(y, pred, average="micro")))
    check("top-3 accuracy", np.isclose(top_k_accuracy(logits, y, 3), m.top_k_accuracy_score(y, logits, k=3)))
    check("분모 0 처리 (예측이 한 번도 안 나온 클래스)", np.isfinite(per_class_prf(confusion_matrix(y, np.zeros(N, int), K))[0]).all())
    demo_imbalance()


if __name__ == "__main__":
    main()
