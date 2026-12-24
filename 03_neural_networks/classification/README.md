# 분류 기초: softmax · 교차엔트로피 · 평가지표 (직접 구현)

`practice/` 의 빈칸(`raise NotImplementedError`)을 채우고, 각 파일을 `python cN_*.py` 로 실행하면 PASS/FAIL 로 바로 채점됩니다.
막히면 `solution/` 의 같은 파일을 참고하세요. (먼저 끙끙대 본 뒤에 보는 걸 추천)

| 순서 | 파일 | 배우는 것 | 예상 시간 |
|---|---|---|---|
| 1 | `c1_softmax_ce.py` | 로짓 → softmax → CE, CE 기울기, 이진(sigmoid/BCE) | 1~1.5h |
| 2 | `c2_metrics.py` | accuracy, 혼동행렬, precision/recall/F1, macro/micro, top-k | 1h |
| 3 | `c3_softmax_regression.py` | c1·c2 를 써서 분류기 하나를 처음부터 학습 | 1h |
| 4 | `c4_roc_auc.py` (선택) | 임계값, ROC, AUC | 0.5~1h |

(시간은 추정치입니다.) 실행은 해당 폴더 안에서: `cd practice && python c1_softmax_ce.py`
필요 패키지: numpy, scikit-learn (정답 비교용).

## 손으로 유도해 보기: dL/dz = p - onehot  (c1 의 ce_grad)
샘플 하나, 정답 클래스 y. `p_k = e^{z_k} / Σ_j e^{z_j}`, `L = -log p_y = -z_y + log Σ_j e^{z_j}`.

1. `-z_y` 를 z_k 로 미분: k = y 이면 -1, 아니면 0  →  `-1[k=y]`
2. `log Σ_j e^{z_j}` 를 z_k 로 미분: `e^{z_k} / Σ_j e^{z_j}` = `p_k`  (chain rule: log 의 미분 1/u, 안쪽 합의 미분 e^{z_k})
3. 합치면 `dL/dz_k = p_k - 1[k=y]`  →  벡터로는 `p - onehot(y)`. 샘플 N개 평균이면 `/N`.

해석: 정답 클래스는 (확률 - 1) < 0 이라 로짓을 **올리는** 방향, 나머지는 (확률 - 0) > 0 이라 **내리는** 방향.
확률이 이미 1이면 기울기가 0 — 맞힌 샘플은 더 안 건드립니다.
이 값이 s1 `backward` 의 `dz2` 입니다.

## 지표 한 줄 정리
- accuracy: 전체 중 맞힌 비율. 클래스 불균형에서 쉽게 속음 (c2 의 `demo_imbalance`).
- precision: "양성이라고 한 것 중 진짜 양성". recall: "진짜 양성 중 잡아낸 것".
- F1: precision 과 recall 의 조화평균. macro = 클래스별 F1 의 단순 평균(작은 클래스도 동등), micro = TP/FP/FN 을 합쳐서 계산.
- cross-entropy(loss) 는 **학습용**(미분 가능, 확률의 질을 봄), accuracy 는 **보고용**(미분 불가, 맞고 틀림만 봄). 둘은 다를 수 있습니다.

## 다 끝낸 뒤 해볼 것
- c3 의 학습률/epoch 를 바꿔 loss 곡선 비교, train/test 정확도 격차 관찰.
- c3 에 은닉층을 넣으면? → `../mnist/` 의 s1 (MLP) 과 연결됩니다.
