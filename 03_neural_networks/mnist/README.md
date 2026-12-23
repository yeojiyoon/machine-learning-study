# MNIST MLP 실습: 역전파 · PyTorch · 최적화 · 진단 지표

`practice/`의 `TODO`를 채우고, 막히면 `solution/`의 같은 파일을 참고합니다.
각 폴더 안에서 `python s1_numpy_backprop.py` 처럼 실행합니다. MNIST는 torchvision이 있으면 자동 다운로드되고(`data/`는 git에서 제외), 없으면 sklearn digits로 대체됩니다.

| 단계 | 파일 | 내용 |
|---|---|---|
| 1 | `s1_numpy_backprop.py` | numpy로 forward/loss/backward 구현, 수치 미분으로 기울기 검증(상대오차 1e-6 이하) |
| 2 | `s2_pytorch_mlp.py` | `nn.Module` 작성, numpy 기울기 vs autograd 비교, forward hook 로깅, 학습 루프 |
| 3 | `s3_optimizers.py` | SGD / Momentum / Adam 직접 구현 및 비교 |
| 4 | `s4_diagnostics.py` | 층별 가중치 노름, 은닉 유효 차원(effective rank), 죽은 유닛 비율 기록 |

`make_practice.py`는 `solution/`의 `>>> SOLUTION ~ <<< SOLUTION` 구간을 `TODO`로 바꿔 `practice/`를 다시 생성합니다 (이미 채운 practice를 덮어쓰므로 주의).

## 실험 질문
- hidden 크기, 학습률을 바꾸면 노름과 유효 차원은 어떻게 달라지나?
- SGD와 Adam에서 죽은 유닛 비율이 다른가? 학습률을 키우면?
- Adam에 weight decay를 넣으면 노름 곡선이 어떻게 바뀌나?
