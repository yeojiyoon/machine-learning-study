"""단계 4: 학습 중 층별 가중치 노름, 은닉 활성의 유효 차원, 죽은 유닛 비율을 기록한다."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from s1_numpy_backprop import forward
from s3_optimizers import SGD, Adam, train
from diagnostics import effective_rank, dead_fraction, frob

def run(name, opt, epochs=30):
    log = {"W1norm": [], "W2norm": [], "erank": [], "dead": [], "acc": []}
    def on_epoch(ep, p, Xte, yte):
        # TODO: 여기를 직접 구현하세요 (정답: solution/s4_diagnostics.py)
        raise NotImplementedError
    train(opt, epochs=epochs, on_epoch=on_epoch)
    return log

if __name__ == "__main__":
    logs = {"SGD(0.1)": run("sgd", SGD(0.1)), "Adam(1e-3)": run("adam", Adam(1e-3))}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
    for name, L in logs.items():
        ax[0].plot(L["W1norm"], label=name); ax[1].plot(L["W2norm"], label=name)
        ax[2].plot(L["erank"], label=name); ax[3].plot(L["dead"], label=name)
    for a, t in zip(ax, ["||W1||_F", "||W2||_F", "effective rank (hidden)", "dead unit fraction"]):
        a.set_title(t); a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig("diagnostics.png", dpi=120)
    for n, L in logs.items():
        print(n, {k: round(v[-1], 3) for k, v in L.items()})
