"""단계 2: 같은 MLP를 PyTorch로 만들고, numpy 수동 기울기와 autograd 기울기를 비교한다.
그 뒤 forward hook으로 은닉층의 유효 차원/죽은 유닛을 기록한다."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import load_data
from s1_numpy_backprop import init_params, forward as np_forward, backward as np_backward

class MLP(nn.Module):
    def __init__(self, d_in, d_h, d_out):
        super().__init__()
        # >>> SOLUTION
        self.fc1 = nn.Linear(d_in, d_h)
        self.fc2 = nn.Linear(d_h, d_out)
        # <<< SOLUTION
    def forward(self, x):
        # >>> SOLUTION
        return self.fc2(F.relu(self.fc1(x)))     # logits (softmax는 cross_entropy 안에 포함)
        # <<< SOLUTION

def load_numpy_params_into(model, p):
    """numpy 파라미터(W: (in,out))를 nn.Linear(weight: (out,in))에 복사."""
    # >>> SOLUTION
    with torch.no_grad():
        model.fc1.weight.copy_(torch.from_numpy(p["W1"].T)); model.fc1.bias.copy_(torch.from_numpy(p["b1"]))
        model.fc2.weight.copy_(torch.from_numpy(p["W2"].T)); model.fc2.bias.copy_(torch.from_numpy(p["b2"]))
    # <<< SOLUTION

def compare_gradients(X, y, hidden=64, seed=0):
    rng = np.random.default_rng(seed)
    p = init_params(X.shape[1], hidden, 10, rng)
    xb, yb = X[:64], y[:64]
    z2, cache = np_forward(p, xb)
    g_np = np_backward(p, cache, z2, yb)
    model = MLP(X.shape[1], hidden, 10); load_numpy_params_into(model, p)
    # >>> SOLUTION
    loss = F.cross_entropy(model(torch.from_numpy(xb)), torch.from_numpy(yb).long())
    model.zero_grad(); loss.backward()
    g_t = {"W1": model.fc1.weight.grad.numpy().T, "b1": model.fc1.bias.grad.numpy(),
           "W2": model.fc2.weight.grad.numpy().T, "b2": model.fc2.bias.grad.numpy()}
    # <<< SOLUTION
    for k in g_np:
        print(f"{k}: 최대 절대차 {np.abs(g_np[k] - g_t[k]).max():.2e}")   # float32 기준 1e-6~1e-7이면 일치

def effective_rank_t(H):
    H = H - H.mean(0, keepdim=True)
    s = torch.linalg.svdvals(H); p = s / s.sum(); p = p[p > 1e-12]
    return torch.exp(-(p * p.log()).sum()).item()

def train_with_hooks(optimizer_name="adam", epochs=10, hidden=64, seed=0):
    torch.manual_seed(seed)
    Xtr, ytr, Xte, yte = load_data()
    Xtr, Xte = torch.from_numpy(Xtr), torch.from_numpy(Xte)
    ytr, yte = torch.from_numpy(ytr).long(), torch.from_numpy(yte).long()
    model = MLP(Xtr.shape[1], hidden, 10)
    opts = {"sgd": lambda: torch.optim.SGD(model.parameters(), lr=0.1),
            "momentum": lambda: torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9),
            "adam": lambda: torch.optim.Adam(model.parameters(), lr=1e-3)}
    opt = opts[optimizer_name]()
    feats = {}
    # >>> SOLUTION
    model.fc1.register_forward_hook(lambda m, i, o: feats.__setitem__("h", F.relu(o.detach())))
    # <<< SOLUTION
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            j = perm[i:i + 64]
            # >>> SOLUTION
            loss = F.cross_entropy(model(Xtr[j]), ytr[j])
            opt.zero_grad(); loss.backward(); opt.step()
            # <<< SOLUTION
        with torch.no_grad():
            logits = model(Xte[:512]); h = feats["h"]
            acc = (model(Xte).argmax(1) == yte).float().mean().item()
            print(f"ep{ep+1} acc={acc:.3f} |W1|={model.fc1.weight.norm():.2f} "
                  f"erank={effective_rank_t(h):.1f} dead={(h.max(0).values <= 0).float().mean():.3f}")

if __name__ == "__main__":
    Xtr, ytr, _, _ = load_data()
    compare_gradients(Xtr, ytr)
    train_with_hooks("adam")
