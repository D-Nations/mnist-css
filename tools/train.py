"""Train the network and save the weights to model/weights.json.

The last 5,000 training images are the validation set. Use that set to compare
designs. The test set is only for the final score (tools/evaluate.py).
"""
import argparse, json, math, time
import torch, torch.nn as nn, torch.nn.functional as F
from data import ROOT, binary, load, pool


class Net(nn.Module):
    """14x14 -> conv 3x3, ReLU, max-pool 2x2 -> conv 3x3, ReLU -> 10 scores."""

    def __init__(self, c1, c2):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(1, c1, 3, bias=False), nn.BatchNorm2d(c1)
        self.c2, self.b2 = nn.Conv2d(c1, c2, 3, bias=False), nn.BatchNorm2d(c2)
        self.fc = nn.Linear(c2 * 16, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)
        x = F.relu(self.b2(self.c2(x)))
        return self.fc(F.dropout(x.flatten(1), 0.2, self.training))


def augment(x):
    """Move, turn and scale each image, then make 14x14 gray or on/off images."""
    n = len(x)
    r = lambda lo, hi: torch.rand(n) * (hi - lo) + lo
    a, shear = r(-0.2, 0.2), r(-0.2, 0.2)
    sx, sy = 1 / r(0.8, 1.3), 1 / r(0.8, 1.3)
    m = torch.stack([
        torch.stack([sx * a.cos(), -sy * a.sin() + shear, r(-0.2, 0.2)], 1),
        torch.stack([sx * a.sin(), sy * a.cos(), r(-0.2, 0.2)], 1)], 1)
    m[: n // 4] = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])  # some images do not change
    x = F.grid_sample(x, F.affine_grid(m, x.shape, align_corners=False), align_corners=False)
    x = F.avg_pool2d(x, 2)
    on_off = (x > r(0.2, 0.6).view(-1, 1, 1, 1)).float()
    on_off *= torch.rand_like(on_off) > 0.03  # a fast mouse does not touch each cell
    return torch.where((torch.rand(n) < 0.5).view(-1, 1, 1, 1), on_off, x)


def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(b).argmax(1) for b in torch.tensor(x)[:, None].split(2000)])
    return (out == torch.tensor(y)).float().mean().item() * 100


def export(net):
    """Put the batch-norm values into the convolution weights."""
    out = {}
    for name, conv, bn in (("conv1", net.c1, net.b1), ("conv2", net.c2, net.b2)):
        s = bn.weight / (bn.running_var + bn.eps).sqrt()
        out[name] = {"w": (conv.weight * s.view(-1, 1, 1, 1)).tolist(),
                     "b": (bn.bias - bn.running_mean * s).tolist()}
    out["fc"] = {"w": net.fc.weight.tolist(), "b": net.fc.bias.tolist()}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--c1", type=int, default=12)
    p.add_argument("--c2", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "model/weights.json"))
    a = p.parse_args()
    torch.manual_seed(a.seed)
    x, y = load("train")
    vx, vy = pool(x[-5000:]), y[-5000:]
    x, y = torch.tensor(x[:-5000])[:, None], torch.tensor(y[:-5000])
    net, batch = Net(a.c1, a.c2), 128
    steps = a.epochs * (len(x) // batch)
    opt = torch.optim.AdamW(net.parameters(), 0.01, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.01, total_steps=steps)
    t = time.time()
    for e in range(a.epochs):
        net.train()
        for i in torch.randperm(len(x))[: len(x) // batch * batch].view(-1, batch):
            loss = F.cross_entropy(net(augment(x[i])), y[i], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (e + 1) % 5 == 0 or e + 1 == a.epochs:
            print(f"epoch {e+1}: validation gray {accuracy(net, vx, vy):.2f}%, "
                  f"on/off {accuracy(net, binary(vx), vy):.2f}%, {time.time()-t:.0f} s", flush=True)
    (ROOT / "model").mkdir(exist_ok=True)
    json.dump(export(net), open(a.out, "w"))
