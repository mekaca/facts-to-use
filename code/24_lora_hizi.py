# /// script
# requires-python = ">=3.12"
# dependencies = ["torch"]
# ///
"""Deney 24 ek hesabı (tam koşudan sonra eklendi): Adam altında LoRA'nın etkin adımı. Rank 16/alfa 32/lr 2e-4 ("zengin") ile
rank 64/alfa 128/lr 5e-5 ("yavaş") aynı hızda mı öğreniyor?

Küçük bir doğrusal regresyon: donuk W0, hedef W0 + düşük ranklı bir fark. Deney 23-24'ün LoRA başlatması
(A kaiming_uniform a=sqrt(5), B sıfır, ölçek alfa/rank). Kayıp eğrilerini karşılaştırır.
"""
import math

import torch

torch.manual_seed(0)
D_IN, D_OUT, N = 512, 512, 4096
X = torch.randn(N, D_IN)
U, V = torch.randn(D_OUT, 8), torch.randn(8, D_IN)
DELTA = (U @ V) / math.sqrt(D_IN * 8)
Y = X @ DELTA.t()


def run(rank, alpha, lr, steps=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.empty(rank, D_IN)
    bound = 1 / math.sqrt(D_IN)
    A.uniform_(-bound, bound, generator=g)
    A.requires_grad_(True)
    B = torch.zeros(D_OUT, rank, requires_grad=True)
    opt = torch.optim.Adam([A, B], lr=lr)
    out = {}
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (64,), generator=g)
        pred = (X[idx] @ A.t()) @ B.t() * (alpha / rank)
        loss = ((pred - Y[idx]) ** 2).mean() / (Y[idx] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (25, 50, 100, 200, 400):
            with torch.no_grad():
                full = ((X @ A.t()) @ B.t() * (alpha / rank) - Y).pow(2).mean() / Y.pow(2).mean()
            out[step] = full.item()
    return out


for name, cfg in [("zengin: r16 a32 lr2e-4", (16, 32, 2e-4)),
                  ("yavaş: r64 a128 lr5e-5", (64, 128, 5e-5)),
                  ("gerçekten yavaş: r16 a32 lr5e-5", (16, 32, 5e-5)),
                  ("r64 a128 lr2e-4", (64, 128, 2e-4))]:
    curves = [run(*cfg, seed=s) for s in range(3)]
    print(f"{name:34s}", "  ".join(f"adım {k}: {sum(c[k] for c in curves) / 3:.3f}" for k in curves[0]))
