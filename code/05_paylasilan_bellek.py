# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Deney 05: Bellek iki derinlikte okunursa, bir kez yazılan yeni bilgi içinden birleşir mi?

Deney 03-04'te bilgi modelin belirli bir derinliğine bağlıydı. Literatürdeki açıklamaya göre
içinden iki adım için her bilginin iki kez, iki ayrı derinlikte öğrenilmesi gerekiyor.
Burada aynı seyrek bellek iki derinlikte okunuyor (0'dan sayarak 1. ve 3. bloklar). Belleğe
bir kez yazılan bilgi, ilk adım için alt derinlikte, ikinci adım için üst derinlikte
okunabilmeli.

İki mimari karşılaştırılıyor; dünya, ön eğitim ve seyrek yazım (B) Deney 03'teki gibi:
  Tek derinlik: bellek yalnızca 2. blokta (Deney 03-04'teki model).
  Paylaşılan bellek: aynı bellek 1. ve 3. bloklarda; 0. ve 2. bloklarda normal MLP.
    (Bir MLP eksik olduğu için bu modelin parametresi biraz daha az.)

Çalıştırma: uv run --python 3.13 code/05_paylasilan_bellek.py [tohum ...]
Ön eğitimli modeller code/results/modeller/ altından okunuyor ya da oraya kaydediliyor.
"""
import copy
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

d3 = importlib.import_module("03_yeni_bilgi_birlestirme")

OUT = Path(__file__).resolve().parent / "results"
MODELS = OUT / "modeller"
SHARED_BLOCKS = (1, 3)
SEEDS = [0, 1, 2]


class SharedMemory(d3.Memory):
    """Birden çok derinlikte okunan bellek; her okumanın yuvaları ayrı kaydediliyor."""

    def forward(self, h):
        out = super().forward(h)
        self.reads.append(self.last_idx)
        return out


class SharedMemoryGPT(d3.TinyGPT):
    def __init__(self, vocab=d3.VOCAB):
        super().__init__(vocab)
        memory = SharedMemory()
        for i, block in enumerate(self.blocks):
            block.ff = memory if i in SHARED_BLOCKS else nn.Sequential(
                nn.Linear(d3.D, 4 * d3.D), nn.GELU(), nn.Linear(4 * d3.D, d3.D))

    @property
    def memory(self):
        return self.blocks[SHARED_BLOCKS[0]].ff

    def forward(self, x):
        self.memory.reads = []
        out = super().forward(x)
        self.memory.last_idx = torch.cat(self.memory.reads, dim=-1)  # iki okumanın yuvaları yan yana
        return out


ARCHS = {
    "Tek derinlik": (d3.TinyGPT, "on_egitim_tohum{}.pt", ("#9ecae1", "tab:blue")),
    "Paylaşılan bellek": (SharedMemoryGPT, "paylasilan_tohum{}.pt", ("#fdae6b", "tab:orange")),
}
METRICS = [
    ("control_direct", "Kontrol grubu:\niki adım, içinden"),
    ("new_recall", "Yeni kişi:\nhatırlama"),
    ("new_direct", "Yeni kişi:\niki adım, içinden"),
    ("full_recall", "Eski kişi:\nhatırlama"),
    ("full_direct", "Eski kişi:\niki adım, içinden"),
]


def pretrained(cls, filename, w, seed):
    path = MODELS / filename.format(seed)
    model = cls()
    if path.exists():
        model.load_state_dict(torch.load(path))
        print(f"  ön eğitimli model diskten yüklendi ({path.name})", flush=True)
    else:
        d3.pretrain(model, w, seed, log=True)
        MODELS.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    return model


@torch.no_grad()
def reach_by_depth(model, w, ids, sel):
    """Son konumda, her derinlikteki okumanın yuvalarının ne kadarı B'de güncellendi?"""
    updated = torch.zeros(d3.MEM_SLOTS, dtype=torch.bool)
    updated[sel] = True
    out = {}
    for name, seqs in d3.PROMPTS.items():
        model(torch.as_tensor(seqs(w, ids)[:, :4]))
        for block, idx in zip(SHARED_BLOCKS, model.memory.reads):
            out[f"{name} @blok{block}"] = updated[idx[:, -1]].float().mean().item()
    return out


def run(arch, seed):
    cls, filename, _ = ARCHS[arch]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    w = d3.make_world(rng)
    pre = pretrained(cls, filename, w, seed)
    inputs = d3.pretrain_data(w)[0]
    background = inputs[torch.randperm(len(inputs))[:2000]]
    b = copy.deepcopy(pre)
    sel, steps = d3.inject_sparse(b, w, background)
    res = {"Öncesi": d3.evaluate(pre, w), "B": d3.evaluate(b, w)}
    if isinstance(b, SharedMemoryGPT):
        diag = reach_by_depth(b, w, w["new"], sel)
    else:
        diag = d3.reach(b, w, w["new"], sel)
    return res, steps, diag


def report(arch, res, steps, diag):
    print(f"  [{arch}] yeni kişileri öğrenme adımı: {steps}")
    for cond in ("Öncesi", "B"):
        cells = "  ".join(f"{name.replace(chr(10), ' ')} {100 * res[cond][k]:5.1f}" for k, name in METRICS)
        print(f"    {cond:7s} {cells}  yeni sesli {100 * res[cond]['new_twohop']:5.1f}")
    print("    güncellenen yuvalara düşen okuma oranı: " + d3.fmt(diag))


def plot(results, path):
    fig, ax = plt.subplots(figsize=(13, 5.8))
    xs = np.arange(len(METRICS))
    width = 0.2
    j = 0
    for arch, (_, _, colors) in ARCHS.items():
        for cond, color in zip(("Öncesi", "B"), colors):
            vals = 100 * np.array([[r[arch][cond][k] for k, _ in METRICS] for r in results])
            label = f"{arch}: {'ön eğitim sonrası' if cond == 'Öncesi' else 'yeni bilgi seyrek yazıldıktan sonra'}"
            ax.bar(xs + (j - 1.5) * width, vals.mean(0), width, yerr=vals.std(0), color=color,
                   label=label, capsize=3)
            j += 1
    ax.set_xticks(xs, [name for _, name in METRICS])
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9)
    ax.set_title(f"Deney 05: Bellek iki derinlikte okunursa yeni bilgi içinden birleşir mi? "
                 f"({len(results)} tohum, ortalama ± std)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or SEEDS
    OUT.mkdir(exist_ok=True)
    results = []
    for seed in seeds:
        print(f"\n=== tohum {seed} ===", flush=True)
        per_arch = {}
        for arch in ARCHS:
            res, steps, diag = run(arch, seed)
            report(arch, res, steps, diag)
            per_arch[arch] = res
        results.append(per_arch)

    print("\n=== ortalama ===")
    for arch in ARCHS:
        for cond in ("Öncesi", "B"):
            cells = "  ".join(
                f"{name.replace(chr(10), ' ')} {100 * np.mean([r[arch][cond][k] for r in results]):5.1f}"
                for k, name in METRICS)
            print(f"  {arch:18s} {cond:7s} {cells}")
    path = OUT / "05_paylasilan_bellek.png"
    plot(results, path)
    print(f"\nGrafik: {path}")


if __name__ == "__main__":
    main()
