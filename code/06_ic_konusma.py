# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Deney 06: İç konuşma kanalı, bir kez yazılan yeni bilgiyi içinden birleştirilebilir yapar mı?

Deney 05'te yeni bilgi modelin iki derinliğinde de okunabiliyordu ama içinden birleşmiyordu.
Aday açıklama: ilk adımın sonucu (şehir) modelin içinde, "şehir -> ülke" bilgisinin
öğrenildiği biçimde (şehir token'ı olarak) durmuyor. Sesli düşünme %100 çalışıyor, çünkü
şehri söylemek onu token biçimine geri çeviriyor.

İç konuşma kanalı: 1. bloktan (belleğin ilk okunduğu yer) sonra model, her konumdaki
temsilden bir token seçiyor ve o token'ın embedding'ini kendi içine geri veriyor. Seçim
ileri yönde kesin (tek bir token), geri yayılımda yumuşak (straight-through). Hangi token'ı
seçeceği öğretilmiyor; yalnızca son cevaplardan gelen kayıpla öğreniyor.

Üç mimari karşılaştırılıyor; dünya, ön eğitim ve seyrek yazım (B) önceki deneylerdeki gibi:
  Tek derinlik (Deney 03-04), Paylaşılan bellek (Deney 05), Paylaşılan bellek + iç konuşma.

Ek ölçüm: içinden sorularda, iç konuşma kanalının son konumda seçtiği token gerçekten o
kişinin şehri mi? Kanala şehir söylemesi hiç öğretilmedi.

Çalıştırma: uv run --python 3.13 code/06_ic_konusma.py [tohum ...]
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
import torch.nn.functional as F

d3 = importlib.import_module("03_yeni_bilgi_birlestirme")
d5 = importlib.import_module("05_paylasilan_bellek")

OUT = Path(__file__).resolve().parent / "results"
SPEECH_AFTER = 1  # iç konuşma, belleğin ilk okunduğu bloktan hemen sonra
SEEDS = [0, 1, 2]


class InnerSpeechGPT(d5.SharedMemoryGPT):
    """Paylaşılan bellek + 1. bloktan sonra iç konuşma kanalı."""

    def __init__(self, vocab=d3.VOCAB):
        super().__init__(vocab)
        self.speech_ln = nn.LayerNorm(d3.D)
        self.speech_head = nn.Linear(d3.D, vocab, bias=False)
        self.speech_gate = nn.Parameter(torch.tensor(0.5))
        self.last_word = None

    def speak(self, h):
        """Temsilden tek bir token seç, o token'ın embedding'ini geri ver."""
        logits = self.speech_head(self.speech_ln(h))
        soft = F.softmax(logits, dim=-1)
        self.last_word = logits.argmax(-1)
        hard = F.one_hot(self.last_word, self.tok.num_embeddings).to(soft.dtype)
        return (hard - soft.detach() + soft) @ self.tok.weight

    def forward(self, x):
        self.memory.reads = []
        t = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(t))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
        for i, block in enumerate(self.blocks):
            h = block(h, causal)
            if i == SPEECH_AFTER:
                h = h + self.speech_gate * self.speak(h)
        self.memory.last_idx = torch.cat(self.memory.reads, dim=-1)
        return self.head(self.ln(h))


ARCHS = {
    "Tek derinlik": (d3.TinyGPT, "on_egitim_tohum{}.pt", ("#9ecae1", "tab:blue")),
    "Paylaşılan bellek": (d5.SharedMemoryGPT, "paylasilan_tohum{}.pt", ("#fdae6b", "tab:orange")),
    "Paylaşılan bellek + iç konuşma": (InnerSpeechGPT, "ic_konusma_tohum{}.pt", ("#bcbddc", "tab:purple")),
}
METRICS = d5.METRICS


@torch.no_grad()
def inner_word_acc(model, w, ids):
    """İçinden soruda, kanalın son konumda seçtiği token kişinin şehri mi?"""
    model(torch.as_tensor(d3.direct_seqs(w, ids)[:, :4]))
    return (model.last_word[:, -1] == torch.as_tensor(d3.CITY0 + w["home"][ids])).float().mean().item()


def run(arch, seed):
    cls, filename, _ = ARCHS[arch]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    w = d3.make_world(rng)
    pre = d5.pretrained(cls, filename, w, seed)
    inputs = d3.pretrain_data(w)[0]
    background = inputs[torch.randperm(len(inputs))[:2000]]
    b = copy.deepcopy(pre)
    _, steps = d3.inject_sparse(b, w, background)
    res = {"Öncesi": d3.evaluate(pre, w), "B": d3.evaluate(b, w)}
    if isinstance(pre, InnerSpeechGPT):
        for cond, model in (("Öncesi", pre), ("B", b)):
            for group in ("full", "control", "new"):
                res[cond][f"{group}_word"] = inner_word_acc(model, w, w[group])
    return res, steps


def report(arch, res, steps):
    print(f"  [{arch}] yeni kişileri öğrenme adımı: {steps}")
    for cond in ("Öncesi", "B"):
        cells = "  ".join(f"{name.replace(chr(10), ' ')} {100 * res[cond][k]:5.1f}" for k, name in METRICS)
        print(f"    {cond:7s} {cells}  yeni sesli {100 * res[cond]['new_twohop']:5.1f}")
        if "new_word" in res[cond]:
            print(f"            iç konuşmada söylenen token = kişinin şehri: tam grup "
                  f"%{100 * res[cond]['full_word']:.0f}, kontrol %{100 * res[cond]['control_word']:.0f}, "
                  f"yeni %{100 * res[cond]['new_word']:.0f}")


def plot(results, path):
    fig, ax = plt.subplots(figsize=(14, 6))
    xs = np.arange(len(METRICS))
    width = 0.13
    j = 0
    for arch, (_, _, colors) in ARCHS.items():
        for cond, color in zip(("Öncesi", "B"), colors):
            vals = 100 * np.array([[r[arch][cond][k] for k, _ in METRICS] for r in results])
            label = f"{arch}: {'ön eğitim sonrası' if cond == 'Öncesi' else 'yeni bilgi seyrek yazıldıktan sonra'}"
            ax.bar(xs + (j - 2.5) * width, vals.mean(0), width, yerr=vals.std(0), color=color,
                   label=label, capsize=2)
            j += 1
    ax.set_xticks(xs, [name for _, name in METRICS])
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)
    ax.set_title(f"Deney 06: İç konuşma kanalı yeni bilgiyi içinden birleştirilebilir yapıyor mu? "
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
            res, steps = run(arch, seed)
            report(arch, res, steps)
            per_arch[arch] = res
        results.append(per_arch)

    print("\n=== ortalama ===")
    for arch in ARCHS:
        for cond in ("Öncesi", "B"):
            cells = "  ".join(
                f"{name.replace(chr(10), ' ')} {100 * np.mean([r[arch][cond][k] for r in results]):5.1f}"
                for k, name in METRICS)
            print(f"  {arch:32s} {cond:7s} {cells}")
    path = OUT / "06_ic_konusma.png"
    plot(results, path)
    print(f"\nGrafik: {path}")


if __name__ == "__main__":
    main()
