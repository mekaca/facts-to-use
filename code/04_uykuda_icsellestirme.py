# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Deney 04: Uykuda sesli düşünüp içselleştirmek, yeni bilgiyi bütünleştirir mi?

Deney 03'teki dünya, model ve ön eğitim aynen kullanılıyor. Yeni 200 kişi yine yalnızca
hatırlama biçiminde seyrek belleğe yazılıyor (B). Sonra iki tür uyku karşılaştırılıyor.
İkisi de aynı sayıda adım sürüyor ve ikisinde de eski bilgi rüyalarla korunuyor:
  C. Uyku, yalnızca tekrar: bellekteki yeni anılar hatırlama biçiminde tekrar ediliyor
     (Deney 03'teki uyku, ama sabit süreli).
  D. Uyku + sesli düşünme: C'ye ek olarak, yeni kişilerin yarısı için model kendine iki adım
     sorusunu sesli soruyor (önce şehri, sonra ülkeyi söylüyor) ve içinden cevaplamayı kendi
     vardığı cevapla çalışıyor. Doğru cevap hiçbir yerden verilmiyor.

Asıl test, pratik yapılmayan öbür yarı. Orada da içinden birleştirme düzeliyorsa, model
yalnızca daha çok cevap ezberlememiş, yeni bilgiyi bütünleştirmeyi öğrenmiş demektir.

Çalıştırma: uv run --python 3.13 code/04_uykuda_icsellestirme.py [tohum ...]
Ön eğitimli modeller code/results/modeller/ altına kaydediliyor ve sonraki koşularda
yeniden kullanılıyor.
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

d3 = importlib.import_module("03_yeni_bilgi_birlestirme")

OUT = Path(__file__).resolve().parent / "results"
MODELS = OUT / "modeller"
SLEEP_STEPS = 200
LOG_EVERY = 50
SEEDS = [0, 1, 2]

CONDITIONS = {
    "Öncesi": ("Yeni bilgiden önce", "0.7"),
    "B": ("B. Seyrek bellek (gündüz)", "tab:blue"),
    "C": ("C. Uyku, yalnızca tekrar", "tab:green"),
    "D": ("D. Uyku + sesli düşünme", "tab:purple"),
}
METRICS = [
    ("practiced_direct", "Yeni, pratik yapılan yarı:\niki adım, içinden"),
    ("heldout_direct", "Yeni, pratik yapılmayan yarı:\niki adım, içinden"),
    ("new_recall", "Yeni kişi:\nhatırlama"),
    ("full_recall", "Eski kişi:\nhatırlama"),
    ("full_direct", "Eski kişi:\niki adım, içinden"),
    ("control_direct", "Kontrol grubu:\niki adım, içinden"),
]


def evaluate(model, w, practiced, heldout):
    def acc(seqs, ids):
        return d3.answer_acc(model, seqs(w, ids), 4)

    return {
        "practiced_direct": acc(d3.direct_seqs, practiced),
        "heldout_direct": acc(d3.direct_seqs, heldout),
        "new_recall": acc(d3.recall_seqs, w["new"]),
        "new_twohop": d3.twohop_acc(model, w, w["new"]),
        "full_recall": acc(d3.recall_seqs, w["full"]),
        "full_direct": acc(d3.direct_seqs, w["full"]),
        "control_direct": acc(d3.direct_seqs, w["control"]),
        "city": d3.answer_acc(model, d3.city_seqs(w), 3),
    }


def pretrained(w, seed):
    path = MODELS / f"on_egitim_tohum{seed}.pt"
    model = d3.TinyGPT()
    if path.exists():
        model.load_state_dict(torch.load(path))
        print("  ön eğitimli model diskten yüklendi", flush=True)
    else:
        d3.pretrain(model, w, seed, log=True)
        MODELS.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    return model


@torch.no_grad()
def think_aloud(model, w, ids):
    """Model iki adım sorusunu sesli cevaplıyor; vardığı ülke, içinden sorunun hedefi oluyor."""
    out = d3.greedy(model, torch.as_tensor(d3.twohop_seqs(w, ids)[:, :4]), 2)
    seq = torch.as_tensor(d3.direct_seqs(w, ids))
    truth = seq[:, 4].clone()
    seq[:, 4] = out[:, 5]
    return d3.batch(seq, 4), (seq[:, 4] == truth).float().mean().item()


def sleep(model_b, pre, w, sel, rng, practiced, heldout, practice):
    student = copy.deepcopy(model_b)
    with torch.no_grad():
        student.memory.values[sel] = pre.memory.values[sel]  # yuvalar sıfırlanıyor
    for p in student.memory.parameters():
        p.requires_grad_(False)

    # Yeni anıların tekrarı: sorular kayıtlı, cevaplar bellekten (B modelinden) geliyor
    replay = d3.batch(d3.pad(d3.greedy(model_b, torch.as_tensor(d3.recall_seqs(w, w["new"])[:, :4]), 1)), 4)
    parts = [replay]
    label_acc = None
    if practice:
        thought, label_acc = think_aloud(model_b, w, practiced)
        parts.append(thought)
    old = np.concatenate([w["full"], w["control"]])

    opt = torch.optim.Adam(student.dense_parameters(), lr=1e-3)
    for step in range(1, SLEEP_STEPS + 1):
        dream = d3.dreams(pre, w, rng.choice(old, d3.N_DREAM, replace=False))
        loss = d3.loss_fn(student, *d3.cat(*parts, dream))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % LOG_EVERY == 0:
            e = evaluate(student, w, practiced, heldout)
            print(f"    uyku {step}: yeni hatırlama {e['new_recall']:.2f}, pratik yarı içinden "
                  f"{e['practiced_direct']:.2f}, öbür yarı içinden {e['heldout_direct']:.2f}, "
                  f"eski hatırlama {e['full_recall']:.2f}", flush=True)
    return student, label_acc


def run(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    w = d3.make_world(rng)
    pre = pretrained(w, seed)
    inputs = d3.pretrain_data(w)[0]
    background = inputs[torch.randperm(len(inputs))[:2000]]
    practiced, heldout = np.array_split(w["new"], 2)

    res = {"Öncesi": evaluate(pre, w, practiced, heldout)}
    b = copy.deepcopy(pre)
    sel, _ = d3.inject_sparse(b, w, background)
    res["B"] = evaluate(b, w, practiced, heldout)
    print("  C: uyku, yalnızca tekrar", flush=True)
    c, _ = sleep(b, pre, w, sel, rng, practiced, heldout, practice=False)
    res["C"] = evaluate(c, w, practiced, heldout)
    print("  D: uyku + sesli düşünme", flush=True)
    d, label_acc = sleep(b, pre, w, sel, rng, practiced, heldout, practice=True)
    res["D"] = evaluate(d, w, practiced, heldout)
    return res, label_acc


def report(res, label_acc):
    for cond in CONDITIONS:
        cells = "  ".join(f"{name.replace(chr(10), ' ')} {100 * res[cond][k]:5.1f}" for k, name in METRICS)
        print(f"  {cond:7s} {cells}  sesli iki adım {100 * res[cond]['new_twohop']:5.1f}")
    print(f"  sesli düşünmeyle üretilen hedeflerin doğruluğu: %{100 * label_acc:.1f}")


def plot(results, path):
    fig, ax = plt.subplots(figsize=(13, 5.8))
    xs = np.arange(len(METRICS))
    width = 0.2
    for j, (cond, (label, color)) in enumerate(CONDITIONS.items()):
        vals = 100 * np.array([[r[cond][k] for k, _ in METRICS] for r in results])
        ax.bar(xs + (j - 1.5) * width, vals.mean(0), width, yerr=vals.std(0), color=color,
               label=label, capsize=3)
    ctrl = 100 * np.mean([r["Öncesi"]["control_direct"] for r in results])
    ax.hlines(ctrl, xs[1] - 2 * width, xs[1] + 2 * width, colors="k", linestyles="--")
    ax.text(xs[1], 104, f"karışık eğitimle: %{ctrl:.0f} (kesikli çizgi)", ha="center", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(1.5, color="0.6", lw=0.8)
    ax.set_xticks(xs, [name for _, name in METRICS])
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=9)
    ax.set_title(f"Deney 04: Uykuda sesli düşünmek yeni bilgiyi bütünleştiriyor mu? "
                 f"({len(results)} tohum, ortalama ± std)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or SEEDS
    OUT.mkdir(exist_ok=True)
    results = []
    for seed in seeds:
        print(f"\n=== tohum {seed} ===", flush=True)
        res, label_acc = run(seed)
        report(res, label_acc)
        results.append(res)

    print("\n=== ortalama ===")
    for cond in CONDITIONS:
        cells = "  ".join(
            f"{name.replace(chr(10), ' ')} {100 * np.mean([r[cond][k] for r in results]):5.1f}"
            for k, name in METRICS)
        print(f"  {cond:7s} {cells}")
    path = OUT / "04_uykuda_icsellestirme.png"
    plot(results, path)
    print(f"\nGrafik: {path}")


if __name__ == "__main__":
    main()
