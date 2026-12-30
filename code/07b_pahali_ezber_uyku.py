# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Deney 07 (tam koşu): Ezber pahalıyken birleştirme tekrarlanıyor mu, uyku unutmayı düzeltiyor mu?

Pilotun (07_pahali_ezber.py) dünyası ve paylaşılan bellekli modeli; K=1 ve K=8, üç tohum.
Her tohumda:
  Öncesi : ön eğitimli model (kontrol grubu içinden soruları hiç görmedi)
  B      : yeni 200 kişi yalnızca hatırlama biçiminde seyrek belleğe yazılıyor
  C      : B'den sonra uyku. Bellekteki yeni anılar hatırlama biçiminde tekrar ediliyor,
           eski dünya ön eğitimli modelin kendi ürettiği rüyalarla tekrar ediliyor (eski veri
           saklanmıyor), yuvalar sıfırlanıyor. Deney 04'teki uzun uyku.

Çalıştırma:
  uv run --python 3.13 code/07b_pahali_ezber_uyku.py calistir <tohum> [<tohum> ...]
  uv run --python 3.13 code/07b_pahali_ezber_uyku.py ozet
Her tohumun sonucu code/results/07b_tohum<tohum>.json dosyasına yazılıyor; "ozet" bunları
birleştirip tabloyu ve grafiği üretiyor.
"""
import copy
import importlib
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

d3 = importlib.import_module("03_yeni_bilgi_birlestirme")
d5 = importlib.import_module("05_paylasilan_bellek")
d7 = importlib.import_module("07_pahali_ezber")

OUT = d5.OUT
K_VALUES = d7.K_VALUES
SLEEP_STEPS = 200
N_DREAM = 300  # her uyku adımında kişiler hakkında rüya sayısı (yarısı hatırlama, yarısı içinden)
N_CITY_DREAM = 100  # her uyku adımında şehir özelliği rüyası

CONDITIONS = {
    (1, "B"): ("K=1, seyrek yazım", "#fdd0a2"),
    (1, "C"): ("K=1, seyrek yazım + uyku", "#c7e9c0"),
    (8, "B"): ("K=8, seyrek yazım", "tab:orange"),
    (8, "C"): ("K=8, seyrek yazım + uyku", "tab:green"),
}
METRICS = [
    ("new_recall", "Yeni kişi:\nhatırlama"),
    ("new_latent", "Yeni kişi:\niçinden (özelliklerin ortalaması)"),
    ("full_recall", "Eski kişi:\nhatırlama"),
    ("full_latent", "Eski kişi:\niçinden"),
]


@torch.no_grad()
def dreams(pre, w, rng):
    """Ön eğitimli modelin eski dünya hakkındaki kendi cevapları; saklanmış veri yok."""
    old = np.concatenate([w["full"], w["control"]])
    recall_ids = rng.choice(old, N_DREAM // 2, replace=False)
    latent_ids = rng.choice(old, N_DREAM // 2, replace=False)
    attrs = rng.integers(w["k"], size=len(latent_ids))
    latent = np.concatenate([d7.person_seqs(w, latent_ids[attrs == a], a) for a in range(w["k"])])
    cities = np.concatenate([d7.city_seqs(w, a) for a in range(w["k"])])
    cities = cities[rng.choice(len(cities), min(N_CITY_DREAM, len(cities)), replace=False)]
    return d3.cat(
        d3.batch(d3.pad(d3.greedy(pre, torch.as_tensor(d3.recall_seqs(w, recall_ids)[:, :4]), 1)), 4),
        d3.batch(d3.pad(d3.greedy(pre, torch.as_tensor(latent[:, :4]), 1)), 4),
        d3.batch(d3.pad(d3.greedy(pre, torch.as_tensor(cities[:, :3]), 1)), 3),
    )


def sleep(model_b, pre, w, sel, rng):
    student = copy.deepcopy(model_b)
    with torch.no_grad():
        student.memory.values[sel] = pre.memory.values[sel]  # yuvalar sıfırlanıyor
    for p in student.memory.parameters():
        p.requires_grad_(False)
    # Yeni anıların tekrarı: sorular kayıtlı, cevaplar bellekten (B modelinden) geliyor
    replay = d3.batch(d3.pad(d3.greedy(model_b, torch.as_tensor(d3.recall_seqs(w, w["new"])[:, :4]), 1)), 4)
    opt = torch.optim.Adam(student.dense_parameters(), lr=1e-3)
    for _ in range(SLEEP_STEPS):
        loss = d3.loss_fn(student, *d3.cat(replay, dreams(pre, w, rng)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return student


def run(seed, k):
    w = d7.make_world(seed, k)
    torch.manual_seed(seed)
    print(f"\n  [tohum {seed}, K={k}]", flush=True)
    pre, history = d7.pretrained(d5.SharedMemoryGPT, "paylasilan", w, seed)
    inputs = d7.pretrain_data(w)[0]
    background = inputs[torch.randperm(len(inputs))[:2000]]
    b = copy.deepcopy(pre)
    sel, steps = d3.inject_sparse(b, w, background)
    c = sleep(b, pre, w, sel, np.random.default_rng(seed + 1000))
    res = {"Öncesi": d7.evaluate(pre, w), "B": d7.evaluate(b, w), "C": d7.evaluate(c, w),
           "history": history, "steps": steps}
    for cond in ("Öncesi", "B", "C"):
        e = res[cond]
        print(f"    {cond:7s} kontrol içinden {e['control_latent']:.2f}  yeni hatırlama {e['new_recall']:.2f}  "
              f"yeni içinden {e['new_latent']:.2f}  eski hatırlama {e['full_recall']:.2f}  "
              f"eski içinden {e['full_latent']:.2f}  şehir {e['city']:.2f}", flush=True)
    return res


def run_seeds(seeds):
    OUT.mkdir(exist_ok=True)
    for seed in seeds:
        results = {f"K={k}": run(seed, k) for k in K_VALUES}
        (OUT / f"07b_tohum{seed}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))


def summarize():
    files = sorted(OUT.glob("07b_tohum*.json"))
    runs = [json.loads(f.read_text()) for f in files]
    print(f"{len(runs)} tohum: {[f.stem for f in files]}")

    def vals(k, cond, metric):
        return 100 * np.array([r[f"K={k}"][cond][metric] for r in runs])

    for k in K_VALUES:
        ctrl = vals(k, "Öncesi", "control_latent")
        print(f"\nK={k}: kontrol grubunda içinden (ön eğitim) %{ctrl.mean():.1f} ± {ctrl.std():.1f}  "
              f"(tohum başına {', '.join(f'{v:.0f}' for v in ctrl)})")
        for cond, name in (("B", "seyrek yazım"), ("C", "seyrek yazım + uyku")):
            cells = "  ".join(
                f"{label.split(chr(10))[0]} {label.split(chr(10))[1].split(' (')[0]} "
                f"%{vals(k, cond, m).mean():.1f} ± {vals(k, cond, m).std():.1f}"
                for m, label in METRICS)
            print(f"  {name:22s} {cells}")
        for cond in ("B", "C"):
            per_seed = ", ".join(f"{v:.0f}" for v in vals(k, cond, "new_latent"))
            print(f"  yeni içinden tohum başına ({cond}): {per_seed}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.7]})
    for r in runs:
        for k, color, ls in ((1, "#fdae6b", "--"), (8, "tab:orange", "-")):
            history = r[f"K={k}"]["history"]
            ax1.plot([h[0] for h in history], [100 * h[2] for h in history], ls, color=color, marker="o",
                     ms=3, alpha=0.8)
    ax1.plot([], [], "--", color="#fdae6b", label="K=1 (her çizgi bir tohum)")
    ax1.plot([], [], "-", color="tab:orange", label="K=8 (her çizgi bir tohum)")
    ax1.axhline(100 / d7.N_VAL, color="0.6", ls=":", label="rastgele tahmin")
    ax1.set_xlabel("Ön eğitim epoch'u")
    ax1.set_ylabel("Kontrol grubunda içinden doğruluk (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Hiç içinden soru görmemiş kişilerde birleştirme", fontsize=11)
    ax1.legend(fontsize=8)

    xs = np.arange(len(METRICS))
    width = 0.2
    for j, ((k, cond), (label, color)) in enumerate(CONDITIONS.items()):
        means = [vals(k, cond, m).mean() for m, _ in METRICS]
        stds = [vals(k, cond, m).std() for m, _ in METRICS]
        ax2.bar(xs + (j - 1.5) * width, means, width, yerr=stds, color=color, label=label, capsize=3,
                edgecolor="0.3", linewidth=0.5)
    ax2.set_xticks(xs, [name for _, name in METRICS], fontsize=9)
    ax2.set_ylabel("Doğruluk (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("Yeni bilgi yazıldıktan sonra", fontsize=11)
    ax2.legend(fontsize=8, loc="upper right", ncol=2)
    fig.suptitle(f"Deney 07: Ezber pahalıyken birleştirme ve uyku ({len(runs)} tohum, ortalama ± std)",
                 fontsize=13)
    fig.tight_layout()
    path = OUT / "07b_pahali_ezber_uyku.png"
    fig.savefig(path, dpi=130)
    print(f"\nGrafik: {path}")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "calistir":
        run_seeds([int(s) for s in sys.argv[2:]])
    elif len(sys.argv) == 2 and sys.argv[1] == "ozet":
        summarize()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
