# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Deney 01: Paylaşım hem genellemenin hem de unutmanın kaynağı mı?

Dünya tek bir fonksiyon: f(x) = sin(2πx), x ∈ [0, 1].
Model bu dünyayı "yaşayarak" görüyor: önce yalnızca [0, 0.5) bölgesini (A),
sonra yalnızca [0.5, 1] bölgesini (B). Karşılaştırma için aynı veriyi
karıştırıp tek seferde öğreten bugünkü yöntem (karışık eğitim) de var.

Model: sabit Gauss nöronlar + doğrusal çıkış, delta kuralıyla (normalize LMS)
öğreniyor. Tek ayar σ: bir anının kaç nörona yayıldığı.
σ küçük -> seyrek temsil (az nöron), σ büyük -> yoğun, paylaşılan temsil.

Çalıştırma: uv run --python 3.13 code/01_paylasim_unutma.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results"

N_NEURONS = 100
CENTERS = np.linspace(0.0, 1.0, N_NEURONS)
N_PER_PHASE = 10  # her bölgede görülen örnek sayısı
EPOCHS = 200  # her örneğin kaç kez tekrarlandığı
LR = 0.5
N_SEEDS = 10
SIGMAS = np.geomspace(0.004, 0.3, 12)
SIGMA_NARROW, SIGMA_MID, SIGMA_WIDE = 0.006, 0.06, 0.3

GRID_A = np.linspace(0.0, 0.5, 200, endpoint=False)
GRID_B = np.linspace(0.5, 1.0, 200)
GRID = np.concatenate([GRID_A, GRID_B])


def world(x):
    return np.sin(2 * np.pi * x)


def features(x, sigma):
    x = np.atleast_1d(x)
    return np.exp(-((x[:, None] - CENTERS[None, :]) ** 2) / (2 * sigma**2))


def active_fraction(sigma):
    """Bir girdide tepe değerinin %10'undan güçlü ateşlenen nöronların oranı."""
    return float(np.mean(features(GRID, sigma) > 0.1))


def train(w, xs, sigma, rng):
    phi = features(xs, sigma)
    ys = world(xs)
    norms = (phi**2).sum(axis=1) + 1e-12
    w = w.copy()
    for _ in range(EPOCHS):
        for i in rng.permutation(len(xs)):
            err = ys[i] - phi[i] @ w
            w += LR * err * phi[i] / norms[i]
    return w


def predict(w, xs, sigma):
    return features(xs, sigma) @ w


def mse(w, xs, sigma):
    return float(np.mean((predict(w, xs, sigma) - world(xs)) ** 2))


def run(sigma, seed):
    rng = np.random.default_rng(seed)
    xa = rng.uniform(0.0, 0.5, N_PER_PHASE)
    xb = rng.uniform(0.5, 1.0, N_PER_PHASE)

    # Sıralı yaşam: önce A, sonra B
    w_a = train(np.zeros(N_NEURONS), xa, sigma, rng)
    w_ab = train(w_a, xb, sigma, rng)
    # Bugünkü yöntem: A ve B karışık, aynı toplam güncelleme sayısıyla
    w_mix = train(np.zeros(N_NEURONS), np.concatenate([xa, xb]), sigma, rng)

    return {
        "xa": xa,
        "xb": xb,
        "w_a": w_a,
        "w_ab": w_ab,
        "w_mix": w_mix,
        "a_after_a": mse(w_a, GRID_A, sigma),
        "a_after_b": mse(w_ab, GRID_A, sigma),
        "b_after_b": mse(w_ab, GRID_B, sigma),
        "a_mix": mse(w_mix, GRID_A, sigma),
        "b_mix": mse(w_mix, GRID_B, sigma),
    }


def sweep():
    keys = ["a_after_a", "a_after_b", "b_after_b", "a_mix", "b_mix"]
    rows = []
    for sigma in SIGMAS:
        runs = [run(sigma, seed) for seed in range(N_SEEDS)]
        row = {k: float(np.mean([r[k] for r in runs])) for k in keys}
        row["sigma"] = float(sigma)
        row["active"] = active_fraction(sigma)
        rows.append(row)
    return rows


def plot_life(ax, sigma, title):
    r = run(sigma, seed=0)
    xs = np.linspace(0, 1, 500)
    ax.axvspan(0.0, 0.5, color="tab:blue", alpha=0.06)
    ax.axvspan(0.5, 1.0, color="tab:orange", alpha=0.06)
    ax.plot(xs, world(xs), color="0.75", lw=4, label="Dünya")
    ax.scatter(r["xa"], world(r["xa"]), color="tab:blue", s=22, zorder=3)
    ax.scatter(r["xb"], world(r["xb"]), color="tab:orange", s=22, zorder=3)
    ax.plot(xs, predict(r["w_a"], xs, sigma), color="tab:blue", lw=1.8,
            label="A'yı öğrendikten sonra")
    ax.plot(xs, predict(r["w_ab"], xs, sigma), color="tab:red", lw=1.8,
            label="B'yi de öğrendikten sonra")
    ax.text(0.25, 1.45, "A bölgesi", ha="center", color="tab:blue")
    ax.text(0.75, 1.45, "B bölgesi", ha="center", color="tab:orange")
    ax.set_title(title, fontsize=11)
    ax.set_ylim(-1.7, 1.7)
    ax.legend(loc="lower left", fontsize=8)


def plot_sweep(ax, rows):
    act = [100 * r["active"] for r in rows]
    ax.plot(act, [r["a_after_a"] for r in rows], "o-", color="tab:blue",
            label="A'yı öğrenir öğrenmez A'daki hata (genelleme)")
    ax.plot(act, [r["a_after_b"] for r in rows], "o-", color="tab:red",
            label="B'yi öğrendikten sonra A'daki hata")
    ax.plot(act, [r["a_mix"] for r in rows], "o--", color="tab:green",
            label="Karışık eğitimle A'daki hata")
    ax.axhline(0.5, color="0.5", ls=":", label="Hiçbir şey bilmeme seviyesi")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([2, 5, 10, 20, 50, 100], labels=["2", "5", "10", "20", "50", "100"])
    ax.set_xlabel("Bir anıyı taşıyan nöron oranı (%)")
    ax.set_ylabel("Ortalama kare hata, A bölgesi")
    ax.set_title("(d) Tek ayar, iki sonuç", fontsize=11)
    ax.legend(fontsize=8)


def main():
    OUT.mkdir(exist_ok=True)
    rows = sweep()
    print(f"{'σ':>7} {'aktif%':>7} {'A→A':>7} {'B sonrası A':>12} {'unutma':>8} {'karışık A':>10} {'karışık B':>10}")
    for r in rows:
        print(f"{r['sigma']:7.4f} {100 * r['active']:7.1f} {r['a_after_a']:7.3f} {r['a_after_b']:12.3f} "
              f"{r['a_after_b'] - r['a_after_a']:8.3f} {r['a_mix']:10.3f} {r['b_mix']:10.3f}")

    def pct(sigma):
        return f"%{100 * active_fraction(sigma):.0f}"

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    plot_life(axes[0, 0], SIGMA_NARROW,
              f"(a) Seyrek, aktif nöron {pct(SIGMA_NARROW)}: unutmuyor ama ezberliyor")
    plot_life(axes[0, 1], SIGMA_MID,
              f"(b) Orta, aktif nöron {pct(SIGMA_MID)}: ikisi de iyi")
    plot_life(axes[1, 0], SIGMA_WIDE,
              f"(c) Yoğun, aktif nöron {pct(SIGMA_WIDE)}: genelliyor ama unutuyor")
    plot_sweep(axes[1, 1], rows)
    fig.suptitle("Deney 01: Paylaşım hem genellemenin hem unutmanın kaynağı mı?", fontsize=13)
    fig.tight_layout()
    path = OUT / "01_paylasim_unutma.png"
    fig.savefig(path, dpi=130)
    print(f"\nGrafik: {path}")


if __name__ == "__main__":
    main()
