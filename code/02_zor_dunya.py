# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Deney 02: Dünya zorlaşınca ortadaki iyi bant kayboluyor mu?

Deney 01'de tek boyutlu dünyada, anıların nöronların yaklaşık %15-50'sine
yayıldığı bir bantta model hem genelliyor hem unutmuyordu. Hipotez: bu bant,
dünyada nöron sayısına göre az "şey" olduğu için vardı. Şey sayısı artınca
alakasız şeyler aynı nöronları paylaşmak zorunda kalır ve bant kaybolur.

Dünya: 50 boyutlu uzayda C tane konu. Her konunun bir merkezi ve kendine ait
bir cevabı var; örnekler merkezin etrafına gürültüyle saçılıyor. Model önce
konuların yarısını (A), sonra diğer yarısını (B) öğreniyor.

Model: N nöron, her nöron girdinin rastgele bir yöndeki izdüşümüne bakıyor.
Her girdide en güçlü k nöron ateşleniyor (aktif oran = k/N). Çıkış katmanı
Deney 01'deki gibi delta kuralıyla (normalize LMS) öğreniyor.

Hatalar "hiçbir şey bilmeme" seviyesine bölünüyor: 1 = hiçbir şey bilmiyor.

Çalıştırma: uv run --python 3.13 code/02_zor_dunya.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results"

DIM = 50
NOISE = 0.5  # örneklerin konu merkezinden sapması (merkezlerin uzunluğu ~1)
N_TRAIN = 5  # konu başına eğitim örneği
N_TEST = 20  # konu başına hiç görülmemiş test örneği
EPOCHS = 50
LR = 0.5
N_SEEDS = 10
TOPICS = [4, 8, 16, 32, 64, 128]
NEURONS = [200, 2000, 20000]
ACTIVE = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
PANEL_NEURONS, PANEL_TOPICS = 200, [4, 32, 128]


def make_world(n_topics, rng):
    centers = rng.normal(size=(n_topics, DIM)) / np.sqrt(DIM)
    answers = rng.normal(size=n_topics)

    def sample(n):
        topic = np.repeat(np.arange(n_topics), n)
        x = centers[topic] + NOISE * rng.normal(size=(len(topic), DIM)) / np.sqrt(DIM)
        return x, topic

    return answers, sample(N_TRAIN), sample(N_TEST)


def top_k(pre, k):
    """Her girdide en güçlü k nöronun indeksleri: seyrek, ikili bir kod."""
    return np.argpartition(-pre, k - 1, axis=1)[:, :k]


def train(w, codes, ys, rng):
    w = w.copy()
    k = codes.shape[1]
    for _ in range(EPOCHS):
        for i in rng.permutation(len(codes)):
            idx = codes[i]
            err = ys[i] - w[idx].sum()
            w[idx] += LR * err / k
    return w


def rel_error(w, codes, ys):
    return float(np.mean((w[codes].sum(axis=1) - ys) ** 2) / np.mean(ys**2))


def run(n_neurons, n_topics, seed):
    """Her aktif oran için (A sonrası A, B sonrası A, karışık A) hataları."""
    rng = np.random.default_rng(seed)
    answers, (x_train, t_train), (x_test, t_test) = make_world(n_topics, rng)
    proj = rng.normal(size=(n_neurons, DIM))
    pre_train, pre_test = x_train @ proj.T, x_test @ proj.T
    y_train, y_test = answers[t_train], answers[t_test]

    half = n_topics // 2
    in_a, in_b, test_a = t_train < half, t_train >= half, t_test < half

    out = []
    for active in ACTIVE:
        k = round(active * n_neurons)
        if k < 1:  # bu kadar az nöronla bu oran mümkün değil
            out.append((np.nan, np.nan, np.nan))
            continue
        c_train, c_test = top_k(pre_train, k), top_k(pre_test[test_a], k)
        a_ys = y_test[test_a]

        # Sıralı yaşam: önce A konuları, sonra B konuları
        w_a = train(np.zeros(n_neurons), c_train[in_a], y_train[in_a], rng)
        w_ab = train(w_a, c_train[in_b], y_train[in_b], rng)
        # Bugünkü yöntem: hepsi karışık, aynı toplam güncelleme sayısıyla
        w_mix = train(np.zeros(n_neurons), c_train, y_train, rng)

        out.append((rel_error(w_a, c_test, a_ys), rel_error(w_ab, c_test, a_ys),
                    rel_error(w_mix, c_test, a_ys)))
    return np.array(out)


def sweep():
    """results[(N, C)] -> dizi [aktif oran, (A sonrası A, B sonrası A, karışık A)]"""
    return {
        (n_neurons, n_topics): np.mean([run(n_neurons, n_topics, s) for s in range(N_SEEDS)], axis=0)
        for n_neurons in NEURONS
        for n_topics in TOPICS
    }


def plot_band(ax, res, n_neurons, n_topics, label):
    act = 100 * np.array(ACTIVE)
    ax.plot(act, res[:, 0], "o-", color="tab:blue", label="A'yı öğrenir öğrenmez A'daki hata (genelleme)")
    ax.plot(act, res[:, 1], "o-", color="tab:red", label="B'yi öğrendikten sonra A'daki hata")
    ax.plot(act, res[:, 2], "o--", color="tab:green", label="Karışık eğitimle A'daki hata")
    ax.axhline(1.0, color="0.5", ls=":", label="Hiçbir şey bilmeme seviyesi")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], labels=["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xlim(0.35, 70)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("Bir anıyı taşıyan nöron oranı (%)")
    ax.set_ylabel("Hata (1 = hiçbir şey bilmiyor)")
    ax.set_title(f"({label}) {n_topics} konu, {n_neurons} nöron", fontsize=11)


def plot_summary(ax, results):
    for n_neurons, style in zip(NEURONS, ["o-", "s--", "^:"]):
        best_seq = [np.nanmin(results[(n_neurons, c)][:, 1]) for c in TOPICS]
        best_mix = [np.nanmin(results[(n_neurons, c)][:, 2]) for c in TOPICS]
        ax.plot(TOPICS, best_seq, style, color="tab:red", label=f"Sıralı yaşam, {n_neurons} nöron")
        ax.plot(TOPICS, best_mix, style, color="tab:green", label=f"Karışık eğitim, {n_neurons} nöron")
    ax.axhline(1.0, color="0.5", ls=":")
    ax.set_xscale("log", base=2)
    ax.minorticks_off()
    ax.set_xticks(TOPICS, labels=[str(c) for c in TOPICS])
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("Dünyadaki konu sayısı")
    ax.set_ylabel("En iyi ayarla A'daki hata")
    ax.set_title("(d) En iyi seyreklik ayarıyla bile ne kadar iyi olabiliyor?", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="upper left")


def main():
    OUT.mkdir(exist_ok=True)
    results = sweep()

    print("Hata: 1 = hiçbir şey bilmiyor. 'unutma' = B'den sonraki hata - A'dan hemen sonraki hata.")
    for n_neurons in NEURONS:
        print(f"\n=== {n_neurons} nöron ===")
        print(f"{'konu':>5} | {'sıralı en iyi':>18} {'o ayarda genelleme':>19} {'unutma':>7} | {'karışık en iyi':>18}")
        for n_topics in TOPICS:
            res = results[(n_neurons, n_topics)]
            i_seq, i_mix = np.nanargmin(res[:, 1]), np.nanargmin(res[:, 2])
            print(f"{n_topics:>5} | {res[i_seq, 1]:7.3f} (aktif %{100 * ACTIVE[i_seq]:<4g})"
                  f" {res[i_seq, 0]:19.3f} {res[i_seq, 1] - res[i_seq, 0]:7.3f}"
                  f" | {res[i_mix, 2]:7.3f} (aktif %{100 * ACTIVE[i_mix]:<4g})")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, n_topics, label in zip(axes.flat[:3], PANEL_TOPICS, "abc"):
        plot_band(ax, results[(PANEL_NEURONS, n_topics)], PANEL_NEURONS, n_topics, label)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    plot_summary(axes[1, 1], results)
    fig.suptitle("Deney 02: Dünya zorlaşınca ortadaki iyi bant kayboluyor mu?", fontsize=13)
    fig.tight_layout()
    path = OUT / "02_zor_dunya.png"
    fig.savefig(path, dpi=130)
    print(f"\nGrafik: {path}")


if __name__ == "__main__":
    main()
