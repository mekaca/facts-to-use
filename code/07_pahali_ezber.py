# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Deney 07 (pilot): Ezberin pahalı olduğu bir dünyada model birleştirmeyi öğrenir mi?

Deney 06'nın teşhisi: model içinden soruları birleştirerek değil, kişi -> cevap bilgisini
ezberleyerek çözüyordu; iç konuşma kanalı da işe yaramadığı için kapanmıştı. Wang ve ark.
(2024): genelleyen devre ancak ezberleyen devreden daha verimli olduğunda kuruluyor.

Burada her şehrin K özelliği var (ülke, bölge, iklim gibi; her biri 12 değerli) ve aynı
soru kelimesi hem şehre hem kişiye soruluyor:
  şehir     : <şehir> <ÖZELLİK_a>       -> <değer>
  kişi      : <ad> <soyad> <ÖZELLİK_a>  -> <kişinin şehrinin değeri>   (içinden iki adım)
  hatırlama : <ad> <soyad> YAŞAR        -> <şehir>
K=1'de her kişi için tek bir içinden soru var ve ezber ucuz. K=8'de her kişi için sekiz
içinden soru var: sekiz cevabı ayrı ayrı ezberlemek, şehri bir kez bilip özellikleri ondan
türetmekten çok daha pahalı.

Ön eğitimde tam grup (1200 kişi) içinden soruları görüyor, kontrol grubu (200) yalnızca
hatırlamayı görüyor. Yeni 200 kişi sonradan, yalnızca hatırlama biçiminde seyrek belleğe
yazılıyor (Deney 03'teki B).

Ölçümler (bütün özelliklerin ortalaması):
  kontrol grubunda içinden doğruluk: model birleştirmeyi öğrendi mi?
  iç konuşma kanalı kişinin şehrini söylüyor mu?
  yeni kişilerde içinden doğruluk: bir kez yazılan bilgi K çıkarımın kapısını açıyor mu?

Çalıştırma: uv run --python 3.13 code/07_pahali_ezber.py [tohum] [--deneme]
  --deneme: birkaç epoch'luk duman testi; model kaydedilmez.
"""
import copy
import importlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

d3 = importlib.import_module("03_yeni_bilgi_birlestirme")
d5 = importlib.import_module("05_paylasilan_bellek")
d6 = importlib.import_module("06_ic_konusma")
d6t = importlib.import_module("06_teshis")

OUT = d5.OUT
K_VALUES = [1, 8]
N_VAL = 12
K_MAX = max(K_VALUES)
REL0 = d3.VOCAB  # özellik soru kelimeleri, Deney 03'ün sözlüğünün hemen arkasında
VAL0 = REL0 + K_MAX
VOCAB = VAL0 + K_MAX * N_VAL
BATCH = 256
TRIAL = "--deneme" in sys.argv
PRE_EPOCHS = 4 if TRIAL else 600
LOG_EVERY = 2 if TRIAL else 100

ARCHS = {
    "Paylaşılan bellek": (d5.SharedMemoryGPT, "paylasilan"),
    "Paylaşılan bellek + iç konuşma": (d6.InnerSpeechGPT, "ic_konusma"),
}
STYLES = {
    (1, "Paylaşılan bellek"): ("#fdd0a2", "--"),
    (1, "Paylaşılan bellek + iç konuşma"): ("#dadaeb", "--"),
    (8, "Paylaşılan bellek"): ("tab:orange", "-"),
    (8, "Paylaşılan bellek + iç konuşma"): ("tab:purple", "-"),
}
BAR_METRICS = [
    ("Öncesi", "control_latent", "Kontrol grubu: içinden\n(ön eğitim sonrası)"),
    ("Öncesi", "control_said_city", "Kanal kontrol grubunda\nşehri söylüyor"),
    ("B", "new_latent", "Yeni kişi: içinden\n(seyrek yazım sonrası)"),
    ("B", "new_said_city", "Kanal yeni kişide\nşehri söylüyor"),
    ("B", "full_recall", "Eski kişi: hatırlama\n(seyrek yazım sonrası)"),
]


# --- Dünya ------------------------------------------------------------------

def make_world(seed, k):
    rng = np.random.default_rng(seed)
    w = d3.make_world(rng)
    w["k"] = k
    w["attrs"] = rng.integers(N_VAL, size=(d3.N_CITY, k))
    return w


def person_seqs(w, ids, a):
    seq = d3.recall_seqs(w, ids)
    seq[:, 3] = REL0 + a
    seq[:, 4] = VAL0 + a * N_VAL + w["attrs"][w["home"][ids], a]
    return seq


def city_seqs(w, a):
    seq = np.full((d3.N_CITY, d3.SEQ), d3.PAD)
    seq[:, 0] = d3.BOS
    seq[:, 1] = d3.CITY0 + np.arange(d3.N_CITY)
    seq[:, 2] = REL0 + a
    seq[:, 3] = VAL0 + a * N_VAL + w["attrs"][:, a]
    return seq


def pretrain_data(w):
    parts = [d3.batch(d3.recall_seqs(w, np.concatenate([w["full"], w["control"]])), 4)]
    for a in range(w["k"]):
        parts.append(d3.batch(person_seqs(w, w["full"], a), 4))
        parts.append(d3.batch(city_seqs(w, a), 3))
    return d3.cat(*parts)


# --- Ölçümler ---------------------------------------------------------------

def latent_acc(model, w, ids):
    return float(np.mean([d3.answer_acc(model, person_seqs(w, ids, a), 4) for a in range(w["k"])]))


@torch.no_grad()
def said_city(model, w, ids):
    """İç konuşma kanalı, içinden sorularda son konumda kişinin şehrini mi söylüyor?"""
    if not isinstance(model, d6.InnerSpeechGPT):
        return float("nan")
    city = torch.as_tensor(d3.CITY0 + w["home"][ids])
    accs = []
    for a in range(w["k"]):
        model(torch.as_tensor(person_seqs(w, ids, a)[:, :4]))
        accs.append((model.last_word[:, -1] == city).float().mean().item())
    return float(np.mean(accs))


def lens_city(model, w, ids):
    """Her bloktan sonra modelin kendi başlığı, içinden soruda kişinin şehrini mi okuyor?"""
    city = torch.as_tensor(d3.CITY0 + w["home"][ids])
    rows = d6t.lens(model, torch.as_tensor(person_seqs(w, ids, 0)[:, :4]))
    return [(r == city).float().mean().item() for r in rows]


def evaluate(model, w):
    return {
        "full_latent": latent_acc(model, w, w["full"]),
        "control_latent": latent_acc(model, w, w["control"]),
        "new_latent": latent_acc(model, w, w["new"]),
        "full_recall": d3.answer_acc(model, d3.recall_seqs(w, w["full"]), 4),
        "new_recall": d3.answer_acc(model, d3.recall_seqs(w, w["new"]), 4),
        "city": float(np.mean([d3.answer_acc(model, city_seqs(w, a), 3) for a in range(w["k"])])),
        "control_said_city": said_city(model, w, w["control"]),
        "new_said_city": said_city(model, w, w["new"]),
    }


# --- Eğitim -----------------------------------------------------------------

def pretrain(model, w, seed):
    """Ön eğitim; her LOG_EVERY epoch'ta (epoch, tam içinden, kontrol içinden, kanal şehri söylüyor)."""
    data = pretrain_data(w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    gen = torch.Generator().manual_seed(seed)
    n = len(data[0])
    history = []
    for epoch in range(1, PRE_EPOCHS + 1):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            loss = d3.loss_fn(model, *(t[b] for t in data))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % LOG_EVERY == 0:
            e = evaluate(model, w)
            history.append((epoch, e["full_latent"], e["control_latent"], e["control_said_city"]))
            gate = f", kapı {model.speech_gate.item():.2f}" if hasattr(model, "speech_gate") else ""
            print(f"    ön eğitim {epoch}: tam grup içinden {e['full_latent']:.2f}, kontrol içinden "
                  f"{e['control_latent']:.2f}, kanal kontrolde şehri söylüyor {e['control_said_city']:.2f}"
                  f"{gate}", flush=True)
    return history


def pretrained(cls, tag, w, seed):
    path = d5.MODELS / f"k{w['k']}_{tag}_tohum{seed}.pt"
    model = cls(VOCAB)
    if path.exists() and not TRIAL:
        saved = torch.load(path)
        model.load_state_dict(saved["state_dict"])
        print("    ön eğitimli model diskten yüklendi", flush=True)
        return model, saved["history"]
    history = pretrain(model, w, seed)
    if not TRIAL:
        d5.MODELS.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "history": history}, path)
    return model, history


def run(k, arch, seed):
    cls, tag = ARCHS[arch]
    w = make_world(seed, k)
    torch.manual_seed(seed)
    print(f"\n  [K={k}, {arch}]", flush=True)
    pre, history = pretrained(cls, tag, w, seed)
    inputs = pretrain_data(w)[0]
    background = inputs[torch.randperm(len(inputs))[:2000]]
    b = copy.deepcopy(pre)
    _, steps = d3.inject_sparse(b, w, background)
    res = {"Öncesi": evaluate(pre, w), "B": evaluate(b, w), "lens": lens_city(pre, w, w["control"]),
           "steps": steps}
    if hasattr(pre, "speech_gate"):
        res["gate"] = pre.speech_gate.item()
    return res, history


def report(k, arch, res):
    pre, b = res["Öncesi"], res["B"]
    print(f"    ön eğitim sonrası: tam içinden {pre['full_latent']:.2f}, kontrol içinden {pre['control_latent']:.2f}, "
          f"şehir özellikleri {pre['city']:.2f}, kanal kontrolde şehri söylüyor {pre['control_said_city']:.2f}"
          + (f", kapı {res['gate']:.3f}" if "gate" in res else ""))
    print(f"    seyrek yazım ({res['steps']} adım) sonrası: yeni hatırlama {b['new_recall']:.2f}, yeni içinden "
          f"{b['new_latent']:.2f}, kanal yeni kişide şehri söylüyor {b['new_said_city']:.2f}, "
          f"eski hatırlama {b['full_recall']:.2f}, eski içinden {b['full_latent']:.2f}")
    print("    logit lens, kontrol grubunda şehir: " + ", ".join(
        f"blok{i} %{100 * v:.0f}" for i, v in enumerate(res["lens"])))


def plot(results, histories, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.7]})
    for key, history in histories.items():
        if history:
            color, ls = STYLES[key]
            epochs = [h[0] for h in history]
            ax1.plot(epochs, [100 * h[2] for h in history], ls, color=color, marker="o",
                     label=f"K={key[0]}, {key[1]}")
    ax1.set_xlabel("Ön eğitim epoch'u")
    ax1.set_ylabel("Kontrol grubunda içinden doğruluk (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Birleştirme ön eğitimde nasıl gelişiyor?", fontsize=11)
    ax1.legend(fontsize=8)

    xs = np.arange(len(BAR_METRICS))
    width = 0.2
    for j, key in enumerate(STYLES):
        vals = [100 * results[key][cond][metric] for cond, metric, _ in BAR_METRICS]
        ax2.bar(xs + (j - 1.5) * width, vals, width, color=STYLES[key][0], label=f"K={key[0]}, {key[1]}",
                edgecolor="0.3", linewidth=0.5)
    ax2.set_xticks(xs, [name for _, _, name in BAR_METRICS], fontsize=8)
    ax2.set_ylabel("Doğruluk (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Ön eğitim ve seyrek yazım sonrası (tek tohum, pilot)", fontsize=11)
    ax2.legend(fontsize=8, loc="upper left")
    fig.suptitle("Deney 07 (pilot): Ezber pahalı olunca model birleştirmeyi öğreniyor mu?", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(args[0]) if args else 0
    OUT.mkdir(exist_ok=True)
    results, histories = {}, {}
    for k in K_VALUES:
        for arch in ARCHS:
            res, history = run(k, arch, seed)
            report(k, arch, res)
            results[(k, arch)] = res
            histories[(k, arch)] = history
    path = OUT / ("07_deneme.png" if TRIAL else "07_pahali_ezber.png")
    plot(results, histories, path)
    print(f"\nGrafik: {path}")


if __name__ == "__main__":
    main()
