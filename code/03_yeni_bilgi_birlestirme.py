# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Deney 03: Seyrek bellekte tutulan yeni bilgi, eski bilgiyle birleştirilebiliyor mu?

Sentetik dünya: 40 ad x 40 soyad = 1600 kişi, 60 şehir, 12 ülke. Her kişi bir şehirde,
her şehir bir ülkede. Her varlık tek bir token.

Soru tipleri:
  hatırlama          : <ad> <soyad> YAŞAR  -> <şehir>
  iki adım, sesli    : <ad> <soyad> ÜLKE   -> <şehir> <ülke>   (önce şehri söylüyor)
  iki adım, içinden  : <ad> <soyad> ÜLKESİ -> <ülke>           (şehri söylemeden)
  şehir              : <şehir> İÇİNDE      -> <ülke>

Ön eğitim (eski dünya):
  tam grup (1200 kişi): hatırlama + iki adım (sesli ve içinden)
  kontrol grubu (200 kişi): yalnızca hatırlama. İki adım sorularını hiç görmüyorlar. Bu grup,
    bir bilgi karışık eğitimle öğrenildiğinde ne kadar birleştirilebildiğini, yani yeni
    kişiler için ulaşılabilecek üst sınırı gösteriyor.
  bütün şehirler: şehir -> ülke

Yeni bilgi: ön eğitimde hiç görülmemiş 200 kişi (ad ve soyad tanıdık, kombinasyon yeni).
Modele yalnızca hatırlama biçiminde öğretiliyor. Üç yol:
  A. Tüm ağırlıklar: doğrudan ince ayar.
  B. Seyrek bellek: yalnızca bellek katmanında yeni verinin özellikle kullandığı yuvalar
     güncelleniyor (Meta 2025'teki TF-IDF seçimine benzer).
  C. Seyrek bellek + uyku: B'deki yeni bilgiler yoğun ağırlıklara aktarılıyor. Bellek yeni
     anıları tekrar ediyor (cevaplar bellekten), eski bilgi ise ön eğitimli modelin kendi
     ürettiği "rüyalarla" tekrar ediliyor; eski veri saklanmıyor. Yuvalar sıfırlanıyor.
Her yol, yeni kişilerin hepsini hatırlayana kadar eğitiliyor.

Çalıştırma: uv run --python 3.13 code/03_yeni_bilgi_birlestirme.py [tohum ...]
"""
import copy
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent / "results"

N_FIRST, N_LAST, N_CITY, N_COUNTRY = 40, 40, 60, 12
N_NEW, N_CONTROL = 200, 200

PAD, BOS, LIVES, COUNTRY, DIRECT, IN = range(6)
FIRST0 = 6
LAST0 = FIRST0 + N_FIRST
CITY0 = LAST0 + N_LAST
COUNTRY0 = CITY0 + N_CITY
VOCAB = COUNTRY0 + N_COUNTRY
SEQ = 6  # en uzun dizi: BOS ad soyad ÜLKE şehir ülke

D, LAYERS, HEADS = 128, 4, 4
MEM_BLOCK = 2  # bu bloğun MLP'si yerine bellek katmanı var
MEM_SLOTS, MEM_TOPK, MEM_KEY = 8192, 32, 64  # her token yuvaların %0.4'ünü okuyor

PRE_EPOCHS = 600
LOG_EVERY = 100
BATCH = 256
SPARSE_SLOTS = 1000  # B'de güncellenen yuva sayısı
LR_SPARSE = 1e-2
MAX_STEPS = 1000  # her yol yeni kişilerin hepsini hatırlayana kadar, en fazla bu kadar adım
N_DREAM = 300  # uykuda her adımdaki rüya sayısı
SEEDS = [0, 1, 2]

CONDITIONS = {
    "Öncesi": ("Yeni bilgiden önce", "0.7"),
    "A": ("A. Tüm ağırlıklar", "tab:red"),
    "B": ("B. Seyrek bellek", "tab:blue"),
    "C": ("C. Seyrek bellek + uyku", "tab:green"),
}
METRICS = [
    ("new_recall", "Yeni kişi:\nhatırlama"),
    ("new_twohop", "Yeni kişi:\niki adım, sesli"),
    ("new_direct", "Yeni kişi:\niki adım, içinden"),
    ("full_recall", "Eski kişi:\nhatırlama"),
    ("full_twohop", "Eski kişi:\niki adım, sesli"),
    ("full_direct", "Eski kişi:\niki adım, içinden"),
]


# --- Dünya ve diziler -------------------------------------------------------

def make_world(rng):
    city_country = rng.integers(N_COUNTRY, size=N_CITY)
    city_country[:N_COUNTRY] = rng.permutation(N_COUNTRY)  # her ülkede en az bir şehir
    people = np.array([(f, l) for f in range(N_FIRST) for l in range(N_LAST)])
    rng.shuffle(people)
    return {
        "city_country": city_country,
        "people": people,
        "home": rng.integers(N_CITY, size=len(people)),
        "new": np.arange(N_NEW),
        "control": np.arange(N_NEW, N_NEW + N_CONTROL),
        "full": np.arange(N_NEW + N_CONTROL, len(people)),
    }


def recall_seqs(w, ids):
    seq = np.full((len(ids), SEQ), PAD)
    seq[:, 0] = BOS
    seq[:, 1] = FIRST0 + w["people"][ids, 0]
    seq[:, 2] = LAST0 + w["people"][ids, 1]
    seq[:, 3] = LIVES
    seq[:, 4] = CITY0 + w["home"][ids]
    return seq


def twohop_seqs(w, ids):
    seq = recall_seqs(w, ids)
    seq[:, 3] = COUNTRY
    seq[:, 5] = COUNTRY0 + w["city_country"][w["home"][ids]]
    return seq


def direct_seqs(w, ids):
    seq = recall_seqs(w, ids)
    seq[:, 3] = DIRECT
    seq[:, 4] = COUNTRY0 + w["city_country"][w["home"][ids]]
    return seq


def city_seqs(w):
    seq = np.full((N_CITY, SEQ), PAD)
    seq[:, 0] = BOS
    seq[:, 1] = CITY0 + np.arange(N_CITY)
    seq[:, 2] = IN
    seq[:, 3] = COUNTRY0 + w["city_country"]
    return seq


PROMPTS = {"hatırlama": recall_seqs, "iki adım, sesli": twohop_seqs, "iki adım, içinden": direct_seqs}


def batch(seq, answer_start):
    """Girdi, hedef ve kayıp maskesi; yalnızca cevap token'ları kayba giriyor."""
    seq = torch.as_tensor(seq)
    x, y = seq[:, :-1], seq[:, 1:]
    mask = (torch.arange(SEQ - 1) >= answer_start - 1) & (y != PAD)
    return x, y, mask


def cat(*batches):
    return tuple(torch.cat(parts) for parts in zip(*batches))


def pad(x):
    return F.pad(x, (0, SEQ - x.shape[1]), value=PAD)


# --- Model ------------------------------------------------------------------

class Memory(nn.Module):
    """Büyük bir yuva havuzu; her token yalnızca en uyumlu MEM_TOPK yuvayı okuyor."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(D, MEM_KEY, bias=False)
        self.keys = nn.Parameter(torch.randn(MEM_SLOTS, MEM_KEY) / math.sqrt(MEM_KEY))
        self.values = nn.Parameter(torch.randn(MEM_SLOTS, D) * 0.02)
        self.last_idx = None

    def forward(self, h):
        top, idx = (self.query(h) @ self.keys.T).topk(MEM_TOPK, dim=-1)
        self.last_idx = idx
        return (F.softmax(top, dim=-1).unsqueeze(-1) * self.values[idx]).sum(-2)


class Block(nn.Module):
    def __init__(self, memory):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.ff = Memory() if memory else nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, h, causal):
        a = self.ln1(h)
        h = h + self.attn(a, a, a, attn_mask=causal, need_weights=False)[0]
        return h + self.ff(self.ln2(h))


class TinyGPT(nn.Module):
    def __init__(self, vocab=VOCAB):
        super().__init__()
        self.tok = nn.Embedding(vocab, D)
        self.pos = nn.Embedding(SEQ, D)
        self.blocks = nn.ModuleList(Block(i == MEM_BLOCK) for i in range(LAYERS))
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)

    @property
    def memory(self):
        return self.blocks[MEM_BLOCK].ff

    def dense_parameters(self):
        mem = {id(p) for p in self.memory.parameters()}
        return [p for p in self.parameters() if id(p) not in mem]

    def forward(self, x):
        t = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(t))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
        for block in self.blocks:
            h = block(h, causal)
        return self.head(self.ln(h))


def loss_fn(model, x, y, mask):
    return F.cross_entropy(model(x)[mask], y[mask])


# --- Ölçümler ---------------------------------------------------------------

@torch.no_grad()
def greedy(model, x, n):
    for _ in range(n):
        x = torch.cat([x, model(x)[:, -1:].argmax(-1)], dim=1)
    return x


@torch.no_grad()
def answer_acc(model, seq, prompt_len):
    """Tek token'lık cevap: sorudan sonraki ilk token doğru mu?"""
    seq = torch.as_tensor(seq)
    return (greedy(model, seq[:, :prompt_len], 1)[:, prompt_len] == seq[:, prompt_len]).float().mean().item()


@torch.no_grad()
def twohop_acc(model, w, ids):
    """Önce şehri, sonra o şehrin ülkesini doğru söylemesi gerekiyor."""
    seq = torch.as_tensor(twohop_seqs(w, ids))
    out = greedy(model, seq[:, :4], 2)
    return ((out[:, 4] == seq[:, 4]) & (out[:, 5] == seq[:, 5])).float().mean().item()


def new_recall(model, w):
    return answer_acc(model, recall_seqs(w, w["new"]), 4)


def evaluate(model, w):
    out = {"city": answer_acc(model, city_seqs(w), 3)}
    for group in ("new", "full", "control"):
        out[f"{group}_recall"] = answer_acc(model, recall_seqs(w, w[group]), 4)
        out[f"{group}_twohop"] = twohop_acc(model, w, w[group])
        out[f"{group}_direct"] = answer_acc(model, direct_seqs(w, w[group]), 4)
    return out


@torch.no_grad()
def last_slots(model, seqs):
    """Sorunun son konumunda (cevabın tahmin edildiği yerde) okunan yuvalar."""
    model(torch.as_tensor(seqs[:, :4]))
    return model.memory.last_idx[:, -1]


def reach(model, w, ids, sel):
    """Her soru tipinde okunan yuvaların ne kadarı B'de güncellendi?"""
    updated = torch.zeros(MEM_SLOTS, dtype=torch.bool)
    updated[sel] = True
    return {name: updated[last_slots(model, seqs(w, ids))].float().mean().item()
            for name, seqs in PROMPTS.items()}


def shared_slots(model, w, ids):
    """Hatırlama sorusuyla aynı yuvaları okuma oranı, her iki adım sorusu için."""
    base = last_slots(model, recall_seqs(w, ids))
    return {name: (base[:, :, None] == last_slots(model, seqs(w, ids))[:, None, :]).any(-1).float().mean().item()
            for name, seqs in PROMPTS.items() if seqs is not recall_seqs}


# --- Eğitim -----------------------------------------------------------------

def pretrain_data(w):
    return cat(
        batch(recall_seqs(w, np.concatenate([w["full"], w["control"]])), 4),
        batch(twohop_seqs(w, w["full"]), 4),
        batch(direct_seqs(w, w["full"]), 4),
        batch(city_seqs(w), 3),
    )


def pretrain(model, w, seed, log):
    data = pretrain_data(w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    gen = torch.Generator().manual_seed(seed)
    n = len(data[0])
    for epoch in range(1, PRE_EPOCHS + 1):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            loss = loss_fn(model, *(t[b] for t in data))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if log and epoch % LOG_EVERY == 0:
            e = evaluate(model, w)
            print(f"  ön eğitim {epoch}: tam grup hatırlama {e['full_recall']:.2f} / sesli {e['full_twohop']:.2f}"
                  f" / içinden {e['full_direct']:.2f}; kontrol sesli {e['control_twohop']:.2f}"
                  f" / içinden {e['control_direct']:.2f}", flush=True)
    return data[0]


def train_until_recalled(model, params, w, data_fn, grad_hook=None, lr=1e-3):
    """Yeni kişilerin hepsi hatırlanana kadar eğit; atılan adım sayısını döndür."""
    opt = torch.optim.Adam(params, lr=lr)
    for step in range(1, MAX_STEPS + 1):
        loss = loss_fn(model, *data_fn())
        opt.zero_grad()
        loss.backward()
        if grad_hook:
            grad_hook()
        opt.step()
        if step % 10 == 0 and new_recall(model, w) == 1.0:
            return step
    return MAX_STEPS


def inject_full(model, w):
    new = batch(recall_seqs(w, w["new"]), 4)
    return train_until_recalled(model, list(model.parameters()), w, lambda: new)


@torch.no_grad()
def select_slots(model, w, background):
    """Yeni verinin, ön eğitim verisine göre özellikle sık okuduğu yuvalar (TF-IDF)."""
    mem = model.memory
    model(torch.as_tensor(recall_seqs(w, w["new"])[:, :4]))
    tf = torch.bincount(mem.last_idx.flatten(), minlength=MEM_SLOTS).float()
    model(background)
    valid = background != PAD
    rows = torch.arange(len(background))[:, None, None].expand_as(mem.last_idx)[valid]
    used = torch.zeros(len(background), MEM_SLOTS, dtype=torch.bool)
    used[rows, mem.last_idx[valid]] = True
    idf = torch.log((len(background) + 1) / (used.sum(0) + 1))
    return (tf * idf).topk(SPARSE_SLOTS).indices


def inject_sparse(model, w, background):
    sel = select_slots(model, w, background)
    mask = torch.zeros(MEM_SLOTS, 1)
    mask[sel] = 1.0
    values = model.memory.values
    for p in model.parameters():
        p.requires_grad_(False)
    values.requires_grad_(True)
    new = batch(recall_seqs(w, w["new"]), 4)
    steps = train_until_recalled(model, [values], w, lambda: new,
                                 grad_hook=lambda: values.grad.mul_(mask), lr=LR_SPARSE)
    for p in model.parameters():
        p.requires_grad_(True)
    return sel, steps


@torch.no_grad()
def dreams(model, w, ids):
    """Ön eğitimli modelin eski dünya hakkındaki kendi cevapları; saklanmış veri yok."""
    r, t, d = np.array_split(ids, 3)
    recall = greedy(model, torch.as_tensor(recall_seqs(w, r)[:, :4]), 1)
    twohop = greedy(model, torch.as_tensor(twohop_seqs(w, t)[:, :4]), 2)
    direct = greedy(model, torch.as_tensor(direct_seqs(w, d)[:, :4]), 1)
    city = greedy(model, torch.as_tensor(city_seqs(w)[:, :3]), 1)
    return cat(batch(pad(recall), 4), batch(pad(twohop), 4), batch(pad(direct), 4), batch(pad(city), 3))


def sleep(model_b, pre, w, sel, rng):
    student = copy.deepcopy(model_b)
    with torch.no_grad():
        student.memory.values[sel] = pre.memory.values[sel]  # yuvalar sıfırlanıyor
    for p in student.memory.parameters():
        p.requires_grad_(False)
    # Yeni anıların tekrarı: sorular kayıtlı, cevaplar bellekten (B modelinden) geliyor
    replay = batch(pad(greedy(model_b, torch.as_tensor(recall_seqs(w, w["new"])[:, :4]), 1)), 4)
    old = np.concatenate([w["full"], w["control"]])
    steps = train_until_recalled(
        student, student.dense_parameters(), w,
        lambda: cat(replay, dreams(pre, w, rng.choice(old, N_DREAM, replace=False))),
    )
    return student, steps


# --- Deney ------------------------------------------------------------------

def run(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    w = make_world(rng)
    t0 = time.time()
    pre = TinyGPT()
    inputs = pretrain(pre, w, seed, log=True)
    background = inputs[torch.randperm(len(inputs))[:2000]]

    res = {"Öncesi": evaluate(pre, w)}
    a = copy.deepcopy(pre)
    steps_a = inject_full(a, w)
    res["A"] = evaluate(a, w)
    b = copy.deepcopy(pre)
    sel, steps_b = inject_sparse(b, w, background)
    res["B"] = evaluate(b, w)
    c, steps_c = sleep(b, pre, w, sel, rng)
    res["C"] = evaluate(c, w)

    diag = {
        "steps": (steps_a, steps_b, steps_c),
        "reach": reach(b, w, w["new"], sel),
        "shared_old": shared_slots(pre, w, w["full"]),
        "shared_new": shared_slots(pre, w, w["new"]),
        "time": time.time() - t0,
    }
    return res, diag


def fmt(d):
    return ", ".join(f"{name} %{100 * v:.0f}" for name, v in d.items())


def report(res, diag):
    for cond in CONDITIONS:
        cells = "  ".join(f"{name.replace(chr(10), ' ')} {100 * res[cond][k]:5.1f}" for k, name in METRICS)
        print(f"  {cond:7s} {cells}  şehir {100 * res[cond]['city']:5.1f}")
    pre = res["Öncesi"]
    print(f"  kontrol grubu (karışık eğitim): sesli %{100 * pre['control_twohop']:.0f}, "
          f"içinden %{100 * pre['control_direct']:.0f}")
    print(f"  yeni kişileri öğrenme adımı A/B/C: {diag['steps']}, toplam süre {diag['time']:.0f} sn")
    print(f"  B'de güncellenen yuvalar, okunan yuvaların: {fmt(diag['reach'])}")
    print(f"  hatırlama sorusuyla ortak yuva oranı: eski kişilerde {fmt(diag['shared_old'])}; "
          f"yeni kişilerde {fmt(diag['shared_new'])}")


def plot(results, path):
    fig, ax = plt.subplots(figsize=(13, 5.8))
    xs = np.arange(len(METRICS))
    width = 0.2
    for j, (cond, (label, color)) in enumerate(CONDITIONS.items()):
        vals = 100 * np.array([[r[cond][k] for k, _ in METRICS] for r in results])
        ax.bar(xs + (j - 1.5) * width, vals.mean(0), width, yerr=vals.std(0), color=color,
               label=label, capsize=3)
    for i, key in ((1, "control_twohop"), (2, "control_direct")):
        ctrl = 100 * np.mean([r["Öncesi"][key] for r in results])
        ax.hlines(ctrl, xs[i] - 2 * width, xs[i] + 2 * width, colors="k", linestyles="--")
        ax.text(xs[i], ctrl + 2, f"karışık eğitimle: %{ctrl:.0f}", ha="center", fontsize=9)
    ax.axvline(2.5, color="0.6", lw=0.8)
    ax.set_xticks(xs, [name for _, name in METRICS])
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=9)
    ax.set_title(f"Deney 03: Yeni bilgi eski bilgiyle birleşiyor mu? ({len(results)} tohum, ortalama ± std)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or SEEDS
    OUT.mkdir(exist_ok=True)
    results = []
    for seed in seeds:
        print(f"\n=== tohum {seed} ===", flush=True)
        res, diag = run(seed)
        report(res, diag)
        results.append(res)

    print("\n=== ortalama ===")
    for cond in CONDITIONS:
        cells = "  ".join(
            f"{name.replace(chr(10), ' ')} {100 * np.mean([r[cond][k] for r in results]):5.1f}"
            for k, name in METRICS)
        print(f"  {cond:7s} {cells}")
    path = OUT / "03_yeni_bilgi_birlestirme.png"
    plot(results, path)
    print(f"\nGrafik: {path}")


if __name__ == "__main__":
    main()
