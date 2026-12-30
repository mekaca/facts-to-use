# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Deney 06 teşhisi: içinden sorularda ara sonuç (şehir) modelin içinde hiç görünüyor mu?

Her bloğun çıkışı, modelin kendi çıkış başlığıyla okunuyor (logit lens). İçinden bir iki adım
sorusunda hangi blokta şehir, hangi blokta ülke okunabiliyor? İç konuşma modelinde ayrıca
kanalın kapı değeri ve en sık söylediği token'lar yazdırılıyor.

Çalıştırma (önce 06_ic_konusma.py aynı tohumla çalışmış olmalı):
  uv run --python 3.13 code/06_teshis.py [tohum]
"""
import copy
import importlib
import sys

import numpy as np
import torch

d3 = importlib.import_module("03_yeni_bilgi_birlestirme")
d5 = importlib.import_module("05_paylasilan_bellek")
d6 = importlib.import_module("06_ic_konusma")

SPECIAL = ["PAD", "BOS", "YAŞAR", "ÜLKE", "ÜLKESİ", "İÇİNDE"]


def token_name(i):
    if i < d3.FIRST0:
        return SPECIAL[i]
    if i < d3.LAST0:
        return f"ad{i - d3.FIRST0}"
    if i < d3.CITY0:
        return f"soyad{i - d3.LAST0}"
    if i < d3.COUNTRY0:
        return f"şehir{i - d3.CITY0}"
    return f"ülke{i - d3.COUNTRY0}"


@torch.no_grad()
def lens(model, x):
    """Her bloktan sonra, son konumda modelin başlığının seçtiği token."""
    if isinstance(model.memory, d5.SharedMemory):
        model.memory.reads = []
    t = x.shape[1]
    h = model.tok(x) + model.pos(torch.arange(t))
    causal = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
    out = []
    for i, block in enumerate(model.blocks):
        h = block(h, causal)
        if isinstance(model, d6.InnerSpeechGPT) and i == d6.SPEECH_AFTER:
            h = h + model.speech_gate * model.speak(h)
        out.append(model.head(model.ln(h))[:, -1].argmax(-1))
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for arch, (cls, filename, _) in d6.ARCHS.items():
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        w = d3.make_world(rng)
        pre = d5.pretrained(cls, filename, w, seed)
        inputs = d3.pretrain_data(w)[0]
        background = inputs[torch.randperm(len(inputs))[:2000]]
        b = copy.deepcopy(pre)
        d3.inject_sparse(b, w, background)

        gate = f", iç konuşma kapısı {pre.speech_gate.item():.3f} (başlangıçta 0.5)" if hasattr(pre, "speech_gate") else ""
        print(f"\n[{arch}]{gate}")
        for label, model, group in (("ön eğitim", pre, "full"), ("ön eğitim", pre, "control"),
                                    ("seyrek yazım sonrası", b, "new")):
            ids = w[group]
            x = torch.as_tensor(d3.direct_seqs(w, ids)[:, :4])
            city = torch.as_tensor(d3.CITY0 + w["home"][ids])
            country = torch.as_tensor(d3.COUNTRY0 + w["city_country"][w["home"][ids]])
            cells = "  ".join(f"blok{i}: şehir %{100 * (r == city).float().mean():.0f} "
                              f"ülke %{100 * (r == country).float().mean():.0f}"
                              for i, r in enumerate(lens(model, x)))
            print(f"  {label:20s} {group:8s} {cells}")
            if isinstance(model, d6.InnerSpeechGPT):
                model(x)
                words, counts = model.last_word[:, -1].unique(return_counts=True)
                top = sorted(zip(counts.tolist(), words.tolist()), reverse=True)[:3]
                print(f"  {'':29s} kanalın en sık söylediği: "
                      + ", ".join(f"{token_name(t)} ({c})" for c, t in top))


if __name__ == "__main__":
    main()
