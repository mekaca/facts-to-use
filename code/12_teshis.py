# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 12 teşhisi: yama yalnızca ikinci adımı mı açıyor, yoksa şehri de söyletiyor mu?

Deney 12'deki bağlamsız şehir temsili ("Note: {şehir}") isme yapıştırılınca, tohum 0'ın
kişilerinde "Q: Where does X live? A:" ve "Note: X lives in" kalıplarında şehri (ve ülkeyi)
söyleme oranı, katman katman.

Çalıştırma: uv run --python 3.13 code/12_teshis.py
"""
import importlib, sys
import numpy as np, torch
d8 = importlib.import_module("08_gercek_model")
d11 = importlib.import_module("11_bolge")
d12 = importlib.import_module("12_yama")
tok, model = d8.load()
for p in model.parameters():
    p.requires_grad_(False)
cities, _ = d8.probe(model, tok)
_, _, _, known = d11.probe_regions(model, tok, cities)
usable = d11.informative(known)
people = d8.make_people(np.random.default_rng(0), usable)
names = [p["name"] for p in people]
free = d12.last_states(model, tok, [f"Note: {p['city']}" for p in people])
prompts = {"soru-cevap": [d8.RECALL_NEW.format(name=n) for n in names],
           "öğretilen kalıp": [f"Note: {n} lives in" for n in names]}
for key, ps in prompts.items():
    row = []
    for layer in [None, 0, 2, 4, 6, 8, 10, 12]:
        outs = d12.complete_patched(model, tok, ps, names, layer, None if layer is None else free[layer])
        city = np.mean([d8.correct(o, p["city"]) for o, p in zip(outs, people)])
        country = np.mean([d8.correct(o, p["country"]) for o, p in zip(outs, people)])
        row.append(f"{'yamasız' if layer is None else layer}: şehir %{100 * city:.0f} ülke %{100 * country:.0f}")
        if layer == 8:
            sample = [(p["city"], d8.cut(o)) for p, o in zip(people[:6], outs[:6])]
    print(f"{key:16s} " + "  ".join(row))
    print(f"{'':16s} 8. katman örnek: {sample}")
