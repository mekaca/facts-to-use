# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 11 teşhisi: kaydedilmiş belleklerle (yeniden eğitim yok).

1. Sesli bölge iki adımı: model önce kişinin şehrini söylüyor, sonra aynı bağlamda
   "..., which is in the region of" ile bölgeyi tamamlıyor. İçinden %3'e karşı sesli kaç?
2. Eski bölge sorularında (yuva seçiminde arka plana girmemiş cümleler) bellek açıkken bozulan
   cevaplar neye dönüşüyor, ve bozulma nereden geliyor: bellek yalnızca şehir adının
   token'larında açıkken mi, yoksa şehir adı dışındaki token'larda açıkken mi?

Çalıştırma: uv run --python 3.13 code/11_teshis.py
"""
import importlib
import json
from collections import Counter

import numpy as np
import torch

d8 = importlib.import_module("08_gercek_model")
d9 = importlib.import_module("09_ozneye_yaz")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")

DEVICE = d8.DEVICE
COT_REGION = ("Q: Where does Akira Tanaka live? A: Sacramento, which is in the region of California. "
              "Q: Where does Maria Rossi live? A: Faro, which is in the region of Algarve. Q: Where does {name} live? A:")
PLACES = {c for cs in d8.CITIES.values() for c in cs}


def load_memory(model, path):
    saved = torch.load(path, weights_only=False)
    memory, gate, handle = d10.attach(model, saved["seed"])
    with torch.no_grad():
        memory.center.copy_(saved["center"].to(DEVICE))
        memory.values[saved["selected"].to(DEVICE)] = saved["values_selected"].to(DEVICE)
    return memory, gate, handle, saved["people"]


@torch.no_grad()
def complete_around(model, tok, gate, prompts, cities, where, n=d11.N_REGION):
    """Bellek yalnızca şehir adının token'larında ('şehir') ya da onlar dışında ('şehir dışı') açık."""
    outs = []
    for i in range(0, len(prompts), 64):
        batch = prompts[i:i + 64]
        enc = tok(batch, return_tensors="pt", padding=True, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")
        mask = torch.zeros(enc["input_ids"].shape)
        for row, (text, city) in enumerate(zip(batch, cities[i:i + 64])):
            mask[row, d11.name_tokens(offsets[row], enc["attention_mask"][row], text, city)] = 1
        if where == "şehir dışı":
            mask = enc["attention_mask"].float() - mask
        gate.mask, gate.gen = mask.to(DEVICE), where == "şehir dışı"
        enc = enc.to(DEVICE)
        gen = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    gate.mask, gate.gen = None, True
    return outs


def broken_kind(text, city, country, trained):
    if d8.correct(text, city):
        return "sorulan şehrin kendisi"
    if any(d8.correct(text, c) for c in trained):
        return "yeni kişilerin bir şehri"
    if any(d8.correct(text, c) for c in PLACES):
        return "başka bir şehir"
    if d8.correct(text, country):
        return "ülkenin kendisi"
    if any(d11.region_correct(text, r) for r in d11.COUNTRY_REGIONS.get(country, ())):
        return "ülkede başka bölge"
    return "diğer"


def main():
    saved = json.loads((d8.OUT / "11_sonuclar.json").read_text())
    known = [tuple(k) for k in saved["known"]]
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    unattached = d9.Gate()
    prompts = {i: [tpl.format(city=c, country=d11.THE.get(k, k)) for c, k in known]
               for i, tpl in enumerate(d11.REGION_PROBES)}
    base = {i: d9.complete(model, tok, unattached, ps, None, "her yer", n=d11.N_REGION) for i, ps in prompts.items()}
    report = {}
    for seed in saved["seeds"]:
        for where in ["her yer", "özne"]:
            label = f"t{seed} | bellek, {where}"
            memory, gate, handle, people = load_memory(
                model, d8.OUT / "modeller" / f"11_bellek_t{seed}_{where.replace(' ', '_')}.pt")
            trained = {p["city"] for p in people}
            rec = {}

            # 1. Sesli bölge iki adımı
            names = [p["name"] for p in people]
            first = [COT_REGION.format(name=n) for n in names]
            said = [d8.cut(o) for o in d9.complete(model, tok, gate, first, names, "her yer")]
            outs = d9.complete(model, tok, gate, [f"{q} {c}, which is in the region of" for q, c in zip(first, said)],
                               names, "her yer", n=d11.N_REGION)
            step1 = np.array([c.lower() == p["city"].lower() for c, p in zip(said, people)])
            step2 = np.array([d11.region_correct(o, p["region"]) for o, p in zip(outs, people)])
            rec["out_loud"] = float((step1 & step2).mean())
            rec["out_loud_step1"] = float(step1.mean())
            rec["out_loud_step2_given_1"] = float(step2[step1].mean()) if step1.any() else float("nan")
            print(f"  {label:22s} sesli bölge: %{100 * rec['out_loud']:.0f} (1. adım şehir %{100 * step1.mean():.0f}, "
                  f"1. adım doğruyken bölge %{100 * rec['out_loud_step2_given_1']:.0f}); "
                  f"örnek {list(zip(said[:3], [d8.cut(o) for o in outs[:3]]))}", flush=True)

            # 2. Eski bölge soruları: bellek her yerde, yalnız şehir adında, şehir adı dışında
            cities = [c for c, _ in known]
            for i, ps in prompts.items():
                ok_base = np.array([d11.region_correct(o, d11.REGIONS[c]) for o, c in zip(base[i], cities)])
                acc, kinds = {}, Counter()
                for mode in ["her yer", "şehir", "şehir dışı"]:
                    outs = (d9.complete(model, tok, gate, ps, None, "her yer", n=d11.N_REGION) if mode == "her yer"
                            else complete_around(model, tok, gate, ps, cities, mode))
                    ok = np.array([d11.region_correct(o, d11.REGIONS[c]) for o, c in zip(outs, cities)])
                    acc[mode] = float(ok.mean())
                    if mode == "her yer":
                        broken = [(c, k, b.strip()[:24], o.strip()[:24]) for o, b, (c, k), good, now in
                                  zip(outs, base[i], known, ok_base, ok) if good and not now]
                        kinds = Counter(broken_kind(o, c, k, trained - {c}) for c, k, _, o in broken)
                        rec[f"old_{i + 1}_broken"] = broken
                rec[f"old_{i + 1}"] = acc
                print(f"  {'':22s} eski bölge {i + 1}. kalıp: bellek her yerde %{100 * acc['her yer']:.0f}, yalnız şehir "
                      f"adında %{100 * acc['şehir']:.0f}, şehir adı dışında %{100 * acc['şehir dışı']:.0f}; "
                      f"bozulanlar: {dict(kinds)}", flush=True)
                print(f"  {'':22s}   örnek (şehir, ülke, önce, sonra): {rec[f'old_{i + 1}_broken'][:4]}", flush=True)
            report[label] = rec
            handle.remove()
            del memory, gate
            d10.free_memory()
    (d8.OUT / "11_teshis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
