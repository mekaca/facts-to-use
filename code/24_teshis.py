# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 24 teşhisi: olgu bağlamdayken renk görevi. Tam koşudan SONRA eklendi; ana ölçütlerin parçası değil.

Soru: Deney 24'te açık yazımlar (zengin, yavaş) şehri söylüyor ama renk görevini yapamıyor (%14); dolaylı yazım renk
görevini yapıyor ama şehri söyleyemiyor. Aynı olgu bağlamda verilince temel model ikisini de yapabiliyor mu? Bağlamda
hatırlama ve bölge birleştirmesi Deney 23-24'te zaten ölçüldü (hatırlama %100, bölge +68). Eksik olan renk görevi.

Kurulum: yazımsız temel model (Qwen3-4B-Base). Deney 24'ün taze çekimleri birebir aynı (her tohumda ilk 48 kişi, rng
2450+tohum, kişi başına 3 renk kalıbı + 1 çoktan seçmeli). İki koşul:
  olgusuz    : istem Deney 24'teki gibi (yazımdan önceki %9-10'u yeniden üretmeli).
  olgu önde  : isteme "{isim} lives in {şehir}. " ekleniyor.
Ayrıca her koşulda cevabın listedeki seçeneklerden biri olma oranı (renk kalıplarında listelenen 4 renk, çoktan seçmelide
A-D): şans düzeyini yorumlamak için.

Koşudan önce yazılan beklenti: "olgu önde" koşulunda renk görevi üç tohumun ortalamasında en az %90.

Çalıştırma: uv run --python 3.13 code/24_teshis.py
"""
import importlib
import json
import time

import numpy as np
import torch

d24 = importlib.import_module("24_yazim_bicimi")
d23, d22, d8, d10 = d24.d23, d24.d22, d24.d8, d24.d10

LOG, RESULTS = d8.OUT / "24_teshis_kayit.txt", d8.OUT / "24_teshis.json"


def items(people, pool, seed, with_fact):
    """Deney 24'ün taze çekimleriyle aynı sırada (implicit_examples ile aynı rng akışı) istem, cevap ve seçenekler."""
    rng = np.random.default_rng(2450 + seed)
    out = []
    for p in people:
        for t in range(len(d24.COLOR_T) + 1):
            prompt, answer = d24.implicit_item(rng, p["name"], p["city"], pool, t)
            if t < len(d24.COLOR_T):
                options = [s.split(" is colored in ")[1] for s in prompt.split(". ")[:4]]
                options = [" " + o.rstrip(".") for o in options]
            else:
                options = [f" {k}" for k in "ABCD"]
            if with_fact:
                prompt = f"{p['name']} lives in {p['city']}. {prompt}"
            out.append((prompt, answer, options, t))
    return out


@torch.no_grad()
def score(model, tok, rows, pad):
    data = [d24.encode(tok, prompt, answer) for prompt, answer, _, _ in rows]
    first = {o: tok(o).input_ids[0] for _, _, opts, _ in rows for o in opts}
    hits, listed = [], []
    for i in range(0, len(data), 32):
        part = list(range(i, min(i + 32, len(data))))
        ids, att, _ = d23.collate(data, part, pad)
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        starts = torch.tensor([data[j][1] - 1 for j in part], device=d23.DEVICE)
        pred = model.lm_head(h[torch.arange(len(part), device=d23.DEVICE), starts]).argmax(-1).tolist()
        for pr, j in zip(pred, part):
            hits.append(pr == data[j][0][data[j][1]])
            listed.append(pr in {first[o] for o in rows[j][2]})
    kinds = np.array([t for *_, t in rows])
    hits, listed = np.array(hits), np.array(listed)
    return {"acc": float(hits.mean()), "listed": float(listed.mean()),
            "acc_color": float(hits[kinds < len(d24.COLOR_T)].mean()), "acc_mc": float(hits[kinds == len(d24.COLOR_T)].mean())}


def main():
    t0 = time.time()
    lines = []

    def stamp(msg):
        line = f"[{time.time() - t0:5.0f} sn] {msg}"
        print(line, flush=True)
        lines.append(line)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    pool = d24.city_pool(saved)
    tok, model = d22.load()
    pad = tok.pad_token_id
    sample = items([dict(p) for p in saved["people"]["0"]][:1], pool, 0, True)[0]
    stamp(f"örnek istem: {sample[0]!r} -> {sample[1]!r}")
    out = {}
    for seed in d23.SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]][:d24.N_PEOPLE]
        out[seed] = {}
        for name, flag in (("olgusuz", False), ("olgu önde", True)):
            r = score(model, tok, items(people, pool, seed, flag), pad)
            out[seed][name] = r
            stamp(f"Tohum {seed}, {name}: renk görevi %{100 * r['acc']:.0f} (renk kalıpları %{100 * r['acc_color']:.0f}, "
                  f"çoktan seçmeli %{100 * r['acc_mc']:.0f}); cevap listedeki seçeneklerden biri %{100 * r['listed']:.0f}")
        d10.free_memory()
    mean = {name: {k: float(np.mean([out[s][name][k] for s in out])) for k in out[d23.SEEDS[0]][name]}
            for name in out[d23.SEEDS[0]]}
    for name, r in mean.items():
        stamp(f"Ortalama, {name}: renk görevi %{100 * r['acc']:.0f} (renk kalıpları %{100 * r['acc_color']:.0f}, çoktan "
              f"seçmeli %{100 * r['acc_mc']:.0f}); listede %{100 * r['listed']:.0f}")
    ok = mean["olgu önde"]["acc"] >= 0.90
    stamp(f"[{'TUTTU' if ok else 'TUTMADI'}] beklenti: olgu önde koşulunda renk görevi %{100 * mean['olgu önde']['acc']:.0f} "
          f"(eşik %90)")
    RESULTS.write_text(json.dumps({"seeds": d23.SEEDS, "people": d24.N_PEOPLE, "per_seed": {str(s): v for s, v in out.items()},
                                   "mean": mean, "expectation_held": bool(ok)}, ensure_ascii=False, indent=1))
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
