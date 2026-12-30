# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 16 teşhisi: bağlama sırası. Ayrı kodlanmış olgular neden okunamıyor?

Deneme koşusu ve iki olguluk ön test (12 kişi): kişinin olgusu ilk sıradaysa ayrı bloklar birlikte metinle
aynı cevabı veriyor (12/12 doğru); ikinci sıradaysa birlikte metin 12/12 doğru, ayrı bloklar 2/12 ve
cevap çoğunlukla öteki kişinin şehri. Okuma adayı: model bağlamdaki olguları içerik eşleşmesiyle değil,
olgular birlikte okunurken kazandıkları sıraya bağlı bir işaretle ayırt ediyor (Feng ve Steinhardt 2023'ün
"binding ID" bulgusuna benziyor). Ayrı kodlanan her olgu "ilk olgu" işaretini taşıyor; soru eşleşmeyi
çözemeyince ilk bloğu seçiyor.

Test: her kişi X için öteki kişi Y (başka ülkede bir şehir) ve yer tutucu kişi W (X ve Y'den farklı şehir;
olgu cümlesi Y'ninkiyle aynı token uzunluğunda). Soru "Q: Where does X live? A:"; bellek koşulları:
  birlikte, X önde / X arkada        : "[X olgusu][Y olgusu]" ya da "[Y][X]" birlikte kodlanmış
  ayrı, X önde / X arkada            : aynı iki olgu, her biri tek başına kodlanmış, konumlar art arda
  ayrı, X arkada, ikinci olarak kodlanmış : Y tek başına; X'in bloğu W'nin olgusundan sonra kodlanmış, W
                                       bellekten atılmış (X ikinci olgu olduğunu "biliyor" ama önündeki Y değil)
  ayrı, X arkada, aynı konumlarda    : paralel bloklar
Ölçülen: X'in şehri, Y'nin şehri, başka.

Koşudan önce yazılan beklentiler (üç tohumun ortalaması):
  1. "ayrı, X önde" doğruluğu "birlikte, X önde"nin en az %90'ı; "ayrı, X arkada" ise "birlikte, X
     arkada"nın yarısından az ve yanlışların çoğu Y'nin şehri -> ayrı kodlamada ilk blok kazanıyor.
  2. "ayrı, X arkada, ikinci olarak kodlanmış" doğruluğu "birlikte, X arkada"nın en az %80'i ise ayırt
     edici olan, olgunun hangi sırada kodlandığı (önündeki olgunun içeriği değil): sıraya bağlı bağlama.
     "ayrı, X arkada" düzeyinde kalırsa X'in kodlanırken asıl önündeki olguyu görmesi gerekiyor.

Çalıştırma: uv run --python 3.13 code/16_teshis.py [--deneme]
"""
import importlib
import json
import time

import numpy as np
import torch

d16 = importlib.import_module("16_dikkat_bellegi")
d8, d15 = d16.d8, d16.d15

TOGETHER_FIRST, TOGETHER_SECOND = "birlikte, X önde", "birlikte, X arkada"
APART_FIRST, APART_SECOND = "ayrı, X önde", "ayrı, X arkada"
APART_SECOND_AS_SECOND, APART_SECOND_PARALLEL = "ayrı, X arkada, ikinci olarak kodlanmış", "ayrı, X arkada, aynı konumlarda"
LABELS = [TOGETHER_FIRST, TOGETHER_SECOND, APART_FIRST, APART_SECOND, APART_SECOND_AS_SECOND, APART_SECOND_PARALLEL]
RESULTS = d8.OUT / f"16_teshis{d16.SUFFIX}.json"


def fact(p):
    return d16.FACT.format(name=p["name"], city=p["city"])


def placeholder_memory(model, tok, first, second, placeholder):
    """first tek başına; second, placeholder'dan sonra kodlanmış ve placeholder atılmış. placeholder ile first
    aynı token uzunluğunda olduğu için second'ın konumları belleğe konduğu yerle aynı."""
    head = tok(d16.HEADER).input_ids
    h = len(head)
    a = tok(d16.HEADER + first).input_ids
    w = tok(d16.HEADER + placeholder).input_ids
    b = tok(d16.HEADER + placeholder + second).input_ids
    assert len(a) == len(w) and b[:len(w)] == w and a[:h] == head
    kv_a, kv_b = d16.encode(model, tok, [a])[0], d16.encode(model, tok, [b])[0]
    memory = [tuple(torch.cat([kv_a[layer][j], kv_b[layer][j][:, :, len(w):]], dim=2) for j in (0, 1))
              for layer in range(len(kv_a))]
    return memory, len(b)


def partners(people, tok, rng):
    """Her kişi için Y (başka ülkede şehir) ve W (X ve Y'den farklı şehir, olgusu Y'ninkiyle aynı uzunlukta)."""
    lengths = [len(tok(fact(p)).input_ids) for p in people]
    out = []
    for i, x in enumerate(people):
        ys = [j for j in rng.permutation(len(people)) if people[j]["country"] != x["country"]]
        pair = None
        for j in ys:
            ws = [k for k in rng.permutation(len(people)) if k not in (i, j) and lengths[k] == lengths[j]
                  and people[k]["city"] not in (x["city"], people[j]["city"])]
            if ws:
                pair = (int(j), int(ws[0]))
                break
        out.append(pair)
    return out


def main():
    t0 = time.time()
    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    report = {}
    for seed in d16.SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]][:d16.TRIAL_PEOPLE if d8.TRIAL else None]
        pairs = partners(people, tok, np.random.default_rng(seed))
        qs = d15.prompts_for(people)["soru-cevap"]
        rows = {label: [] for label in LABELS}
        for x, q, pair in zip(people, qs, pairs):
            if pair is None:
                continue
            y, w = people[pair[0]], people[pair[1]]
            memories = {TOGETHER_FIRST: d16.joint_memory(model, tok, [fact(x), fact(y)]),
                        TOGETHER_SECOND: d16.joint_memory(model, tok, [fact(y), fact(x)]),
                        APART_FIRST: d16.block_memory(model, tok, [fact(x), fact(y)], parallel=False),
                        APART_SECOND: d16.block_memory(model, tok, [fact(y), fact(x)], parallel=False),
                        APART_SECOND_AS_SECOND: placeholder_memory(model, tok, fact(y), fact(x), fact(w)),
                        APART_SECOND_PARALLEL: d16.block_memory(model, tok, [fact(y), fact(x)], parallel=True)}
            for label, memory in memories.items():
                out = d8.cut(d16.complete_on(model, tok, memory, [q], 6)[0])
                rows[label].append("x" if d15.said_city(out, x["city"]) else "y" if d15.said_city(out, y["city"])
                                   else "başka")
        report[seed] = {label: {k: rows[label].count(k) / len(rows[label]) for k in ("x", "y", "başka")}
                        for label in LABELS}
        report[seed]["n"] = len(rows[TOGETHER_FIRST])
        print(f"[{time.time() - t0:.0f} sn] Tohum {seed}: {report[seed]['n']} kişi", flush=True)
        for label in LABELS:
            r = report[seed][label]
            print(f"  {label:42s} X'in şehri %{100 * r['x']:3.0f}   Y'nin şehri %{100 * r['y']:3.0f}   "
                  f"başka %{100 * r['başka']:3.0f}", flush=True)

    rs = list(report.values())

    def avg(label, k):
        return float(np.mean([r[label][k] for r in rs]))

    print("\nÖzet: tohumların ortalaması")
    for label in LABELS:
        print(f"  {label:42s} X'in şehri %{100 * avg(label, 'x'):3.0f}   Y'nin şehri %{100 * avg(label, 'y'):3.0f}   "
              f"başka %{100 * avg(label, 'başka'):3.0f}")
    first_ok = avg(APART_FIRST, "x") >= 0.9 * avg(TOGETHER_FIRST, "x")
    second_bad = (avg(APART_SECOND, "x") < 0.5 * avg(TOGETHER_SECOND, "x")
                  and avg(APART_SECOND, "y") > avg(APART_SECOND, "başka"))
    restored = avg(APART_SECOND_AS_SECOND, "x") >= 0.8 * avg(TOGETHER_SECOND, "x")
    print("\nKoşudan önce yazılan beklentiler:")
    print(f"  [{'TUTTU' if first_ok and second_bad else 'TUTMADI'}] 1. ayrı kodlamada ilk blok kazanıyor "
          f"(ayrı/birlikte, X önde: %{100 * avg(APART_FIRST, 'x'):.0f}/%{100 * avg(TOGETHER_FIRST, 'x'):.0f}; X arkada: "
          f"%{100 * avg(APART_SECOND, 'x'):.0f}/%{100 * avg(TOGETHER_SECOND, 'x'):.0f}, Y'nin şehri "
          f"%{100 * avg(APART_SECOND, 'y'):.0f})")
    print(f"  [{'TUTTU' if restored else 'TUTMADI'}] 2. ikinci olarak kodlanınca geri geliyor "
          f"(%{100 * avg(APART_SECOND_AS_SECOND, 'x'):.0f}; eşik %{80 * avg(TOGETHER_SECOND, 'x'):.0f})")
    RESULTS.write_text(json.dumps({"seeds": d16.SEEDS, "results": json.loads(json.dumps(report)),
                                   "criteria": {"first_block_wins": bool(first_ok and second_bad),
                                                "order_restores": bool(restored)}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
