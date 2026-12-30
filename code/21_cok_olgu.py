# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 21: Çok olgu. Deney 16-17'deki kapasite sınırı (birleştirme 50 olguda +5'e iniyor) kapının yokluğundan mı?

Deney 17: kişiler ülkeye göre N'lik gruplara bölünüp grubun olguları birlikte okununca içinden bölge (zorunlu seçim,
ülke içi şansın üstü) +47, +16, +11, +6, +5 (N = 1, 5, 10, 25, 50); soru-cevapta şehir %100, %92, %84, %76, %61.
Deney 18-20: 5 olguda kayıp, köprünün çeldiricilerle karışmasından; çeldiricileri 12-23. katmanlarda gizleyen kapı
(kâhin) +40 veriyor; modelin kendi 16. katman dikkatiyle seçip soruyu yeniden okumak da (%98 doğru seçim) aynısını
veriyor; kapıyı yalnız karar katmanından itibaren kurmak (tek geçiş) +33'te kalıyor.

Soru: çok olguda da birleştirme kapıyla geri geliyor mu? Geliyorsa Deney 16-17'deki sınır bellekte değil, okumada:
kalan sınır yalnızca doğru olguyu seçmek. Modelin 16. katmandaki seçimi 10-50 olguda ne kadar isabetli kalıyor?

İlk yazılan kurulum (eğitim yok): Deney 17'nin grupları birebir; her grubun N olgusu "Notes:" başlığıyla birlikte
kodlanıyor; grubun her üyesi bir kez hedef. N = 1, 5, 10, 25, 50. Seçim Deney 20'deki gibi: sorunun son token'ının 16.
katmandaki dikkati, başlar ve her olgunun token'ları üstünden toplanıp en çok dikkat alan olgu; her soru kendi seçimini
yapıyor.
  birlikte           : müdahale yok
  tek geçiş          : seçilmeyen olgular 16-23. katmanlarda gizli
  yeniden okuma      : seçilmeyen olgular 12-23. katmanlarda gizli
  kâhin              : hedef dışındaki olgular 12-23. katmanlarda gizli
  kâhin, her katmanda: hedef dışındaki olgular 0-23. katmanlarda gizli (hedef olgu yine çok olgu arasında kodlanmış,
                       yerinde; çok olgunun erken katmanlarda okunmasının ve kodlamanın etkisini ayırmak için)
Ölçülen: içinden bölge zorunlu seçimi (ülke içi şans 150 kişi üzerinden, iki kalıp), soru-cevapta şehir (aynı müdahale,
şehir sorusu kendi seçimiyle), seçimin doğruluğu (12-23. katmanların her biriyle; kapıda kullanılan 16), hedefin
sırasına göre döküm.

Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Sağlama: birlikte, N = 5, 10, 25, 50'de Deney 17'nin birlikte metin değerlerini (seçim fazlası ve soru-cevap)
     2 puan içinde veriyor.
  1. Kapıyla kapasite sınırı kalkıyor: kâhinin seçim fazlası N = 10, 25 ve 50'nin her birinde tek olgununkinin (N = 1)
     en az %75'i; N = 50'de kâhinle soru-cevap en az %90.
  2. Modelin kendi seçimi çok olguda da yetiyor: yeniden okumanın seçim fazlası N = 10, 25 ve 50'nin her birinde
     birlikteninkinin en az 15 puan üstünde.
  3. İç karar sesli hatırlamadan kötü değil: 16. katman seçiminin doğruluğu (iki bölge kalıbının ortalaması) N = 50'de,
     birlikte okumada soru-cevabın en fazla 5 puan altında.
Yorum: 1 tutarsa Deney 16-17'deki birleştirme sınırı bellekte değil okumada: doğru kapıyla çok olguda da birleştirme tek
olguya yakın. 2 de tutarsa modelin kendi kararı bunun büyük kısmını geri getiriyor; kalan kayıp seçimin isabetinden.
1 tutmazsa çok olgu, kapıdan bağımsız bir zarar da veriyor (kodlama ya da konum); "her katmanda kâhin" bunu ayırıyor.
3, seçimin sesli hatırlama kadar ölçeklenip ölçeklenmediğini söylüyor. Tek geçiş ile yeniden okuma arasındaki farkın N ile
nasıl değiştiği raporlanıyor (ölçüt yok).

Deneme koşusundan sonra (tohum 0, Deney 17'nin grupları, her N için ilk 50 hedef; günlük 21_kayit_deneme_ilk.txt),
tam koşudan önce değiştirildi:
  - Bulgu: Deney 17'nin gruplarında hedefin şehri çoğu zaman gruptaki daha önceki bir olguda da geçiyor (gruplar ülkeye
    göre kurulu, aynı şehirden birçok kişi var; denemede N = 5, 10, 25, 50'de hedeflerin %34, %54, %64, %74'ü). Bu
    hedeflerde kâhin kapısı soru-cevabı çökertti (N = 5'te %24, N = 10'da %22; birlikte okumada %94 ve %81, cevap çoğu
    zaman istemdeki örneğin şehri "Rome"). Şehri bağlamda ilk kez kendi olgusunda geçen hedeflerde kâhinle soru-cevap her
    N'de %100. Yani birlikte kodlanan bağlamda tekrar eden bir şehrin sonraki anılışı öncekine dayanıyor; önceki olguyu
    gizleyen kapı sonrakini de bozuyor. Deney 17'nin bağlamlarında "kâhin" bu yüzden kâhin değil.
  - Ana test bu yüzden hedefin şehrinin bağlamda tek olduğu bağlamlarda: Deney 18'in bağlamları 10, 25 ve 50 olguya
    uzatılıyor. İlk 4 çeldirici Deney 18'inkiler (N = 1 ve 5 bağlamları Deney 18-20'yle birebir aynı); ek çeldiriciler
    ayrı bir üreteçle (2100 + tohum), aynı kuralla: hedefle aynı ülkede, başka bölgede bir şehir (şehirler kendi
    aralarında tekrar ediyor), hedefle adı ya da soyadı ortak olmayan isimler. 40 ad x 40 soyad 49 çeldiriciye yetmediği
    için ek çeldiriciler birbirleriyle (ilk dördüyle de) ad ya da soyad paylaşabiliyor; hedefinkiyle hiçbiri. Hedefin
    sırası her N için rastgele. Ülke içi şans 150 kişi üzerinden, Deney 18-20'deki gibi.
  - Ölçüt 0 yeniden yazıldı: N = 1'de birlikte, N = 5'te birlikte ve kâhin Deney 20'nin değerlerini 1 puan içinde
    veriyor. Ölçüt 1-3 aynı.
  - Ek "tekrar testi", denemede görülen etkiyi en küçük düzende sınamak için: her kişi için iki olgulu üç bağlam (öteki
    kişi Deney 18'deki ilk çeldiricinin ismiyle): önce aynı şehirde yaşayan öteki kişi, sonra hedef; önce başka bir
    bölgede yaşayan öteki kişi, sonra hedef; önce hedef, sonra aynı şehirde yaşayan öteki kişi. Koşullar: birlikte, öteki
    olgu 12-23. katmanlarda gizli, öteki olgu her katmanda gizli. Ölçüt 4 (denemeden sonra yazıldı, ayrıca işaretleniyor):
    öteki olgu 12-23. katmanlarda gizliyken soru-cevap, "önce aynı şehir" düzeninde öbür iki düzenin her birinden en az
    30 puan düşük.
  - Yeni tasarımla ikinci deneme (24 kişi, tohum 0; günlük 21_kayit_deneme.txt): hiçbir şey değişmedi. Ölçüt 1 sınırda
    tutmadı (kâhin N = 25'te +36, eşik +37), öbürleri tuttu.

Çalıştırma: uv run --python 3.13 code/21_cok_olgu.py [--deneme] [--grafik | --yeniden]
  --yeniden: kaydedilmiş kişi kayıtlarından özet, ölçüt ve grafik
"""
import importlib
import json
import pickle
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d20 = importlib.import_module("20_yeniden_okuma")  # Deney 19'un dikkat müdahalesi onun üstünden geliyor
d19, d18 = d20.d19, d20.d18
d8, d10, d11, d15, d16 = d18.d8, d18.d10, d18.d11, d18.d15, d18.d16

SEEDS = [0] if d8.TRIAL else [0, 1, 2]
SIZES = [1, 5, 10, 25, 50]
MAX_N = max(SIZES)
TRIAL_PEOPLE = 24
EXTRA_RNG = 2100
LATE, SELECT_LAYER, FROM_DECISION = d20.LATE, d20.SELECT_LAYER, d20.FROM_DECISION
ALL_LAYERS = list(range(24))
QA, REGION_KEYS, PROMPTS = d19.QA, d19.REGION_KEYS, d19.PROMPTS
JOINT, ORACLE, REREAD, ONE_PASS = d19.JOINT, d19.ORACLE, d20.REREAD, d20.ONE_PASS
ORACLE_ALL = "kâhin, her katmanda"
VARIANTS = [JOINT, ONE_PASS, REREAD, ORACLE, ORACLE_ALL]
SAME_FIRST, OTHER_FIRST, SAME_AFTER = "önce aynı şehir", "önce başka şehir", "sonra aynı şehir"
LAYOUTS = [SAME_FIRST, OTHER_FIRST, SAME_AFTER]
GATE, GATE_ALL = "öteki 12-23'te gizli", "öteki her katmanda gizli"
REPEAT_VARIANTS = [JOINT, GATE, GATE_ALL]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"21_sonuclar{SUFFIX}.json", d8.OUT / f"21_cok_olgu{SUFFIX}.png"


# --- Bağlamlar -----------------------------------------------------------------------------

def extend_items(people, items, seed):
    """Deney 18'in bağlamları 10, 25, 50 olguya: ilk 4 çeldirici aynı, ekler ayrı üreteçle, iç içe."""
    rng = np.random.default_rng(EXTRA_RNG + seed)
    taken = {p["name"] for p in people}
    free = [f"{a} {b}" for a in d8.FIRST for b in d8.LAST if f"{a} {b}" not in taken]
    k = MAX_N - 5
    out = []
    for p, it in zip(people, items):
        first, last = p["name"].split()
        names, cities = list(it[5]["names"]), list(it[5]["cities"])
        used = set(names)
        extra = [free[i] for i in rng.permutation(len(free))]
        names += [nm for nm in extra if nm not in used and nm.split()[0] != first and nm.split()[1] != last][:k]
        options = [c for c in d18.LISTED[p["country"]] if d11.REGIONS[c] != p["region"]]
        more = []
        while len(more) < k:
            more += [options[i] for i in rng.permutation(len(options))]
        cities += more[:k]
        others = [d16.FACT.format(name=a, city=c) for a, c in zip(names, cities)]
        contexts = {1: it[1], 5: it[5]}
        for n in SIZES:
            if n > 5:
                slot = int(rng.integers(n))
                contexts[n] = {"slot": slot, "names": names[:n - 1], "cities": cities[:n - 1],
                               "facts": others[:slot] + [d18.fact(p)] + others[slot:n - 1]}
        out.append(contexts)
    return out


def repeat_layouts(p, it):
    """Tekrar testi: iki olgu; öteki kişi Deney 18'deki ilk çeldiricinin ismiyle. -> düzen: (olgular, hedefin sırası)"""
    other = it[5]["names"][0]
    same = d16.FACT.format(name=other, city=p["city"])
    diff = d16.FACT.format(name=other, city=it[5]["cities"][0])
    target = d18.fact(p)
    return {SAME_FIRST: ([same, target], 1), OTHER_FIRST: ([diff, target], 1), SAME_AFTER: ([target, same], 0)}


# --- Ölçüm ---------------------------------------------------------------------------------

def measure(model, tok, memory, p, variants):
    """Koşul -> zorunlu seçim (iki kalıp; adaylar ülkenin bölgeleri, sonda şehir) ve soru-cevap."""
    prompts = d15.prompts_for([p])
    cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
    rows, answers, specs = [], [], []
    for v in variants:
        for key in REGION_KEYS:
            for a in cands + [p["city"]]:
                rows.append(prompts[key][0])
                answers.append(a)
                specs.append(variants[v][key])
    lp = d19.logprobs_on(model, tok, memory, rows, answers, specs).reshape(len(variants), len(REGION_KEYS), -1)
    names = list(variants)
    outs = d19.complete_on(model, tok, memory, [prompts[QA][0]] * len(names), 6, [variants[v][QA] for v in names])
    return {v: {"fc": {key: lp[i, j].tolist() for j, key in enumerate(REGION_KEYS)}, "answer": d8.cut(outs[i])}
            for i, v in enumerate(names)}


def run_target(model, tok, p, contexts, layouts):
    enc = {n: d18.spans(tok, contexts[n]["facts"]) for n in SIZES}
    enc.update({lay: d18.spans(tok, layouts[lay][0]) for lay in LAYOUTS})
    keys = list(enc)
    kvs = dict(zip(keys, d16.encode(model, tok, [enc[k][0] for k in keys])))
    prompts = d15.prompts_for([p])
    at = LATE.index(SELECT_LAYER)
    out = {}
    for n in SIZES:
        ids, sp = enc[n]
        slot = contexts[n]["slot"]
        memory = (kvs[n], len(ids))

        def keep_only(j, layers):
            return {"hide": (layers, [x for i, (a, e) in enumerate(sp) if i != j for x in range(a, e)])}

        variants = {JOINT: {k: None for k in PROMPTS}}
        sel = None
        if n > 1:
            # İlk okuma: her sorunun son token'ının 12-23. katmanlardaki dikkati (başlar üstünden toplam)
            _, att = d19.states_on(model, tok, memory, [prompts[k][0] for k in PROMPTS], [None] * len(PROMPTS),
                                   capture=LATE)
            mass = {k: np.stack([att[j][:, a:e].sum(-1) for a, e in sp], -1) for j, k in enumerate(PROMPTS)}  # katman x olgu
            pick = {k: int(np.argmax(mass[k][at])) for k in PROMPTS}
            sel = {"katman": {k: mass[k].argmax(-1).tolist() for k in PROMPTS},
                   "pay16": {k: float(mass[k][at][pick[k]] / mass[k][at].sum()) for k in PROMPTS},
                   "seçilen": pick}
            variants[ONE_PASS] = {k: keep_only(pick[k], FROM_DECISION) for k in PROMPTS}
            variants[REREAD] = {k: keep_only(pick[k], LATE) for k in PROMPTS}
            variants[ORACLE] = {k: keep_only(slot, LATE) for k in PROMPTS}
            variants[ORACLE_ALL] = {k: keep_only(slot, ALL_LAYERS) for k in PROMPTS}
        out[n] = measure(model, tok, memory, p, variants)
        out[n]["_seçim"], out[n]["_hedef"] = sel, slot
    out["tekrar"] = {}
    for lay in LAYOUTS:
        ids, sp = enc[lay]
        t = layouts[lay][1]
        a, e = sp[1 - t]
        hide = lambda layers: {k: {"hide": (layers, list(range(a, e)))} for k in PROMPTS}
        out["tekrar"][lay] = measure(model, tok, (kvs[lay], len(ids)), p,
                                     {JOINT: {k: None for k in PROMPTS}, GATE: hide(LATE), GATE_ALL: hide(ALL_LAYERS)})
    return out


# --- Özet --------------------------------------------------------------------------

def thirds(slot, n):
    return min(3 * slot // n, 2)


def score(people, recs, v):
    """Zorunlu seçim fazlası (ülke içi şans bu kişiler üstünden), kişi başına isabet ve soru-cevap."""
    picks = {key: [] for key in REGION_KEYS}
    for p, rec in zip(people, recs):
        cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
        for key in REGION_KEYS:
            picks[key].append(cands[int(np.argmax(rec[v]["fc"][key][:-1]))])
    hit = np.mean([[pk == p["region"] for pk, p in zip(picks[key], people)] for key in REGION_KEYS], 0)
    within = float(np.mean([d11.within_country_chance(picks[key], people) for key in REGION_KEYS]))
    said = np.array([bool(d15.said_city(rec[v]["answer"], p["city"])) for p, rec in zip(people, recs)], float)
    return float(hit.mean() - within), within, hit, said


def summarize_seed(people, records):
    res = {"fc": {}, "recall": {}, "selection": {}, "slot": {}, "repeat": {}}
    for n in SIZES:
        recs = [r[n] for r in records]
        third = [thirds(rec["_hedef"], n) for rec in recs]
        for v in [x for x in recs[0] if not x.startswith("_")]:
            ex, within, hit, said = score(people, recs, v)
            res["fc"][f"{n}|{v}"] = {"excess": ex, "within": within}
            res["recall"][f"{n}|{v}"] = float(said.mean())
            if n > 1:
                res["slot"][f"{n}|{v}"] = {"fc": [float(hit[np.array(third) == t].mean()) for t in range(3)],
                                           "recall": [float(said[np.array(third) == t].mean()) for t in range(3)]}
        if n == 1:
            continue
        at = LATE.index(SELECT_LAYER)
        sel = {}
        for k in PROMPTS:
            hits = np.array([[pk == rec["_hedef"] for pk in rec["_seçim"]["katman"][k]] for rec in recs], float)
            sel[k] = {"by_layer": hits.mean(0).tolist(), "at16": float(hits[:, at].mean()),
                      "share16": float(np.mean([rec["_seçim"]["pay16"][k] for rec in recs])),
                      "by_third": [float(hits[np.array(third) == t, at].mean()) for t in range(3)]}
        res["selection"][str(n)] = sel
    for lay in LAYOUTS:
        recs = [r["tekrar"][lay] for r in records]
        for v in REPEAT_VARIANTS:
            ex, _, _, said = score(people, recs, v)
            res["repeat"][f"{lay}|{v}"] = {"excess": ex, "recall": float(said.mean())}
    return res


def mean_fc(rs, n, v):
    return float(np.mean([r["fc"][f"{n}|{v}"]["excess"] for r in rs]))


def mean_recall(rs, n, v):
    return float(np.mean([r["recall"][f"{n}|{v}"] for r in rs]))


def sel_region(rs, n, field="at16"):
    return np.mean([np.mean([r["selection"][str(n)][k][field] for k in REGION_KEYS], 0) for r in rs], 0)


def rep(rs, lay, v, field):
    return float(np.mean([r["repeat"][f"{lay}|{v}"][field] for r in rs]))


def summarize(results):
    rs = list(results.values())
    print(f"\n  İçinden bölge, zorunlu seçim (ülke içi şansın üstü) | soru-cevapta şehir")
    print("  " + f"{'':20s}" + "".join(f"{f'N = {n}':>16s}" for n in SIZES))
    for v in VARIANTS:
        cells = [f"{100 * mean_fc(rs, n, v):+5.0f} | %{100 * mean_recall(rs, n, v):3.0f}" if f"{n}|{v}" in rs[0]["fc"] else ""
                 for n in SIZES]
        print(f"  {v:20s}" + "".join(f"{c:>16s}" for c in cells))
    print("\n  N = 50, tohumlar: " + "; ".join(f"{v} " + "/".join(f"{100 * r['fc'][f'50|{v}']['excess']:+.0f}" for r in rs)
                                           for v in VARIANTS))
    print(f"\n  {SELECT_LAYER}. katmanla seçimin doğruluğu, şehir sorusu | bölge 1 | bölge 2 (seçilen olgunun payı):")
    for n in SIZES[1:]:
        s = {k: np.mean([r["selection"][str(n)][k]["at16"] for r in rs]) for k in PROMPTS}
        sh = {k: np.mean([r["selection"][str(n)][k]["share16"] for r in rs]) for k in PROMPTS}
        print(f"    N = {n:2d}: " + " | ".join(f"%{100 * s[k]:.0f} ({sh[k]:.2f})" for k in PROMPTS) + f"   (şans %{100 / n:.0f})")
    for n in (10, 50):
        reg = sel_region(rs, n, "by_layer")
        qa = np.mean([r["selection"][str(n)][QA]["by_layer"] for r in rs], 0)
        print(f"  Katman katman seçim, N = {n} (bölge | şehir): "
              + "  ".join(f"L{L}: %{100 * a:.0f}|%{100 * b:.0f}" for L, a, b in zip(LATE, reg, qa)))
    print("\n  N = 50, hedefin sırasına göre (ilk / orta / son üçte bir): bölge isabeti | soru-cevap")
    for v in VARIANTS:
        fc = np.mean([r["slot"][f"50|{v}"]["fc"] for r in rs], 0)
        rec = np.mean([r["slot"][f"50|{v}"]["recall"] for r in rs], 0)
        print(f"    {v:20s} " + "/".join(f"%{100 * x:.0f}" for x in fc) + " | " + "/".join(f"%{100 * x:.0f}" for x in rec))
    print(f"    {'16. katman seçimi':20s} " + "/".join(f"%{100 * x:.0f}" for x in sel_region(rs, 50, "by_third")))
    print("\n  Tekrar testi (iki olgu): soru-cevap | seçim fazlası")
    for lay in LAYOUTS:
        print(f"    {lay:18s} " + "   ".join(f"{v}: %{100 * rep(rs, lay, v, 'recall'):3.0f} | {100 * rep(rs, lay, v, 'excess'):+3.0f}"
                                            for v in REPEAT_VARIANTS))


def criteria(results):
    rs = list(results.values())
    lines = []
    old = json.loads((d8.OUT / f"20_sonuclar{SUFFIX}.json").read_text())["results"]
    seeds = [str(s) for s in results]
    ref = {(n, v): float(np.mean([old[s]["fc"][f"{n}|{v}"]["excess"] for s in seeds]))
           for n, v in ((1, JOINT), (5, JOINT), (5, ORACLE))}
    gaps = {key: mean_fc(rs, *key) - x for key, x in ref.items()}
    lines.append((all(abs(g) <= 0.01 for g in gaps.values()),
                  "0. yeniden üretim (denemeden sonra yazıldı), Deney 20'ye fark: "
                  + ", ".join(f"N = {n} {v} {100 * g:+.1f}" for (n, v), g in gaps.items()) + " (eşik 1)"))
    one = mean_fc(rs, 1, JOINT)
    o = {n: mean_fc(rs, n, ORACLE) for n in (10, 25, 50)}
    rec50 = mean_recall(rs, 50, ORACLE)
    lines.append((all(x >= 0.75 * one for x in o.values()) and rec50 >= 0.9,
                  "1. kâhin: " + ", ".join(f"N = {n} {100 * x:+.0f}" for n, x in o.items())
                  + f" (eşik {75 * one:+.0f}); N = 50 soru-cevap %{100 * rec50:.0f} (eşik %90)"))
    g = {n: mean_fc(rs, n, REREAD) - mean_fc(rs, n, JOINT) for n in (10, 25, 50)}
    lines.append((all(x >= 0.15 for x in g.values()),
                  "2. yeniden okuma - birlikte: " + ", ".join(f"N = {n} {100 * x:+.0f}" for n, x in g.items()) + " (eşik +15)"))
    acc, rec = float(sel_region(rs, 50)), mean_recall(rs, 50, JOINT)
    lines.append((acc >= rec - 0.05, f"3. N = 50: 16. katman seçimi %{100 * acc:.0f}, birlikte soru-cevap %{100 * rec:.0f} "
                                     f"(seçim en fazla 5 puan altında olabilir)"))
    same = rep(rs, SAME_FIRST, GATE, "recall")
    others = {lay: rep(rs, lay, GATE, "recall") for lay in (OTHER_FIRST, SAME_AFTER)}
    lines.append((all(x - same >= 0.30 for x in others.values()),
                  f"4. tekrar testi (denemeden sonra yazıldı): öteki 12-23'te gizliyken soru-cevap: {SAME_FIRST} %{100 * same:.0f}, "
                  + ", ".join(f"{lay} %{100 * x:.0f}" for lay, x in others.items()) + " (fark en az 30 puan)"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


# --- Grafik ---------------------------------------------------------------------------

COLORS = {JOINT: "#2a78d6", ONE_PASS: "#eb6834", REREAD: "#1baf7a", ORACLE: "#8c8c8c", ORACLE_ALL: "#5a3fc0"}
NAMES = {JOINT: "birlikte (müdahale yok)", ONE_PASS: "tek geçiş: kendi seçimi, 16-23. katmanda kapı",
         REREAD: "yeniden okuma: kendi seçimi, 12-23. katmanda kapı", ORACLE: "kâhin: 12-23. katmanda kapı",
         ORACLE_ALL: "kâhin, her katmanda (0-23)"}


def plot(saved, path):
    rs = list(saved["results"].values())
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    def below(ax):
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    def by_n(ax, fn, ylabel, title):
        for v in [ORACLE, ORACLE_ALL, JOINT, ONE_PASS, REREAD]:
            xs = [n for n in SIZES if f"{n}|{v}" in rs[0]["fc"]]
            ys = [100 * fn(rs, n, v) for n in xs]
            if v == ORACLE:
                ax.plot(xs, ys, "-", color=COLORS[v], lw=7, alpha=0.3, solid_capstyle="round")
                ax.plot(xs, ys, "s", color=COLORS[v], ms=11, mfc="none", mew=1.5, label=NAMES[v])
            else:
                ax.plot(xs, ys, "^--" if v == ORACLE_ALL else "o-", color=COLORS[v], lw=2, ms=6, label=NAMES[v])
        ax.set_xscale("log")
        ax.set_xticks(SIZES, [str(n) for n in SIZES])
        ax.minorticks_off()
        ax.set_xlabel("bağlamdaki olgu sayısı N (log ölçek)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, loc="left")
        below(ax)

    by_n(axes[0, 0], mean_fc, "içinden bölge: ülke içi şansın üstü (puan)", "A. Birleştirme")
    axes[0, 0].axhline(0, color="#bbbbbb", lw=0.8)
    by_n(axes[0, 1], mean_recall, "soru-cevapta şehir (%)", "B. Hatırlama")
    axes[0, 1].set_ylim(0, 103)

    ax = axes[1, 0]
    ns = SIZES[1:]
    ax.plot(ns, [100 * sel_region(rs, n) for n in ns], "o-", color="#1baf7a", lw=2,
            label="16. katmanın seçimi, bölge sorusu (iki kalıp)")
    ax.plot(ns, [100 * np.mean([r["selection"][str(n)][QA]["at16"] for r in rs]) for n in ns], "o-", color="#7a5cd6",
            lw=2, label="16. katmanın seçimi, şehir sorusu")
    best = [100 * max(np.delete(sel_region(rs, n, "by_layer"), LATE.index(SELECT_LAYER))) for n in ns]
    ax.plot(ns, best, "o:", color="#1baf7a", lw=1.2, ms=4, label="bölge sorusu, en iyi öteki katman (12-23)")
    ax.plot(ns, [100 * mean_recall(rs, n, JOINT) for n in ns], "s--", color=COLORS[JOINT], lw=1.5,
            label="sesli hatırlama: birlikte okumada soru-cevap")
    ax.plot(ns, [100 / n for n in ns], ":", color="#8c8c8c", label="şans (1/N)")
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_ylim(0, 103)
    ax.set_xlabel("bağlamdaki olgu sayısı N (log ölçek)")
    ax.set_ylabel("%")
    ax.set_title("C. Model doğru olguyu seçebiliyor mu?", fontsize=11, loc="left")
    below(ax)

    ax = axes[1, 1]
    xs = np.arange(len(LAYOUTS))
    w = 0.26
    shades = {JOINT: "#2a78d6", GATE: "#8c8c8c", GATE_ALL: "#5a3fc0"}
    for j, v in enumerate(REPEAT_VARIANTS):
        ys = [100 * rep(rs, lay, v, "recall") for lay in LAYOUTS]
        ax.bar(xs + (j - 1) * w, ys, w * 0.92, color=shades[v], label={JOINT: "birlikte", GATE: "öteki olgu 12-23. katmanda gizli",
                                                                      GATE_ALL: "öteki olgu her katmanda gizli"}[v])
        for x, y in zip(xs + (j - 1) * w, ys):
            ax.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs, ["öteki aynı şehirde,\nönce o, sonra hedef", "öteki başka bölgede,\nönce o, sonra hedef",
                       "öteki aynı şehirde,\nönce hedef, sonra o"], fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("soru-cevapta hedefin şehri (%)")
    ax.set_title("D. Tekrar testi: iki olgu, hedefin şehri öncekinde de geçiyorsa", fontsize=11, loc="left")
    below(ax)
    fig.suptitle(f"Deney 21: çok olgu (Qwen2.5-0.5B, {len(rs)} tohum, Deney 18'in bağlamları 50 olguya uzatılmış)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Ana akış --------------------------------------------------------------------------

def finish(results):
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": list(results), "sizes": SIZES, "criteria": crit,
                                   "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))
    plot(json.loads(RESULTS.read_text()), FIGURE)


def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        return
    if "--yeniden" in sys.argv:
        results = {}
        for seed in SEEDS:
            with open(d8.OUT / f"21_kayitlar{SUFFIX}_t{seed}.pkl", "rb") as fh:
                saved = pickle.load(fh)
            results[seed] = summarize_seed(saved["people"], saved["records"])
        finish(results)
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:5.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    assert model.config._attn_implementation == "sdpa"
    for prm in model.parameters():
        prm.requires_grad_(False)
    results = {}
    for seed in SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        items, _, _ = d18.build_items(tok, people, np.random.default_rng(1800 + seed))  # Deney 18'in bağlamları
        contexts = extend_items(people, items, seed)
        stamp(f"Tohum {seed}: {len(people)} kişi; ilk bağlam (N = 10): {contexts[0][10]['facts']}")
        records = []
        for i, (p, it, ctx) in enumerate(zip(people, items, contexts)):
            records.append(run_target(model, tok, p, ctx, repeat_layouts(p, it)))
            if i % 25 == 0 or i == len(people) - 1:
                stamp(f"Tohum {seed}: {i + 1}/{len(people)} kişi")
                d10.free_memory()
        with open(d8.OUT / f"21_kayitlar{SUFFIX}_t{seed}.pkl", "wb") as fh:
            pickle.dump({"people": people, "contexts": contexts, "records": records}, fh)
        res = summarize_seed(people, records)
        results[seed] = res
        stamp(f"Tohum {seed}: N = 50 " + "; ".join(f"{v} {100 * res['fc'][f'50|{v}']['excess']:+.0f}" for v in VARIANTS)
              + "; 16. katmanla seçim " + ", ".join(f"{k} %{100 * res['selection']['50'][k]['at16']:.0f}" for k in PROMPTS))
        d10.free_memory()
    finish(results)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
