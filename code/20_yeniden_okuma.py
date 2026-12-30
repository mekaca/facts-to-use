# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 20: Yeniden okuma. Modelin kendi erişim kararı (16. katmanın dikkati) kâhinsiz ve sözsüz bir kapı olarak
uygulanırsa birleştirme geri geliyor mu? Karar aynı geçişte uygulanabilir mi, yoksa soruyu ikinci kez okumak mı gerekiyor?

Deney 18-19: bağlamda 5 olgu varken içinden bölge +16 (tek olgu +47). Çeldiricileri yalnız 12-23. katmanlarda gizlemek
(kâhin) +40 veriyor. Kâhinsiz seçimlerden yalnız modelin sesli cevabıyla seçmek kâhine ulaştı (%98 doğru, +40); bölge
sorusunun 12-15. katmanlardaki dikkati %59 doğru seçti (+19). Deney 19'un teşhisi (tohum 0): son token'ın 16. katmandaki
dikkati, başlar üstünden toplanınca, N = 5'te hedef olguyu şehir sorusunda da bölge sorusunda (1. kalıp) da %99 seçiyor;
öteki katmanlar %44-90. Köprü de bölge sorusunun son token'ında ilk kez 16. katmanın çıktısında okunuyor (Deney 18'in
W'si). Deney 18'in katman eğrisi (N = 5, kâhin): çeldiricileri 12. katmandan itibaren gizlemek +40, 16'dan itibaren +32.

Soru: bu iç karar, dışarıdan bilgi ya da sesli cevap olmadan kapı olarak uygulanınca kâhin düzeyini veriyor mu? Ve kapı,
kararın verildiği geçişte mi kurulabilir, yoksa kararı daha önceki katmanlara taşımak için ikinci bir okuma mı gerekiyor?

Kurulum: Deney 18-19'un bağlamları birebir (N = 1, 2, 3, 5; üç tohum, 150 kişi), birlikte kodlanmış, soru saklanmış KV
temsillerinin üstünde. Seçim: sorunun son token'ının 16. katmandaki dikkati başlar ve her olgunun token'ları üstünden
toplanıyor, en çok dikkat alan olgu seçiliyor. Her soru kendi seçimini yapıyor (iki bölge kalıbı ve şehir sorusu ayrı
ayrı). Hedefin hangisi olduğu seçimde hiçbir yerde kullanılmıyor.
  birlikte      : müdahale yok (Deney 19'u yeniden üretmeli)
  tek geçiş     : seçilmeyen olgular 16-23. katmanlarda gizli. Seçim 16. katmanın kendi dikkatinden geliyor ve 0-15.
                  katmanlar değişmiyor; bu yüzden bu, kararın verildiği katmandan itibaren aynı ileri geçişte uygulanan
                  bir kapıyla birebir aynı hesap.
  yeniden okuma : aynı seçim, ama seçilmeyen olgular 12-23. katmanlarda gizli (kâhinin kapısı). Karar 16. katmanda
                  verildiği için bu, sorunun ikinci kez okunmasını gerektiriyor (ilk okumanın 16. katmana kadarı yeterli).
  kâhin         : hedef dışındaki olgular 12-23. katmanlarda gizli (Deney 19'daki gibi)
Ölçülen: içinden bölge zorunlu seçimi (ülke içi şansın üstü, iki kalıp), soru-cevapta şehir (şehir sorusu kendi
seçimiyle), seçimin doğruluğu (12-23. katmanların her biriyle ayrı ayrı; kapıda kullanılan 16), köprü okuması (W = 16-20,
kâhine göre karışım payları). Ek döküm: seçimin yanlış olduğu kişilerde yeniden okumanın cevabı seçilen olgunun bölgesi mi.

Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Sağlama: birlikte ve kâhin N = 5'te Deney 19'un değerlerini 1 puan içinde veriyor.
  1. Seçim: bölge sorusunun 16. katmandaki dikkati N = 5'te hedef olguyu en az %95 seçiyor (iki kalıbın ortalaması).
     Katman tohum 0'ın teşhisinden seçildiği için aynı eşik tohum 1-2'de ayrıca sınanıyor.
  2. Yeniden okuma kâhine ulaşıyor: N = 2, 3, 5'in her birinde seçim fazlası kâhinin en fazla 3 puan altında; tohum
     1-2'de de N = 5'te.
  3. Tek geçiş yetmiyor: N = 5'te tek geçişin seçim fazlası yeniden okumanınkinin en az 5 puan altında (Deney 18'in
     eğrisinden beklenen fark yaklaşık 8 puan).
  4. Köprü: yeniden okumada N = 5'te çeldiricilerin köprüdeki payı (W, iki bölge sorusu, kâhine göre) en fazla 0,05
     (Deney 19'da birlikte 0,26).
Yorum: 1 ve 2 tutarsa modelin kendi iç kararı yeterli: doğru olguyu seçen bilgi modelde var, eksik olan bu kararı okumaya
uygulayan yol. 3 de tutarsa karar zarardan sonra geliyor (karar 16. katmanda, zarar 12. katmanda başlıyor); tek bir ileri
geçişte kararı geri götürecek yol yok, ikinci okuma ya da yukarıdan aşağı bir geri besleme gerekiyor. 3 tutmazsa kararın
verildiği yerden itibaren kurulan bir kapı yetiyor.

Deneme koşusundan sonra (24 kişi, tek tohum), tam koşudan önce: ölçütler ve koşullar değişmedi (denemede beşi de tuttu:
16. katmanla seçim %98, yeniden okuma kâhinle aynı +31, tek geçiş +25). Yalnız grafik düzeltildi (çakışan çizgiler,
etiketler, katman ekseni).

Çalıştırma: uv run --python 3.13 code/20_yeniden_okuma.py [--deneme] [--grafik | --yeniden]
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

d19 = importlib.import_module("19_keskin_okuma")  # dikkat müdahalesi (gizleme, okuma) buradan geliyor
d18 = d19.d18
d8, d10, d11, d15, d16 = d18.d8, d18.d10, d18.d11, d18.d15, d18.d16

SEEDS = [0] if d8.TRIAL else [0, 1, 2]
FRESH = [1, 2]  # seçim katmanı tohum 0'ın teşhisinden seçildi; bu tohumların katman dökümüne bakılmadı
SIZES = d19.SIZES
TRIAL_PEOPLE = 24
LATE = d19.LATE  # 12-23: kâhinin ve yeniden okumanın kapısı
SELECT_LAYER = 16
FROM_DECISION = list(range(SELECT_LAYER, 24))  # tek geçiş: karar katmanı ve sonrası
W = d19.W
QA, REGION_KEYS, PROMPTS = d19.QA, d19.REGION_KEYS, d19.PROMPTS
JOINT, ORACLE = d19.JOINT, d19.ORACLE
REREAD, ONE_PASS = "yeniden okuma", "tek geçiş"
VARIANTS = [JOINT, ONE_PASS, REREAD, ORACLE]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"20_sonuclar{SUFFIX}.json", d8.OUT / f"20_yeniden_okuma{SUFFIX}.png"


# --- Bir kişi -----------------------------------------------------------------------

def fact_city(contexts, n, p):
    """Bağlamdaki sırayla her olgunun şehri."""
    slot, cities = contexts[n]["slot"], contexts[n]["cities"]
    return [cities[j] if j < slot else p["city"] if j == slot else cities[j - 1] for j in range(n)]


def run_target(model, tok, p, contexts, dirs):
    keys = list(SIZES)
    enc = {n: d18.spans(tok, contexts[n]["facts"]) for n in keys}
    kvs = dict(zip(keys, d16.encode(model, tok, [enc[n][0] for n in keys])))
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
                   "pay16": {k: (mass[k][at] / mass[k][at].sum()).tolist() for k in PROMPTS},
                   "kütle16": {k: float(mass[k][at].sum()) for k in PROMPTS},
                   "seçilen": pick}
            variants[ONE_PASS] = {k: keep_only(pick[k], FROM_DECISION) for k in PROMPTS}
            variants[REREAD] = {k: keep_only(pick[k], LATE) for k in PROMPTS}
            variants[ORACLE] = {k: keep_only(slot, LATE) for k in PROMPTS}
        out[n] = d19.measure(model, tok, memory, p, variants, dirs)
        out[n]["_seçim"] = sel
        out[n]["_hedef"] = slot
    return out


# --- Özet --------------------------------------------------------------------------

def summarize_seed(people, items, records):
    res = {"fc": {}, "recall": {}, "selection": {}, "readout": {}, "wrong": {}}
    for n in SIZES:
        variants = [v for v in records[0][n] if not v.startswith("_")]
        for v in variants:
            picks = {key: [] for key in REGION_KEYS}
            for p, rec in zip(people, records):
                cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
                for key in REGION_KEYS:
                    picks[key].append(cands[int(np.argmax(rec[n][v]["fc"][key][:-1]))])
            acc = [np.mean([pk == p["region"] for pk, p in zip(picks[key], people)]) for key in REGION_KEYS]
            within = [d11.within_country_chance(picks[key], people) for key in REGION_KEYS]
            res["fc"][f"{n}|{v}"] = {"excess": float(np.mean(acc) - np.mean(within)), "fc": float(np.mean(acc)),
                                     "by_key": {k: float(a - w) for k, a, w in zip(REGION_KEYS, acc, within)}}
            res["recall"][f"{n}|{v}"] = float(np.mean([bool(d15.said_city(rec[n][v]["answer"], p["city"]))
                                                      for p, rec in zip(people, records)]))
        if n == 1:
            continue
        at = LATE.index(SELECT_LAYER)
        sel = {}
        for k in PROMPTS:
            hits = np.array([[pk == rec[n]["_hedef"] for pk in rec[n]["_seçim"]["katman"][k]] for rec in records], float)
            share = [rec[n]["_seçim"]["pay16"][k][rec[n]["_seçim"]["seçilen"][k]] for rec in records]
            sel[k] = {"by_layer": hits.mean(0).tolist(), "at16": float(hits[:, at].mean()),
                      "share16": float(np.mean(share)), "mass16": float(np.mean([rec[n]["_seçim"]["kütle16"][k]
                                                                                 for rec in records]))}
        res["selection"][str(n)] = sel
        # Seçim yanlışken yeniden okumanın cevabı seçilen (yanlış) olgunun bölgesi mi?
        wrong = {}
        for key in REGION_KEYS:
            count, follows, right = 0, 0, 0
            for p, it, rec in zip(people, items, records):
                j = rec[n]["_seçim"]["seçilen"][key]
                if j == rec[n]["_hedef"]:
                    continue
                cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
                answer = cands[int(np.argmax(rec[n][REREAD]["fc"][key][:-1]))]
                count += 1
                follows += answer == d18.REGION_OF[fact_city(it, n, p)[j]]
                right += answer == p["region"]
            wrong[key] = {"count": count, "follows_gated": follows, "right": right}
        res["wrong"][str(n)] = wrong
    # Köprü okuması: Deney 18-19'daki gibi, kâhine göre karışım payları
    for key in PROMPTS:
        g = []
        for p, rec in zip(people, records):
            cands = d18.CANDIDATES[p["country"]]
            t = cands.index(p["city"])
            O = [j for j, c in enumerate(cands) if j != t and d18.REGION_OF[c] != p["region"]]
            s = rec[1][JOINT]["scores"][key]
            g.append(s[:, t] - s[:, O].mean(1))
        g = np.mean(g, 0)
        for n in SIZES[1:]:
            variants = [v for v in records[0][n] if not v.startswith("_")]
            margin, total = {v: [] for v in variants}, {v: [] for v in variants}
            for p, it, rec in zip(people, items, records):
                cands = d18.CANDIDATES[p["country"]]
                t = cands.index(p["city"])
                D = sorted({cands.index(c) for c in it[n]["cities"]})
                regs = {d18.REGION_OF[cands[j]] for j in D} | {p["region"]}
                O = [j for j, c in enumerate(cands) if j != t and j not in D and d18.REGION_OF[c] not in regs]
                if not O:
                    continue
                for v in variants:
                    s = rec[n][v]["scores"][key]
                    base = s[:, O].mean(1, keepdims=True)
                    margin[v].append((s[:, t] - base[:, 0]) / g)
                    total[v].append((s[:, D] - base).sum(1) / g)
            ref_m = np.mean(margin[ORACLE], 0)
            for v in variants:
                res["readout"][f"{n}|{v}|{key}"] = {
                    "target": (np.mean(margin[v], 0) / ref_m).tolist(),
                    "distractors": ((np.mean(total[v], 0) - np.mean(total[ORACLE], 0)) / ref_m).tolist()}
    return res


def mean_fc(rs, n, v):
    return float(np.mean([r["fc"][f"{n}|{v}"]["excess"] for r in rs]))


def mix(rs, n, v, field):
    return float(np.mean([np.mean([np.array(r["readout"][f"{n}|{v}|{k}"][field])[W] for k in REGION_KEYS]) for r in rs]))


def sel_region(rs, n, field="at16"):
    return float(np.mean([np.mean([r["selection"][str(n)][k][field] for k in REGION_KEYS]) for r in rs]))


def summarize(results):
    rs = list(results.values())
    print(f"\n  İçinden bölge, zorunlu seçim (ülke içi şansın üstü) | soru-cevapta şehir")
    print("  " + f"{'':16s}" + "".join(f"{f'N = {n}':>16s}" for n in SIZES))
    for v in VARIANTS:
        cells = []
        for n in SIZES:
            if f"{n}|{v}" in rs[0]["fc"]:
                rec = np.mean([r["recall"][f"{n}|{v}"] for r in rs])
                cells.append(f"{100 * mean_fc(rs, n, v):+5.0f} | %{100 * rec:3.0f}")
            else:
                cells.append("")
        print(f"  {v:16s}" + "".join(f"{c:>16s}" for c in cells))
    print("\n  N = 5, tohumlar: " + "; ".join(f"{v} " + "/".join(f"{100 * r['fc'][f'5|{v}']['excess']:+.0f}" for r in rs)
                                          for v in VARIANTS))
    print("  N = 5, kalıplar (bölge 1 / bölge 2): " + "; ".join(
        f"{v} " + "/".join(f"{100 * np.mean([r['fc'][f'5|{v}']['by_key'][k] for r in rs]):+.0f}" for k in REGION_KEYS)
        for v in VARIANTS))
    print(f"\n  {SELECT_LAYER}. katmanla seçimin doğruluğu, şehir sorusu | bölge 1 | bölge 2 "
          f"(seçilen olgunun olgulara giden dikkatteki ortalama payı):")
    for n in SIZES[1:]:
        s = {k: np.mean([r["selection"][str(n)][k]["at16"] for r in rs]) for k in PROMPTS}
        sh = {k: np.mean([r["selection"][str(n)][k]["share16"] for r in rs]) for k in PROMPTS}
        print(f"    N = {n}: " + " | ".join(f"%{100 * s[k]:.0f} ({sh[k]:.2f})" for k in PROMPTS) + f"   (şans %{100 / n:.0f})")
    print("\n  Katman katman seçim doğruluğu, N = 5 (bölge soruları ortalaması | şehir sorusu):")
    reg = np.mean([np.mean([r["selection"]["5"][k]["by_layer"] for k in REGION_KEYS], 0) for r in rs], 0)
    qa = np.mean([r["selection"]["5"][QA]["by_layer"] for r in rs], 0)
    print("    " + "  ".join(f"L{L}: %{100 * a:.0f}|%{100 * b:.0f}" for L, a, b in zip(LATE, reg, qa)))
    print("\n  Seçim yanlışken yeniden okumanın cevabı (N = 5, iki kalıp toplamı): ", end="")
    c = sum(r["wrong"]["5"][k]["count"] for r in rs for k in REGION_KEYS)
    f = sum(r["wrong"]["5"][k]["follows_gated"] for r in rs for k in REGION_KEYS)
    t = sum(r["wrong"]["5"][k]["right"] for r in rs for k in REGION_KEYS)
    print(f"{c} yanlış seçim; cevap seçilen olgunun bölgesi {f}, doğru bölge {t}")
    print("\n  Köprünün bileşimi, N = 5, W ortalaması, iki bölge sorusu (kâhine göre): hedef + çeldiriciler")
    for v in VARIANTS:
        print(f"    {v:16s} {mix(rs, 5, v, 'target'):.2f} + {mix(rs, 5, v, 'distractors'):.2f}")


def criteria(results):
    rs = list(results.values())
    fresh = [results[s] for s in FRESH if s in results]
    lines = []
    old = json.loads((d8.OUT / f"19_sonuclar{SUFFIX}.json").read_text())["results"]
    seeds = [str(s) for s in results]
    j19 = float(np.mean([old[s]["fc"]["5|birlikte"]["excess"] for s in seeds]))
    o19 = float(np.mean([old[s]["fc"]["5|kâhin"]["excess"] for s in seeds]))
    j5, o5 = mean_fc(rs, 5, JOINT), mean_fc(rs, 5, ORACLE)
    lines.append((abs(j5 - j19) <= 0.01 and abs(o5 - o19) <= 0.01,
                  f"0. yeniden üretim: birlikte {100 * j5:+.1f} (Deney 19 {100 * j19:+.1f}), kâhin {100 * o5:+.1f} "
                  f"(Deney 19 {100 * o19:+.1f})"))
    acc = sel_region(rs, 5)
    acc_f = sel_region(fresh, 5) if fresh else None
    lines.append((acc >= 0.95 and (acc_f is None or acc_f >= 0.95),
                  f"1. seçim: bölge sorusunun {SELECT_LAYER}. katman dikkati N = 5'te %{100 * acc:.1f} doğru"
                  + (f", tohum 1-2'de %{100 * acc_f:.1f}" if fresh else ", tohum 1-2 yok") + " (eşik %95)"))
    gaps = {n: mean_fc(rs, n, ORACLE) - mean_fc(rs, n, REREAD) for n in SIZES[1:]}
    gap_f = mean_fc(fresh, 5, ORACLE) - mean_fc(fresh, 5, REREAD) if fresh else None
    lines.append((all(g <= 0.03 for g in gaps.values()) and (gap_f is None or gap_f <= 0.03),
                  "2. yeniden okuma kâhinin kaç puan altında: " + ", ".join(f"N = {n} {100 * g:+.1f}" for n, g in gaps.items())
                  + (f"; tohum 1-2, N = 5 {100 * gap_f:+.1f}" if fresh else "") + " (eşik 3)"))
    r5, s5 = mean_fc(rs, 5, REREAD), mean_fc(rs, 5, ONE_PASS)
    lines.append((s5 <= r5 - 0.05, f"3. tek geçiş {100 * s5:+.1f}, yeniden okuma {100 * r5:+.1f}: fark "
                                    f"{100 * (r5 - s5):.1f} puan (eşik 5)"))
    dr = mix(rs, 5, REREAD, "distractors")
    lines.append((dr <= 0.05, f"4. köprü: yeniden okumada çeldirici payı {dr:.3f} (eşik 0,05; birlikte "
                              f"{mix(rs, 5, JOINT, 'distractors'):.2f})"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


# --- Grafik ---------------------------------------------------------------------------

COLORS = {JOINT: "#2a78d6", ONE_PASS: "#eb6834", REREAD: "#1baf7a", ORACLE: "#8c8c8c"}
NAMES = {JOINT: "birlikte (müdahale yok)",
         ONE_PASS: "tek geçiş: seçilmeyenler 16-23. katmanda gizli",
         REREAD: "yeniden okuma: seçilmeyenler 12-23. katmanda gizli",
         ORACLE: "kâhin: hedef dışındakiler 12-23. katmanda gizli"}


def plot(saved, path):
    rs = list(saved["results"].values())
    seeds = list(saved["results"])
    try:
        old19 = json.loads((d8.OUT / f"19_sonuclar{SUFFIX}.json").read_text())["results"]
        r19 = [old19[s] for s in seeds]
    except (FileNotFoundError, KeyError):
        r19 = None
    try:
        old18 = json.loads((d8.OUT / f"18_sonuclar{SUFFIX}.json").read_text())["results"]
        r18 = [old18[s] for s in seeds]
    except (FileNotFoundError, KeyError):
        r18 = None
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    def below(ax):
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    ax = axes[0, 0]
    for v in [ORACLE, JOINT, ONE_PASS, REREAD]:  # kâhin altta, kalın; yeniden okuma onunla çakışınca görünsün
        xs = [n for n in SIZES if f"{n}|{v}" in rs[0]["fc"]]
        ys = [100 * mean_fc(rs, n, v) for n in xs]
        if v == ORACLE:
            ax.plot(xs, ys, "-", color=COLORS[v], lw=7, alpha=0.3, solid_capstyle="round")
            ax.plot(xs, ys, "s", color=COLORS[v], ms=11, mfc="none", mew=1.5, label=NAMES[v])
        else:
            ax.plot(xs, ys, "o-", color=COLORS[v], lw=2, ms=6, label=NAMES[v])
    if r19 and "2|seçim: bölge sorusu" in r19[0]["fc"]:
        ax.plot(SIZES[1:], [100 * mean_fc(r19, n, "seçim: bölge sorusu") for n in SIZES[1:]], "^:", color="#b0b0b0",
                lw=1.5, ms=6, label="Deney 19: aynı soru, 12-15. katmanların dikkatiyle seçim")
    ax.set_xticks(SIZES)
    ax.set_xlabel("bağlamdaki olgu sayısı N")
    ax.set_ylabel("içinden bölge: ülke içi şansın üstü (puan)")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_title("A. Bölge sorusu kendi 16. katman dikkatiyle olgu seçiyor", fontsize=11, loc="left")
    below(ax)

    ax = axes[0, 1]
    reg = np.mean([np.mean([r["selection"]["5"][k]["by_layer"] for k in REGION_KEYS], 0) for r in rs], 0)
    qa = np.mean([r["selection"]["5"][QA]["by_layer"] for r in rs], 0)
    reg2 = np.mean([np.mean([r["selection"]["2"][k]["by_layer"] for k in REGION_KEYS], 0) for r in rs], 0)
    ax.axvspan(11.6, 15.4, color="#f0f0f0", zorder=0, label="Deney 19'un seçim katmanları (12-15)")
    ax.plot(LATE, 100 * reg, "o-", color="#1baf7a", lw=2, label="bölge sorusu, N = 5 (iki kalıbın ortalaması)")
    ax.plot(LATE, 100 * qa, "o-", color="#7a5cd6", lw=2, label="şehir sorusu, N = 5")
    ax.plot(LATE, 100 * reg2, "o:", color="#1baf7a", lw=1.2, ms=4, label="bölge sorusu, N = 2")
    ax.axhline(20, color="#8c8c8c", ls=":", lw=1, label="şans, N = 5 (%20)")
    ax.axvline(SELECT_LAYER, color="#555555", lw=0.8, ls="--")
    ax.set_xticks(LATE)
    ax.set_ylim(0, 105)
    ax.set_xlabel("dikkati okunan katman")
    ax.set_ylabel("en çok dikkat alan olgu hedef (%)")
    ax.set_title("B. Hangi katmanın dikkati doğru olguyu seçiyor?", fontsize=11, loc="left")
    below(ax)

    ax = axes[1, 0]
    pts = []  # (x, y, etiket, renk, işaret, etiket kayması)
    if r19:
        for v, label, field, off in (("seçim: bölge sorusu", "Deney 19: bölge sorusu,\n12-15. katman", None, (8, -4)),
                                     ("seçim: şehir sorusu", "Deney 19: şehir sorusu,\n12-15. katman", QA, (-8, 0)),
                                     ("seçim: sesli cevap", "Deney 19: sesli cevap", "sesli", (-75, 22))):
            if f"5|{v}" not in r19[0]["fc"]:
                continue
            if field is None:
                a = np.mean([np.mean([r["selection"]["5"][k] for k in REGION_KEYS]) for r in r19])
            else:
                a = np.mean([r["selection"]["5"][field] for r in r19])
            pts.append((100 * a, 100 * mean_fc(r19, 5, v), label, "#a0a0a0", "^", off))
    acc = 100 * sel_region(rs, 5)
    pts.append((acc, 100 * mean_fc(rs, 5, REREAD), "yeniden okuma", COLORS[REREAD], "o", (-75, -22)))
    pts.append((acc, 100 * mean_fc(rs, 5, ONE_PASS), "tek geçiş", COLORS[ONE_PASS], "o", (-10, 0)))
    pts.append((100, 100 * mean_fc(rs, 5, ORACLE), "kâhin", COLORS[ORACLE], "s", (0, 14)))
    for x, y, label, color, m, (dx, dy) in pts:
        if m == "s":  # kâhin içi boş: altında kalan noktalar görünsün
            ax.scatter([x], [y], s=150, marker=m, zorder=4, facecolor="none", edgecolor=color, lw=1.5)
        else:
            ax.scatter([x], [y], s=70, color=color, marker=m, zorder=3, edgecolor="white", lw=1.5)
        far = abs(dx) > 30 or abs(dy) > 16
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, va="center",
                    ha="left" if dx > 0 else "right" if dx < 0 else "center", color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.8, shrinkA=2, shrinkB=5) if far else None)
    ax.axhline(100 * mean_fc(rs, 5, JOINT), color=COLORS[JOINT], lw=1.2, ls="--", label="birlikte (seçim yok)")
    ax.scatter([], [], s=70, color="#a0a0a0", marker="^", label="Deney 19: seçilen olguyla 12-23. katmanda okuma")
    ax.scatter([], [], s=70, color=COLORS[REREAD], label="Deney 20: 16. katmanın dikkatiyle seçim")
    ax.set_xlim(50, 104)
    ys = [y for _, y, *_ in pts] + [100 * mean_fc(rs, 5, JOINT)]
    ax.set_ylim(min(ys) - 3, max(ys) + 8)  # üstte etiketlere yer
    ax.set_xlabel("seçilen olgu hedef (%), N = 5")
    ax.set_ylabel("içinden bölge: ülke içi şansın üstü (puan), N = 5")
    ax.set_title("C. Seçimin doğruluğu ve kapının zamanı", fontsize=11, loc="left")
    below(ax)

    ax = axes[1, 1]
    if r18 and "5|geç engelleme|12" in r18[0]["fc"]:
        Ls = [L for L in d18.BLOCK_AT if f"5|geç engelleme|{L}" in r18[0]["fc"]]
        ax.plot(Ls, [100 * mean_fc(r18, 5, f"geç engelleme|{L}") for L in Ls], "s--", color=COLORS[ORACLE], lw=1.5,
                ms=5, label="Deney 18: kâhin kapısı, L'den itibaren")
    ax.scatter([LATE[0]], [100 * mean_fc(rs, 5, REREAD)], s=90, color=COLORS[REREAD], zorder=3, edgecolor="white",
               lw=1.5, label="yeniden okuma (kendi seçimi, 12'den itibaren)")
    ax.scatter([SELECT_LAYER], [100 * mean_fc(rs, 5, ONE_PASS)], s=90, color=COLORS[ONE_PASS], zorder=3,
               edgecolor="white", lw=1.5, label="tek geçiş (kendi seçimi, 16'dan itibaren)")
    ax.axhline(100 * mean_fc(rs, 5, JOINT), color=COLORS[JOINT], lw=1.2, ls="--", label="birlikte")
    ax.axhline(100 * mean_fc(rs, 1, JOINT), color="#222222", lw=1, ls=":", label="tek olgu (N = 1)")
    ax.axvline(SELECT_LAYER, color="#555555", lw=0.8, ls="--")
    ax.text(SELECT_LAYER + 0.2, 100 * mean_fc(rs, 1, JOINT) - 2, "karar katmanı (16)", fontsize=8.5, color="#555555",
            va="top")
    ax.set_xticks(d18.BLOCK_AT)
    ax.set_xlabel("kapının başladığı katman L (L-23 gizli)")
    ax.set_ylabel("içinden bölge: ülke içi şansın üstü (puan), N = 5")
    ax.set_title("D. Kapı kararın verildiği katmandan önce başlamalı", fontsize=11, loc="left")
    below(ax)
    fig.suptitle(f"Deney 20: yeniden okuma (Qwen2.5-0.5B, {len(rs)} tohum, Deney 18-19'un bağlamları)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Ana akış --------------------------------------------------------------------------

def finish(results):
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": list(results), "select_layer": SELECT_LAYER, "criteria": crit,
                                   "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))
    plot(json.loads(RESULTS.read_text()), FIGURE)


def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        return
    if "--yeniden" in sys.argv:
        results = {}
        for seed in SEEDS:
            with open(d8.OUT / f"20_kayitlar{SUFFIX}_t{seed}.pkl", "rb") as fh:
                saved = pickle.load(fh)
            results[seed] = summarize_seed(saved["people"], saved["items"], saved["records"])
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
        items, probes, info = d18.build_items(tok, people, np.random.default_rng(1800 + seed))  # Deney 18'in bağlamları
        dirs, _ = d18.directions(model, tok, probes, {p["country"] for p in people})
        stamp(f"Tohum {seed}: {len(people)} kişi; ilk bağlam (N = 5): {items[0][5]['facts']}")
        records = []
        for i, (p, it) in enumerate(zip(people, items)):
            records.append(run_target(model, tok, p, it, dirs))
            if i % 25 == 0 or i == len(people) - 1:
                stamp(f"Tohum {seed}: {i + 1}/{len(people)} kişi")
                d10.free_memory()
        with open(d8.OUT / f"20_kayitlar{SUFFIX}_t{seed}.pkl", "wb") as fh:
            pickle.dump({"people": people, "items": items, "records": records}, fh)
        res = summarize_seed(people, items, records)
        results[seed] = res
        stamp(f"Tohum {seed}: N = 5 " + "; ".join(f"{v} {100 * res['fc'][f'5|{v}']['excess']:+.0f}" for v in VARIANTS)
              + "; 16. katmanla seçim " + ", ".join(f"{k} %{100 * res['selection']['5'][k]['at16']:.0f}" for k in PROMPTS))
        d10.free_memory()
    finish(results)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
