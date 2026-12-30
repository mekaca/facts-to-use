# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 17: Bağlama kodu. Ayrı saklanan olgulara sıra işareti yazma anında verilirse birlikte okumanın
yerini tutuyor mu, kaç olguya kadar?

Deney 16'nın teşhisi: model bağlamdaki olguları birlikte okunurken kazandıkları sıra işaretiyle ayırt
ediyor. Tek başına kodlanan her olgu "ilk olgu" işaretini taşıyor ve soru onları ayıramıyor (iki olguda
ikinci sıradaki kişinin şehri %30); X'in bloğu ilgisiz bir olgudan sonra kodlanıp o olgu silinince %100.

Test (eğitim yok): kişiler N'lik gruplara bölünüyor; her grubun olguları bir bellek. Üç bellek biçimi:
  birlikte : N olgu tek metin olarak birlikte kodlanmış (Deney 16'daki metin)
  kodlu    : i. olgu, önüne i tane yer tutucu olgu konarak tek başına kodlanmış, yer tutucular atılmış.
             Yer tutucular başka kişilerin olguları, her biri yerini tuttuğu gerçek olguyla aynı token
             uzunluğunda; böylece konumlar birlikte metinle birebir aynı, fark yalnızca olgunun kodlanırken
             önünde ne gördüğü (gerçek olgular yerine ilgisiz olgular).
  kodsuz   : her olgu tek başına kodlanmış, konumlar art arda (Deney 16'daki sıralı bloklar)
N = 1, 2, 5, 10, 25, 50 (teklif edilen 20 yerine 25, çünkü 150 kişi 25'lik gruplara tam bölünüyor;
N = 1'de üç biçim aynı). Soru, kişinin kendi grubunun belleği üstünde. Ölçülen: soru-cevapta şehir
("In X" ve "the city of X" kabul), gruptan başka bir kişinin şehrini söyleme (bağlama hatası), içinden
bölge zorunlu seçimi (ülkenin bölgeleri arasında, şehir aday değil; ülke içi şans 150 kişi üzerinden) ve
şehrin en iyi bölgeyi geçme oranı. Bölge üretimi ve kimlik ölçülmüyor (süre; Deney 16'da kimlik hep %0'dı).

Koşudan önce yazılan ölçütler, N = 2, 5, 10'un her birinde ve üç tohumun hepsinde:
  1. kodlu bellekte soru-cevap, birlikte metnin en fazla 10 puan altında ve kodsuz belleğin en az 30 puan
     üstünde;
  2. kodlu bellekte zorunlu seçim fazlası, birlikte metnin en fazla 10 puan altında.
Tutarsa: bağlama yazma anında verilip ayrı saklanabiliyor; birlikte okumanın katkısı sıra işaretinden
ibaret. N = 25 ve 50 kapasiteyi gösteriyor (ölçüt yok; kodlu ile birlikte arasındaki fark izleniyor).
Kodlu bellek kodsuza yakın kalırsa sıra işareti tek başına yetmiyor; birlikte okuma daha fazlasını sağlıyor.

Deneme koşusundan sonra, tam koşudan önce değiştirildi: bölge sorusu ülkeyi veriyor ("In which region of
Canada..."), rastgele kurulan küçük gruplarda ise kişinin ülkesinden genellikle tek bir olgu var; ülke, doğru
olguyu kişiye bağlamadan içerikten seçtiriyor (denemede kodsuz bellekte soru-cevap %35 iken seçim +26). Bu
yüzden gruplar ülkeye göre kuruluyor (kişiler ülkeye, ülke içinde rastgele sıralanıp N'lik dilimlere
bölünüyor); böylece çoğu kişinin grubunda aynı ülkeden başka biri var. Bu oran da raporlanıyor. Ölçütler aynı.

Çalıştırma: uv run --python 3.13 code/17_baglama_kodu.py [--deneme] [--grafik]
"""
import importlib
import json
import sys
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

d8 = importlib.import_module("08_gercek_model")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")
d15 = importlib.import_module("15_baglam_yamasi")
d16 = importlib.import_module("16_dikkat_bellegi")

DEVICE = d8.DEVICE
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
SIZES = [1, 2, 5] if d8.TRIAL else [1, 2, 5, 10, 25, 50]
TRIAL_PEOPLE = 20
JOINT, CODED, PLAIN = "birlikte", "kodlu", "kodsuz"
KINDS = [JOINT, CODED, PLAIN]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"17_sonuclar{SUFFIX}.json", d8.OUT / f"17_baglama_kodu{SUFFIX}.png"


def fact(p):
    return d16.FACT.format(name=p["name"], city=p["city"])


def coded_memory(model, tok, facts, placeholders):
    """i. olgu, önündeki i yer tutucuyla birlikte kodlanmış; yer tutucuların temsilleri atılmış. Yer tutucular
    gerçek olgularla aynı uzunlukta olduğu için olguların konumları birlikte metindekiyle aynı."""
    head = tok(d16.HEADER).input_ids
    seqs, keep = [], []
    for i, f in enumerate(facts):
        prefix = tok(d16.HEADER + "".join(placeholders[:i])).input_ids
        s = tok(d16.HEADER + "".join(placeholders[:i]) + f).input_ids
        assert s[:len(prefix)] == prefix and prefix[:len(head)] == head
        seqs.append(s)
        keep.append(len(prefix))
    kvs = d16.encode(model, tok, seqs)
    memory = [tuple(torch.cat([kvs[0][layer][j][:, :, :len(head)]] + [kv[layer][j][:, :, k:] for kv, k in zip(kvs, keep)],
                              dim=2) for j in (0, 1)) for layer in range(len(kvs[0]))]
    return memory, len(seqs[-1])


def by_length(tok, pool):
    groups = defaultdict(list)
    for f in pool:
        groups[len(tok(f).input_ids)].append(f)
    return groups


def placeholders_for(tok, facts, pool, rng):
    """Her gerçek olgu için aynı token uzunluğunda bir yabancı olgu (pool: uzunluk -> olgular); bulunamazsa
    olgunun kendisi (sayılıyor)."""
    out, missing = [], 0
    for f in facts:
        options = pool.get(len(tok(f).input_ids), [])
        if options:
            out.append(options[int(rng.integers(len(options)))])
        else:
            out.append(f)
            missing += 1
    return out, missing


def run_size(model, tok, people, pool, size, rng, stamp, seed):
    """N'lik gruplar; her biçim için kişi başına soru-cevap çıktısı, seçim, şehir kazanıyor."""
    noise = rng.random(len(people))
    order = np.array(sorted(range(len(people)), key=lambda i: (people[i]["country"], noise[i])))
    groups = [order[i:i + size] for i in range(0, len(people), size)]
    shared = float(np.mean([sum(people[j]["country"] == people[i]["country"] for j in g) > 1
                            for g in groups for i in g]))
    qa = d15.prompts_for(people)
    region = {k: qa[k] for k in d15.REGION}
    kinds = [JOINT] if size == 1 else KINDS
    out = {kind: {"answer": [None] * len(people), "slot": [None] * len(people), "group": [None] * len(people),
                  "pick": {k: [None] * len(people) for k in region}, "wins": {k: [None] * len(people) for k in region}}
           for kind in kinds}
    missing = 0
    for g, members in enumerate(groups):
        facts = [fact(people[i]) for i in members]
        holders, miss = placeholders_for(tok, facts, pool, rng)
        missing += miss
        for kind in kinds:
            memory = (d16.joint_memory(model, tok, facts) if kind == JOINT
                      else coded_memory(model, tok, facts, holders) if kind == CODED
                      else d16.block_memory(model, tok, facts, parallel=False))
            outs = d16.complete_on(model, tok, memory, [qa["soru-cevap"][i] for i in members], 6)
            for slot, (i, o) in enumerate(zip(members, outs)):
                out[kind]["answer"][i], out[kind]["slot"][i], out[kind]["group"][i] = d8.cut(o), slot, g
            for key, prompts in region.items():
                sub = [people[i] for i in members]
                cands = [sorted(d11.COUNTRY_REGIONS[p["country"]]) for p in sub]
                idx = [m for m, cs in enumerate(cands) for _ in cs] + list(range(len(sub)))
                lp = d16.logprobs_on(model, tok, memory, [prompts[members[m]] for m in idx],
                                     [c for cs in cands for c in cs] + [p["city"] for p in sub])
                k = 0
                for m, (cs, city_lp) in enumerate(zip(cands, lp[-len(sub):])):
                    scores = lp[k:k + len(cs)]
                    k += len(cs)
                    out[kind]["pick"][key][members[m]] = cs[int(scores.argmax())]
                    out[kind]["wins"][key][members[m]] = bool(city_lp > scores.max())
            del memory
        if g % max(1, len(groups) // 4) == 0:
            d10.free_memory()
    res = {}
    for kind in kinds:
        o = out[kind]
        recall = [d15.said_city(a, p["city"]) for a, p in zip(o["answer"], people)]
        others = [{people[j]["city"] for j in groups[o["group"][i]] if j != i} - {people[i]["city"]}
                  for i in range(len(people))]
        binding = [not ok and any(d15.said_city(a, c) for c in cs) for a, ok, cs in zip(o["answer"], recall, others)]
        fc = [np.mean([pk == p["region"] for pk, p in zip(o["pick"][k], people)]) for k in region]
        within = [d11.within_country_chance(o["pick"][k], people) for k in region]
        res[kind] = {"recall": float(np.mean(recall)), "binding_error": float(np.mean(binding)),
                     "fc": float(np.mean(fc)), "fc_within": float(np.mean(within)),
                     "fc_excess": float(np.mean(fc) - np.mean(within)),
                     "city_wins": float(np.mean([np.mean(o["wins"][k]) for k in region])),
                     "recall_by_slot": slot_curve(recall, o["slot"], size), "samples": o["answer"][:6]}
        stamp(f"Tohum {seed} | N = {size:2d} | {kind:8s} soru-cevap %{100 * res[kind]['recall']:3.0f}  "
              f"bağlama hatası %{100 * res[kind]['binding_error']:3.0f}  seçim fazlası {100 * res[kind]['fc_excess']:+4.0f}  "
              f"şehir kazanıyor %{100 * res[kind]['city_wins']:3.0f}  örnek {res[kind]['samples'][:3]}")
    if size == 1:
        for kind in (CODED, PLAIN):
            res[kind] = res[JOINT]
    res["placeholder_fallback"], res["same_country_share"] = missing, shared
    stamp(f"Tohum {seed} | N = {size:2d} | grubunda aynı ülkeden başka biri olan kişiler %{100 * shared:.0f}")
    return res


def slot_curve(recall, slots, size):
    """Gruptaki sıraya göre doğruluk: ilk olgu, ikinci olgu, sonrakiler."""
    recall, slots = np.array(recall), np.array(slots)
    parts = {"ilk": slots == 0, "ikinci": slots == 1, "sonrakiler": slots >= 2}
    return {name: float(recall[mask].mean()) for name, mask in parts.items() if mask.any()}


# --- Rapor ----------------------------------------------------------------------

def summarize(results):
    rs = list(results.values())
    print(f"  {'':16s}" + "".join(f"{name:>20s}" for name in
                                  ["soru-cevap", "bağlama hatası", "seçim fazlası", "şehir kazanıyor"]))
    for size in SIZES:
        for kind in KINDS:
            if size == 1 and kind != JOINT:
                continue
            cells = [d15.cell([r[str(size)][kind][k] for r in rs], k)
                     for k in ("recall", "binding_error", "fc_excess", "city_wins")]
            print(f"  {f'N = {size}, {kind}':16s}" + "".join(f"{c:>20s}" for c in cells))
    print("\n  Gruptaki sıraya göre soru-cevap (ilk / ikinci / sonrakiler), tohum ortalaması:")
    for size in SIZES[1:]:
        row = []
        for kind in KINDS:
            curves = [r[str(size)][kind]["recall_by_slot"] for r in rs]
            row.append(f"{kind} " + " / ".join(f"%{100 * np.mean([c[s] for c in curves]):.0f}"
                                               for s in ("ilk", "ikinci", "sonrakiler") if s in curves[0]))
        print(f"    N = {size:2d}: " + "   ".join(row))


def criteria(results):
    rs = list(results.values())
    lines = []
    for size in [s for s in (2, 5, 10) if s in SIZES]:
        rows = [r[str(size)] for r in rs]
        c1 = all(x[CODED]["recall"] >= x[JOINT]["recall"] - 0.10 and x[CODED]["recall"] >= x[PLAIN]["recall"] + 0.30
                 for x in rows)
        c2 = all(x[CODED]["fc_excess"] >= x[JOINT]["fc_excess"] - 0.10 for x in rows)
        detail = (f"soru-cevap kodlu/birlikte/kodsuz " + ", ".join(
            f"{100 * x[CODED]['recall']:.0f}/{100 * x[JOINT]['recall']:.0f}/{100 * x[PLAIN]['recall']:.0f}" for x in rows)
            + "; seçim kodlu/birlikte " + ", ".join(
            f"{100 * x[CODED]['fc_excess']:+.0f}/{100 * x[JOINT]['fc_excess']:+.0f}" for x in rows))
        lines.append((c1 and c2, f"N = {size}: (1) {'tuttu' if c1 else 'tutmadı'}, (2) {'tuttu' if c2 else 'tutmadı'}; {detail}"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


# --- Grafik ---------------------------------------------------------------------

STYLE = {JOINT: ("#2a78d6", "o", "birlikte okunmuş metin"), CODED: ("#1baf7a", "s", "ayrı bloklar, yazarken sıra kodu verilmiş"),
         PLAIN: ("#eb6834", "^", "ayrı bloklar, kodsuz")}
PANELS = [("recall", "Soru-cevapta şehri söylüyor (%)", False),
          ("binding_error", "Gruptan başka birinin şehrini söylüyor (%)", False),
          ("fc_excess", "İçinden bölge, zorunlu seçim (şansın üstü)", True)]


def plot(saved, path):
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    rs = list(saved["results"].values())
    sizes = saved["sizes"]
    fig = plt.figure(figsize=(15.5, 5.8), dpi=130, facecolor=S.SURFACE)
    width, gap, left = 0.27, 0.055, 0.05
    for j, (key, title, signed) in enumerate(PANELS):
        ax = fig.add_axes([left + j * (width + gap), 0.13, width, 0.6], facecolor=S.SURFACE)
        ax.set_xscale("log")
        ax.set_xlim(0.8, max(sizes) * 1.35)
        top = (10 * int(np.ceil(max(100 * np.mean([r[str(n)][k][key] for r in rs]) for n in sizes for k in KINDS) / 10))
               + 5) if signed else 105
        ax.set_ylim(-5 if signed else 0, max(top, 45) if signed else top)
        for y in (range(10, top, 10) if signed else [25, 50, 75, 100]):
            ax.axhline(y, color=S.GRID, lw=0.8, zorder=0)
        if signed:
            ax.axhline(0, color=S.INK, lw=1.0, zorder=1)
        for kind, dodge in zip(KINDS, (0.95, 1.0, 1.05)):  # üst üste binen noktalar görünsün diye
            color, marker, _ = STYLE[kind]
            xs = [n * dodge for n in sizes]
            means = [100 * np.mean([r[str(n)][kind][key] for r in rs]) for n in sizes]
            ax.plot(xs, means, color=color, lw=2, zorder=3, solid_capstyle="round")
            ax.plot(xs, means, marker, ms=6.5, mfc=color, mec=S.SURFACE, mew=1.2, zorder=4)
            for x, n in zip(xs, sizes):
                vals = [100 * r[str(n)][kind][key] for r in rs]
                ax.plot([x, x], [min(vals), max(vals)], color=color, lw=1, alpha=0.5, zorder=2)
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("bellekteki olgu sayısı (N)", color=S.MUTED, fontsize=9)
        ticks = list(range(0, top, 20)) if signed else [0, 25, 50, 75, 100]
        ax.set_yticks(ticks, [("+" if signed and t else "") + str(t) for t in ticks])
        ax.tick_params(colors=S.MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(S.BASELINE)
        ax.set_title(title, loc="left", fontsize=10.5, color=S.INK, pad=8)
    fig.text(0.05, 0.955, f"Deney 17: bağlama kodu ({len(rs)} tohum, Qwen2.5-0.5B, ağırlıklar değişmiyor)", fontsize=15,
             fontweight="bold", color=S.INK, va="top")
    fig.text(0.05, 0.9, "Kodlu: her olgu tek başına kodlandı ama önüne, sonra silinen, aynı uzunlukta ilgisiz olgular "
             "kondu; konumlar birlikte metinle aynı. Çizgiler tohum ortalaması, dikey çubuklar en düşük-en yüksek.",
             fontsize=9.5, color=S.INK2, va="top")
    handles = [Line2D([], [], color=STYLE[k][0], lw=2, marker=STYLE[k][1], ms=6.5, mec=S.SURFACE, label=STYLE[k][2])
               for k in KINDS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.865), ncol=3, frameon=False, fontsize=9.5,
               labelcolor=S.INK, handlelength=2.4, columnspacing=2.0)
    fig.savefig(path, facecolor=S.SURFACE)


def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        print(f"Grafik: {FIGURE}")
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    stamp(f"Tohumlar {SEEDS}, N {SIZES}")
    results = {}
    for seed in SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        names = {p["name"] for p in people}
        pool = by_length(tok, sorted({fact(p) for s in saved["people"] if s != str(seed) for p in saved["people"][s]
                                      if p["name"] not in names}))
        rng = np.random.default_rng(seed)
        results[seed] = {}
        for size in SIZES:
            results[seed][size] = run_size(model, tok, people, pool, size, rng, stamp, seed)
            if results[seed][size]["placeholder_fallback"]:
                print(f"      uyarı: {results[seed][size]['placeholder_fallback']} olguda aynı uzunlukta yer tutucu "
                      f"bulunamadı, olgunun kendisi kullanıldı", flush=True)
    out = {"seeds": SEEDS, "sizes": SIZES, "results": json.loads(json.dumps(results))}
    stamp("Özet: tohumların ortalaması (en düşük-en yüksek)")
    summarize(out["results"])
    print("\n  Koşudan önce yazılan ölçütler:")
    out["criteria"] = criteria(out["results"])
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    plot(out, FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
