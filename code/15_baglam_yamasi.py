# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 15: Bağlam yaması. Bilgi bağlamda verilince ismin temsili ilişkiyi taşıyor mu?

Deney 14'ün teşhisi: iki yazım türümüz ilişki kurmuyor. Kelime kaybı bir refleks yazıyor (kişi kişi
olarak kalıyor, bellekte yalnızca şehrin adı var); temsil kaybı bir yerine koyma yazıyor ("Xiomara Varga
is a city in the province of Alberta"). "Calgary'de yaşayan bir kişi" ilişkisini yalnızca istemdeki
cümle veriyor: zorunlu seçimde bölge +44, kişi kişi olarak kalıyor.

Soru: bağlamda bu ilişki ismin temsilinde mi duruyor, yoksa cevap anında dikkatin okuduğu bağlam
token'larında mı? Test (eğitim yok, bellek yok; Deney 12 gibi): bir kaynak temsil, L. katmanın
çıktısında, bilginin verilmediği sorudaki ismin son token'ına yapıştırılıyor. Kaynaklar:
  şehir                  : "Note: {şehir}" metninde şehrin son token'ı (Deney 12; yerine koyma beklentisi)
  isim, nötr bağlam      : "{isim} lives in {şehir}. {isim}" metninde ismin ikinci geçişinin son token'ı
  isim, sorulu bağlam    : bilginin verildiği aynı soruda ("{isim} lives in {şehir}. " + soru) ismin son token'ı
  kontrol: ilgisiz bağlam: "{isim} likes tea. {isim}" (ikinci geçişin kendi etkisi, bilgi yok)
Başvurular: yamasız (kişi bilinmiyor) ve bağlamda (bilgi istemde, yama yok).
Ölçülen, her katmanda: soru-cevapta şehir ("Q: Where does X live? A:", "the city of" öneki kabul),
içinden bölge (Deney 11'in iki kalıbı; üretim, ülke içi şans, cevapta kendi şehri) ve kimlik ("X is a"
tamamlamasında yer adı: city, town, province...). Zorunlu seçim (Deney 14 teşhisi: ülkenin bölgeleri
arasında log-olasılığı en yüksek olan, şehir aday değil) ve şehrin en iyi bölgeyi geçme oranı, süre
yüzünden yalnızca 0, 4, 8, 12, 16, 20. katmanlarda. Kişiler, şehirler, tohumlar Deney 11-14'teki gibi.

Koşudan önce yazılan ölçütler. "İsim, nötr bağlam" kaynağı için zorunlu seçim katmanlarından birinde
üç tohumun hepsinde:
  1. soru-cevapta şehir en az %50,
  2. zorunlu seçimde bölge, ülke içi şansın en az 35 puan üstünde (bağlamda +44; yalnız kelime
     belleklerinin ve modelsiz gömme benzerliğinin düzeyi +30),
  3. "X is a" tamamlamalarında yer adı en fazla %10 (kişi kişi olarak kalıyor; B'de %95).
Okuma: tutarsa, ilişkiyi taşıyan bağlamdan bağımsız bir isim temsili var ve ilişkisel bir yazımın
hedefi o. Tutmayıp aynı üç koşul "isim, sorulu bağlam" için tutarsa, ilişki isimde ama soruya bağlı.
İkisi de tutmazsa bağlamdaki ilişki ismin temsilinde taşınmıyor; cevap anında dikkatin okuduğu bağlam
token'larında. Bu durumda eksik parça "ağırlıklarda dikkatle okunabilen bir bellek yok" diye daralıyor.
Sağlama: kontrol kaynağında soru-cevap en fazla %5 ve seçim fazlası en fazla +5 (tohum ortalaması, her
seçim katmanında); şehir kaynağı 8. katmanda yer adı en az %50 (saf yamayla yerine koyma).

Ek sağlama (--tum-isim), ana koşudan sonra eklendi: yalnız son token değil, ismin bütün token'ları sorulu
bağlamdaki temsilleriyle değiştiriliyor (4, 8, 12, 16. katmanlar; soru-cevap ve zorunlu seçim). Tohum
ortalamasında bir katmanda soru-cevap en az %20 ya da seçim fazlası en az +15 olursa, "ilişki ismin
temsilinde taşınmıyor" okuması yalnızca son token için geçerli sayılır.

Çalıştırma: uv run --python 3.13 code/15_baglam_yamasi.py [--deneme] [--grafik] [--tum-isim]
"""
import importlib
import json
import re
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D

d8 = importlib.import_module("08_gercek_model")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")
d12 = importlib.import_module("12_yama")
t14 = importlib.import_module("14_teshis")

DEVICE = d8.DEVICE
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
LAYERS = [4, 12] if d8.TRIAL else list(range(0, 24, 2))
FC_LAYERS = [4, 12] if d8.TRIAL else [0, 4, 8, 12, 16, 20]
TRIAL_PEOPLE = 24
FACT = "{name} lives in {city}. "
QA, IDENTITY = d8.RECALL_NEW, "{name} is a"
REGION = {"bölge 1": d11.LATENT_REGION[0], "bölge 2": d11.LATENT_REGION[1]}
CITY, NEUTRAL, MATCHED, CONTROL = "şehir", "isim, nötr bağlam", "isim, sorulu bağlam", "kontrol: ilgisiz bağlam"
SOURCES = [CITY, NEUTRAL, MATCHED, CONTROL]
BEFORE, TOLD = "yamasız", "bağlamda"
PREFIX = re.compile(r"^(in )?(the )?((city|town|village|capital) of )?", re.I)  # "In Calgary", "the city of Calgary"
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"15_sonuclar{SUFFIX}.json", d8.OUT / f"15_baglam_yamasi{SUFFIX}.png"


def said_city(text, city):
    t = d8.cut(text)
    return d8.correct(t, city) or d8.correct(PREFIX.sub("", t), city)


def prompts_for(people):
    """Bilginin verilmediği istemler: anahtar -> kişi başına bir istem."""
    country = [d11.THE.get(p["country"], p["country"]) for p in people]
    return {"soru-cevap": [QA.format(name=p["name"]) for p in people],
            **{k: [t.format(name=p["name"], country=c) for p, c in zip(people, country)] for k, t in REGION.items()},
            "kimlik": [IDENTITY.format(name=p["name"]) for p in people]}


def source_states(model, tok, people, prompts):
    """Kaynak -> (istem anahtarı -> katman x kişi x boyut). Sorulu bağlam her istem için ayrı: bilginin
    verildiği istem ismin son geçişinden sonra kesiliyor (nedensel dikkat yüzünden temsil değişmiyor)."""
    def told(p, q):
        text = FACT.format(name=p["name"], city=p["city"]) + q
        return text[:text.rfind(p["name"]) + len(p["name"])]

    fixed = {CITY: [f"Note: {p['city']}" for p in people],
             NEUTRAL: [FACT.format(name=p["name"], city=p["city"]) + p["name"] for p in people],
             CONTROL: [f"{p['name']} likes tea. {p['name']}" for p in people]}
    states = {s: dict.fromkeys(prompts, d12.last_states(model, tok, texts)) for s, texts in fixed.items()}
    states[MATCHED] = {k: d12.last_states(model, tok, [told(p, q) for p, q in zip(people, ps)])
                       for k, ps in prompts.items()}
    return states


def patch_hook(current):
    """Katman çıktısında current'taki (satır, konum) çiftlerini current['vec'] ile değiştiren kanca; üretimde
    yeni token'lara dokunmuyor."""
    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:
            h[current["rows"], current["pos"]] = current["vec"]
        return output
    return hook


def flat_patch(spans, vecs):
    """Satır başına konum listeleri ve (token x boyut) temsiller -> düz satır, konum ve temsil yığını."""
    assert all(len(s) == v.shape[0] for s, v in zip(spans, vecs)), "isim token sayısı kaynakla aynı değil"
    rows = torch.cat([torch.full((len(s),), r) for r, s in enumerate(spans)])
    return rows.to(DEVICE), torch.cat(list(spans)).to(DEVICE), torch.cat(list(vecs))


@torch.no_grad()
def logprobs_patched(model, tok, prompts, answers, names, layer=None, vectors=None, size=64):
    """Cevabın bütün token'larının toplam log-olasılığı; layer verilirse o katmanın çıktısında ismin
    son token'ı vectors'taki temsille değiştiriliyor (Deney 14 teşhisindeki hesabın yamalı hâli).
    vectors bir listeyse (kişi başına token x boyut) ismin bütün token'ları değiştiriliyor."""
    out, current = [], {}
    handle = model.model.layers[layer].register_forward_hook(patch_hook(current)) if layer is not None else None
    try:
        for i in range(0, len(prompts), size):
            pre = [tok(p, return_offsets_mapping=True) for p in prompts[i:i + size]]
            full = [tok(f"{p} {a}").input_ids for p, a in zip(prompts[i:i + size], answers[i:i + size])]
            width = max(len(f) for f in full)
            ids = torch.full((len(full), width), tok.pad_token_id)
            att = torch.zeros((len(full), width), dtype=torch.long)
            for row, f in enumerate(full):
                ids[row, :len(f)], att[row, :len(f)] = torch.tensor(f), 1
            spans = [d11.name_tokens(torch.tensor(e["offset_mapping"]), torch.ones(len(e.input_ids)), p, n)
                     for e, p, n in zip(pre, prompts[i:i + size], names[i:i + size])]
            if isinstance(vectors, list):  # ismin bütün token'ları
                current["rows"], current["pos"], current["vec"] = flat_patch(spans, vectors[i:i + size])
            elif layer is not None:  # yalnız son token
                current["rows"] = torch.arange(len(spans), device=DEVICE)
                current["pos"] = torch.tensor([int(s[-1]) for s in spans], device=DEVICE)
                current["vec"] = vectors[i:i + size]
            h = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).last_hidden_state
            for row, (e, f) in enumerate(zip(pre, full)):
                p = e.input_ids
                assert f[:len(p)] == p, (prompts[i + row], answers[i + row])
                lp = F.log_softmax(model.lm_head(h[row, len(p) - 1:len(f) - 1]).float(), -1)
                out.append(lp[torch.arange(len(f) - len(p)), torch.tensor(f[len(p):], device=DEVICE)].sum().item())
    finally:
        if handle:
            handle.remove()
    return np.array(out)


def forced_choice(model, tok, people, prompts, layer=None, vectors=None):
    """Kişinin ülkesindeki bölgeler arasında en olası olan (şehir aday değil) ve şehrin en iyi bölgeyi geçmesi."""
    cands = [sorted(d11.COUNTRY_REGIONS[p["country"]]) for p in people]
    idx = [i for i, cs in enumerate(cands) for _ in cs] + list(range(len(people)))
    picked = (None if vectors is None else [vectors[i] for i in idx] if isinstance(vectors, list)
              else vectors[idx])
    lp = logprobs_patched(model, tok, [prompts[i] for i in idx], [c for cs in cands for c in cs] +
                          [p["city"] for p in people], [people[i]["name"] for i in idx], layer, picked)
    picks, wins, k = [], [], 0
    for cs, city_lp in zip(cands, lp[-len(people):]):
        scores = lp[k:k + len(cs)]
        k += len(cs)
        picks.append(cs[int(scores.argmax())])
        wins.append(city_lp > scores.max())
    return (float(np.mean([pick == p["region"] for pick, p in zip(picks, people)])),
            d11.within_country_chance(picks, people), float(np.mean(wins)))


def measure(model, tok, people, prompts, layer=None, states=None, fc=True):
    names = [p["name"] for p in people]

    def vec(key):
        return None if states is None else states[key][layer]

    def run(key, n):
        return d12.complete_patched(model, tok, prompts[key], names, layer, vec(key), n=n)

    res = {}
    outs = run("soru-cevap", 6)
    res["recall"] = float(np.mean([said_city(o, p["city"]) for o, p in zip(outs, people)]))
    res["recall_samples"] = [d8.cut(o) for o in outs[:6]]
    acc, within, own, fcs = [], [], [], []
    for key in REGION:
        outs = run(key, d11.N_REGION)
        acc.append(np.mean([d11.region_correct(o, p["region"]) for o, p in zip(outs, people)]))
        within.append(d11.within_country_chance(outs, people))
        own.append(np.mean([d11.region_kind(o, p) == "kendi şehri" for o, p in zip(outs, people)]))
        if fc:
            fcs.append(forced_choice(model, tok, people, prompts[key], layer, vec(key)))
    res["region_samples"] = [d8.cut(o) for o in outs[:6]]
    res["region"], res["region_within"], res["region_city"] = map(float, (np.mean(acc), np.mean(within), np.mean(own)))
    res["region_excess"] = res["region"] - res["region_within"]
    if fc:
        res["fc"], res["fc_within"], res["city_wins"] = (float(np.mean([f[j] for f in fcs])) for j in range(3))
        res["fc_excess"] = res["fc"] - res["fc_within"]
    outs = run("kimlik", 8)
    res["place"] = float(np.mean([any(w in d8.cut(o).lower().split() for w in t14.PLACE_WORDS) for o in outs]))
    res["identity_samples"] = [d8.cut(o) for o in outs[:6]]
    return res


def line(r):
    s = (f"soru-cevap %{100 * r['recall']:3.0f}  bölge %{100 * r['region']:3.0f} (şans %{100 * r['region_within']:.0f}, "
         f"kendi şehri %{100 * r['region_city']:.0f})")
    if "fc_excess" in r:
        s += f"  seçim fazlası {100 * r['fc_excess']:+4.0f} (şehir kazanıyor %{100 * r['city_wins']:.0f})"
    return s + f"  'X is a' yer %{100 * r['place']:3.0f}"


def run_seed(model, tok, seed, people, stamp):
    prompts = prompts_for(people)
    told = {k: [FACT.format(name=p["name"], city=p["city"]) + q for p, q in zip(people, ps)] for k, ps in prompts.items()}
    res = {BEFORE: measure(model, tok, people, prompts), TOLD: measure(model, tok, people, told)}
    for label in (BEFORE, TOLD):
        stamp(f"Tohum {seed} | {label:23s} {line(res[label])}")
        print(f"      örnek soru-cevap {res[label]['recall_samples'][:4]}, kimlik {res[label]['identity_samples'][:3]}",
              flush=True)
    states = source_states(model, tok, people, prompts)
    for source in SOURCES:
        res[source] = {}
        for layer in LAYERS:
            r = measure(model, tok, people, prompts, layer, states[source], fc=layer in FC_LAYERS)
            res[source][layer] = r
            stamp(f"Tohum {seed} | {source:23s} katman {layer:2d}: {line(r)}")
            if source in (NEUTRAL, MATCHED) and layer in FC_LAYERS:
                print(f"      örnek soru-cevap {r['recall_samples'][:4]}, kimlik {r['identity_samples'][:3]}", flush=True)
        del states[source]
        d10.free_memory()
    return res


# --- Ek sağlama: ismin bütün token'ları ------------------------------------------

ALL_LAYERS = [4, 12] if d8.TRIAL else [4, 8, 12, 16]
ALL_RESULTS = d8.OUT / f"15_tum_isim{SUFFIX}.json"


@torch.no_grad()
def name_token_states(model, tok, texts, names):
    """Her metinde ismin son geçişinin bütün token'larının her katmandaki temsili (kişi başına katman x token x boyut)."""
    out, store = [], []
    hooks = [layer.register_forward_hook(lambda m, i, o: store.append(o[0] if isinstance(o, tuple) else o))
             for layer in model.model.layers]
    try:
        for i in range(0, len(texts), 32):
            store.clear()
            enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            attention = enc["attention_mask"]
            model(**enc.to(DEVICE))
            hs = torch.stack(store)
            for r, (t, n) in enumerate(zip(texts[i:i + 32], names[i:i + 32])):
                out.append(hs[:, r, d11.name_tokens(offsets[r], attention[r], t, n).to(DEVICE)].clone())
    finally:
        for h in hooks:
            h.remove()
    return out


@torch.no_grad()
def complete_all(model, tok, prompts, names, layer, vecs, n=6):
    """Açgözlü üretim; istem geçişinde ismin bütün token'ları vecs'teki temsillerle değiştiriliyor."""
    outs, current = [], {}
    handle = model.model.layers[layer].register_forward_hook(patch_hook(current))
    try:
        for i in range(0, len(prompts), 64):
            batch = prompts[i:i + 64]
            enc = tok(batch, return_tensors="pt", padding=True, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            spans = [d11.name_tokens(offsets[r], enc["attention_mask"][r], t, nm)
                     for r, (t, nm) in enumerate(zip(batch, names[i:i + 64]))]
            current["rows"], current["pos"], current["vec"] = flat_patch(spans, vecs[i:i + 64])
            enc = enc.to(DEVICE)
            gen = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    finally:
        handle.remove()
    return outs


def all_tokens_run():
    t0 = time.time()
    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    report = {}
    for seed in SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        names = [p["name"] for p in people]
        prompts = {k: v for k, v in prompts_for(people).items() if k != "kimlik"}
        states = {}
        for key, ps in prompts.items():
            told = [FACT.format(name=p["name"], city=p["city"]) + q for p, q in zip(people, ps)]
            states[key] = name_token_states(model, tok, [t[:t.rfind(n) + len(n)] for t, n in zip(told, names)], names)
        report[seed] = {}
        for layer in ALL_LAYERS:
            def vec(key):
                return [s[layer] for s in states[key]]

            outs = complete_all(model, tok, prompts["soru-cevap"], names, layer, vec("soru-cevap"))
            r = {"recall": float(np.mean([said_city(o, p["city"]) for o, p in zip(outs, people)])),
                 "recall_samples": [d8.cut(o) for o in outs[:6]]}
            fcs = [forced_choice(model, tok, people, prompts[k], layer, vec(k)) for k in REGION]
            r["fc"], r["fc_within"], r["city_wins"] = (float(np.mean([f[j] for f in fcs])) for j in range(3))
            r["fc_excess"] = r["fc"] - r["fc_within"]
            report[seed][layer] = r
            print(f"[{time.time() - t0:.0f} sn] Tohum {seed} | isim, sorulu bağlam, bütün token'lar, katman {layer:2d}: "
                  f"soru-cevap %{100 * r['recall']:.0f}, seçim fazlası {100 * r['fc_excess']:+.0f} (şehir kazanıyor "
                  f"%{100 * r['city_wins']:.0f}); örnek {r['recall_samples'][:4]}", flush=True)
        del states
        d10.free_memory()
    print("\nÖzet (tohum ortalaması, en düşük-en yüksek):")
    flagged = []
    for layer in ALL_LAYERS:
        rec = [report[s][layer]["recall"] for s in report]
        fc = [report[s][layer]["fc_excess"] for s in report]
        print(f"  katman {layer:2d}: soru-cevap {cell(rec, 'recall'):>12s}   seçim fazlası {cell(fc, 'fc_excess'):>14s}")
        if np.mean(rec) >= 0.2 or np.mean(fc) >= 0.15:
            flagged.append(layer)
    print("\nKoşudan önce yazılan ek sağlama: " + (f"{flagged}. katmanlarda eşik aşıldı -> okuma yalnızca son token için"
                                                 if flagged else "hiçbir katmanda eşik aşılmadı -> okuma bütün isim için geçerli"))
    ALL_RESULTS.write_text(json.dumps({"seeds": SEEDS, "layers": ALL_LAYERS, "flagged": flagged,
                                       "results": json.loads(json.dumps(report))}, ensure_ascii=False, indent=1))


# --- Rapor ----------------------------------------------------------------------

KEYS = [("recall", "soru-cevap"), ("region_excess", "bölge fazlası"), ("region_city", "bölgede şehir"),
        ("fc_excess", "seçim fazlası"), ("city_wins", "şehir kazanıyor"), ("place", "'X is a' yer")]


def cell(vals, k):
    if not vals:
        return "-"
    v = [100 * x for x in vals]
    return (f"{np.mean(v):+.0f} ({min(v):+.0f}/{max(v):+.0f})" if "excess" in k
            else f"{np.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})")


def summarize(results):
    rs = list(results.values())
    print(f"  {'':30s}" + "".join(f"{name:>17s}" for _, name in KEYS))
    for label in (BEFORE, TOLD):
        print(f"  {label:30s}" + "".join(f"{cell([r[label][k] for r in rs if k in r[label]], k):>17s}" for k, _ in KEYS))
    for source in SOURCES:
        for layer in LAYERS:
            row = [cell([r[source][str(layer)][k] for r in rs if k in r[source][str(layer)]], k) for k, _ in KEYS]
            print(f"  {source + ', katman ' + str(layer):30s}" + "".join(f"{c:>17s}" for c in row))


def criteria(results):
    rs = list(results.values())
    lines = []

    def holds(source, layer):
        rows = [r[source][str(layer)] for r in rs]
        return (all(x["recall"] >= 0.5 for x in rows) and all(x["fc_excess"] >= 0.35 for x in rows)
                and all(x["place"] <= 0.10 for x in rows))

    def seeds(source, layer, key, fmt):
        return "/".join(format(100 * r[source][str(layer)][key], fmt) for r in rs)

    for source in (NEUTRAL, MATCHED):
        good = [layer for layer in FC_LAYERS if holds(source, layer)]
        best = max(FC_LAYERS, key=lambda layer: np.mean([r[source][str(layer)]["fc_excess"] for r in rs]))
        detail = "; ".join(f"{layer}. katman: soru-cevap {seeds(source, layer, 'recall', '.0f')}, seçim "
                           f"{seeds(source, layer, 'fc_excess', '+.0f')}, yer {seeds(source, layer, 'place', '.0f')}"
                           for layer in sorted({best, *good}))
        lines.append((bool(good), f"{source}: üç koşul bir katmanda birlikte ({detail})"))
    control = [np.mean([r[CONTROL][str(layer)][k] for r in rs]) for layer in FC_LAYERS for k in ("recall", "fc_excess")]
    lines.append((all(v <= 0.05 for v in control[0::2]) and all(v <= 0.05 for v in control[1::2]),
                  f"sağlama: kontrolde soru-cevap ≤ %5 ve seçim fazlası ≤ +5 (en yüksek %{100 * max(control[0::2]):.0f}, "
                  f"{100 * max(control[1::2]):+.0f})"))
    if 8 in LAYERS:
        place = [r[CITY]["8"]["place"] for r in rs]
        lines.append((np.mean(place) >= 0.5, f"sağlama: şehir kaynağı 8. katmanda yer adı ≥ %50 "
                                              f"({'/'.join(f'{100 * v:.0f}' for v in place)})"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


# --- Grafik ---------------------------------------------------------------------

STYLE = {CITY: ("#2a78d6", "şehrin kendi temsili"), NEUTRAL: ("#eb6834", "isim, nötr bağlamda"),
         MATCHED: ("#6250d6", "isim, sorulu bağlamda"), CONTROL: (d10.MUTED, "isim, ilgisiz bağlamda (kontrol)")}
PANELS = [("recall", "Soru-cevapta şehri söylüyor (%)", False),
          ("fc_excess", "İçinden bölge, zorunlu seçim (şansın üstü)", True),
          ("region_excess", "İçinden bölge, üretim (şansın üstü)", True),
          ("place", "\"X is a\" cevabı bir yer (%)", False)]


def plot(saved, path):
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    rs = list(saved["results"].values())
    layers = saved["layers"]
    fig = plt.figure(figsize=(17, 5.6), dpi=130, facecolor=S.SURFACE)
    width, gap, left = 0.205, 0.04, 0.045
    for j, (key, title, signed) in enumerate(PANELS):
        ax = fig.add_axes([left + j * (width + gap), 0.13, width, 0.6], facecolor=S.SURFACE)
        top, bottom = 100, 0
        if signed:
            vals = [100 * np.mean([r[s][str(layer)][key] for r in rs]) for s in SOURCES for layer in layers
                    if key in rs[0][s][str(layer)]] + [100 * np.mean([r[ref][key] for r in rs]) for ref in (BEFORE, TOLD)]
            top = 10 * int(np.ceil(max(vals) / 10)) + 5
            bottom = min(-10, 10 * int(np.floor(min(vals) / 10)) - 2)
        ax.set_ylim(bottom, top)
        ax.set_xlim(min(layers) - 1, max(layers) + 1)
        for y in range(0 if not signed else 10, int(top) + 1, 25 if not signed else 10):
            ax.axhline(y, color=S.GRID, lw=0.8, zorder=0)
        if signed:
            ax.axhline(0, color=S.INK, lw=1.0, zorder=1)
        for ref, style in [(BEFORE, (0, (2, 2))), (TOLD, (0, (6, 3)))]:
            ax.axhline(100 * np.mean([r[ref][key] for r in rs]), color=S.INK2, lw=1.2, ls=style, zorder=2)
        for source in SOURCES:
            color, _ = STYLE[source]
            xs = [layer for layer in layers if key in rs[0][source][str(layer)]]
            ys = [100 * np.mean([r[source][str(layer)][key] for r in rs]) for layer in xs]
            ax.plot(xs, ys, color=color, lw=2, zorder=3, solid_capstyle="round")
            ax.plot(xs, ys, "o", ms=5.5, mfc=color, mec=S.SURFACE, mew=1.2, zorder=4)
        ax.set_title(title, loc="left", fontsize=10.5, color=S.INK, pad=8)
        if j == 0:
            ax.annotate("üç isim kaynağı da burada, üst üste", xy=(14, 0.8), xytext=(10.5, 12), fontsize=8.5,
                        color=S.INK2, arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.8))
        ax.set_xticks([layer for layer in layers if layer % 4 == 0])
        ax.set_xlabel("yamanın yapıldığı katman", color=S.MUTED, fontsize=8.5)
        ticks = [t for t in ax.get_yticks() if bottom <= t <= top] if signed else [0, 25, 50, 75, 100]
        ax.set_yticks(ticks, [(f"{t:+.0f}" if t else "0") if signed else f"{t:.0f}" for t in ticks])
        ax.tick_params(colors=S.MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(S.BASELINE)
    fig.text(0.045, 0.955, f"Deney 15: bağlam yaması ({len(rs)} tohum, Qwen2.5-0.5B)", fontsize=15, fontweight="bold",
             color=S.INK, va="top")
    fig.text(0.045, 0.9, "Bilginin verilmediği soruda ismin son token'ına, L. katmanın çıktısında başka bir metindeki "
             "temsil yapıştırılıyor. Zorunlu seçim yalnızca 0, 4, 8, 12, 16, 20. katmanlarda.",
             fontsize=9.5, color=S.INK2, va="top")
    handles = [Line2D([], [], color=STYLE[s][0], lw=2, marker="o", ms=5.5, mec=S.SURFACE, label=STYLE[s][1])
               for s in SOURCES]
    handles += [Line2D([], [], color=S.INK2, lw=1.2, ls=(0, (6, 3)), label="bilgi istemde, yama yok"),
                Line2D([], [], color=S.INK2, lw=1.2, ls=(0, (2, 2)), label="yamasız")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.865), ncol=6, frameon=False, fontsize=9.5,
               labelcolor=S.INK, handlelength=2.2, columnspacing=1.6)
    fig.savefig(path, facecolor=S.SURFACE)


def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        print(f"Grafik: {FIGURE}")
        return
    if "--tum-isim" in sys.argv:
        all_tokens_run()
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    stamp(f"Tohumlar {SEEDS}, katmanlar {LAYERS}, zorunlu seçim katmanları {FC_LAYERS}")
    results, people = {}, {}
    for seed in SEEDS:
        people[seed] = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        results[seed] = run_seed(model, tok, seed, people[seed], stamp)
    out = {"seeds": SEEDS, "layers": LAYERS, "fc_layers": FC_LAYERS, "people": people,
           "results": json.loads(json.dumps(results))}
    stamp("Özet: tohumların ortalaması (en düşük-en yüksek)")
    summarize(out["results"])
    print("\n  Koşudan önce yazılan ölçütler:")
    out["criteria"] = criteria(out["results"])
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    plot(out, FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
