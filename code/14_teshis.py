# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 14 teşhisi: kaydedilmiş belleklerle (yeniden eğitim yok).

Çıktı belleği (Ç) eklenince içinden bölge düşüyor ve model bölge sorusuna kendi şehrini söylüyor.
İki okuma var:
  yarış   : bağlantının (B) taşıdığı bölge bilgisi hâlâ içeride, ama şehri söyleme çağrışımı cevabı
            ele geçiriyor. Ç@12 ve Ç@16, 8. katmandaki bağlantıya yapı gereği dokunamıyor.
  bozulma : Ç'nin yazdığı şey, sonraki katmanların bağlantıyı okumasını da bozuyor.
Ayırmak için zorunlu seçim: aynı iki bölge kalıbında, kişinin ülkesindeki bölgelerin her birinin
(adının bütün token'larının toplam) log-olasılığı hesaplanıyor ve en yükseği seçiliyor; şehir aday değil.
Şans: seçimin aynı ülkedeki öteki kişilerin bölgesine uyma oranı (Deney 11'deki ülke içi şans).
Ayrıca: kişinin şehrinin log-olasılığı en iyi bölgeninkini geçiyor mu ("şehir kazanıyor").

Koşudan önce yazılan beklenti: bir Ç ayrımının zorunlu seçim fazlası (doğru − şans) üç tohumda da
B'ninkinden en fazla 5 puan düşükse yarış okuması o ayrım için destekleniyor; B'ninkinin yarısının
altındaysa bozulma; arada kalırsa ikisi birden.

Kontroller (--kontrol), ilk tohumda Ç@12'nin zorunlu seçim fazlası +51 çıktıktan sonra eklendi:
  gömme benzerliği : model yok; kişinin şehrinin çıktı gömmesine (token'ların ortalaması) en yakın bölge.
                     Şehri söyletme eğitimi, şehre benzeyen bölge token'larını da yükseltiyorsa zorunlu
                     seçim bileşim olmadan da tutar (Deney 10'daki ülke kısayolunun bölge karşılığı).
  bağlamda         : bellek yok, "X lives in Calgary." sorudan önce (Deney 12'deki gibi); tavan.
  Deney 11 isim, Deney 13 kelime : yalnızca kelime kaybıyla eğitilmiş, bağlantısız bellekler.
  Deney 13 yalnız temsil@8       : yalnızca temsil kaybıyla eğitilmiş bellek (B'nin karşılığı).
Beklentiler: (1) gömme benzerliğinin fazlası Ç ayrımlarınınkinin yarısına ulaşırsa, Ç'li zorunlu seçim
başarısı bileşime yorulamaz. (2) Deney 11/13'ün kelime belleklerinin fazlası +20'yi geçerse, "içinden
bölge başarısız" sonucu üretim düzeyinde geçerli ama bilgi düzeyinde yanlış; yeniden yazılmalı.

Kimlik (--kimlik), kontrollerden sonra eklendi: B soru-cevapta çoğunlukla ülkeyi söylüyor ("Where does X
live?" -> "Canada"), sanki soru şehrin kendisi hakkındaymış gibi. B kişiyi şehre mi dönüştürüyor (yerine
koyma), yoksa kişi kişi olarak kalıp şehre mi bağlanıyor? Az örnekli soru "Is X a person or a city?":
" a city" ile " a person" log-olasılıkları (örneklerin iki sırası ortalanıyor), ayrıca "X is a" tamamlaması.
Beklenti: B'de yeni kişilerin en az %30'u "şehir" seçiliyorsa (öncesi en fazla %5) yerine koyma okuması
destekleniyor; %10'un altında kalıyorsa kişi kişi olarak kalıyor.

Çalıştırma: uv run --python 3.13 code/14_teshis.py [--kontrol] [--kimlik] [--grafik]
"""
import importlib
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import transforms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path

d8 = importlib.import_module("08_gercek_model")
d9 = importlib.import_module("09_ozneye_yaz")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")
d14 = importlib.import_module("14_iki_yer")

DEVICE = d8.DEVICE
MODELS = d8.OUT / "modeller"
LABELS = [d14.BEFORE, d14.LINK] + list(d14.VARIANTS)
EMBED, IN_CONTEXT = "gömme benzerliği", "bağlamda"
CONTROLS = {"Deney 11: isim, kelime": "11_bellek_t{s}_özne.pt", "Deney 13: kelime": "13_bellek_t{s}_kelime.pt",
            "Deney 13: yalnız temsil@8": "13_bellek_t{s}_yalnız_temsil8.pt"}


def load_memory(model, path):
    saved = torch.load(path, weights_only=False)
    memory, gate, handle = d14.attach(model, saved.get("layer", d10.LAYER), saved["seed"])
    with torch.no_grad():
        memory.center.copy_(saved["center"].to(DEVICE))
        memory.values[saved["selected"].to(DEVICE)] = saved["values_selected"].to(DEVICE)
    return memory, handle, saved["people"]


@torch.no_grad()
def logprobs(model, tok, prompts, answers):
    """Her (istem, cevap) çifti için cevabın bütün token'larının toplam log-olasılığı; bellek her yerde açık
    (kapılar varsayılan durumda). Logit yalnızca gereken konumlarda hesaplanıyor."""
    out = []
    for i in range(0, len(prompts), 32):
        pre = [tok(p).input_ids for p in prompts[i:i + 32]]
        full = [tok(f"{p} {a}").input_ids for p, a in zip(prompts[i:i + 32], answers[i:i + 32])]
        width = max(len(f) for f in full)
        ids = torch.full((len(full), width), tok.pad_token_id)
        att = torch.zeros((len(full), width), dtype=torch.long)
        for row, f in enumerate(full):
            ids[row, :len(f)], att[row, :len(f)] = torch.tensor(f), 1
        h = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).last_hidden_state
        for row, (p, f) in enumerate(zip(pre, full)):
            assert f[:len(p)] == p, (prompts[i + row], answers[i + row])
            lp = F.log_softmax(model.lm_head(h[row, len(p) - 1:len(f) - 1]).float(), -1)
            out.append(lp[torch.arange(len(f) - len(p)), torch.tensor(f[len(p):], device=DEVICE)].sum().item())
    return np.array(out)


def forced_choice(model, tok, people, told=False):
    res = {}
    for i, tpl in enumerate(d11.LATENT_REGION, 1):
        prompts = [(f"{p['name']} lives in {p['city']}. " if told else "")
                   + tpl.format(name=p["name"], country=d11.THE.get(p["country"], p["country"])) for p in people]
        cands = [sorted(d11.COUNTRY_REGIONS[p["country"]]) for p in people]
        lp = logprobs(model, tok, [q for q, cs in zip(prompts, cands) for _ in cs] + prompts,
                      [c for cs in cands for c in cs] + [p["city"] for p in people])
        picks, city_wins, k = [], [], 0
        for p, cs, city_lp in zip(people, cands, lp[-len(people):]):
            scores = lp[k:k + len(cs)]
            k += len(cs)
            picks.append(cs[int(scores.argmax())])
            city_wins.append(city_lp > scores.max())
        res[f"fc_{i}"] = float(np.mean([pick == p["region"] for pick, p in zip(picks, people)]))
        res[f"fc_{i}_within"] = d11.within_country_chance(picks, people)
        res[f"city_wins_{i}"] = float(np.mean(city_wins))
    for k, pattern in {"fc": "fc_{}", "fc_within": "fc_{}_within", "city_wins": "city_wins_{}"}.items():
        res[k] = (res[pattern.format(1)] + res[pattern.format(2)]) / 2
    res["fc_excess"] = res["fc"] - res["fc_within"]
    return res


@torch.no_grad()
def embedding_choice(model, tok, people):
    """Modelden geçmeden: kişinin şehrinin çıktı gömmesine en yakın bölge (token gömmelerinin ortalaması)."""
    W = model.lm_head.weight.float()

    def vec(text):
        return F.normalize(W[tok(f" {text}").input_ids].mean(0), dim=-1)

    picks = []
    for p in people:
        cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
        picks.append(cands[int((torch.stack([vec(r) for r in cands]) @ vec(p["city"])).argmax())])
    fc = float(np.mean([pick == p["region"] for pick, p in zip(picks, people)]))
    within = d11.within_country_chance(picks, people)
    return {"fc": fc, "fc_within": within, "fc_excess": fc - within}


def show(tag, r):
    if "city_wins" not in r:
        print(f"  {tag:14s} seçim %{100 * r['fc']:.0f} (şans %{100 * r['fc_within']:.0f}, fazla "
              f"{100 * r['fc_excess']:+.0f})", flush=True)
        return
    print(f"  {tag:14s} zorunlu seçim %{100 * r['fc']:.0f} (şans %{100 * r['fc_within']:.0f}, fazla "
          f"{100 * r['fc_excess']:+.0f}; kalıplar %{100 * r['fc_1']:.0f}/%{100 * r['fc_2']:.0f}), "
          f"şehir en iyi bölgeyi geçiyor %{100 * r['city_wins']:.0f}", flush=True)


def controls():
    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    report = {}
    for seed in saved["seeds"]:
        tok, model = d8.load()
        for p in model.parameters():
            p.requires_grad_(False)
        people = [dict(p) for p in saved["people"][str(seed)]]
        rec = {EMBED: embedding_choice(model, tok, people), IN_CONTEXT: forced_choice(model, tok, people, told=True)}
        for label in (EMBED, IN_CONTEXT):
            show(f"t{seed} | {label}", rec[label])
        for label, pattern in CONTROLS.items():
            memory, handle, mem_people = load_memory(model, MODELS / pattern.format(s=seed))
            assert [p["name"] for p in mem_people] == [p["name"] for p in people]
            rec[label] = forced_choice(model, tok, people)
            show(f"t{seed} | {label}", rec[label])
            handle.remove()
            del memory
            d10.free_memory()
        report[seed] = rec
        del model
        d10.free_memory()

    main_report = json.loads((d8.OUT / "14_teshis.json").read_text())
    print("\nÖzet: tohumların ortalaması (en düşük/en yüksek); Deney 14 satırları 14_teshis.json'dan")
    print(f"  {'':26s}{'zorunlu seçim':>16s}{'şans':>16s}{'seçim fazlası':>18s}{'şehir kazanıyor':>18s}")
    rows = [(label, [report[s][label] for s in report]) for label in [EMBED, IN_CONTEXT, *CONTROLS]]
    rows += [(label, [main_report[str(s)][label] for s in report]) for label in LABELS]
    for label, recs in rows:
        cells = []
        for k in ["fc", "fc_within", "fc_excess", "city_wins"]:
            vals = [100 * r[k] for r in recs if k in r]
            cells.append("-" if not vals else f"{np.mean(vals):+.0f} ({min(vals):+.0f}/{max(vals):+.0f})"
                         if k == "fc_excess" else f"{np.mean(vals):.0f} ({min(vals):.0f}-{max(vals):.0f})")
        print(f"  {label:26s}" + "".join(f"{c:>{w}s}" for c, w in zip(cells, [16, 16, 18, 18])))

    out_excess = [100 * main_report[str(s)][label]["fc_excess"] for s in report for label in d14.VARIANTS]
    emb = [100 * report[s][EMBED]["fc_excess"] for s in report]
    print("\nKoşudan önce yazılan beklentiler:")
    print(f"  (1) gömme benzerliği fazlası {np.mean(emb):+.0f}, Ç ayrımlarınınki ortalama {np.mean(out_excess):+.0f}: "
          + ("yarısına ulaşıyor -> Ç'li seçim başarısı bileşime yorulamaz" if np.mean(emb) >= np.mean(out_excess) / 2
             else "yarısının altında -> sığ benzerlik tek başına açıklamıyor"))
    for label in ["Deney 11: isim, kelime", "Deney 13: kelime"]:
        ex = [100 * report[s][label]["fc_excess"] for s in report]
        print(f"  (2) {label}: fazla {'/'.join(f'{e:+.0f}' for e in ex)} -> "
              + ("+20'yi geçiyor: 'içinden bölge başarısız' yalnızca üretim düzeyinde" if all(e > 20 for e in ex)
                 else "+20'yi her tohumda geçmiyor"))
    (d8.OUT / "14_teshis_kontrol.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


def main():
    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    sizes = {k: len(v) for k, v in d11.COUNTRY_REGIONS.items()}
    print(f"Ülke başına aday bölge sayısı: {sizes}", flush=True)
    report = {}
    for seed in saved["seeds"]:
        tok, model = d8.load()
        for p in model.parameters():
            p.requires_grad_(False)
        people = [dict(p) for p in saved["people"][str(seed)]]
        rec = {d14.BEFORE: forced_choice(model, tok, people)}
        show(f"t{seed} | {d14.BEFORE}", rec[d14.BEFORE])
        link, link_handle, link_people = load_memory(model, MODELS / f"14_bellek_t{seed}_B.pt")
        assert [p["name"] for p in link_people] == [p["name"] for p in people]
        rec[d14.LINK] = forced_choice(model, tok, people)
        show(f"t{seed} | {d14.LINK}", rec[d14.LINK])
        for label, (layer, _) in d14.VARIANTS.items():
            out, handle, _ = load_memory(model, MODELS / f"14_bellek_t{seed}_C{layer}.pt")
            rec[label] = forced_choice(model, tok, people)
            for k in ["region", "region_within", "region_excess", "region_city"]:
                rec[label][f"gen_{k}"] = saved["results"][str(seed)][label][k]
            show(f"t{seed} | {label}", rec[label])
            handle.remove()
            del out
            d10.free_memory()
        for k in ["region", "region_within", "region_excess", "region_city"]:
            rec[d14.LINK][f"gen_{k}"] = saved["results"][str(seed)][d14.LINK][k]
        report[seed] = rec
        link_handle.remove()
        del model, link
        d10.free_memory()

    print("\nÖzet: tohumların ortalaması (en düşük-en yüksek); üretim sütunları Deney 14'ün kaydından")
    cols = [("fc", "zorunlu seçim"), ("fc_within", "şans"), ("fc_excess", "seçim fazlası"),
            ("city_wins", "şehir kazanıyor"), ("gen_region_excess", "üretim fazlası"), ("gen_region_city", "bölgede şehir")]
    print(f"  {'':12s}" + "".join(f"{name:>17s}" for _, name in cols))
    for label in LABELS:
        cells = []
        for k, _ in cols:
            vals = [100 * report[s][label][k] for s in report if k in report[s][label]]
            cells.append(f"{np.mean(vals):+.0f} ({min(vals):+.0f}/{max(vals):+.0f})" if vals and "excess" in k
                         else f"{np.mean(vals):.0f} ({min(vals):.0f}-{max(vals):.0f})" if vals else "-")
        print(f"  {label:12s}" + "".join(f"{c:>17s}" for c in cells))

    print("\nKoşudan önce yazılan beklenti (zorunlu seçim fazlası, B'ye göre):")
    for label in d14.VARIANTS:
        gaps = [100 * (report[s][d14.LINK]["fc_excess"] - report[s][label]["fc_excess"]) for s in report]
        ratios = [report[s][label]["fc_excess"] / max(report[s][d14.LINK]["fc_excess"], 1e-9) for s in report]
        verdict = ("yarış" if all(g <= 5 for g in gaps) else "bozulma" if all(r < 0.5 for r in ratios)
                   else "ikisi birden")
        print(f"  {label:10s} B'den düşüş {'/'.join(f'{g:+.0f}' for g in gaps)} puan, "
              f"B'nin {'/'.join(f'{r:.2f}' for r in ratios)} katı -> {verdict}")
    (d8.OUT / "14_teshis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


# --- Kimlik ---------------------------------------------------------------------

IDENTITY_SHOTS = [("Paris", "a city"), ("Albert Einstein", "a person")]
PLACE_WORDS = ("city", "town", "capital", "municipality", "province", "region", "port", "village", "metropolis",
               "state", "country", "district", "county", "commune", "suburb")


def identity_prompts(name, order):
    shots = IDENTITY_SHOTS if order == 0 else IDENTITY_SHOTS[::-1]
    return "".join(f"Q: Is {n} a person or a city? A: {a}. " for n, a in shots) + f"Q: Is {name} a person or a city? A:"


def identity(model, tok, gate, people):
    names = [p["name"] for p in people]
    city = []
    for order in (0, 1):
        prompts = [identity_prompts(n, order) for n in names]
        lp = logprobs(model, tok, prompts + prompts, ["a city"] * len(names) + ["a person"] * len(names))
        city.append(lp[:len(names)] > lp[len(names):])
    outs = d9.complete(model, tok, gate, [f"{n} is a" for n in names], names, "her yer", n=8)
    place = [any(w in d8.cut(o).lower().split() for w in PLACE_WORDS) for o in outs]
    return {"city_choice": float(np.mean(city[0] | city[1])), "city_choice_both": float(np.mean(city[0] & city[1])),
            "place_completion": float(np.mean(place)), "samples": [d8.cut(o) for o in outs[:8]]}


def identity_run():
    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    report = {}
    for seed in saved["seeds"]:
        tok, model = d8.load()
        for p in model.parameters():
            p.requires_grad_(False)
        people = [dict(p) for p in saved["people"][str(seed)]]
        rec = {d14.BEFORE: identity(model, tok, d9.Gate(), people)}
        link, link_handle, _ = load_memory(model, MODELS / f"14_bellek_t{seed}_B.pt")
        rec[d14.LINK] = identity(model, tok, d9.Gate(), people)
        out, handle, _ = load_memory(model, MODELS / f"14_bellek_t{seed}_C16.pt")
        rec["B + Ç@16"] = identity(model, tok, d9.Gate(), people)
        handle.remove()
        link_handle.remove()
        memory, handle, _ = load_memory(model, MODELS / f"13_bellek_t{seed}_kelime.pt")
        rec["Deney 13: kelime"] = identity(model, tok, d9.Gate(), people)
        handle.remove()
        for label, r in rec.items():
            print(f"  t{seed} | {label:18s} 'şehir' seçimi %{100 * r['city_choice']:.0f} (iki sırada da "
                  f"%{100 * r['city_choice_both']:.0f}), 'X is a' yer tamamlaması %{100 * r['place_completion']:.0f}; "
                  f"örnek {r['samples'][:4]}", flush=True)
        report[seed] = rec
        del model, link, out, memory
        d10.free_memory()
    print("\nÖzet (tohum ortalaması, en düşük-en yüksek):")
    for label in report[saved["seeds"][0]]:
        cells = []
        for k in ["city_choice", "city_choice_both", "place_completion"]:
            vals = [100 * report[s][label][k] for s in report]
            cells.append(f"%{np.mean(vals):.0f} ({min(vals):.0f}-{max(vals):.0f})")
        print(f"  {label:18s} 'şehir' seçimi {cells[0]:>14s}   iki sırada da {cells[1]:>14s}   yer tamamlaması {cells[2]:>14s}")
    b = [100 * report[s][d14.LINK]["city_choice"] for s in report]
    before = [100 * report[s][d14.BEFORE]["city_choice"] for s in report]
    verdict = ("yerine koyma destekleniyor" if min(b) >= 30 and max(before) <= 5 else
               "kişi kişi olarak kalıyor" if max(b) < 10 else "arada")
    print(f"\nKoşudan önce yazılan beklenti: B'de 'şehir' seçimi {'/'.join(f'%{v:.0f}' for v in b)}, öncesi "
          f"{'/'.join(f'%{v:.0f}' for v in before)} -> {verdict}")
    (d8.OUT / "14_teshis_kimlik.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


# --- Grafik ---------------------------------------------------------------------

FIGURE = d8.OUT / "14_teshis.png"
GEN, FC, CITY = "#eb6834", "#2a78d6", "#e34948"  # üretim, zorunlu seçim, şehir kazanıyor


def hbar_path(y, h, length, rx, ry):
    """Sıfırdan başlayan, sağ ucu yuvarlatılmış yatay çubuk."""
    rx = min(rx, length / 2)
    verts = [(0, y), (length - rx, y), (length, y), (length, y + ry), (length, y + h - ry), (length, y + h),
             (length - rx, y + h), (0, y + h), (0, y)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CLOSEPOLY]
    return Path(verts, codes)


def rows():
    """(grup, etiket, üretim fazlası, zorunlu seçim fazlası, şehir kazanıyor); tohum ortalaması, yüzde puanı.
    Üretim değerleri her deneyin kendi kaydından (aynı kişiler, aynı iki kalıp)."""
    main_r = json.loads((d8.OUT / "14_teshis.json").read_text())
    ctrl = json.loads((d8.OUT / "14_teshis_kontrol.json").read_text())
    res = {n: json.loads((d8.OUT / f"{n}_sonuclar.json").read_text())["results"] for n in (11, 12, 13, 14)}
    seeds = sorted(main_r)

    def avg(f):
        vals = [f(s) for s in seeds]
        return None if None in vals else 100 * float(np.mean(vals))

    def told(s):
        b = [res[12][s]["bağlamda"][k] for k in ("bölge 1", "bölge 2")]
        return float(np.mean([x["acc"] for x in b]) - np.mean([x["chance"] for x in b]))

    def entry(group, name, gen, src, key):
        return (group, name, avg(gen), avg(lambda s: src[s][key]["fc_excess"]),
                avg(lambda s: src[s][key].get("city_wins")))

    groups = ["Başvuru", "Yalnız çıktı çağrışımı (kelime kaybı)", "Yalnız bağlantı (temsil kaybı)",
              "Bağlantı + çıktı (Deney 14)"]
    out = [entry(groups[0], "bellek yok", lambda s: res[14][s][d14.BEFORE]["region_excess"], main_r, d14.BEFORE),
           entry(groups[0], "şehir istemde yazılı", told, ctrl, IN_CONTEXT),
           entry(groups[0], "şehir gömmesine en yakın bölge", lambda s: None, ctrl, EMBED),
           entry(groups[1], "Deney 11: isim belleği", lambda s: res[11][s]["bellek, özne"]["region_excess"],
                 ctrl, "Deney 11: isim, kelime"),
           entry(groups[1], "Deney 13: kelime", lambda s: res[13][s]["kelime"]["region_excess"], ctrl, "Deney 13: kelime"),
           entry(groups[2], "Deney 13: yalnız temsil@8", lambda s: res[13][s]["yalnız temsil@8"]["region_excess"],
                 ctrl, "Deney 13: yalnız temsil@8"),
           entry(groups[2], "B: 4. katman, son token", lambda s: res[14][s][d14.LINK]["region_excess"], main_r, d14.LINK)]
    out += [entry(groups[3], f"B + Ç, {layer}. katman" + (", son token dışı" if layer == 4 else ""),
                  lambda s, label=label: res[14][s][label]["region_excess"], main_r, label)
            for label, (layer, _) in d14.VARIANTS.items()]
    return out


def signed(v):
    r = int(round(v))
    return "0" if r == 0 else f"{r:+d}".replace("-", "−")


def plot():
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    data = rows()
    fig = plt.figure(figsize=(13, 7.6), dpi=130, facecolor=S.SURFACE)
    fa, fb = [0.25, 0.08, 0.46, 0.69], [0.76, 0.08, 0.2, 0.69]
    ax, axb = fig.add_axes(fa, facecolor=S.SURFACE), fig.add_axes(fb, facecolor=S.SURFACE)

    y, ys, heads, last = 0.0, [], [], None
    for group, *_ in data:
        if group != last:
            y += 0.0 if last is None else 0.55
            heads.append((y, group))
            y, last = y + 0.85, group
        ys.append(y)
        y += 1
    for a in (ax, axb):
        a.set_ylim(y - 0.4, -0.7)
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.spines["bottom"].set_color(S.BASELINE)
        a.tick_params(axis="y", length=0)
        a.tick_params(axis="x", colors=S.MUTED, labelsize=8.5, length=0, pad=6)

    top = 10 * int(np.ceil(max(v for _, _, g, f, _ in data for v in (g, f) if v is not None) / 10))
    ax.set_xlim(-12, top + 8)
    for x in range(10, top + 1, 10):
        ax.axvline(x, color=S.GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=S.INK, lw=1.2, zorder=1)
    ax.set_xticks(range(0, top + 1, 10), [signed(x) if x else "0" for x in range(0, top + 1, 10)])
    ax.set_xlabel("ülke içi şansın üstünde, yüzde puanı", color=S.MUTED, fontsize=9, labelpad=6)
    ax.set_yticks(ys, [name for _, name, *_ in data], fontsize=9.5, color=S.INK)
    side = transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for hy, group in heads:
        ax.text(0.015, hy, group, transform=side, fontsize=9.5, fontweight="bold", color=S.INK, va="center")

    for yy, (_, _, gen, fc, _) in zip(ys, data):
        if gen is not None:
            ax.plot([gen, fc], [yy, yy], color=S.BASELINE, lw=2, zorder=2, solid_capstyle="round")
            ax.plot(gen, yy, "o", ms=9, mfc=S.SURFACE, mec=GEN, mew=2.2, zorder=3)
        ax.plot(fc, yy, "o", ms=9, mfc=FC, mec=S.SURFACE, mew=1.5, zorder=4)
        lo, hi = (fc, fc) if gen is None else sorted([gen, fc])
        if gen is not None:
            ax.text(lo - 2.4, yy, signed(lo), va="center", ha="right", fontsize=8.5, color=S.INK2)
        ax.text(hi + 2.4, yy, signed(hi), va="center", ha="left", fontsize=8.5, color=S.INK2)

    axb.set_xlim(0, 100)
    for x in (25, 50, 75, 100):
        axb.axvline(x, color=S.GRID, lw=0.8, zorder=0)
    axb.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    axb.set_yticks([])
    px = (100 / (fig.get_figwidth() * fig.dpi * fb[2]), (y + 0.3) / (fig.get_figheight() * fig.dpi * fb[3]))
    for yy, (*_, city) in zip(ys, data):
        if city is None:
            continue
        axb.add_patch(PathPatch(hbar_path(yy - 0.26, 0.52, max(city, 0.6), 4 * px[0], 4 * px[1]),
                                fc=CITY, ec="none", zorder=2))
        axb.text(city + 2.5, yy, f"{city:.0f}", va="center", ha="left", fontsize=8.5, color=S.INK2)

    ax.set_title("İçinden bölge: söylediği ve bildiği", loc="left", fontsize=10.5, color=S.INK, pad=10)
    axb.set_title("Şehir, en olası bölgeden daha olası", loc="left", fontsize=10.5, color=S.INK, pad=10)
    fig.text(0.015, 0.955, "Deney 14 teşhisi: bölge bilgisi içeride, cevabı şehir alıyor", fontsize=15,
             fontweight="bold", color=S.INK, va="top")
    fig.text(0.015, 0.905, "Aynı kişiler ve iki bölge kalıbı, kaydedilmiş bellekler, Qwen2.5-0.5B, 3 tohum ortalaması. "
             "Zorunlu seçim: kişinin ülkesindeki bölgeler arasında log-olasılığı en yüksek olan; şehir aday değil.",
             fontsize=9.5, color=S.INK2, va="top")
    handles = [Line2D([], [], ls="", marker="o", ms=9, mfc=S.SURFACE, mec=GEN, mew=2.2,
                      label="üretim: modelin yazdığı cevap"),
               Line2D([], [], ls="", marker="o", ms=9, mfc=FC, mec=S.SURFACE, mew=1.5,
                      label="zorunlu seçim: ülkenin bölgeleri arasında"),
               Line2D([], [], color=S.INK, lw=1.2, label="0: ülke içi şans"),
               Patch(fc=CITY, ec="none", label="şehir daha olası: kişilerin yüzdesi")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.875), ncol=4, frameon=False,
               fontsize=9.5, labelcolor=S.INK, handletextpad=0.5, columnspacing=1.8)
    fig.savefig(FIGURE, facecolor=S.SURFACE)
    print(f"Grafik: {FIGURE}")


if __name__ == "__main__":
    if "--grafik" in sys.argv:
        plot()
    elif "--kimlik" in sys.argv:
        identity_run()
    elif "--kontrol" in sys.argv:
        controls()
        plot()
    else:
        main()
