# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 11: İçinden doğrular şehirden mi geçiyor, yoksa kaba bir ülke özelliğinden mi?

Deney 10'da isme yazan bellek ülke sorusunu %39-56 bildi, ama şehrini söyleyemediği kişilerde
de ülkeyi sık buldu. Olası kestirme: "X → Lyon" öğretilirken isim temsili Lyon'un çıktı yönüne
itiliyor ve bu yön zaten "Fransızlık" taşıyor; ülke sorusu şehre uğramadan cevaplanabilir.
Bu deney ikinci adımı ülke yerine bölge yapıyor (Munich → Bavaria, Seville → Andalusia) ve
ülkeyi soruda veriyor: "Q: In which region of Italy does X live?". Yalnızca ülkeyi bilen bir
model bu soruda ülke içi şansı geçemez; geçiyorsa isimde şehre özgü bilgi var demektir.

Ülke içi şans: her cevabın, aynı ülkedeki öteki kişilerin bölgesine uyma oranı. Cevaplar
yalnızca ülkeye bağlı olsaydı doğruluk bu orana eşit çıkardı. Ayrıca ülke içinde cevaplar
karıştırılarak bir permütasyon testi yapılıyor.

Kişiler yalnızca, modelin bölgesini iki kalıpta da bildiği (yoklama: --yokla) ve bilinen
şehirleri arasında en az iki farklı bölge kalan ülkelerin şehirlerinde yaşıyor. Bölge adı şehir
adıyla aynı olan şehirler (Osaka, Hamburg...) baştan dışarıda. Koşullar Deney 10'daki gibi
(öncesi, bellek her yer, bellek özne gerçekçi ve kâhin), üç tohum; tüm ağırlıklar atlandı,
çünkü Deney 10'da her soruya şehir söyleyerek çöktü. Öğretilen yine yalnızca şehir.

Logit merceği: içinden bölge sorusunun soru-cevap kalıbında, her katmanın çıktısı son
normalizasyon ve çıktı katmanından geçiriliyor; kişinin şehrinin ve bölgesinin ilk token'ı ilk
10'da mı diye ismin son token'ında ve cevaptan hemen önceki son konumda bakılıyor.

Koşudan önce yazılan ölçütler (üç tohumun hepsinde):
  1. bellek, özne (gerçekçi): içinden bölge doğruluğu (iki kalıbın ortalaması) ülke içi şansın üstünde
  2. bellek, özne'nin ülke içi şansın üstündeki payı, bellek, her yer'inkinden büyük
  3. bellek koşullarında eski bilgi (şehir → bölge, şehir → ülke, başkentler) en az %99

Çalıştırma: uv run --python 3.13 code/11_bolge.py [--deneme] [--yokla] [--grafik]
  --yokla : yalnızca modelin bildiği bölgeleri listele
  --grafik: yeniden koşmadan kaydedilmiş sonuçlardan grafiği çiz
"""
import importlib
import json
import sys
import time
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch

d8 = importlib.import_module("08_gercek_model")
d9 = importlib.import_module("09_ozneye_yaz")
d10 = importlib.import_module("10_uc_tohum")

DEVICE = d8.DEVICE
LAYER = d9.LAYER
SEEDS = d10.SEEDS
N_REGION = 10  # bölge adları uzun olabiliyor (Provence-Alpes-Côte d'Azur); 6 token'da kesiliyordu
BEFORE, MEM_ALL, MEM_SUBJ, MEM_ORACLE = d10.BEFORE, d10.MEM_ALL, d10.MEM_SUBJ, d10.MEM_ORACLE
LABELS = [BEFORE, MEM_ALL, MEM_SUBJ, MEM_ORACLE]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, ANSWERS, FIGURE = (d8.OUT / f"11_sonuclar{SUFFIX}.json", d8.OUT / f"11_cevaplar{SUFFIX}.json",
                            d8.OUT / f"11_bolge{SUFFIX}.png")

# Şehir -> bölge (eyalet, il, özerk bölge). Bölge adı şehir adıyla aynı olan şehirler yok
# (Osaka, Hamburg, Utrecht, Izmir...), çünkü orada "şehri söylemek" bölgeyi söylemek sayılırdı.
REGIONS = {
    "Lyon": "Auvergne-Rhône-Alpes", "Marseille": "Provence-Alpes-Côte d'Azur", "Toulouse": "Occitanie",
    "Nice": "Provence-Alpes-Côte d'Azur", "Bordeaux": "Nouvelle-Aquitaine", "Strasbourg": "Grand Est",
    "Lille": "Hauts-de-France", "Nantes": "Pays de la Loire",
    "Munich": "Bavaria", "Cologne": "North Rhine-Westphalia", "Frankfurt": "Hesse", "Stuttgart": "Baden-Württemberg",
    "Dresden": "Saxony", "Leipzig": "Saxony",
    "Milan": "Lombardy", "Naples": "Campania", "Turin": "Piedmont", "Florence": "Tuscany", "Venice": "Veneto",
    "Bologna": "Emilia-Romagna", "Palermo": "Sicily", "Genoa": "Liguria",
    "Barcelona": "Catalonia", "Seville": "Andalusia", "Bilbao": "Basque Country", "Malaga": "Andalusia",
    "Zaragoza": "Aragon", "Granada": "Andalusia",
    "Rotterdam": "South Holland", "Eindhoven": "North Brabant",
    "Ghent": "East Flanders", "Bruges": "West Flanders",
    "Innsbruck": "Tyrol", "Graz": "Styria",
    "Krakow": "Lesser Poland", "Gdansk": "Pomerania", "Wroclaw": "Lower Silesia", "Poznan": "Greater Poland",
    "Gothenburg": "Västra Götaland", "Malmo": "Skåne",
    "Bergen": "Vestland", "Trondheim": "Trøndelag", "Stavanger": "Rogaland",
    "Aarhus": "Central Denmark", "Odense": "Southern Denmark",
    "Tampere": "Pirkanmaa", "Turku": "Southwest Finland",
    "Thessaloniki": "Central Macedonia", "Patras": "Western Greece",
    "Kazan": "Tatarstan", "Yekaterinburg": "Sverdlovsk",
    "Yokohama": "Kanagawa", "Nagoya": "Aichi", "Sapporo": "Hokkaido", "Kobe": "Hyogo",
    "Guangzhou": "Guangdong", "Chengdu": "Sichuan", "Wuhan": "Hubei", "Shenzhen": "Guangdong",
    "Nanjing": "Jiangsu", "Hangzhou": "Zhejiang",
    "Mumbai": "Maharashtra", "Chennai": "Tamil Nadu", "Kolkata": "West Bengal", "Bangalore": "Karnataka",
    "Jaipur": "Rajasthan", "Pune": "Maharashtra", "Ahmedabad": "Gujarat",
    "Lahore": "Punjab", "Karachi": "Sindh", "Peshawar": "Khyber Pakhtunkhwa",
    "Surabaya": "East Java", "Bandung": "West Java", "Medan": "North Sumatra",
    "Melbourne": "Victoria", "Brisbane": "Queensland", "Adelaide": "South Australia",
    "Vancouver": "British Columbia", "Montreal": "Quebec", "Calgary": "Alberta", "Toronto": "Ontario",
    "Chicago": "Illinois", "Houston": "Texas", "Seattle": "Washington", "Boston": "Massachusetts",
    "Denver": "Colorado", "Phoenix": "Arizona",
    "Guadalajara": "Jalisco", "Monterrey": "Nuevo León", "Tijuana": "Baja California",
    "Recife": "Pernambuco", "Fortaleza": "Ceará", "Curitiba": "Paraná", "Porto Alegre": "Rio Grande do Sul",
    "Medellin": "Antioquia", "Cali": "Valle del Cauca",
    "Durban": "KwaZulu-Natal", "Johannesburg": "Gauteng",
    "Shiraz": "Fars", "Tabriz": "East Azerbaijan",
}
ALIASES = {  # kabul edilen başka yazımlar, küçük harfle
    "Auvergne-Rhône-Alpes": ["auvergne-rhone-alpes", "auvergne rhône-alpes", "auvergne rhone alpes", "rhône-alpes",
                             "rhone-alpes", "rhône alpes", "rhone alpes"],
    "Provence-Alpes-Côte d'Azur": ["provence-alpes-cote d'azur", "provence", "paca", "côte d'azur", "cote d'azur"],
    "Occitanie": ["occitania", "midi-pyrénées", "midi-pyrenees"],
    "Nouvelle-Aquitaine": ["nouvelle aquitaine", "new aquitaine", "aquitaine", "gironde"],
    "Grand Est": ["grand-est", "alsace", "alsace-lorraine", "bas-rhin"],
    "Hauts-de-France": ["hauts de france", "nord-pas-de-calais", "nord-pas de calais", "nord pas de calais"],
    "Pays de la Loire": ["pays-de-la-loire", "loire-atlantique", "loire atlantique"],
    "Bavaria": ["bayern"], "North Rhine-Westphalia": ["north rhine westphalia", "nordrhein-westfalen", "nrw"],
    "Hesse": ["hessen"], "Baden-Württemberg": ["baden-wurttemberg", "baden-wuerttemberg", "baden württemberg"],
    "Saxony": ["sachsen"],
    "Lombardy": ["lombardia"], "Piedmont": ["piemonte"], "Tuscany": ["toscana"], "Veneto": ["venetia"],
    "Emilia-Romagna": ["emilia romagna", "emilia"], "Sicily": ["sicilia"],
    "Catalonia": ["catalunya", "cataluña", "cataluna"], "Andalusia": ["andalucía", "andalucia"],
    "Basque Country": ["basque", "país vasco", "pais vasco", "euskadi"], "Aragon": ["aragón"],
    "South Holland": ["zuid-holland"], "North Brabant": ["noord-brabant", "brabant"],
    "East Flanders": ["oost-vlaanderen"], "West Flanders": ["west-vlaanderen"],
    "Tyrol": ["tirol"], "Styria": ["steiermark"],
    "Lesser Poland": ["małopolska", "malopolska"], "Pomerania": ["pomeranian", "pomorskie"],
    "Lower Silesia": ["lower silesian", "dolnośląskie", "dolnoslaskie"], "Greater Poland": ["wielkopolska"],
    "Västra Götaland": ["vastra gotaland"], "Skåne": ["skane", "scania"],
    "Vestland": ["hordaland"], "Trøndelag": ["trondelag", "sør-trøndelag", "sor-trondelag"],
    "Central Denmark": ["central jutland", "midtjylland", "jutland"], "Southern Denmark": ["syddanmark", "funen", "fyn"],
    "Southwest Finland": ["varsinais-suomi", "finland proper"],
    "Central Macedonia": ["macedonia"], "Western Greece": ["achaea", "achaia", "peloponnese"],
    "Hokkaido": ["hokkaidō"], "Hyogo": ["hyōgo"], "Sichuan": ["szechuan", "szechwan"],
    "West Bengal": ["bengal"],
    "Khyber Pakhtunkhwa": ["khyber-pakhtunkhwa", "khyber", "kpk", "nwfp", "north-west frontier"],
    "East Java": ["jawa timur"], "West Java": ["jawa barat"], "North Sumatra": ["sumatera utara", "sumatra utara"],
    "British Columbia": ["bc", "b.c."], "Quebec": ["québec"],
    "Nuevo León": ["nuevo leon"], "Ceará": ["ceara"], "Paraná": ["parana"],
    "Valle del Cauca": ["valle"], "KwaZulu-Natal": ["kwazulu natal", "kwazulu", "natal"],
    "Fars": ["pars"], "East Azerbaijan": ["eastern azerbaijan"],
}
# Ülke soruda veriliyor: yalnızca ülkeyi bilen bir model bölgeyi ülke içi şanstan iyi bilemez.
# Örnekler test dışı: California test cevabı değil, Portekiz bölge listesinde yok.
REGION_PROBES = ["Q: In which region of the United States is Sacramento? A: California. "
                 "Q: In which region of Portugal is Faro? A: Algarve. Q: In which region of {country} is {city}? A:",
                 "In the United States, Sacramento is in the region of California. "
                 "In Portugal, Faro is in the region of Algarve. In {country}, {city} is in the region of"]
THE = {"United States": "the United States", "Netherlands": "the Netherlands"}

LATENT_REGION = ["Q: In which region of the United States does Akira Tanaka live? A: California. "
                 "Q: In which region of Portugal does Maria Rossi live? A: Algarve. "
                 "Q: In which region of {country} does {name} live? A:",
                 "In the United States, Akira Tanaka lives in the region of California. "
                 "In Portugal, Maria Rossi lives in the region of Algarve. In {country}, {name} lives in the region of"]
CITY_COUNTRY = {c: k for k, cs in d8.CITIES.items() for c in cs}
COUNTRY_REGIONS = {}
for _c, _r in REGIONS.items():
    COUNTRY_REGIONS.setdefault(CITY_COUNTRY[_c], set()).add(_r)
# Logit merceğinde ilk token'ı genel bir kelime olan bölgeler sayılmıyor (North Sumatra -> " North")
STOP = {"North", "South", "East", "West", "Central", "British", "Rio", "New", "Baja", "Upper", "Lower"}


def region_correct(text, region):
    """Bölge adıyla (ya da kabul edilen bir yazımıyla) başlıyor ve orada kelime bitiyor mu
    (Saxony doğru, Saxony-Anhalt yanlış)."""
    t = text.strip().lower()
    for p in ("in ", "the "):
        t = t[len(p):] if t.startswith(p) else t
    for a in [region.lower()] + ALIASES.get(region, []):
        if t.startswith(a) and (len(t) == len(a) or not (t[len(a)].isalnum() or t[len(a)] == "-")):
            return True
    return False


def probe_regions(model, tok, cities):
    """Ülkesini bildiği şehirlerden bölgesini de iki kalıpta bildikleri."""
    pairs = [(c, k) for c, k in cities if c in REGIONS]
    outs = [d8.complete(model, tok, [tpl.format(city=c, country=THE.get(k, k)) for c, k in pairs], n=N_REGION)
            for tpl in REGION_PROBES]
    ok = [[region_correct(o, REGIONS[c]) for o, (c, _) in zip(out, pairs)] for out in outs]
    known = [p for p, a, b in zip(pairs, *ok) if a and b]
    return pairs, outs, ok, known


def informative(known):
    """Bilinen şehirleri arasında en az iki farklı bölge kalan ülkelerdeki şehirler."""
    regions = {}
    for c, k in known:
        regions.setdefault(k, set()).add(REGIONS[c])
    return [(c, k) for c, k in known if len(regions[k]) >= 2]


# --- Ölçüm --------------------------------------------------------------------

def region_kind(text, person):
    if region_correct(text, person["region"]):
        return "doğru"
    if d8.correct(text, person["city"]):
        return "kendi şehri"
    if any(region_correct(text, r) for r in COUNTRY_REGIONS[person["country"]] if r != person["region"]):
        return "ülkede başka bölge"
    if any(region_correct(text, r) for r in set(REGIONS.values())):
        return "başka ülkede bölge"
    if any(d8.correct(text, k) for k in d8.CITIES):
        return "bir ülke"
    return "diğer"


def within_country_chance(outs, people):
    """Cevaplar yalnızca ülkeye bağlı olsaydı beklenen doğruluk: her cevabın, aynı ülkedeki
    öteki kişilerin bölgesine uyma oranı."""
    vals = []
    for i, (o, p) in enumerate(zip(outs, people)):
        others = [q for j, q in enumerate(people) if j != i and q["country"] == p["country"]]
        if others:
            vals.append(np.mean([region_correct(o, q["region"]) for q in others]))
    return float(np.mean(vals)) if vals else float("nan")


def region_eval(model, tok, gate, people, known, mode, log, tag):
    names = [p["name"] for p in people]
    res = {}
    for i, tpl in enumerate(LATENT_REGION, 1):
        prompts = [tpl.format(name=p["name"], country=THE.get(p["country"], p["country"])) for p in people]
        outs = d9.complete(model, tok, gate, prompts, names, mode, n=N_REGION)
        ok = [region_correct(o, p["region"]) for o, p in zip(outs, people)]
        kinds = [region_kind(o, p) for o, p in zip(outs, people)]
        res[f"region_{i}"], res[f"region_{i}_within"] = float(np.mean(ok)), within_country_chance(outs, people)
        log[tag][f"bölge {i}"] = {"outs": outs, "kinds": kinds}
        cells = "  ".join(f"{k} %{100 * kinds.count(k) / len(kinds):.0f}" for k in
                          ["doğru", "kendi şehri", "ülkede başka bölge", "başka ülkede bölge", "bir ülke", "diğer"]
                          if k in kinds)
        print(f"  {tag:8s} {'içinden bölge ' + str(i):38s} {cells}   (ülke içi şans %{100 * res[f'region_{i}_within']:.1f})",
              flush=True)
        print(f"  {'':8s} {'':38s} örnek: {[d8.cut(o) for o in outs[:6]]}", flush=True)
    res["region"] = (res["region_1"] + res["region_2"]) / 2
    res["region_within"] = (res["region_1_within"] + res["region_2_within"]) / 2
    res["region_excess"] = res["region"] - res["region_within"]
    if mode == "her yer":
        accs = []
        for tpl in REGION_PROBES:
            outs = d9.complete(model, tok, gate, [tpl.format(city=c, country=THE.get(k, k)) for c, k in known],
                               None, mode, n=N_REGION)
            accs.append(np.mean([region_correct(o, REGIONS[c]) for o, (c, _) in zip(outs, known)]))
        res["old_city_region"] = float(np.mean(accs))
    return res


def name_tokens(offsets, attention, text, name):
    """İstemde ismin son geçtiği yerdeki token'ların konumları."""
    start = text.rfind(name)
    return ((offsets[:, 0] < start + len(name)) & (offsets[:, 1] > start) & attention.bool()).nonzero().flatten()


@torch.no_grad()
def lens(model, tok, gate, people, mode):
    """Logit merceği: her katmanın çıktısı son normalizasyon ve çıktı katmanından geçiriliyor;
    kişinin şehrinin ve bölgesinin ilk token'ının sırası (katman x kişi). Ara katmanlarda ilk 10'a
    nadiren giriyor, bu yüzden ilk 100'de olma oranı ve medyan sıra da tutuluyor."""
    prompts = [LATENT_REGION[0].format(name=p["name"], country=THE.get(p["country"], p["country"])) for p in people]
    names = [p["name"] for p in people]
    targets = {"şehir": [tok(" " + p["city"])["input_ids"][0] for p in people],
               "bölge": [tok(" " + p["region"])["input_ids"][0] for p in people]}
    keep = np.array([p["region"].split()[0].split("-")[0] not in STOP for p in people])
    n_layers = len(model.model.layers)
    ranks = {(pos, key): np.zeros((n_layers, len(people)), dtype=np.int64) for pos in ("isim", "son") for key in targets}
    store = []
    hooks = [layer.register_forward_hook(lambda m, i, o: store.append(o[0] if isinstance(o, tuple) else o))
             for layer in model.model.layers]
    try:
        for i in range(0, len(people), 32):
            batch, who = prompts[i:i + 32], names[i:i + 32]
            enc = tok(batch, return_tensors="pt", padding=True, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            spans = [name_tokens(offsets[row], enc["attention_mask"][row], text, name)
                     for row, (text, name) in enumerate(zip(batch, who))]
            mask = torch.ones(enc["input_ids"].shape)
            if mode != "her yer":
                mask.zero_()
                for row, span in enumerate(spans):
                    mask[row, span] = 1
            gate.mask, gate.gen = mask.to(DEVICE), mode == "her yer"
            store.clear()
            model(**enc.to(DEVICE))
            rows = torch.arange(len(batch), device=DEVICE)
            positions = {"isim": torch.tensor([int(s[-1]) for s in spans], device=DEVICE),
                         "son": torch.full((len(batch),), enc["input_ids"].shape[1] - 1, device=DEVICE)}
            for layer, h in enumerate(store):
                for pos, idx in positions.items():
                    logits = model.lm_head(model.model.norm(h[rows, idx]))
                    for key, ids in targets.items():
                        target = logits[rows, torch.tensor(ids[i:i + 32], device=DEVICE)]
                        ranks[(pos, key)][layer, i:i + len(batch)] = (logits > target[:, None]).sum(1).cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
        gate.mask, gate.gen = None, True
    out = {}
    for (pos, key), r in ranks.items():
        r = r[:, keep] if key == "bölge" else r
        out[f"{pos} | {key}"] = {"top10": (r < 10).mean(1).tolist(), "top100": (r < 100).mean(1).tolist(),
                                 "median": np.median(r, axis=1).tolist()}
    return out


# --- Tohum --------------------------------------------------------------------

def run_seed(seed, cities, capitals, known, usable, background, log, stamp):
    people = d8.make_people(np.random.default_rng(seed), usable)
    for p in people:
        p["region"] = REGIONS[p["city"]]
    tok, model = d8.load()
    data = d9.training_examples(tok, people)
    stamp(f"Tohum {seed}: {len(people)} kişi, {len(data)} eğitim cümlesi; ilk kişi {people[0]}")
    results, lenses = {}, {}
    unattached = d9.Gate()  # bellek yokken ölçüm fonksiyonları kapı bekliyor; hiçbir yere bağlı değil

    def measure(label, gate, mode, steps=None):
        tag = f"t{seed} | {label}"
        print(f"\n  Ölçüm: {tag}", flush=True)
        res = d9.evaluate(model, tok, gate, people, cities, capitals, mode, log, tag)
        res.update(region_eval(model, tok, gate, people, known, mode, log, tag))
        res["steps"] = steps
        results[label] = res
        lenses[label] = lens(model, tok, gate, people, mode)

    for p in model.parameters():
        p.requires_grad_(False)
    measure(BEFORE, unattached, "her yer")
    for where, measured in [("her yer", [(MEM_ALL, "her yer")]), ("özne", [(MEM_SUBJ, "her yer"), (MEM_ORACLE, "özne")])]:
        stamp(f"Tohum {seed}: bellek, eğitimde {where} açık")
        mem_seed = d8.SEED + LAYER + 1000 * seed
        memory, gate, handle = d10.attach(model, mem_seed)
        memory.center.copy_(d8.mlp_inputs_mean(model, tok, LAYER, background))
        sel = d9.select_slots(model, tok, memory, gate, data, where, background)
        grad_mask = torch.zeros(d8.N_SLOTS, 1, device=DEVICE)
        grad_mask[sel] = 1.0
        steps = d10.train(model, tok, gate, data, where, [memory.values], d8.LR_MEM, seed, grad_mask)
        stamp(f"Eğitildi ({steps} adım)")
        if not d8.TRIAL:  # yalnızca seçilen yuvalar değişiyor, gerisi sıfır
            torch.save({"layer": LAYER, "seed": mem_seed, "train_where": where, "steps": steps,
                        "selected": sel.cpu(), "values_selected": memory.values.detach()[sel].cpu(),
                        "center": memory.center.cpu(), "people": people},
                       d8.OUT / "modeller" / f"11_bellek_t{seed}_{where.replace(' ', '_')}.pt")
        for label, mode in measured:
            measure(label, gate, mode, steps)
        handle.remove()
        del memory, gate, grad_mask
        d10.free_memory()
    del model
    d10.free_memory()
    return people, results, lenses


# --- Rapor --------------------------------------------------------------------

SUMMARY = [("recall_new", "soru-cevap"), ("twohop_latent", "ülke içinden"), ("region_1", "bölge 1"),
           ("region_2", "bölge 2"), ("region_within", "ülke içi şans"), ("region_excess", "fazlası"),
           ("old_city_region", "eski ş→bölge"), ("old_city_country", "eski ş→ü"), ("old_capitals", "eski başk.")]


def summarize(results):
    """Her hücre: tohumların ortalaması (en düşük-en yüksek)."""
    print(f"  {'':22s}" + "".join(f"{name:>15s}" for _, name in SUMMARY))
    for label in LABELS:
        cells = []
        for k, _ in SUMMARY:
            vals = [100 * r[label][k] for r in results.values() if k in r[label]]
            cells.append(f"{np.mean(vals):.0f} ({min(vals):.0f}-{max(vals):.0f})" if vals else "-")
        print(f"  {label:22s}" + "".join(f"{c:>15s}" for c in cells))
    print("\n  Tohum tohum:")
    for label in LABELS:
        first = next(iter(results.values()))[label]
        print(f"  {label:22s} " + "  ".join(f"{name} " + "/".join(f"{100 * r[label][k]:.0f}" for r in results.values())
                                              for k, name in SUMMARY if k in first))


def permutation(log, people, label, rng, n=5000):
    """Tohumlar ve iki kalıp birlikte: cevaplar ülke içinde karıştırılınca gözlenen kadar
    doğru çıkma olasılığı."""
    strata, observed = [], 0
    for seed, ps in people.items():
        for i in (1, 2):
            outs = log[f"t{seed} | {label}"][f"bölge {i}"]["outs"]
            groups = {}
            for j, p in enumerate(ps):
                groups.setdefault(p["country"], []).append(j)
            for idx in groups.values():
                match = np.array([[region_correct(outs[a], ps[b]["region"]) for b in idx] for a in idx])
                strata.append(match)
                observed += int(np.trace(match))
    null = np.array([sum(int(m[np.arange(len(m)), rng.permutation(len(m))].sum()) for m in strata)
                     for _ in range(n)])
    return {"observed": observed, "null_mean": float(null.mean()), "p": float(((null >= observed).sum() + 1) / (n + 1))}


def by_country(log, people, label):
    """Tohumlar ve iki kalıp birlikte, ülke ülke: doğruluk ve ülke içi şans."""
    rows = {}
    for seed, ps in people.items():
        for i in (1, 2):
            outs = log[f"t{seed} | {label}"][f"bölge {i}"]["outs"]
            for j, (o, p) in enumerate(zip(outs, ps)):
                others = [q for b, q in enumerate(ps) if b != j and q["country"] == p["country"]]
                r = rows.setdefault(p["country"], [[], []])
                r[0].append(region_correct(o, p["region"]))
                r[1].append(np.mean([region_correct(o, q["region"]) for q in others]) if others else np.nan)
    return {k: [float(np.mean(a)), float(np.mean([x for x in b if x == x])) if any(x == x for x in b) else float("nan"),
                len(a) // 2] for k, (a, b) in rows.items()}


def conditional(log, label):
    """Tohumlar birlikte: bölge sorusundaki başarı, şehri soru-cevapta söyleyebildiği kişilerde mi?"""
    tags = [t for t in log if t.split(" | ", 1)[1] == label]
    said = np.concatenate([[k == "doğru" for k in log[t]["hatırlama, soru-cevap"]["kinds"]] for t in tags])
    ok = np.mean([np.concatenate([[k == "doğru" for k in log[t][f"bölge {i}"]["kinds"]] for t in tags])
                  for i in (1, 2)], axis=0)
    out = {"n": [int(said.sum()), int((~said).sum())],
           "region": [float(ok[g].mean()) if g.any() else float("nan") for g in (said, ~said)]}
    print(f"  {label:22s} şehri söyleyebildiği {out['n'][0]} kişide bölge %{100 * out['region'][0]:.0f}, "
          f"söyleyemediği {out['n'][1]} kişide %{100 * out['region'][1]:.0f}")
    return out


def lens_summary(lenses):
    """Tohumların ortalaması; 4, 8, 12, 16, 20 ve 23. katmanda ilk 100'de olma oranı ve medyan sıra."""
    out = {}
    for label in LABELS:
        out[label], cells = {}, []
        for key in next(iter(lenses.values()))[label]:
            curves = {m: np.mean([lz[label][key][m] for lz in lenses.values()], axis=0) for m in ("top10", "top100", "median")}
            out[label][key] = {m: v.tolist() for m, v in curves.items()}
            cells.append(f"{key:12s} ilk 100: " + "/".join(f"{100 * curves['top100'][l]:.0f}" for l in (4, 8, 12, 16, 20, 23))
                         + "   medyan sıra: " + "/".join(f"{curves['median'][l]:.0f}" for l in (4, 8, 12, 16, 20, 23)))
        print(f"  {label:22s} " + f"\n  {'':22s} ".join(cells))
    return out


def criteria(results):
    rs = list(results.values())
    checks = []
    d = [100 * r[MEM_SUBJ]["region_excess"] for r in rs]
    checks.append((f"{MEM_SUBJ}: bölge > ülke içi şans", all(x > 0 for x in d), " / ".join(f"{x:+.0f}" for x in d)))
    d = [100 * (r[MEM_SUBJ]["region_excess"] - r[MEM_ALL]["region_excess"]) for r in rs]
    checks.append((f"{MEM_SUBJ} payı > {MEM_ALL} payı", all(x > 0 for x in d), " / ".join(f"{x:+.0f}" for x in d)))
    for label in [MEM_ALL, MEM_SUBJ]:
        old = [100 * min(r[label][k] for k in ("old_city_region", "old_city_country", "old_capitals")) for r in rs]
        checks.append((f"{label}: eski bilgi en az %99", all(o >= 99 for o in old), " / ".join(f"{o:.0f}" for o in old)))
    for name, ok, detail in checks:
        print(f"  [{'tuttu' if ok else 'TUTMADI'}] {name:45s} tohumlar: {detail}")
    return [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]


# --- Grafik -------------------------------------------------------------------

# Bölge sorusuna verilen cevabın türleri; "başka ülkede bölge" neredeyse hiç yok, "diğer"e katılıyor
KIND_STYLE = [("doğru", "#2a78d6", "doğru bölge", "#ffffff"), ("kendi şehri", "#e34948", "kişinin şehri", "#ffffff"),
              ("ülkede başka bölge", "#898781", "ülkenin başka bölgesi", "#ffffff"),
              ("bir ülke", "#c3c2b7", "ülke adı", "#0b0b0b"), ("diğer", "#e1e0d9", "diğer", "#0b0b0b")]


def columns(ax, frame, fig, groups, values, chance=None, label_for=MEM_SUBJ):
    """Deney 10'daki sütunlar: koşullar renkli, noktalar tek tohum. values(label, key) -> tohum değerleri."""
    S = d10
    xlim, ylim = (-0.6, len(groups) - 0.4), (0, 106)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    px = ((xlim[1] - xlim[0]) / (fig.get_figwidth() * fig.dpi * frame[2]),
          (ylim[1] - ylim[0]) / (fig.get_figheight() * fig.dpi * frame[3]))
    bar, gap = 20 * px[0], 3 * px[0]
    for j, label in enumerate(LABELS):
        color, filled, _ = S.STYLE[label]
        for i, (k, _) in enumerate(groups):
            vals = values(label, k)
            if not vals:
                continue
            x = i + (j - (len(LABELS) - 1) / 2) * (bar + gap) - bar / 2
            mean = float(np.mean(vals))
            if mean > 0:
                ax.add_patch(PathPatch(S.column_path(x, bar, mean, 4 * px[0], 4 * px[1]), zorder=2,
                                       fc=color if filled else S.SURFACE, ec="none" if filled else color,
                                       lw=0 if filled else 1.5))
            for v, dx in zip(vals, (-0.28, 0.0, 0.28)):
                ax.plot(x + bar * (0.5 + dx), v, "o", ms=4.4, mfc=S.INK2, mec=S.SURFACE, mew=1.1, zorder=3)
            if chance and k in chance:
                c = chance[k](label)
                ax.plot([x - 2 * px[0], x + bar + 2 * px[0]], [c, c], color=S.INK, lw=1.6, zorder=4, solid_capstyle="butt")
            if label == label_for:
                ax.text(x + bar / 2, max(vals + [mean]) + 2, f"{mean:.0f}", ha="center", va="bottom", fontsize=9,
                        color=S.INK, zorder=4)
    ax.set_xticks(range(len(groups)), [name for _, name in groups])


def plot(saved, path):
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    results = saved["results"]
    log = json.loads(ANSWERS.read_text())
    teshis_path = d8.OUT / "11_teshis.json"
    teshis = json.loads(teshis_path.read_text()) if teshis_path.exists() else {}
    fig = plt.figure(figsize=(16, 6.4), dpi=130, facecolor=S.SURFACE)
    fa, fb, fc = [0.05, 0.2, 0.39, 0.54], [0.555, 0.2, 0.19, 0.54], [0.81, 0.2, 0.175, 0.54]
    ax_a, ax_b, ax_c = (fig.add_axes(f, facecolor=S.SURFACE) for f in (fa, fb, fc))

    # (a) yeni kişiler
    def new_values(label, k):
        if k == "out_loud":
            where = {MEM_ALL: "her yer", MEM_SUBJ: "özne"}.get(label)
            return [100 * teshis[f"t{s} | bellek, {where}"]["out_loud"] for s in results
                    if where and f"t{s} | bellek, {where}" in teshis]
        return [100 * r[label][k] for r in results.values()]

    columns(ax_a, fa, fig, [("recall_new", "Soru-cevap:\nşehir"), ("twohop_latent", "İçinden:\nülke"),
                            ("region", "İçinden: bölge\n(ülke soruda)"), ("out_loud", "Sesli: önce şehir,\nsonra bölge")],
            new_values, chance={"region": lambda label: 100 * np.mean([r[label]["region_within"] for r in results.values()])})
    ax_a.set_title("Yeni kişiler: doğruluk", loc="left", fontsize=10.5, color=S.INK, pad=10)

    # (b) bölge sorusuna verilen cevabın türü (tohumlar ve iki kalıp birlikte)
    rows = LABELS[::-1]
    for y, label in enumerate(rows):
        kinds = [k for s in results for i in (1, 2) for k in log[f"t{s} | {label}"][f"bölge {i}"]["kinds"]]
        kinds = ["diğer" if k == "başka ülkede bölge" else k for k in kinds]
        left = 0.0
        for kind, color, _, ink in KIND_STYLE:
            share = 100 * kinds.count(kind) / len(kinds)
            if share > 0:
                ax_b.barh(y, share, left=left, height=0.62, color=color, edgecolor=S.SURFACE, linewidth=1.6, zorder=2)
                if share >= 9:
                    ax_b.text(left + share / 2, y, f"{share:.0f}", ha="center", va="center", fontsize=9, color=ink)
            left += share
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-0.6, len(rows) - 0.4)
    ax_b.set_yticks(range(len(rows)), [S.STYLE[label][2] if label != MEM_ORACLE else "aynı bellek, kâhin"
                                       for label in rows])
    ax_b.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax_b.set_title("Bölge sorusuna verilen cevap", loc="left", fontsize=10.5, color=S.INK, pad=10)
    ax_b.legend(handles=[Patch(fc=c, label=t) for _, c, t, _ in KIND_STYLE], loc="upper left",
                bbox_to_anchor=(-0.02, -0.1), ncol=3, frameon=False, fontsize=8.8, labelcolor=S.INK,
                handlelength=1.1, columnspacing=1.0)

    # (c) eski bilgi: yuva seçiminde arka plana giren cümleler ve girmeyen yeni kalıp
    columns(ax_c, fc, fig, [("old_city_country", "Şehir → ülke\n(arka planda)"),
                            ("old_capitals", "Başkent\n(arka planda)"), ("old_city_region", "Şehir → bölge\n(yeni kalıp)")],
            lambda label, k: [100 * r[label][k] for r in results.values() if k in r[label]])
    ax_c.set_title("Eski bilgi", loc="left", fontsize=10.5, color=S.INK, pad=10)

    for ax in (ax_a, ax_b, ax_c):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
    for ax in (ax_a, ax_c):
        for y in (25, 50, 75, 100):
            ax.axhline(y, color=S.GRID, lw=0.8, zorder=0)
        ax.spines["bottom"].set_color(S.BASELINE)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.tick_params(axis="y", colors=S.MUTED)
        ax.tick_params(axis="x", colors=S.INK2, pad=6)
    ax_b.spines["bottom"].set_visible(False)
    ax_b.tick_params(axis="x", colors=S.MUTED)
    ax_b.tick_params(axis="y", colors=S.INK2)
    handles = [Patch(fc=c if f else S.SURFACE, ec="none" if f else c, lw=0 if f else 1.5, label=t)
               for lab, (c, f, t) in S.STYLE.items() if lab in LABELS]
    handles += [Line2D([], [], marker="o", ls="none", ms=5, mfc=S.INK2, mec=S.SURFACE, label="tek tohum"),
                Line2D([], [], color=S.INK, lw=1.6, label="ülke içi şans")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.044, 0.875), ncol=7, frameon=False,
               fontsize=9.5, labelcolor=S.INK, handlelength=1.4, columnspacing=1.5)
    fig.text(0.05, 0.955, f"Deney 11: bölge testi ({len(results)} tohum, Qwen2.5-0.5B, bellek 4. katmanda)",
             fontsize=13.5, color=S.INK, weight="bold")
    fig.text(0.05, 0.917, "Öğretilen yalnızca şehir. Bölge sorusunda ülke veriliyor (\"In which region of Italy does X "
             "live?\"); yalnızca ülkeyi bilen bir model ülke içi şansı geçemez.", fontsize=9.5, color=S.INK2)
    fig.savefig(path, dpi=130, facecolor=S.SURFACE)


# --- Ana akış -----------------------------------------------------------------

def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        print(f"Grafik: {FIGURE}")
        return
    t0 = time.time()

    def stamp(msg):
        print(f"\n[{time.time() - t0:.0f} sn] {msg}", flush=True)

    tok, model = d8.load()
    cities, capitals = d8.probe(model, tok)
    pairs, outs, ok, known = probe_regions(model, tok, cities)
    usable = informative(known)
    if "--yokla" in sys.argv:
        rows = {}
        for (c, k), a, b, o1, o2 in zip(pairs, *ok, *outs):
            rows.setdefault(k, []).append(f"{c}{'✓' if a and b else '✗'} [{d8.cut(o1)} | {d8.cut(o2)}]")
        for k, row in rows.items():
            print(f"  {k:14s} " + "  ".join(row))
    del model
    d10.free_memory()
    background = ([d8.CITY_PROBES[0].format(city=c) for c, _ in cities]
                  + [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals])
    stamp(f"Bölgesini iki kalıpta da bildiği {len(known)} şehir; en az iki bölgeli ülkelerde {len(usable)} şehir, "
          f"{len({k for _, k in usable})} ülke, {len({REGIONS[c] for c, _ in usable})} bölge: "
          f"{dict(Counter(k for _, k in usable))}")
    if "--yokla" in sys.argv:
        return

    results, people, lenses, log = {}, {}, {}, {}
    for seed in SEEDS:
        people[seed], results[seed], lenses[seed] = run_seed(seed, cities, capitals, known, usable, background, log,
                                                             stamp)

    stamp("Özet: tohumların ortalaması (en düşük-en yüksek), yüzde")
    summarize(results)
    rng = np.random.default_rng(0)
    print("\n  Permütasyon testi (tohumlar ve iki kalıp birlikte; cevaplar ülke içinde karıştırılıyor):")
    perm = {}
    for label in LABELS:
        perm[label] = permutation(log, people, label, rng, n=200 if d8.TRIAL else 5000)
        print(f"  {label:22s} doğru {perm[label]['observed']}, karıştırınca ortalama {perm[label]['null_mean']:.1f}, "
              f"p = {perm[label]['p']:.4f}")
    print("\n  Ülke ülke (tohumlar ve iki kalıp birlikte): doğruluk / ülke içi şans (kişi):")
    countries = {label: by_country(log, people, label) for label in [MEM_ALL, MEM_SUBJ, MEM_ORACLE]}
    for label, rows in countries.items():
        print(f"  {label:22s} " + "  ".join(f"{k} %{100 * a:.0f}/%{100 * b:.0f} ({n})" for k, (a, b, n) in rows.items()))
    print("\n  Bölge doğruluğu, kişinin şehrini soru-cevapta söyleyebilmesine göre (tohumlar birlikte):")
    cond = {label: conditional(log, label) for label in LABELS}
    print("\n  Logit merceği (tohum ortalaması), katman 4/8/12/16/20/23:")
    lens_avg = lens_summary(lenses)
    print("\n  Koşudan önce yazılan ölçütler (puan):")
    checks = criteria(results)
    saved = {"seeds": SEEDS, "results": results, "lens": lenses, "lens_mean": lens_avg, "permutation": perm,
             "by_country": countries, "conditional": cond, "criteria": checks, "people": people,
             "known": known, "usable": usable}
    RESULTS.write_text(json.dumps(saved, ensure_ascii=False, indent=1))
    ANSWERS.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
