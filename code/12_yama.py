# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 12: Yama testi. Şehrin kendi temsili ismin üstüne konunca model bölgeyi içinden bulabiliyor mu?

Deney 11: isme yazan bellek kişinin şehrini biliyor (soru-cevap %70, sesli bölge %68), ama bölge
içinden sorulunca şehri söylüyor (%59-71) ve bölgeyi bulamıyor (%3). Hipotez: bellek bilgiyi bir
çıktı çağrışımı olarak saklıyor ("bu isimden sonra Calgary de"), modelin kendi bilgi devrelerinin
açabileceği bir varlık temsili olarak değil. Model bir şehri girdi token'ı olarak okuduğunda,
erken katmanlarda o token'ın temsiline bölge ve ülke gibi özellikler ekleniyor.

Test (eğitim yok, bellek yok): modelin bir şehri okurken oluşturduğu temsil, L. katmanın
çıktısında, sorudaki kişinin isminin son token'ına yapıştırılıyor. Kaynak iki türlü:
  bağlamsız : "Note: {şehir}" metninde şehrin son token'ı (bir belleğin yazabileceği türden)
  bağlamlı  : aynı soru, isim yerine şehirle; şehrin son token'ı (üst sınır)
Ölçülen: içinden bölge (ülke soruda, Deney 11'in iki kalıbı) ve içinden ülke (Deney 08'in iki
kalıbı) doğruluğu, şehri söyleme oranı, ülke içi şans. Karşılaştırma: yamasız (kişi
bilinmiyor), şehir bağlamda yazılı ("X lives in Milan." sorudan önce), Deney 11'in belleği.
Kişiler Deney 11'deki gibi (aynı 37 şehir, üç tohum); tohum yalnızca kişileri değiştiriyor.

Koşudan önce yazılan ölçütler (üç tohumun hepsinde):
  1. Bağlamsız şehir temsili 4. katmanın çıktısına yapıştırılınca içinden bölge doğruluğu
     (iki kalıbın ortalaması) ülke içi şansın en az 20 puan üstünde.
  2. Aynı koşulda içinden ülke doğruluğu en az %50.
Okuma: 1 tutarsa biçim hipotezi güçlenir (bellek şehrin temsilini yazmalı). 1 yalnızca daha erken
katmanlarda tutuyorsa bellek daha erken yazmalı. Hiçbir katmanda tutmuyorsa sınır, modelin içinden
ikinci adımı atabilmesinin kendisinde.

Çalıştırma: uv run --python 3.13 code/12_yama.py [--deneme] [--grafik]
"""
import importlib
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

d8 = importlib.import_module("08_gercek_model")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")

DEVICE = d8.DEVICE
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
LAYERS = [0, 4, 12] if d8.TRIAL else list(range(0, 24, 2))
MEM_LAYER = 4
TEMPLATES = {"bölge 1": d11.LATENT_REGION[0], "bölge 2": d11.LATENT_REGION[1],
             "ülke 1": d8.LATENT[0], "ülke 2": d8.LATENT[1]}
SOURCES = ["bağlamsız", "bağlamlı"]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"12_sonuclar{SUFFIX}.json", d8.OUT / f"12_yama{SUFFIX}.png"


def fill(tpl, p, name=None):
    return tpl.format(name=name or p["name"], country=d11.THE.get(p["country"], p["country"]))


@torch.no_grad()
def last_states(model, tok, texts):
    """Her katmanın çıktısında metnin son token'ının temsili (katman x metin x boyut)."""
    store, chunks = [], []
    hooks = [layer.register_forward_hook(lambda m, i, o: store.append((o[0] if isinstance(o, tuple) else o)[:, -1]))
             for layer in model.model.layers]
    try:
        for i in range(0, len(texts), 64):
            store.clear()
            model(**tok(texts[i:i + 64], return_tensors="pt", padding=True).to(DEVICE))
            chunks.append(torch.stack(store))
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(chunks, dim=1)


@torch.no_grad()
def complete_patched(model, tok, prompts, names, layer=None, vectors=None, n=6):
    """Açgözlü üretim. layer verilirse istem geçişinde o katmanın çıktısında ismin son token'ı
    vectors'taki temsille değiştiriliyor; üretilen token'lara dokunulmuyor."""
    outs, current = [], {}

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:
            h[torch.arange(h.shape[0], device=DEVICE), current["pos"]] = current["vec"]
        return output

    handle = model.model.layers[layer].register_forward_hook(hook) if layer is not None else None
    try:
        for i in range(0, len(prompts), 64):
            batch = prompts[i:i + 64]
            enc = tok(batch, return_tensors="pt", padding=True, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            current["pos"] = torch.tensor([int(d11.name_tokens(offsets[r], enc["attention_mask"][r], t, nm)[-1])
                                           for r, (t, nm) in enumerate(zip(batch, names[i:i + 64]))], device=DEVICE)
            if layer is not None:
                current["vec"] = vectors[i:i + 64].to(DEVICE)
            enc = enc.to(DEVICE)
            gen = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    finally:
        if handle:
            handle.remove()
    return outs


def score(key, outs, people):
    """Doğruluk, şehri söyleme oranı ve şans (bölgede ülke içi, ülkede çıktı dağılımına göre)."""
    if key.startswith("bölge"):
        ok = [d11.region_correct(o, p["region"]) for o, p in zip(outs, people)]
        chance = d11.within_country_chance(outs, people)
    else:
        ok = [d8.correct(o, p["country"]) for o, p in zip(outs, people)]
        chance = float(np.mean([np.mean([d8.correct(o, q["country"]) for q in people]) for o in outs]))
    return {"acc": float(np.mean(ok)), "chance": chance,
            "city": float(np.mean([d8.correct(o, p["city"]) for o, p in zip(outs, people)]))}


def run_seed(model, tok, seed, usable, samples, stamp):
    people = d8.make_people(np.random.default_rng(seed), usable)
    for p in people:
        p["region"] = d11.REGIONS[p["city"]]
    names = [p["name"] for p in people]
    res = {"yamasız": {}, "bağlamda": {}, **{s: {} for s in SOURCES}}
    free = last_states(model, tok, [f"Note: {p['city']}" for p in people])
    for key, tpl in TEMPLATES.items():
        n = d11.N_REGION if key.startswith("bölge") else 6
        prompts = [fill(tpl, p) for p in people]
        res["yamasız"][key] = score(key, complete_patched(model, tok, prompts, names, n=n), people)
        told = [f"{p['name']} lives in {p['city']}. " + q for p, q in zip(people, prompts)]
        res["bağlamda"][key] = score(key, complete_patched(model, tok, told, names, n=n), people)
        bound = [fill(tpl, p, name=p["city"]) for p in people]
        matched = last_states(model, tok, [b[:b.rfind(p["city"]) + len(p["city"])] for b, p in zip(bound, people)])
        for source, states in [("bağlamsız", free), ("bağlamlı", matched)]:
            for layer in LAYERS:
                outs = complete_patched(model, tok, prompts, names, layer, states[layer], n=n)
                res[source].setdefault(str(layer), {})[key] = score(key, outs, people)
                samples[f"t{seed} | {source} | {layer} | {key}"] = [(p["city"], d8.cut(o)) for p, o in
                                                                     zip(people[:8], outs[:8])]
        stamp(f"Tohum {seed}, {key}: yamasız %{100 * res['yamasız'][key]['acc']:.0f}, bağlamda "
              f"%{100 * res['bağlamda'][key]['acc']:.0f}; bağlamsız yama katman katman "
              + " ".join(f"{l}:%{100 * res['bağlamsız'][str(l)][key]['acc']:.0f}" for l in LAYERS))
    return people, res


# --- Rapor --------------------------------------------------------------------

def mean_over(results, source, layer, kind, metric):
    """Tohumların ve aynı türden iki kalıbın ortalaması."""
    keys = [k for k in TEMPLATES if k.startswith(kind)]
    rows = [r[source][layer] if layer is not None else r[source] for r in results.values()]
    return [float(np.mean([row[k][metric] for k in keys])) for row in rows]


def summarize(results):
    for kind in ("bölge", "ülke"):
        print(f"\n  İçinden {kind} (iki kalıbın ortalaması, tohum ortalaması; parantezde şans, köşelide şehri söyleme):")
        for ref in ("yamasız", "bağlamda"):
            acc, ch, city = (np.mean(mean_over(results, ref, None, kind, m)) for m in ("acc", "chance", "city"))
            print(f"    {ref:10s} %{100 * acc:.0f} (%{100 * ch:.0f}) [%{100 * city:.0f}]")
        for source in SOURCES:
            cells = []
            for layer in LAYERS:
                acc, ch, city = (np.mean(mean_over(results, source, str(layer), kind, m)) for m in ("acc", "chance", "city"))
                cells.append(f"{layer}: %{100 * acc:.0f} (%{100 * ch:.0f}) [%{100 * city:.0f}]")
            print(f"    {source:10s} " + "  ".join(cells))


def criteria(results):
    layer = str(MEM_LAYER)
    excess = [100 * (a - c) for a, c in zip(mean_over(results, "bağlamsız", layer, "bölge", "acc"),
                                            mean_over(results, "bağlamsız", layer, "bölge", "chance"))]
    country = [100 * a for a in mean_over(results, "bağlamsız", layer, "ülke", "acc")]
    checks = [("bağlamsız, 4. katman: bölge ≥ ülke içi şans + 20", all(x >= 20 for x in excess),
               " / ".join(f"{x:+.0f}" for x in excess)),
              ("bağlamsız, 4. katman: ülke ≥ %50", all(x >= 50 for x in country), " / ".join(f"{x:.0f}" for x in country))]
    for name, ok, detail in checks:
        print(f"  [{'tuttu' if ok else 'TUTMADI'}] {name:45s} tohumlar: {detail}")
    return [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]


# --- Grafik -------------------------------------------------------------------

def deney11_reference():
    """Deney 11'in isme yazan belleği (gerçekçi ölçüm): bölge, ülke ve bölge sorusunda şehir."""
    path, answers = d8.OUT / "11_sonuclar.json", d8.OUT / "11_cevaplar.json"
    if not (path.exists() and answers.exists()):
        return None
    saved, log = json.loads(path.read_text()), json.loads(answers.read_text())
    rs = saved["results"].values()
    kinds = [k for s in saved["seeds"] for i in (1, 2) for k in log[f"t{s} | bellek, özne"][f"bölge {i}"]["kinds"]]
    return {"bölge acc": 100 * np.mean([r["bellek, özne"]["region"] for r in rs]),
            "ülke acc": 100 * np.mean([r["bellek, özne"]["twohop_latent"] for r in rs]),
            "bölge city": 100 * kinds.count("kendi şehri") / len(kinds)}


def plot(saved, path):
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    results = saved["results"]
    layers = sorted(int(l) for l in next(iter(results.values()))["bağlamsız"])
    ref11 = deney11_reference()
    colors = {"bağlamsız": "#2a78d6", "bağlamlı": "#eb6834"}
    fig = plt.figure(figsize=(16, 6.0), dpi=130, facecolor=S.SURFACE)
    frames = [[0.05, 0.14, 0.27, 0.58], [0.38, 0.14, 0.27, 0.58], [0.71, 0.14, 0.27, 0.58]]
    panels = [("bölge", "acc", "İçinden bölge doğruluğu (ülke soruda)"), ("ülke", "acc", "İçinden ülke doğruluğu"),
              ("bölge", "city", "Bölge sorusuna kişinin şehrini söyleme")]
    for frame, (kind, metric, title) in zip(frames, panels):
        ax = fig.add_axes(frame, facecolor=S.SURFACE)
        for ref, color, text in [("bağlamda", S.INK2, "şehir bağlamda yazılı"), ("yamasız", S.MUTED, "yamasız")]:
            v = 100 * np.mean(mean_over(results, ref, None, kind, metric))
            ax.axhline(v, color=color, lw=1.0, zorder=1)
            ax.text(layers[-1], v + 1.5, f"{text} {v:.0f}", ha="right", va="bottom", fontsize=8.5, color=S.INK2)
        for source in SOURCES:
            vals = 100 * np.array([np.mean(mean_over(results, source, str(l), kind, metric)) for l in layers])
            ax.plot(layers, vals, color=colors[source], lw=1.6, marker="o", ms=4.4, mec=S.SURFACE, mew=1.1, zorder=3)
            if kind == "bölge" and metric == "acc":
                chance = 100 * np.array([np.mean(mean_over(results, source, str(l), kind, "chance")) for l in layers])
                ax.plot(layers, chance, color=colors[source], lw=0.9, alpha=0.45, zorder=2)
        if ref11:
            ax.plot(MEM_LAYER, ref11[f"{kind} {metric}"], marker="D", ms=6, color=S.INK, mec=S.SURFACE, mew=1.1, zorder=4)
        ax.axvline(MEM_LAYER, color=S.BASELINE, lw=0.8, zorder=0)
        ax.set_xlim(layers[0] - 0.6, layers[-1] + 0.6)
        ax.set_ylim(0, 106)
        ax.set_xticks(layers)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_xlabel("yapıştırılan katman", fontsize=9, color=S.INK2)
        ax.set_title(title, loc="left", fontsize=10.5, color=S.INK, pad=10)
        for y in (25, 50, 75, 100):
            ax.axhline(y, color=S.GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(S.BASELINE)
        ax.tick_params(length=0, labelsize=9)
        ax.tick_params(axis="y", colors=S.MUTED)
        ax.tick_params(axis="x", colors=S.INK2)
    handles = [Line2D([], [], color=colors["bağlamsız"], lw=1.6, marker="o", ms=5, mec=S.SURFACE,
                      label="yama: \"Note: Milan\" içindeki şehir temsili"),
               Line2D([], [], color=colors["bağlamlı"], lw=1.6, marker="o", ms=5, mec=S.SURFACE,
                      label="yama: aynı soruda isim yerine şehir"),
               Line2D([], [], color=S.INK2, lw=0.9, alpha=0.6, label="ince çizgi: ülke içi şans"),
               Line2D([], [], marker="D", ls="none", ms=6, color=S.INK, mec=S.SURFACE, label="Deney 11 belleği (4. katman)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.044, 0.865), ncol=4, frameon=False,
               fontsize=9.5, labelcolor=S.INK, handlelength=1.8, columnspacing=1.8)
    fig.text(0.05, 0.955, f"Deney 12: yama testi (Qwen2.5-0.5B, eğitim yok, {len(results)} tohum × "
             f"{len(saved['people'][next(iter(saved['people']))])} kişi)", fontsize=13.5, color=S.INK, weight="bold")
    fig.text(0.05, 0.917, "Şehrin temsili, seçilen katmanın çıktısında sorudaki kişinin isminin son token'ına "
             "yapıştırılıyor; model kişiyi tanımıyor, şehir yalnızca bu temsille geliyor.", fontsize=9.5, color=S.INK2)
    fig.savefig(path, dpi=130, facecolor=S.SURFACE)


# --- Ana akış -----------------------------------------------------------------

def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        print(f"Grafik: {FIGURE}")
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:.0f} sn] {msg}", flush=True)

    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    cities, _ = d8.probe(model, tok)
    _, _, _, known = d11.probe_regions(model, tok, cities)
    usable = d11.informative(known)
    stamp(f"{len(usable)} şehir, {len({k for _, k in usable})} ülke; tohumlar {SEEDS}, katmanlar {LAYERS}")
    results, people, samples = {}, {}, {}
    for seed in SEEDS:
        people[seed], results[seed] = run_seed(model, tok, seed, usable, samples, stamp)

    stamp("Özet")
    summarize(results)
    print("\n  Örnek (şehir, cevap), tohum 0, bağlamsız yama, 4. katman:")
    for key in TEMPLATES:
        print(f"    {key}: {samples.get(f't{SEEDS[0]} | bağlamsız | {MEM_LAYER} | {key}')}")
    print("\n  Koşudan önce yazılan ölçütler (puan):")
    checks = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": SEEDS, "layers": LAYERS, "results": results, "criteria": checks,
                                   "samples": samples, "people": people}, ensure_ascii=False, indent=1))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
