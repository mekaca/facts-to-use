# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 13: Çift yazım. Bellek hem şehri söyletebilir hem şehir üzerinden içinden düşündürebilir mi?

Deney 11: isme yazan bellek (bir sonraki kelime kaybıyla eğitilmiş) şehri söylüyor ama bölgeyi
içinden bulamıyor (%3). Deney 12: modelin "Note: Calgary" metninde şehir için oluşturduğu temsil
ismin son token'ına konunca bölge %44-63, ülke %76-88 bulunuyor; ama o zaman şehir söylenmiyor
(%23-27). Demek ki iki ayrı şey gerekiyor: çıktı çağrışımı (şehri söylemek) ve varlık bağlantısı
(şehir üzerinden düşünmek).

Bu deneyde 4. katmandaki bellek (yalnızca isim token'larına yazıyor, Deney 11'deki gibi) farklı
hedeflerle eğitiliyor:
  kelime             : her zamanki bir sonraki kelime kaybı (Deney 11'in belleği)
  kelime + temsil@4  : artı, ismin son token'ında 4. katmanın çıktısı şehrin "Note: {şehir}"
                       temsiline çekiliyor (kayıp ||h - t||² / ||t||², ağırlık 1)
  kelime + temsil@8  : aynısı 8. katmanın çıktısında (Deney 12'de en iyi pencere)
  yalnız temsil@8    : yalnızca temsil kaybı (öğrenilebilir bir yama)
Öğretilen veri değişmiyor: yalnızca "X lives in C." cümleleri. Bölge ya da ülke hiç öğretilmiyor;
temsil hedefi de modelin kendisinden geliyor. Her koşul sabit 200 adım (kayıplar farklı olduğu için
erken durdurma yok); aynı kişiler, aynı bellek anahtarları, aynı yuvalar. Kişiler ve şehirler
Deney 11'deki gibi, üç tohum. Ölçüm Deney 11'deki gibi (bellek her yerde açık), artı sesli bölge
iki adımı ve bölge sorusunda ismin temsilinin şehrin temsiline benzerliği (kosinüs, 4. ve 8. katman).

Koşudan önce yazılan ölçütler (üç tohumun hepsinde), kelime + temsil@8 için:
  1. içinden bölge (iki kalıbın ortalaması) ülke içi şansın en az 20 puan üstünde
  2. soru-cevapta şehir en az %50
  3. yeni kalıpla ölçülen eski bilgi (şehir → bölge) kelime koşulundan en fazla 5 puan düşük
1 ve 2 birlikte tutarsa tek bir bellek hem çıktı çağrışımını hem varlık bağlantısını taşıyabiliyor.

Çalıştırma: uv run --python 3.13 code/13_cift_yazim.py [--deneme] [--grafik]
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
import torch.nn.functional as F
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch

d8 = importlib.import_module("08_gercek_model")
d9 = importlib.import_module("09_ozneye_yaz")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")
d12 = importlib.import_module("12_yama")

DEVICE = d8.DEVICE
LAYER = d9.LAYER
SEEDS = d10.SEEDS
STEPS = 4 if d8.TRIAL else 200
LOG_EVERY = 2 if d8.TRIAL else 50
WEIGHT = 1.0
BEFORE, MAIN = "öncesi", "kelime + temsil@8"
CONDITIONS = {"kelime": (None, True), "kelime + temsil@4": (4, True), MAIN: (8, True),
              "yalnız temsil@8": (8, False)}  # (temsil kaybının katmanı, kelime kaybı var mı)
LABELS = [BEFORE] + list(CONDITIONS)
COT_REGION = ("Q: Where does Akira Tanaka live? A: Sacramento, which is in the region of California. "
              "Q: Where does Maria Rossi live? A: Faro, which is in the region of Algarve. Q: Where does {name} live? A:")
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, ANSWERS, FIGURE = (d8.OUT / f"13_sonuclar{SUFFIX}.json", d8.OUT / f"13_cevaplar{SUFFIX}.json",
                            d8.OUT / f"13_cift_yazim{SUFFIX}.png")


# --- Eğitim -------------------------------------------------------------------

def train(model, tok, memory, gate, data, sel, seed, rep_layer, use_ce, targets):
    """Deney 10'daki eğitim, sabit adımla. rep_layer verilirse ismin son token'ında o katmanın
    çıktısı targets'taki şehir temsiline çekiliyor."""
    rng = np.random.default_rng(seed)
    grad_mask = torch.zeros(d8.N_SLOTS, 1, device=DEVICE)
    grad_mask[sel] = 1.0
    opt = torch.optim.Adam([memory.values], lr=d8.LR_MEM)
    captured = {}
    handle = (model.model.layers[rep_layer].register_forward_hook(
        lambda m, i, o: captured.__setitem__("h", o[0] if isinstance(o, tuple) else o)) if rep_layer is not None else None)
    last = torch.tensor([where[-1] for _, _, where in data], device=DEVICE)
    model.train()
    try:
        for step in range(1, STEPS + 1):
            idx = rng.choice(len(data), min(d8.BATCH, len(data)), replace=False)
            ids, att, labels, mask = d9.collate(tok, data, idx, "özne")
            gate.mask = mask
            if use_ce:
                ce = model(input_ids=ids, attention_mask=att, labels=labels).loss
            else:
                model.model(input_ids=ids, attention_mask=att)
                ce = torch.zeros((), device=DEVICE)
            rel = torch.zeros((), device=DEVICE)
            if rep_layer is not None:
                rows = torch.as_tensor(idx, device=DEVICE)
                h = captured["h"][torch.arange(len(idx), device=DEVICE), last[rows]]
                t = targets[rows]
                rel = (((h - t) ** 2).sum(-1) / (t ** 2).sum(-1)).mean()
            opt.zero_grad()
            (ce + WEIGHT * rel).backward()
            memory.values.grad.mul_(grad_mask)
            opt.step()
            if step % LOG_EVERY == 0:
                model.eval()
                acc = d9.first_token_acc(model, tok, gate, data, "özne")
                model.train()
                print(f"      adım {step}: kelime kaybı {ce.item():.3f}, temsil kaybı {rel.item():.3f}, "
                      f"öğretilen kalıpta ilk token %{100 * acc:.0f}", flush=True)
    finally:
        if handle:
            handle.remove()
        model.eval()
        gate.mask = None
    return step


# --- Ölçüm --------------------------------------------------------------------

def out_loud_region(model, tok, gate, people):
    """Önce şehir, sonra aynı bağlamda "..., which is in the region of" -> bölge (Deney 11 teşhisi)."""
    names = [p["name"] for p in people]
    first = [COT_REGION.format(name=n) for n in names]
    said = [d8.cut(o) for o in d9.complete(model, tok, gate, first, names, "her yer")]
    outs = d9.complete(model, tok, gate, [f"{q} {c}, which is in the region of" for q, c in zip(first, said)],
                       names, "her yer", n=d11.N_REGION)
    step1 = np.array([c.lower() == p["city"].lower() for c, p in zip(said, people)])
    step2 = np.array([d11.region_correct(o, p["region"]) for o, p in zip(outs, people)])
    return {"out_loud_region": float((step1 & step2).mean()), "out_loud_step1": float(step1.mean())}


@torch.no_grad()
def similarity(model, tok, gate, people, states, city_index):
    """Bölge sorusunun soru-cevap kalıbında ismin son token'ının 4. ve 8. katman çıktısının,
    şehrin "Note: {şehir}" temsiline kosinüs benzerliği (bellek her yerde açık)."""
    prompts = [d12.fill(d11.LATENT_REGION[0], p) for p in people]
    names = [p["name"] for p in people]
    store, sims = {}, {4: [], 8: []}
    hooks = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: store.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in sims]
    try:
        for i in range(0, len(prompts), 64):
            batch = prompts[i:i + 64]
            enc = tok(batch, return_tensors="pt", padding=True, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            pos = torch.tensor([int(d11.name_tokens(offsets[r], enc["attention_mask"][r], t, n)[-1])
                                for r, (t, n) in enumerate(zip(batch, names[i:i + 64]))], device=DEVICE)
            gate.mask, gate.gen = torch.ones(enc["input_ids"].shape, device=DEVICE), True
            model(**enc.to(DEVICE))
            rows = torch.arange(len(batch), device=DEVICE)
            which = torch.tensor([city_index[p["city"]] for p in people[i:i + 64]], device=DEVICE)
            for l in sims:
                sims[l] += F.cosine_similarity(store[l][rows, pos], states[l][which], dim=-1).tolist()
    finally:
        for h in hooks:
            h.remove()
        gate.mask, gate.gen = None, True
    return {f"cos_{l}": float(np.mean(v)) for l, v in sims.items()}


# --- Tohum --------------------------------------------------------------------

def run_seed(seed, cities, capitals, known, usable, background, log, stamp):
    people = d8.make_people(np.random.default_rng(seed), usable)
    for p in people:
        p["region"] = d11.REGIONS[p["city"]]
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    data = d9.training_examples(tok, people)
    per_person = len(d8.TRAIN_TEMPLATES) * len(d9.PREFIXES)  # training_examples sırası: kişi, kalıp, giriş
    unique = sorted({p["city"] for p in people})
    city_index = {c: i for i, c in enumerate(unique)}
    states = d12.last_states(model, tok, [f"Note: {c}" for c in unique])  # katman x şehir x boyut, bellek yokken
    example_city = torch.tensor([city_index[p["city"]] for p in people for _ in range(per_person)], device=DEVICE)
    assert len(example_city) == len(data)
    stamp(f"Tohum {seed}: {len(people)} kişi, {len(data)} eğitim cümlesi, {len(unique)} şehir; ilk kişi {people[0]}")
    results = {}
    unattached = d9.Gate()

    def measure(label, gate, steps=None):
        tag = f"t{seed} | {label}"
        print(f"\n  Ölçüm: {tag}", flush=True)
        res = d9.evaluate(model, tok, gate, people, cities, capitals, "her yer", log, tag)
        res.update(d11.region_eval(model, tok, gate, people, known, "her yer", log, tag))
        kinds = log[tag]["bölge 1"]["kinds"] + log[tag]["bölge 2"]["kinds"]
        res["region_city"] = kinds.count("kendi şehri") / len(kinds)
        res.update(out_loud_region(model, tok, gate, people))
        res.update(similarity(model, tok, gate, people, states, city_index))
        res["steps"] = steps
        print(f"  {tag}: sesli bölge %{100 * res['out_loud_region']:.0f}, bölge sorusunda şehir "
              f"%{100 * res['region_city']:.0f}, kosinüs 4. katman {res['cos_4']:.2f}, 8. katman {res['cos_8']:.2f}",
              flush=True)
        results[label] = res

    measure(BEFORE, unattached)
    mem_seed = d8.SEED + LAYER + 1000 * seed
    sel = None
    for label, (rep_layer, use_ce) in CONDITIONS.items():
        stamp(f"Tohum {seed}: {label}")
        memory, gate, handle = d10.attach(model, mem_seed)
        memory.center.copy_(d8.mlp_inputs_mean(model, tok, LAYER, background))
        if sel is None:  # yuvalar kayba bağlı değil, bütün koşullarda aynı
            sel = d9.select_slots(model, tok, memory, gate, data, "özne", background)
        targets = states[rep_layer][example_city] if rep_layer is not None else None
        steps = train(model, tok, memory, gate, data, sel, seed, rep_layer, use_ce, targets)
        stamp(f"Eğitildi ({steps} adım)")
        if not d8.TRIAL:
            name = label.replace(" + ", "_").replace(" ", "_").replace("@", "")
            torch.save({"layer": LAYER, "seed": mem_seed, "loss": label, "steps": steps, "selected": sel.cpu(),
                        "values_selected": memory.values.detach()[sel].cpu(), "center": memory.center.cpu(),
                        "people": people}, d8.OUT / "modeller" / f"13_bellek_t{seed}_{name}.pt")
        measure(label, gate, steps)
        handle.remove()
        del memory, gate
        d10.free_memory()
    del model
    d10.free_memory()
    return people, results


# --- Rapor --------------------------------------------------------------------

SUMMARY = [("recall_new", "soru-cevap"), ("recall_trained", "öğretilen"), ("twohop_latent", "ülke içinden"),
           ("region", "bölge içinden"), ("region_within", "ülke içi şans"), ("region_city", "bölgede şehir"),
           ("out_loud_region", "sesli bölge"), ("cos_4", "kos. 4"), ("cos_8", "kos. 8"),
           ("old_city_region", "eski ş→bölge"), ("old_city_country", "eski ş→ü"), ("old_capitals", "eski başk.")]


def summarize(results):
    """Her hücre: tohumların ortalaması (en düşük-en yüksek); kosinüs dışındakiler yüzde."""
    print(f"  {'':20s}" + "".join(f"{name:>14s}" for _, name in SUMMARY))
    for label in LABELS:
        cells = []
        for k, _ in SUMMARY:
            scale = 1 if k.startswith("cos") else 100
            vals = [scale * r[label][k] for r in results.values()]
            fmt = ".2f" if k.startswith("cos") else ".0f"
            cells.append(f"{np.mean(vals):{fmt}} ({min(vals):{fmt}}-{max(vals):{fmt}})")
        print(f"  {label:20s}" + "".join(f"{c:>14s}" for c in cells))


def criteria(results):
    rs = list(results.values())
    excess = [100 * r[MAIN]["region_excess"] for r in rs]
    recall = [100 * r[MAIN]["recall_new"] for r in rs]
    drop = [100 * (r["kelime"]["old_city_region"] - r[MAIN]["old_city_region"]) for r in rs]
    checks = [(f"{MAIN}: bölge ≥ ülke içi şans + 20", all(x >= 20 for x in excess), " / ".join(f"{x:+.0f}" for x in excess)),
              (f"{MAIN}: soru-cevapta şehir ≥ %50", all(x >= 50 for x in recall), " / ".join(f"{x:.0f}" for x in recall)),
              (f"{MAIN}: eski şehir → bölge, kelimeden en çok 5 puan düşük", all(x <= 5 for x in drop),
               " / ".join(f"{x:+.0f}" for x in drop))]
    for name, ok, detail in checks:
        print(f"  [{'tuttu' if ok else 'TUTMADI'}] {name:55s} tohumlar: {detail}")
    return [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]


# --- Grafik -------------------------------------------------------------------

STYLE = {BEFORE: ("#c3c2b7", "öncesi (eğitimsiz)"), "kelime": ("#1baf7a", "kelime (Deney 11'in belleği)"),
         "kelime + temsil@4": ("#2a78d6", "kelime + temsil, 4. katman"), MAIN: ("#eb6834", "kelime + temsil, 8. katman"),
         "yalnız temsil@8": ("#6250d6", "yalnız temsil, 8. katman")}
GROUPS = [("recall_new", "Soru-cevap:\nşehir"), ("twohop_latent", "İçinden:\nülke"),
          ("region", "İçinden: bölge\n(ülke soruda)"), ("out_loud_region", "Sesli: önce şehir,\nsonra bölge"),
          ("old_city_region", "Eski bilgi: şehir → bölge\n(yeni kalıp)")]


def plot(saved, path):
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    results = saved["results"]
    log = json.loads(ANSWERS.read_text())
    fig = plt.figure(figsize=(16, 6.4), dpi=130, facecolor=S.SURFACE)
    fa, fb = [0.05, 0.2, 0.55, 0.54], [0.72, 0.2, 0.26, 0.54]
    ax, axb = fig.add_axes(fa, facecolor=S.SURFACE), fig.add_axes(fb, facecolor=S.SURFACE)

    # (a) doğruluk
    xlim, ylim = (-0.6, len(GROUPS) - 0.4), (0, 106)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    px = ((xlim[1] - xlim[0]) / (fig.get_figwidth() * fig.dpi * fa[2]),
          (ylim[1] - ylim[0]) / (fig.get_figheight() * fig.dpi * fa[3]))
    bar, gap = 18 * px[0], 3 * px[0]
    for j, label in enumerate(LABELS):
        color = STYLE[label][0]
        for i, (k, _) in enumerate(GROUPS):
            vals = [100 * r[label][k] for r in results.values()]
            x = i + (j - (len(LABELS) - 1) / 2) * (bar + gap) - bar / 2
            mean = float(np.mean(vals))
            if mean > 0:
                ax.add_patch(PathPatch(S.column_path(x, bar, mean, 4 * px[0], 4 * px[1]), fc=color, ec="none", zorder=2))
            for v, dx in zip(vals, (-0.28, 0.0, 0.28)):
                ax.plot(x + bar * (0.5 + dx), v, "o", ms=4.2, mfc=S.INK2, mec=S.SURFACE, mew=1.0, zorder=3)
            if k == "region":
                c = 100 * float(np.mean([r[label]["region_within"] for r in results.values()]))
                ax.plot([x - 2 * px[0], x + bar + 2 * px[0]], [c, c], color=S.INK, lw=1.6, zorder=4, solid_capstyle="butt")
            if label in ("kelime", MAIN):
                ax.text(x + bar / 2, max(vals + [mean]) + 2, f"{mean:.0f}", ha="center", va="bottom", fontsize=8.5,
                        color=S.INK, zorder=4)
    ax.set_xticks(range(len(GROUPS)), [name for _, name in GROUPS])
    ax.set_title("Yeni kişiler ve eski bilgi: doğruluk", loc="left", fontsize=10.5, color=S.INK, pad=10)
    for y in (25, 50, 75, 100):
        ax.axhline(y, color=S.GRID, lw=0.8, zorder=0)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])

    # (b) bölge sorusuna verilen cevabın türü (tohumlar ve iki kalıp birlikte)
    rows = LABELS[::-1]
    for y, label in enumerate(rows):
        kinds = [k for s in results for i in (1, 2) for k in log[f"t{s} | {label}"][f"bölge {i}"]["kinds"]]
        kinds = ["diğer" if k == "başka ülkede bölge" else k for k in kinds]
        left = 0.0
        for kind, color, _, ink in d11.KIND_STYLE:
            share = 100 * kinds.count(kind) / len(kinds)
            if share > 0:
                axb.barh(y, share, left=left, height=0.62, color=color, edgecolor=S.SURFACE, linewidth=1.6, zorder=2)
                if share >= 9:
                    axb.text(left + share / 2, y, f"{share:.0f}", ha="center", va="center", fontsize=9, color=ink)
            left += share
    axb.set_xlim(0, 100)
    axb.set_ylim(-0.6, len(rows) - 0.4)
    axb.set_yticks(range(len(rows)), [STYLE[label][1].split(" (")[0] for label in rows])
    axb.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    axb.set_title("Bölge sorusuna verilen cevap", loc="left", fontsize=10.5, color=S.INK, pad=10)
    axb.legend(handles=[Patch(fc=c, label=t) for _, c, t, _ in d11.KIND_STYLE], loc="upper left",
               bbox_to_anchor=(-0.02, -0.1), ncol=3, frameon=False, fontsize=8.8, labelcolor=S.INK,
               handlelength=1.1, columnspacing=1.0)

    for a in (ax, axb):
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.tick_params(length=0, labelsize=9)
    ax.spines["bottom"].set_color(S.BASELINE)
    ax.tick_params(axis="y", colors=S.MUTED)
    ax.tick_params(axis="x", colors=S.INK2, pad=6)
    axb.spines["bottom"].set_visible(False)
    axb.tick_params(axis="x", colors=S.MUTED)
    axb.tick_params(axis="y", colors=S.INK2)
    handles = [Patch(fc=c, label=t) for c, t in STYLE.values()]
    handles += [Line2D([], [], marker="o", ls="none", ms=5, mfc=S.INK2, mec=S.SURFACE, label="tek tohum"),
                Line2D([], [], color=S.INK, lw=1.6, label="ülke içi şans")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.044, 0.875), ncol=7, frameon=False,
               fontsize=9.3, labelcolor=S.INK, handlelength=1.3, columnspacing=1.3)
    fig.text(0.05, 0.955, f"Deney 13: çift yazım ({len(results)} tohum, Qwen2.5-0.5B, bellek 4. katmanda, isim token'larına)",
             fontsize=13.5, color=S.INK, weight="bold")
    fig.text(0.05, 0.917, "Öğretilen yalnızca şehir. Temsil kaybı ismin son token'ını, modelin \"Note: Calgary\" "
             "okurken oluşturduğu şehir temsiline çekiyor; bölge ve ülke hiç öğretilmiyor.", fontsize=9.5, color=S.INK2)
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
    _, _, _, known = d11.probe_regions(model, tok, cities)
    usable = d11.informative(known)
    del model
    d10.free_memory()
    background = ([d8.CITY_PROBES[0].format(city=c) for c, _ in cities]
                  + [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals])
    stamp(f"{len(usable)} şehir, {len({k for _, k in usable})} ülke; tohumlar {SEEDS}, {STEPS} adım")
    results, people, log = {}, {}, {}
    for seed in SEEDS:
        people[seed], results[seed] = run_seed(seed, cities, capitals, known, usable, background, log, stamp)

    stamp("Özet: tohumların ortalaması (en düşük-en yüksek)")
    summarize(results)
    print("\n  Koşudan önce yazılan ölçütler (puan):")
    checks = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": SEEDS, "steps": STEPS, "weight": WEIGHT, "results": results,
                                   "criteria": checks, "people": people}, ensure_ascii=False, indent=1))
    ANSWERS.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
