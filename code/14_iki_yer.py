# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 14: İki yere yaz. Varlık bağlantısı ve çıktı çağrışımı ayrı yerlere yazılınca ikisi birlikte tutuyor mu?

Deney 13: tek bir bellekte bir ödünleşim var. İsim şehrin temsiline yaklaştıkça model içinden
bölgeyi buluyor (yalnız temsil: %38, şans %14) ama soru-cevapta şehri söyleyemiyor (%19);
yalnız kelime kaybıyla tersi (şehir %82, bölge %2). Hipotez: iki yazım aynı yeri paylaştığı için
yarışıyor. Bu deneyde iki ayrı bellek var:
  B (bağlantı) : 4. katmanda, yalnızca ismin son token'ına yazıyor; yalnızca temsil kaybıyla
                 (son token'ın 8. katman çıktısı -> şehrin "Note: {şehir}" temsili) eğitiliyor,
                 sonra donduruluyor.
  Ç (çıktı)    : B açıkken yalnızca bir sonraki kelime kaybıyla eğitiliyor. Üç yerde deneniyor:
       Ç@4 : 4. katmanda, ismin son token'ı dışındaki isim token'larında (token ayrımı)
       Ç@12: 12. katmanda, isim token'larında (derinlik ayrımı; yama penceresinin kapandığı yer)
       Ç@16: 16. katmanda, isim token'larında (daha derin)
Her bellek 200 adım; kişiler, şehirler, tohumlar Deney 11-13'teki gibi. Deney 13'ün "kelime" ve
"yalnız temsil@8" bellekleri karşılaştırma olarak dosyadan okunuyor (aynı kişiler ve tohumlar).
Ölçüm Deney 13'teki gibi; iki bellek de ölçümde her yerde açık (gerçekçi).

Koşudan önce yazılan ölçütler: bir ayrım, üç tohumun hepsinde
  1. soru-cevapta şehri en az %60 söylüyor ve
  2. içinden bölgede ülke içi şansın en az 20 puan üstünde ise "işe yarıyor" sayılıyor.
Hipotez, üç ayrımdan en az biri işe yararsa destekleniyor. Ek olarak (ikincil): işe yarayan ayrımda
yeni kalıpla ölçülen eski bilgi (şehir → bölge) en az %85 (Deney 13'teki kelime belleğinin düzeyi).

Çalıştırma: uv run --python 3.13 code/14_iki_yer.py [--deneme] [--grafik]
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
from matplotlib.patches import Patch, PathPatch

d8 = importlib.import_module("08_gercek_model")
d9 = importlib.import_module("09_ozneye_yaz")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")
d12 = importlib.import_module("12_yama")
d13 = importlib.import_module("13_cift_yazim")

DEVICE = d8.DEVICE
SEEDS = d10.SEEDS
STEPS = d13.STEPS
LOG_EVERY = d13.LOG_EVERY
LINK_LAYER, TARGET_LAYER = 4, 8
BEFORE, LINK = "öncesi", "B"
VARIANTS = {"B + Ç@4": (4, "son hariç"), "B + Ç@12": (12, "isim"), "B + Ç@16": (16, "isim")}  # (katman, konum)
LABELS = [BEFORE, LINK] + list(VARIANTS)
WHERE = {"isim": lambda w: w, "son": lambda w: w[-1:], "son hariç": lambda w: w[:-1] or w[-1:]}
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, ANSWERS, FIGURE = (d8.OUT / f"14_sonuclar{SUFFIX}.json", d8.OUT / f"14_cevaplar{SUFFIX}.json",
                            d8.OUT / f"14_iki_yer{SUFFIX}.png")


# --- İki bellek -----------------------------------------------------------------

class Gates:
    """Ölçüm fonksiyonları tek bir kapı bekliyor; bu nesne mask ve gen ayarını bütün kapılara iletiyor."""

    def __init__(self, *gates):
        object.__setattr__(self, "gates", gates)

    def __setattr__(self, key, value):
        for g in self.gates:
            setattr(g, key, value)

    def __getattr__(self, key):
        return getattr(self.gates[0], key)


def attach(model, layer, mem_seed):
    """Deney 10'daki bellek, istenen katmanın MLP'sine."""
    memory = d8.Memory(model.config.hidden_size, mem_seed).to(DEVICE)
    gate = d9.Gate()

    def hook(module, inputs, output):
        out = memory(inputs[0])
        if gate.mask is None:
            return output + out
        if inputs[0].shape[1] == 1:
            return output + out if gate.gen else output
        return output + out * gate.mask.unsqueeze(-1)

    return memory, gate, model.model.layers[layer].mlp.register_forward_hook(hook)


def batch(tok, data, idx):
    """Sağa dolgulu yığın ve her satırın isim token'ları."""
    seqs = [data[i] for i in idx]
    width = max(len(s) for s, _, _ in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id)
    att = torch.zeros((len(seqs), width), dtype=torch.long)
    labels = torch.full((len(seqs), width), -100)
    for row, (s, start, _) in enumerate(seqs):
        ids[row, :len(s)] = torch.tensor(s)
        att[row, :len(s)] = 1
        labels[row, start:len(s)] = torch.tensor(s[start:])
    return ids.to(DEVICE), att.to(DEVICE), labels.to(DEVICE), [where for _, _, where in seqs]


def set_masks(gates, wheres, width):
    """gates: [(kapı, konum türü)]; her kapıya o türden konumların maskesi."""
    for gate, part in gates:
        mask = torch.zeros((len(wheres), width), device=DEVICE)
        for row, where in enumerate(wheres):
            mask[row, WHERE[part](where)] = 1
        gate.mask = mask


@torch.no_grad()
def select_slots(model, tok, memory, gates, data, background):
    """Deney 08'deki TF-IDF: yeni verinin, eğitimde açık olduğu konumlarda arka plana göre
    özellikle sık okuduğu yuvalar (gates'in ilki seçilen belleğin kapısı)."""
    own_gate, part = gates[0]
    tf = torch.zeros(d8.N_SLOTS, device=DEVICE)
    for i in range(0, len(data), 64):
        ids, att, _, wheres = batch(tok, data, range(i, min(i + 64, len(data))))
        set_masks(gates, wheres, ids.shape[1])
        model(input_ids=ids, attention_mask=att)
        tf += torch.bincount(memory.last_idx[own_gate.mask.bool()].flatten(), minlength=d8.N_SLOTS)
    for gate, _ in gates:
        gate.mask = None
    df = torch.zeros(d8.N_SLOTS, device=DEVICE)
    enc = tok(background, return_tensors="pt", padding=True).to(DEVICE)
    model(**enc)
    for row in range(len(background)):
        df[memory.last_idx[row][enc["attention_mask"][row].bool()].flatten().unique()] += 1
    idf = torch.log((len(background) + 1) / (df + 1))
    return (tf * idf).topk(d8.N_SELECT).indices


@torch.no_grad()
def first_token_acc(model, tok, gates, data):
    hits = []
    for i in range(0, len(data), 64):
        idx = range(i, min(i + 64, len(data)))
        ids, att, _, wheres = batch(tok, data, idx)
        set_masks(gates, wheres, ids.shape[1])
        hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        rows = torch.arange(len(idx), device=DEVICE)
        last = torch.tensor([data[j][1] - 1 for j in idx], device=DEVICE)
        target = torch.tensor([data[j][0][data[j][1]] for j in idx], device=DEVICE)
        hits += (model.lm_head(hidden[rows, last]).argmax(-1) == target).tolist()
    for gate, _ in gates:
        gate.mask = None
    return float(np.mean(hits))


def train(model, tok, data, memory, sel, gates, seed, use_ce, targets=None):
    """gates: [(kapı, konum türü)], ilki eğitilen belleğin. targets verilirse ismin son token'ında
    TARGET_LAYER çıktısı şehrin temsiline çekiliyor (Deney 13'teki kayıp)."""
    rng = np.random.default_rng(seed)
    grad_mask = torch.zeros(d8.N_SLOTS, 1, device=DEVICE)
    grad_mask[sel] = 1.0
    opt = torch.optim.Adam([memory.values], lr=d8.LR_MEM)
    captured = {}
    handle = (model.model.layers[TARGET_LAYER].register_forward_hook(
        lambda m, i, o: captured.__setitem__("h", o[0] if isinstance(o, tuple) else o)) if targets is not None else None)
    last = torch.tensor([where[-1] for _, _, where in data], device=DEVICE)
    model.train()
    try:
        for step in range(1, STEPS + 1):
            idx = rng.choice(len(data), min(d8.BATCH, len(data)), replace=False)
            ids, att, labels, wheres = batch(tok, data, idx)
            set_masks(gates, wheres, ids.shape[1])
            if use_ce:
                ce = model(input_ids=ids, attention_mask=att, labels=labels).loss
            else:
                model.model(input_ids=ids, attention_mask=att)
                ce = torch.zeros((), device=DEVICE)
            rel = torch.zeros((), device=DEVICE)
            if targets is not None:
                rows = torch.as_tensor(idx, device=DEVICE)
                h = captured["h"][torch.arange(len(idx), device=DEVICE), last[rows]]
                t = targets[rows]
                rel = (((h - t) ** 2).sum(-1) / (t ** 2).sum(-1)).mean()
            opt.zero_grad()
            (ce + rel).backward()
            memory.values.grad.mul_(grad_mask)
            opt.step()
            if step % LOG_EVERY == 0:
                model.eval()
                acc = first_token_acc(model, tok, gates, data)
                model.train()
                print(f"      adım {step}: kelime kaybı {ce.item():.3f}, temsil kaybı {rel.item():.3f}, "
                      f"öğretilen kalıpta ilk token %{100 * acc:.0f}", flush=True)
    finally:
        if handle:
            handle.remove()
        model.eval()
        for gate, _ in gates:
            gate.mask = None
    memory.values.requires_grad_(False)
    return step


# --- Tohum ----------------------------------------------------------------------

def run_seed(seed, cities, capitals, known, usable, background, log, stamp):
    people = d8.make_people(np.random.default_rng(seed), usable)
    for p in people:
        p["region"] = d11.REGIONS[p["city"]]
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    data = d9.training_examples(tok, people)
    per_person = len(d8.TRAIN_TEMPLATES) * len(d9.PREFIXES)
    unique = sorted({p["city"] for p in people})
    city_index = {c: i for i, c in enumerate(unique)}
    states = d12.last_states(model, tok, [f"Note: {c}" for c in unique])  # bellek yokken
    example_city = torch.tensor([city_index[p["city"]] for p in people for _ in range(per_person)], device=DEVICE)
    stamp(f"Tohum {seed}: {len(people)} kişi, {len(data)} eğitim cümlesi; ilk kişi {people[0]}")
    results = {}

    def measure(label, gate, steps=None):
        tag = f"t{seed} | {label}"
        print(f"\n  Ölçüm: {tag}", flush=True)
        res = d9.evaluate(model, tok, gate, people, cities, capitals, "her yer", log, tag)
        res.update(d11.region_eval(model, tok, gate, people, known, "her yer", log, tag))
        kinds = log[tag]["bölge 1"]["kinds"] + log[tag]["bölge 2"]["kinds"]
        res["region_city"] = kinds.count("kendi şehri") / len(kinds)
        res.update(d13.out_loud_region(model, tok, gate, people))
        res.update(d13.similarity(model, tok, gate, people, states, city_index))
        res["steps"] = steps
        print(f"  {tag}: soru-cevap %{100 * res['recall_new']:.0f}, içinden bölge %{100 * res['region']:.0f} "
              f"(şans %{100 * res['region_within']:.0f}), bölgede şehir %{100 * res['region_city']:.0f}, "
              f"sesli bölge %{100 * res['out_loud_region']:.0f}, kosinüs 8. katman {res['cos_8']:.2f}", flush=True)
        results[label] = res

    measure(BEFORE, d9.Gate())

    # B: bağlantı belleği, yalnızca son isim token'ı, yalnızca temsil kaybı
    stamp(f"Tohum {seed}: B (bağlantı)")
    link, link_gate, _ = attach(model, LINK_LAYER, d8.SEED + LINK_LAYER + 1000 * seed)
    link.center.copy_(d8.mlp_inputs_mean(model, tok, LINK_LAYER, background))
    sel = select_slots(model, tok, link, [(link_gate, "son")], data, background)
    steps = train(model, tok, data, link, sel, [(link_gate, "son")], seed, use_ce=False,
                  targets=states[TARGET_LAYER][example_city])
    stamp(f"Eğitildi ({steps} adım)")
    if not d8.TRIAL:
        torch.save({"layer": LINK_LAYER, "seed": d8.SEED + LINK_LAYER + 1000 * seed, "where": "son", "steps": steps,
                    "selected": sel.cpu(), "values_selected": link.values.detach()[sel].cpu(),
                    "center": link.center.cpu(), "people": people}, d8.OUT / "modeller" / f"14_bellek_t{seed}_B.pt")
    measure(LINK, link_gate, steps)

    # Ç: çıktı belleği, B açıkken ve donmuşken, yalnızca kelime kaybı
    for label, (layer, part) in VARIANTS.items():
        stamp(f"Tohum {seed}: {label}")
        mem_seed = d8.SEED + layer + 1000 * seed + 500  # B'nin anahtarlarından farklı
        out, out_gate, handle = attach(model, layer, mem_seed)
        out.center.copy_(d8.mlp_inputs_mean(model, tok, layer, background))
        gates = [(out_gate, part), (link_gate, "son")]
        sel = select_slots(model, tok, out, gates, data, background)
        steps = train(model, tok, data, out, sel, gates, seed, use_ce=True)
        stamp(f"Eğitildi ({steps} adım)")
        if not d8.TRIAL:
            torch.save({"layer": layer, "seed": mem_seed, "where": part, "steps": steps, "selected": sel.cpu(),
                        "values_selected": out.values.detach()[sel].cpu(), "center": out.center.cpu(),
                        "people": people}, d8.OUT / "modeller" / f"14_bellek_t{seed}_C{layer}.pt")
        measure(label, Gates(out_gate, link_gate), steps)
        handle.remove()
        del out, out_gate
        d10.free_memory()
    del model, link
    d10.free_memory()
    return people, results


# --- Rapor ----------------------------------------------------------------------

SUMMARY = d13.SUMMARY


def summarize(results):
    print(f"  {'':12s}" + "".join(f"{name:>14s}" for _, name in SUMMARY))
    for label in LABELS:
        cells = []
        for k, _ in SUMMARY:
            scale, fmt = (1, ".2f") if k.startswith("cos") else (100, ".0f")
            vals = [scale * r[label][k] for r in results.values()]
            cells.append(f"{np.mean(vals):{fmt}} ({min(vals):{fmt}}-{max(vals):{fmt}})")
        print(f"  {label:12s}" + "".join(f"{c:>14s}" for c in cells))


def criteria(results):
    rs = list(results.values())
    checks, working = [], []
    for label in VARIANTS:
        recall = [100 * r[label]["recall_new"] for r in rs]
        excess = [100 * r[label]["region_excess"] for r in rs]
        ok = all(x >= 60 for x in recall) and all(x >= 20 for x in excess)
        working += [label] if ok else []
        checks.append((f"{label}: soru-cevap ≥ %60 ve bölge ≥ şans + 20", ok,
                       "soru-cevap " + "/".join(f"{x:.0f}" for x in recall) + ", bölge fazlası "
                       + "/".join(f"{x:+.0f}" for x in excess)))
    checks.append(("en az bir ayrım işe yarıyor (hipotez)", bool(working), ", ".join(working) or "hiçbiri"))
    for label in working:
        old = [100 * r[label]["old_city_region"] for r in rs]
        checks.append((f"{label}: eski şehir → bölge ≥ %85 (ikincil)", all(x >= 85 for x in old),
                       "/".join(f"{x:.0f}" for x in old)))
    for name, ok, detail in checks:
        print(f"  [{'tuttu' if ok else 'TUTMADI'}] {name:50s} {detail}")
    return [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]


# --- Grafik ---------------------------------------------------------------------

STYLE = {BEFORE: ("#c3c2b7", "öncesi"), "kelime": ("#1baf7a", "Deney 13: tek bellek, kelime"),
         LINK: ("#6250d6", "B: bağlantı belleği tek başına"), "B + Ç@4": ("#eb6834", "B + Ç, 4. katman, son token dışı"),
         "B + Ç@12": ("#2a78d6", "B + Ç, 12. katman"), "B + Ç@16": ("#008300", "B + Ç, 16. katman")}


def plot(saved, path):
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    results = {s: dict(r) for s, r in saved["results"].items()}
    log = json.loads(ANSWERS.read_text())
    ref_path = d8.OUT / "13_sonuclar.json"
    order = [BEFORE, LINK] + list(VARIANTS)
    if ref_path.exists():  # Deney 13'ün kelime belleği: aynı kişiler ve tohumlar
        ref = json.loads(ref_path.read_text())["results"]
        for s in results:
            if s in ref:
                results[s]["kelime"] = ref[s]["kelime"]
        order = [BEFORE, "kelime", LINK] + list(VARIANTS)
    fig = plt.figure(figsize=(16, 6.4), dpi=130, facecolor=S.SURFACE)
    fa, fb = [0.05, 0.2, 0.55, 0.54], [0.72, 0.2, 0.26, 0.54]
    ax, axb = fig.add_axes(fa, facecolor=S.SURFACE), fig.add_axes(fb, facecolor=S.SURFACE)
    groups = d13.GROUPS
    xlim, ylim = (-0.6, len(groups) - 0.4), (0, 106)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    px = ((xlim[1] - xlim[0]) / (fig.get_figwidth() * fig.dpi * fa[2]),
          (ylim[1] - ylim[0]) / (fig.get_figheight() * fig.dpi * fa[3]))
    bar, gap = 16 * px[0], 3 * px[0]
    for j, label in enumerate(order):
        color = STYLE[label][0]
        for i, (k, _) in enumerate(groups):
            vals = [100 * r[label][k] for r in results.values() if label in r]
            x = i + (j - (len(order) - 1) / 2) * (bar + gap) - bar / 2
            mean = float(np.mean(vals))
            if mean > 0:
                ax.add_patch(PathPatch(S.column_path(x, bar, mean, 4 * px[0], 4 * px[1]), fc=color, ec="none", zorder=2))
            for v, dx in zip(vals, (-0.28, 0.0, 0.28)):
                ax.plot(x + bar * (0.5 + dx), v, "o", ms=4.0, mfc=S.INK2, mec=S.SURFACE, mew=1.0, zorder=3)
            if k == "region":
                c = 100 * float(np.mean([r[label]["region_within"] for r in results.values() if label in r]))
                ax.plot([x - 2 * px[0], x + bar + 2 * px[0]], [c, c], color=S.INK, lw=1.6, zorder=4, solid_capstyle="butt")
    ax.set_xticks(range(len(groups)), [name for _, name in groups])
    ax.set_title("Yeni kişiler ve eski bilgi: doğruluk", loc="left", fontsize=10.5, color=S.INK, pad=10)
    for y in (25, 50, 75, 100):
        ax.axhline(y, color=S.GRID, lw=0.8, zorder=0)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])

    rows = order[::-1]
    for y, label in enumerate(rows):
        if label == "kelime":
            ref_log = json.loads((d8.OUT / "13_cevaplar.json").read_text())
            kinds = [k for s in results for i in (1, 2) for k in ref_log[f"t{s} | kelime"][f"bölge {i}"]["kinds"]]
        else:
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
    axb.set_yticks(range(len(rows)), [STYLE[label][1] for label in rows])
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
    handles = [Patch(fc=STYLE[label][0], label=STYLE[label][1]) for label in order]
    handles += [Line2D([], [], marker="o", ls="none", ms=5, mfc=S.INK2, mec=S.SURFACE, label="tek tohum"),
                Line2D([], [], color=S.INK, lw=1.6, label="ülke içi şans")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.044, 0.885), ncol=4, frameon=False,
               fontsize=9.3, labelcolor=S.INK, handlelength=1.3, columnspacing=1.5)
    fig.text(0.05, 0.955, f"Deney 14: iki yere yaz ({len(saved['results'])} tohum, Qwen2.5-0.5B)", fontsize=13.5,
             color=S.INK, weight="bold")
    fig.text(0.05, 0.917, "B: 4. katmanda ismin son token'ına, ismi şehrin temsiline çeken bağlantı belleği. Ç: B donmuşken "
             "şehri söyletmek için eğitilen çıktı belleği, üç farklı yerde.", fontsize=9.5, color=S.INK2)
    fig.savefig(path, dpi=130, facecolor=S.SURFACE)


# --- Ana akış -------------------------------------------------------------------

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
    stamp(f"{len(usable)} şehir; tohumlar {SEEDS}, {STEPS} adım")
    results, people, log = {}, {}, {}
    for seed in SEEDS:
        people[seed], results[seed] = run_seed(seed, cities, capitals, known, usable, background, log, stamp)
    stamp("Özet: tohumların ortalaması (en düşük-en yüksek)")
    summarize(results)
    print("\n  Koşudan önce yazılan ölçütler:")
    checks = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": SEEDS, "steps": STEPS, "results": results, "criteria": checks,
                                   "people": people}, ensure_ascii=False, indent=1))
    ANSWERS.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
