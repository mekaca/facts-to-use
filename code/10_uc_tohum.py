# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 10: Deney 09'un sonucu tohuma dayanıklı mı?

Deney 09 tek tohumla şunu gösterdi: 4. katmandaki seyrek belleği yalnızca kişinin isim
token'larına yazmaya zorlamak yeni bilgiyi soru biçiminden bağımsızlaştırıyor (soru-cevapta
şehir %5 -> %72), içinden iki adımı %42-53'e çıkarıyor ve eski bilgiye dokunmuyor. İddia
kurmadan önce aynı karşılaştırma üç tohumla tekrarlanıyor. Tohum üç şeyi değiştiriyor:
kişileri (isim ve şehir eşleşmeleri), belleğin rastgele anahtarlarını ve sorgusunu, eğitim
cümlelerinin sırasını. Tohum 0, Deney 09'u aynen tekrarlıyor (aynı kişiler, aynı anahtarlar).

Her tohumda aynı eğitim verisiyle (dört girişli 1200 cümle; yalnızca şehir öğretiliyor):
  öncesi               : eğitimsiz model (taban)
  tüm ağırlıklar       : bütün ağırlıklarla ince ayar (Deney 08'deki A, artık girişli veriyle)
  bellek, her yer      : bellek bütün token'larda açık
  bellek, özne         : bellek eğitimde yalnızca isim token'larında açık; ölçümde her yerde açık
  bellek, özne (kâhin) : aynı bellek, ölçümde de yalnızca isim token'larında açık

Koşudan önce yazılan ölçütler (üç tohumun hepsinde tutarsa sonuç sağlam sayılıyor):
  1. bellek, özne > bellek, her yer : soru-cevap, sesli iki adım ve içinden iki adım
  2. bellek, özne > tüm ağırlıklar  : sesli iki adım ve içinden iki adım
  3. bellek koşullarında eski bilgi en az %99

Çalıştırma: uv run --python 3.13 code/10_uc_tohum.py [--deneme] [--grafik]
  --grafik: yeniden koşmadan kaydedilmiş sonuçlardan grafiği çiz
"""
import gc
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
from matplotlib.path import Path

d8 = importlib.import_module("08_gercek_model")
dt = importlib.import_module("08_teshis")
d9 = importlib.import_module("09_ozneye_yaz")

DEVICE = d8.DEVICE
LAYER = d9.LAYER
SEEDS = [0, 1] if d8.TRIAL else [0, 1, 2]
BEFORE, FULL, MEM_ALL, MEM_SUBJ, MEM_ORACLE = (
    "öncesi", "tüm ağırlıklar", "bellek, her yer", "bellek, özne", "bellek, özne (kâhin)")
LABELS = [BEFORE, FULL, MEM_ALL, MEM_SUBJ, MEM_ORACLE]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, ANSWERS, FIGURE = (d8.OUT / f"10_sonuclar{SUFFIX}.json", d8.OUT / f"10_cevaplar{SUFFIX}.json",
                            d8.OUT / f"10_uc_tohum{SUFFIX}.png")


# --- Eğitim -------------------------------------------------------------------

def attach(model, mem_seed):
    """Deney 09'daki bellek; anahtarlar ve sorgu tohuma göre. Kancayı sökmek için tutamak da dönüyor."""
    memory = d8.Memory(model.config.hidden_size, mem_seed).to(DEVICE)
    gate = d9.Gate()

    def hook(module, inputs, output):
        out = memory(inputs[0])
        if gate.mask is None:
            return output + out
        if inputs[0].shape[1] == 1:  # üretim sırasında yeni token'lar
            return output + out if gate.gen else output
        return output + out * gate.mask.unsqueeze(-1)

    return memory, gate, model.model.layers[LAYER].mlp.register_forward_hook(hook)


def train(model, tok, gate, data, train_where, params, lr, seed, grad_mask=None):
    """Deney 09'daki eğitim, sıra tohuma göre. grad_mask yalnızca bellekte: seçilen yuvalar."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(params, lr=lr)
    model.train()
    for step in range(1, d8.MAX_STEPS + 1):
        idx = rng.choice(len(data), min(d8.BATCH, len(data)), replace=False)
        ids, att, labels, mask = d9.collate(tok, data, idx, train_where)
        gate.mask = mask
        loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        if grad_mask is not None:
            params[0].grad.mul_(grad_mask)
        opt.step()
        if step % d8.EVAL_EVERY == 0:
            model.eval()
            acc = d9.first_token_acc(model, tok, gate, data, train_where)
            model.train()
            print(f"      adım {step}: kayıp {loss.item():.3f}, öğretilen kalıpta ilk token %{100 * acc:.0f}", flush=True)
            if acc >= d8.TARGET:
                break
    model.eval()
    gate.mask = None
    return step


def free_memory():
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def run_seed(seed, cities, capitals, background, log, stamp):
    people = d8.make_people(np.random.default_rng(seed), cities)
    tok, model = d8.load()
    data = d9.training_examples(tok, people)
    stamp(f"Tohum {seed}: {len(people)} kişi, {len(data)} eğitim cümlesi; ilk kişi {people[0]}")
    results = {}
    unattached = d9.Gate()  # bellek yokken ölçüm fonksiyonları kapı bekliyor; hiçbir yere bağlı değil

    def measure(label, gate, mode, steps=None):
        tag = f"t{seed} | {label}"
        print(f"\n  Ölçüm: {tag}", flush=True)
        res = d9.evaluate(model, tok, gate, people, cities, capitals, mode, log, tag)
        for key, probe in [("1", "içinden 1, soru-cevap"), ("2", "içinden 2, 'lives in the country of'")]:
            kinds = log[tag][probe]["kinds"]
            res[f"own_city_{key}"] = kinds.count("kendi şehri") / len(kinds)
            res[f"chance_{key}"] = log[tag][probe]["chance"]
        res["steps"] = steps
        results[label] = res

    for p in model.parameters():
        p.requires_grad_(False)
    measure(BEFORE, unattached, "her yer")

    for where, measured in [("her yer", [(MEM_ALL, "her yer")]), ("özne", [(MEM_SUBJ, "her yer"), (MEM_ORACLE, "özne")])]:
        stamp(f"Tohum {seed}: bellek, eğitimde {where} açık")
        mem_seed = d8.SEED + LAYER + 1000 * seed  # tohum 0'da Deney 09'daki anahtarlar
        memory, gate, handle = attach(model, mem_seed)
        memory.center.copy_(d8.mlp_inputs_mean(model, tok, LAYER, background))
        sel = d9.select_slots(model, tok, memory, gate, data, where, background)
        grad_mask = torch.zeros(d8.N_SLOTS, 1, device=DEVICE)
        grad_mask[sel] = 1.0
        steps = train(model, tok, gate, data, where, [memory.values], d8.LR_MEM, seed, grad_mask)
        stamp(f"Eğitildi ({steps} adım)")
        if not d8.TRIAL:  # yalnızca seçilen yuvalar değişiyor, gerisi sıfır
            torch.save({"layer": LAYER, "seed": mem_seed, "train_where": where, "steps": steps,
                        "selected": sel.cpu(), "values_selected": memory.values.detach()[sel].cpu(),
                        "center": memory.center.cpu(), "people": people},
                       d8.OUT / "modeller" / f"10_bellek_t{seed}_{where.replace(' ', '_')}.pt")
        for label, mode in measured:
            measure(label, gate, mode, steps)
        handle.remove()
        del memory, gate, grad_mask
        free_memory()

    # En sonda, çünkü modeli kalıcı olarak değiştiriyor
    stamp(f"Tohum {seed}: tüm ağırlıklar")
    for p in model.parameters():
        p.requires_grad_(True)
    steps = train(model, tok, unattached, data, "her yer", list(model.parameters()), d8.LR_FULL, seed)
    stamp(f"Eğitildi ({steps} adım)")
    measure(FULL, unattached, "her yer", steps)
    del model
    free_memory()
    return people, results


# --- Rapor --------------------------------------------------------------------

SUMMARY = [("recall_trained", "öğretilen"), ("recall_new", "soru-cevap"), ("twohop_cot", "sesli"),
           ("latent_1", "içinden 1"), ("latent_2", "içinden 2"), ("own_city_1", "1'de şehir"),
           ("old_city_country", "eski ş→ü"), ("old_capitals", "eski başk.")]


def summarize(results):
    """Her hücre: üç tohumun ortalaması (en düşük-en yüksek)."""
    print(f"  {'':22s}" + "".join(f"{name:>15s}" for _, name in SUMMARY))
    for label in LABELS:
        cells = []
        for k, _ in SUMMARY:
            vals = [100 * r[label][k] for r in results.values() if k in r[label]]
            cells.append(f"{np.mean(vals):.0f} ({min(vals):.0f}-{max(vals):.0f})" if vals else "-")
        print(f"  {label:22s}" + "".join(f"{c:>15s}" for c in cells))
    print("\n  Tohum tohum (sıra: " + ", ".join(f"t{s}" for s in results) + "):")
    for label in LABELS:
        cells = [f"{name} " + "/".join(f"{100 * r[label][k]:.0f}" for r in results.values())
                 for k, name in SUMMARY if k in r_first(results)[label]]
        print(f"  {label:22s} " + "  ".join(cells))


def r_first(results):
    return next(iter(results.values()))


def criteria(results):
    """Koşudan önce yazılan ölçütler; her tohumda tek tek bakılıyor."""
    rs = list(results.values())
    latent = lambda r, label: (r[label]["latent_1"] + r[label]["latent_2"]) / 2
    checks = []
    for other, keys in [(MEM_ALL, ["recall_new", "twohop_cot", "latent"]), (FULL, ["twohop_cot", "latent"])]:
        for k in keys:
            diffs = [100 * ((latent(r, MEM_SUBJ) - latent(r, other)) if k == "latent"
                            else (r[MEM_SUBJ][k] - r[other][k])) for r in rs]
            checks.append((f"{MEM_SUBJ} > {other}: {k}", all(d > 0 for d in diffs),
                           " / ".join(f"{d:+.0f}" for d in diffs)))
    for label in [MEM_ALL, MEM_SUBJ]:
        old = [100 * min(r[label]["old_city_country"], r[label]["old_capitals"]) for r in rs]
        checks.append((f"{label}: eski bilgi en az %99", all(o >= 99 for o in old), " / ".join(f"{o:.0f}" for o in old)))
    for name, ok, detail in checks:
        print(f"  [{'tuttu' if ok else 'TUTMADI'}] {name:45s} tohumlar: {detail}")
    return [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]


def conditional(log, label):
    """Üç tohum birlikte: ülke sorusundaki başarı, şehri soru-cevapta söyleyebildiği kişilerde mi?"""
    tags = [t for t in log if t.split(" | ", 1)[1] == label]
    said = np.concatenate([[k == "doğru" for k in log[t]["hatırlama, soru-cevap"]["kinds"]] for t in tags])
    out, cells = {"n": [int(said.sum()), int((~said).sum())]}, []
    for key, probe in [("latent_1", "içinden 1, soru-cevap"), ("latent_2", "içinden 2, 'lives in the country of'")]:
        ok = np.concatenate([[k == "doğru" for k in log[t][probe]["kinds"]] for t in tags])
        pair = [float(ok[group].mean()) if group.any() else float("nan") for group in (said, ~said)]
        out[key] = pair
        cells.append(f"{probe.split(',')[0]}: söyleyebildiği %{100 * pair[0]:.0f}, söyleyemediği %{100 * pair[1]:.0f}")
    print(f"  {label:22s} ({out['n'][0]} / {out['n'][1]} kişi) " + "; ".join(cells), flush=True)
    return out


# --- Grafik -------------------------------------------------------------------

SURFACE, INK, INK2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# (renk, dolu mu, gösterge metni); renkler sabit kategorik sırayla, kâhin aynı belleğin içi boş hâli
STYLE = {BEFORE: (BASELINE, True, "öncesi (eğitimsiz)"),
         FULL: ("#2a78d6", True, "tüm ağırlıklar"),
         MEM_ALL: ("#eb6834", True, "bellek, her token'da"),
         MEM_SUBJ: ("#1baf7a", True, "bellek, isim token'larında"),
         MEM_ORACLE: ("#1baf7a", False, "aynı bellek, ölçümde yalnızca isimde açık (kâhin)")}
METRICS = [("recall_trained", "Öğretilen kalıp\n(Note: X lives in)"),
           ("recall_new", "Soru-cevap\n(Where does X live?)"),
           ("twohop_cot", "Sesli iki adım\n(önce şehir, sonra ülke)"),
           ("latent_1", "İçinden 1\n(Which country…?)"),
           ("latent_2", "İçinden 2\n(…the country of)"),
           ("old_city_country", "Şehir → ülke"),
           ("old_capitals", "Başkentler")]


def column_path(x, w, h, rx, ry):
    """Tabanı köşeli, ucu yuvarlatılmış sütun (rx, ry: köşe yarıçapı, veri biriminde)."""
    rx, ry, k = min(rx, w / 2), min(ry, h / 2), 0.5523  # k: çeyrek çember için Bezier katsayısı
    verts = [(x, 0), (x, h - ry), (x, h - ry + k * ry), (x + rx - k * rx, h), (x + rx, h), (x + w - rx, h),
             (x + w - rx + k * rx, h), (x + w, h - ry + k * ry), (x + w, h - ry), (x + w, 0), (x, 0)]
    codes = [Path.MOVETO, Path.LINETO] + [Path.CURVE4] * 3 + [Path.LINETO] + [Path.CURVE4] * 3 + [Path.LINETO,
                                                                                                Path.CLOSEPOLY]
    return Path(verts, codes)


def plot(results, path):
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig = plt.figure(figsize=(15, 6.2), dpi=130, facecolor=SURFACE)
    frame = [0.05, 0.12, 0.93, 0.65]
    ax = fig.add_axes(frame, facecolor=SURFACE)
    xlim, ylim = (-0.6, len(METRICS) - 0.4), (0, 106)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    px = ((xlim[1] - xlim[0]) / (fig.get_figwidth() * fig.dpi * frame[2]),  # veri birimi / piksel
          (ylim[1] - ylim[0]) / (fig.get_figheight() * fig.dpi * frame[3]))
    bar, gap = 22 * px[0], 3 * px[0]
    for j, label in enumerate(LABELS):
        color, filled, _ = STYLE[label]
        for i, (k, _) in enumerate(METRICS):
            vals = [100 * r[label][k] for r in results.values() if k in r[label]]
            if not vals:
                continue
            x = i + (j - (len(LABELS) - 1) / 2) * (bar + gap) - bar / 2
            mean = float(np.mean(vals))
            if mean > 0:
                ax.add_patch(PathPatch(column_path(x, bar, mean, 4 * px[0], 4 * px[1]), zorder=2,
                                       fc=color if filled else SURFACE, ec="none" if filled else color,
                                       lw=0 if filled else 1.5))
            for v, dx in zip(vals, (-0.28, 0.0, 0.28)):
                ax.plot(x + bar * (0.5 + dx), v, "o", ms=4.6, mfc=INK2, mec=SURFACE, mew=1.1, zorder=3)
            if label == MEM_SUBJ:
                ax.text(x + bar / 2, max(vals + [mean]) + 2, f"{mean:.0f}", ha="center", va="bottom",
                        fontsize=9, color=INK, zorder=4)
    for y in (25, 50, 75, 100):
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
    ax.axvline(4.5, color=BASELINE, lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xticks(range(len(METRICS)), [name for _, name in METRICS])
    ax.tick_params(axis="y", length=0, colors=MUTED, labelsize=9)
    ax.tick_params(axis="x", length=0, colors=INK2, labelsize=9.5, pad=8)
    top = frame[1] + frame[3]
    fig.text(frame[0] + frame[2] * 2.6 / 7.2, top + 0.012, "Yeni kişiler (yalnızca şehir öğretildi)",
             ha="center", fontsize=10, color=INK2)
    fig.text(frame[0] + frame[2] * 6.1 / 7.2, top + 0.012, "Eski bilgi", ha="center", fontsize=10, color=INK2)
    handles = [Patch(fc=c if f else SURFACE, ec="none" if f else c, lw=0 if f else 1.5, label=t)
               for c, f, t in STYLE.values()]
    handles.append(Line2D([], [], marker="o", ls="none", ms=5, mfc=INK2, mec=SURFACE, label="tek tohum"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(frame[0] - 0.006, top + 0.105), ncol=6,
               frameon=False, fontsize=9.5, labelcolor=INK, handlelength=1.4, columnspacing=1.6)
    seeds = len(results)
    fig.text(frame[0], 0.955, f"Deney 10: {seeds} tohum, Qwen2.5-0.5B, bellek 4. katmanda", fontsize=13.5,
             color=INK, weight="bold")
    fig.text(frame[0], 0.917, f"Çubuk: {seeds} tohumun ortalaması · nokta: tek tohum (her tohumda başka kişiler, "
             "bellek anahtarları ve eğitim sırası) · kâhin kipinde eski bilgi ölçülmedi", fontsize=9.5, color=INK2)
    fig.savefig(path, dpi=130, facecolor=SURFACE)


# --- Ana akış -----------------------------------------------------------------

def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text())["results"], FIGURE)
        print(f"Grafik: {FIGURE}")
        return
    t0 = time.time()

    def stamp(msg):
        print(f"\n[{time.time() - t0:.0f} sn] {msg}", flush=True)

    tok, model = d8.load()
    cities, capitals = d8.probe(model, tok)
    del model
    free_memory()
    background = ([d8.CITY_PROBES[0].format(city=c) for c, _ in cities]
                  + [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals])
    stamp(f"{len(cities)} şehir, {len(capitals)} başkent; tohumlar {SEEDS}")

    results, people, log = {}, {}, {}
    for seed in SEEDS:
        people[seed], results[seed] = run_seed(seed, cities, capitals, background, log, stamp)

    stamp("Özet: üç tohumun ortalaması (en düşük-en yüksek), yüzde")
    summarize(results)
    print("\n  İçinden doğruluk, kişinin şehrini soru-cevapta söyleyebilmesine göre (tohumlar birlikte):")
    cond = {label: conditional(log, label) for label in LABELS}
    print("\n  Koşudan önce yazılan ölçütler (fark, puan):")
    checks = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": SEEDS, "results": results, "conditional": cond, "criteria": checks,
                                   "people": people}, ensure_ascii=False, indent=1))
    ANSWERS.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    plot(json.loads(RESULTS.read_text())["results"], FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
