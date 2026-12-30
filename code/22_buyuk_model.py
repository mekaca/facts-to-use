# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 22: Büyük model. Deney 18-21'in bulguları ölçekle kayboluyor mu? Qwen3-4B-Base (36 katman, 4,0 milyar parametre;
Qwen2.5-0.5B'nin 8 katı, yeni nesil, Apache 2.0).

Qwen2.5-0.5B'de: benzer olgular arttıkça içinden bölge çöküyor (+47, +16, +3; N = 1, 5, 50), hatırlama daha yavaş
(%100, %97, %75). Çeldiricileri ikinci yarıda gizleyen kapı (kâhin) birleştirmenin çoğunu geri getiriyor; modelin kendi
16. katman dikkati doğru olguyu %94-99 seçiyor ve bu seçimle soruyu yeniden okumak kâhine eşit. Kararı yalnız karar
katmanından itibaren uygulamak (tek geçiş) 5-8 puan geride; çünkü zarar karardan önceki katmanlarda başlıyor. Birlikte
kodlanan bağlamda tekrar eden bir şehrin sonraki anılışı öncekine dayanıyor (öncekini gizleyince %20).

Bu model 0.5B'den kabaca 5-8 kat yavaş; bu yüzden önce kısa bir teşhis, sonra daraltılmış ana koşu.

Teşhis (--teshis; tohum 0, ilk 48 kişi; Deney 21'in bağlamları ve tekrar testi): N = 1 ve 5'te birlikte okuma; N = 5 ve
25'te her katmanın dikkatiyle seçimin doğruluğu (son token, başlar ve olgu token'ları üstünden toplam); N = 5'te kâhin
kapısının katman eğrisi (hedef dışındaki olgular L'den 35'e gizli, L = 0, 6, 12, 15, 18, 21, 24, 27, 30, 33).
Teşhisten önce yazılan seçim kuralları (ana koşuda kullanılacak değerler bunlarla seçiliyor):
  - Karar katmanı L*: N = 5'te bölge sorusunun (iki kalıbın ortalaması) tek katmanla seçim doğruluğu en yüksek katman
    (eşitlikte en erken).
  - Kapının başladığı katman G: katman eğrisinde kâhin seçim fazlası, eğrinin en yüksek değerinin en fazla 3 puan
    altında olan en erken L.
Ana koşunun ölçütleri, teşhisin sonuçları görüldükten sonra ama ana koşudan önce yazılacak ve bu belgeye eklenecek.

Teşhisin sonuçları (tohum 0, 48 kişi; günlük 22_teshis_kayit.txt): N = 1'de birlikte +68 (soru-cevap %100); N = 5'te
+56, N = 25'te +51 (%100). Kâhin kapısının katman eğrisi (N = 5): L = 0'dan +51, 6'dan +50, 12'den +54, 15-27'den +60-62,
30'dan +59, 33'ten +56. Tek katmanla seçim N = 5'te 21-29. katmanlarda %96-100, N = 25'te en iyisi 23. katman (%99). Tekrar
testi (öteki 18-35'te gizli): "önce aynı şehir" %100, "önce başka şehir" %100. Kurallarla seçilen: L* = 23, G = 15.

Ana koşu (teşhisten sonra, ana koşudan önce yazıldı): Deney 21'in bağlamları (hedefin şehri bağlamda tek; tokenizer
Qwen2.5 ile aynı böldüğü için bağlamlar birebir aynı), üç tohum x 150 kişi, N = 1, 5, 25, 50. Seçim 23. katmanın dikkatiyle,
her soru kendi seçimini yapıyor.
  birlikte      : müdahale yok
  tek geçiş     : seçilmeyen olgular 23-35. katmanlarda gizli (kararın verildiği katmandan itibaren)
  yeniden okuma : seçilmeyen olgular 15-35. katmanlarda gizli
  kâhin         : hedef dışındaki olgular 15-35. katmanlarda gizli
Tekrar testi, Deney 21'deki üç düzen: birlikte; öteki olgu 15-35'te gizli; öteki olgu her katmanda gizli.
Ölçütler 0.5B'nin bulgularının bu modelde sürüp sürmediğini sınıyor (üç tohumun ortalaması):
  0. Sağlama: N = 1'de birlikte okuma en az +30.
  1. Çöküş sürüyor: birlikte okumanın seçim fazlası N = 25 ve 50'de tek olgununkinin en fazla %50'si (0.5B'de %11, %7).
  2. Kapı kaybı geri getiriyor: N = 5, 25 ve 50'nin her birinde kâhin, birlikte okuma ile tek olgu arasındaki farkın en
     az yarısını kapatıyor.
  3. Seçim modelde var: 23. katmanın seçimi N = 5, 25 ve 50'de en az %90 (iki bölge kalıbının ortalaması; tohum 1-2'de de)
     ve yeniden okuma her N'de kâhinin en fazla 3 puan altında.
  4. Karar geç geliyor: N = 25 ve 50'de tek geçiş yeniden okumanın en az 3 puan altında.
  5. Tekrar bağımlılığı: öteki olgu 15-35'te gizliyken "önce aynı şehir" düzeninde soru-cevap, öbür iki düzenin her
     birinden en az 30 puan düşük.
Yorum: 1 tutmazsa çöküş ölçekle büyük ölçüde kayboluyor ve adayın "ölçekle kaybolmaz" sınavı zayıflıyor. 4 ve 5 tutmazsa
zamanlama sorunu ve tekrar bağımlılığı küçük modele özgü. Teşhis bunların bir kısmının tutmayacağını düşündürüyor;
ölçütler teşhise göre ayarlanmadı, 0.5B'nin bulgularından türetildi. Ana koşudan önce 6 kişilik bir duman testi yapılıyor
(--deneme; yalnızca kodun çalıştığını görmek için).
Duman testinden sonra, ana koşudan önce: kişi başına ~38 sn sürdü (3 tohum x 150 kişi ~4,7 saat), üçte biri tekrar
testinden. Süre için tekrar testi yalnızca tohum 0'da (150 kişi) yapılıyor; ölçüt 5 onunla değerlendiriliyor. Başka
değişiklik yok.

Çalıştırma: uv run --python 3.13 code/22_buyuk_model.py [--teshis | --deneme | --grafik | --yeniden]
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
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

d21 = importlib.import_module("21_cok_olgu")
d20, d19, d18 = d21.d20, d21.d19, d21.d18
d8, d10, d11, d15, d16 = d18.d8, d18.d10, d18.d11, d18.d15, d18.d16

MODEL_NAME = "Qwen/Qwen3-4B-Base"
N_LAYERS = 36
d19.N_LAYERS = d18.N_LAYERS = N_LAYERS  # ortak dikkat müdahalesi katman sayısını buradan alıyor
d19.BATCH = 16  # 64 satırda bağlamın KV kopyaları (4B modelde 50 olguda ~4,5 GB) belleği taşırıyor, hız çöküyor
DEVICE = d8.DEVICE
QA, REGION_KEYS, PROMPTS = d19.QA, d19.REGION_KEYS, d19.PROMPTS
JOINT = d19.JOINT
CURVE = [0, 6, 12, 15, 18, 21, 24, 27, 30, 33]
DIAG_PEOPLE = 48
OUT_DIAG = d8.OUT / "22_teshis.json"
# Ana koşu
L_STAR, GATE_START = 23, 15  # teşhisten, belgedeki kurallarla (22_teshis.json: "L*", "G")
SIZES = [1, 5, 25, 50]
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
FRESH = [1, 2]  # teşhis tohum 0'ın ilk 48 kişisinde yapıldı
TRIAL_PEOPLE = 6
ORACLE, REREAD, ONE_PASS = d19.ORACLE, d20.REREAD, d20.ONE_PASS
VARIANTS = [JOINT, ONE_PASS, REREAD, ORACLE]
LAYOUTS = d21.LAYOUTS
GATE, GATE_ALL = "öteki 15-35'te gizli", "öteki her katmanda gizli"
REPEAT_VARIANTS = [JOINT, GATE, GATE_ALL]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"22_sonuclar{SUFFIX}.json", d8.OUT / f"22_buyuk_model{SUFFIX}.png"


def load():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEVICE)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    assert model.config.num_hidden_layers == N_LAYERS
    return tok, model


def keep_only(sp, j, layers):
    return {"hide": (layers, [x for i, (a, e) in enumerate(sp) if i != j for x in range(a, e)])}


def diagnose():
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:5.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = load()
    stamp(f"{MODEL_NAME} yüklendi ({model.dtype}, {sum(p.numel() for p in model.parameters()) / 1e9:.2f} milyar parametre)")
    seed = 0
    people = [dict(p) for p in saved["people"][str(seed)]]
    items, _, _ = d18.build_items(tok, people, np.random.default_rng(1800 + seed))  # Deney 18-21'in bağlamları
    contexts = d21.extend_items(people, items, seed)
    people, items, contexts = people[:DIAG_PEOPLE], items[:DIAG_PEOPLE], contexts[:DIAG_PEOPLE]
    layers = list(range(N_LAYERS))
    recs = []
    for i, (p, it, ctx) in enumerate(zip(people, items, contexts)):
        enc = {n: d18.spans(tok, ctx[n]["facts"]) for n in (1, 5, 25)}
        kvs = dict(zip(enc, d16.encode(model, tok, [enc[n][0] for n in enc])))
        prompts = d15.prompts_for([p])
        rec = {"tek": d21.measure(model, tok, (kvs[1], len(enc[1][0])), p, {JOINT: {k: None for k in PROMPTS}})}
        for n in (5, 25):
            ids, sp = enc[n]
            slot = ctx[n]["slot"]
            memory = (kvs[n], len(ids))
            _, att = d19.states_on(model, tok, memory, [prompts[k][0] for k in PROMPTS], [None] * len(PROMPTS),
                                   capture=layers)
            mass = {k: np.stack([att[j][:, a:e].sum(-1) for a, e in sp], -1) for j, k in enumerate(PROMPTS)}
            rec[f"seçim{n}"] = {k: (mass[k].argmax(-1) == slot).tolist() for k in PROMPTS}
            variants = {JOINT: {k: None for k in PROMPTS}}
            if n == 5:
                for L in CURVE:
                    variants[f"kâhin|{L}"] = {k: keep_only(sp, slot, range(L, N_LAYERS)) for k in PROMPTS}
            rec[n] = d21.measure(model, tok, memory, p, variants)
        layouts = d21.repeat_layouts(p, it)
        rec["tekrar"] = {}
        for lay in (d21.SAME_FIRST, d21.OTHER_FIRST):
            ids, sp = d18.spans(tok, layouts[lay][0])
            kv = d16.encode(model, tok, [ids])[0]
            a, e = sp[0]
            rec["tekrar"][lay] = d21.measure(model, tok, (kv, len(ids)), p, {
                JOINT: {k: None for k in PROMPTS},
                "gizli": {k: {"hide": (range(N_LAYERS // 2, N_LAYERS), list(range(a, e)))} for k in PROMPTS}})
        recs.append(rec)
        if i % 8 == 0 or i == len(people) - 1:
            stamp(f"{i + 1}/{len(people)} kişi")
            d10.free_memory()

    out = {}
    one, _, _, said1 = d21.score(people, [r["tek"] for r in recs], JOINT)
    out["N1"] = {"excess": one, "recall": float(said1.mean())}
    for v in [JOINT] + [f"kâhin|{L}" for L in CURVE]:
        ex, _, _, said = d21.score(people, [r[5] for r in recs], v)
        out[f"5|{v}"] = {"excess": ex, "recall": float(said.mean())}
    ex, _, _, said = d21.score(people, [r[25] for r in recs], JOINT)
    out[f"25|{JOINT}"] = {"excess": ex, "recall": float(said.mean())}
    for n in (5, 25):
        out[f"seçim{n}"] = {k: np.mean([r[f"seçim{n}"][k] for r in recs], 0).tolist() for k in PROMPTS}
    for lay in (d21.SAME_FIRST, d21.OTHER_FIRST):
        for v in (JOINT, "gizli"):
            _, _, _, said = d21.score(people, [r["tekrar"][lay] for r in recs], v)
            out[f"tekrar|{lay}|{v}"] = float(said.mean())
    reg5 = np.mean([out["seçim5"][k] for k in REGION_KEYS], 0)
    star = int(np.argmax(reg5))
    curve = {L: out[f"5|kâhin|{L}"]["excess"] for L in CURVE}
    best = max(curve.values())
    gate = min(L for L, x in curve.items() if x >= best - 0.03)
    out["L*"], out["G"] = star, gate
    OUT_DIAG.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    print(f"\n  N = 1 birlikte: seçim fazlası {100 * one:+.0f}, soru-cevap %{100 * said1.mean():.0f}")
    print(f"  N = 5 birlikte: {100 * out[f'5|{JOINT}']['excess']:+.0f} (%{100 * out[f'5|{JOINT}']['recall']:.0f}); "
          f"N = 25 birlikte: {100 * out[f'25|{JOINT}']['excess']:+.0f} (%{100 * out[f'25|{JOINT}']['recall']:.0f})")
    print("  N = 5, kâhin kapısı L'den 35'e: " + "  ".join(f"L{L}: {100 * x:+.0f}" for L, x in curve.items()))
    for n in (5, 25):
        reg = np.mean([out[f"seçim{n}"][k] for k in REGION_KEYS], 0)
        qa = np.array(out[f"seçim{n}"][QA])
        print(f"  N = {n}, tek katmanla seçim (bölge | şehir): "
              + "  ".join(f"L{L}: %{100 * a:.0f}|%{100 * b:.0f}" for L, a, b in zip(range(N_LAYERS), reg, qa)))
    print("  Tekrar testi, soru-cevap (birlikte | öteki ikinci yarıda gizli): "
          + "; ".join(f"{lay}: %{100 * out[f'tekrar|{lay}|{JOINT}']:.0f} | %{100 * out[f'tekrar|{lay}|gizli']:.0f}"
                      for lay in (d21.SAME_FIRST, d21.OTHER_FIRST)))
    print(f"\n  Kurallarla seçilen: karar katmanı L* = {star} (N = 5'te bölge seçimi %{100 * reg5[star]:.0f}); "
          f"kapı G = {gate} (eğrinin en yükseği {100 * best:+.0f})")
    stamp("Bitti.")


# --- Ana koşu ------------------------------------------------------------------------------

def run_target(model, tok, p, contexts, layouts, repeat=True):
    enc = {n: d18.spans(tok, contexts[n]["facts"]) for n in SIZES}
    if repeat:
        enc.update({lay: d18.spans(tok, layouts[lay][0]) for lay in LAYOUTS})
    keys = list(enc)
    kvs = dict(zip(keys, d16.encode(model, tok, [enc[k][0] for k in keys])))
    prompts = d15.prompts_for([p])
    out = {}
    for n in SIZES:
        ids, sp = enc[n]
        slot = contexts[n]["slot"]
        memory = (kvs[n], len(ids))
        variants = {JOINT: {k: None for k in PROMPTS}}
        sel = None
        if n > 1:
            # İlk okuma: her sorunun son token'ının bütün katmanlardaki dikkati (başlar üstünden toplam)
            _, att = d19.states_on(model, tok, memory, [prompts[k][0] for k in PROMPTS], [None] * len(PROMPTS),
                                   capture=list(range(N_LAYERS)))
            mass = {k: np.stack([att[j][:, a:e].sum(-1) for a, e in sp], -1) for j, k in enumerate(PROMPTS)}  # katman x olgu
            pick = {k: int(np.argmax(mass[k][L_STAR])) for k in PROMPTS}
            sel = {"katman": {k: mass[k].argmax(-1).tolist() for k in PROMPTS}, "seçilen": pick}
            variants[ONE_PASS] = {k: keep_only(sp, pick[k], range(L_STAR, N_LAYERS)) for k in PROMPTS}
            variants[REREAD] = {k: keep_only(sp, pick[k], range(GATE_START, N_LAYERS)) for k in PROMPTS}
            variants[ORACLE] = {k: keep_only(sp, slot, range(GATE_START, N_LAYERS)) for k in PROMPTS}
        out[n] = d21.measure(model, tok, memory, p, variants)
        out[n]["_seçim"], out[n]["_hedef"] = sel, slot
    out["tekrar"] = {} if repeat else None
    for lay in (LAYOUTS if repeat else []):
        ids, sp = enc[lay]
        a, e = sp[1 - layouts[lay][1]]
        hide = lambda layers: {k: {"hide": (layers, list(range(a, e)))} for k in PROMPTS}
        out["tekrar"][lay] = d21.measure(model, tok, (kvs[lay], len(ids)), p, {
            JOINT: {k: None for k in PROMPTS}, GATE: hide(range(GATE_START, N_LAYERS)), GATE_ALL: hide(range(N_LAYERS))})
    return out


def summarize_seed(people, records):
    res = {"fc": {}, "recall": {}, "selection": {}, "repeat": {}}
    for n in SIZES:
        recs = [r[n] for r in records]
        for v in [x for x in recs[0] if not x.startswith("_")]:
            ex, _, _, said = d21.score(people, recs, v)
            res["fc"][f"{n}|{v}"] = {"excess": ex}
            res["recall"][f"{n}|{v}"] = float(said.mean())
        if n > 1:
            res["selection"][str(n)] = {
                k: np.mean([[pk == rec["_hedef"] for pk in rec["_seçim"]["katman"][k]] for rec in recs], 0).tolist()
                for k in PROMPTS}
    for lay in (LAYOUTS if records[0]["tekrar"] is not None else []):
        recs = [r["tekrar"][lay] for r in records]
        for v in REPEAT_VARIANTS:
            ex, _, _, said = d21.score(people, recs, v)
            res["repeat"][f"{lay}|{v}"] = {"excess": ex, "recall": float(said.mean())}
    return res


def mean_fc(rs, n, v):
    return float(np.mean([r["fc"][f"{n}|{v}"]["excess"] for r in rs]))


def mean_recall(rs, n, v):
    return float(np.mean([r["recall"][f"{n}|{v}"] for r in rs]))


def sel_layers(rs, n, keys=REGION_KEYS):
    return np.mean([np.mean([r["selection"][str(n)][k] for k in keys], 0) for r in rs], 0)


def rep(rs, lay, v, field):
    """Tekrar testi yalnızca tohum 0'da."""
    return float(np.mean([r["repeat"][f"{lay}|{v}"][field] for r in rs if r["repeat"]]))


def summarize(results):
    rs = list(results.values())
    print(f"\n  İçinden bölge, zorunlu seçim (ülke içi şansın üstü) | soru-cevapta şehir")
    print("  " + f"{'':16s}" + "".join(f"{f'N = {n}':>16s}" for n in SIZES))
    for v in VARIANTS:
        cells = [f"{100 * mean_fc(rs, n, v):+5.0f} | %{100 * mean_recall(rs, n, v):3.0f}" if f"{n}|{v}" in rs[0]["fc"] else ""
                 for n in SIZES]
        print(f"  {v:16s}" + "".join(f"{c:>16s}" for c in cells))
    print("\n  N = 50, tohumlar: " + "; ".join(f"{v} " + "/".join(f"{100 * r['fc'][f'50|{v}']['excess']:+.0f}" for r in rs)
                                           for v in VARIANTS))
    print(f"\n  {L_STAR}. katmanla seçim (bölge 1 | bölge 2 | şehir sorusu):")
    for n in SIZES[1:]:
        print(f"    N = {n:2d}: " + " | ".join(f"%{100 * np.mean([r['selection'][str(n)][k][L_STAR] for r in rs]):.0f}"
                                          for k in PROMPTS))
    for n in (5, 50):
        reg, qa = sel_layers(rs, n), sel_layers(rs, n, [QA])
        print(f"  Katman katman seçim, N = {n} (bölge | şehir): "
              + "  ".join(f"L{L}: %{100 * a:.0f}|%{100 * b:.0f}" for L, a, b in zip(range(N_LAYERS), reg, qa)))
    print("\n  Tekrar testi: soru-cevap | seçim fazlası")
    for lay in LAYOUTS:
        print(f"    {lay:18s} " + "   ".join(f"{v}: %{100 * rep(rs, lay, v, 'recall'):3.0f} | {100 * rep(rs, lay, v, 'excess'):+3.0f}"
                                            for v in REPEAT_VARIANTS))


def criteria(results):
    rs = list(results.values())
    fresh = [results[s] for s in FRESH if s in results]
    lines = []
    one = mean_fc(rs, 1, JOINT)
    lines.append((one >= 0.30, f"0. N = 1'de birlikte {100 * one:+.0f} (eşik +30)"))
    j = {n: mean_fc(rs, n, JOINT) for n in (25, 50)}
    lines.append((all(x <= 0.5 * one for x in j.values()),
                  "1. çöküş: birlikte " + ", ".join(f"N = {n} {100 * x:+.0f} (tek olgunun %{100 * x / one:.0f}'i)" for n, x in j.items())
                  + " (eşik %50)"))
    share = {n: (mean_fc(rs, n, ORACLE) - mean_fc(rs, n, JOINT)) / max(one - mean_fc(rs, n, JOINT), 1e-9) for n in (5, 25, 50)}
    lines.append((all(x >= 0.5 for x in share.values()),
                  "2. kâhinin kapattığı kayıp payı: " + ", ".join(f"N = {n} %{100 * x:.0f}" for n, x in share.items()) + " (eşik %50)"))
    acc = {n: float(sel_layers(rs, n)[L_STAR]) for n in (5, 25, 50)}
    acc_f = {n: float(sel_layers(fresh, n)[L_STAR]) for n in (5, 25, 50)} if fresh else {}
    gap = {n: mean_fc(rs, n, ORACLE) - mean_fc(rs, n, REREAD) for n in (5, 25, 50)}
    lines.append((all(x >= 0.9 for x in list(acc.values()) + list(acc_f.values())) and all(g <= 0.03 for g in gap.values()),
                  f"3. {L_STAR}. katman seçimi " + ", ".join(f"N = {n} %{100 * x:.0f}" for n, x in acc.items())
                  + (" (tohum 1-2: " + ", ".join(f"%{100 * x:.0f}" for x in acc_f.values()) + ")" if acc_f else "")
                  + "; yeniden okuma kâhinin " + ", ".join(f"{100 * g:+.1f}" for g in gap.values()) + " puan altında (eşik %90, 3)"))
    t = {n: mean_fc(rs, n, REREAD) - mean_fc(rs, n, ONE_PASS) for n in (25, 50)}
    lines.append((all(x >= 0.03 for x in t.values()),
                  "4. yeniden okuma - tek geçiş: " + ", ".join(f"N = {n} {100 * x:+.1f}" for n, x in t.items()) + " (eşik +3)"))
    same = rep(rs, d21.SAME_FIRST, GATE, "recall")
    others = {lay: rep(rs, lay, GATE, "recall") for lay in (d21.OTHER_FIRST, d21.SAME_AFTER)}
    lines.append((all(x - same >= 0.30 for x in others.values()),
                  f"5. tekrar testi, öteki 15-35'te gizli: {d21.SAME_FIRST} %{100 * same:.0f}, "
                  + ", ".join(f"{lay} %{100 * x:.0f}" for lay, x in others.items()) + " (fark en az 30 puan)"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


COLORS = {JOINT: "#2a78d6", ONE_PASS: "#eb6834", REREAD: "#1baf7a", ORACLE: "#8c8c8c"}
NAMES = {JOINT: "birlikte", ONE_PASS: f"tek geçiş: kendi seçimi, {L_STAR}-35. katmanda kapı",
         REREAD: f"yeniden okuma: kendi seçimi, {GATE_START}-35. katmanda kapı", ORACLE: f"kâhin: {GATE_START}-35. katmanda kapı"}


def plot(saved, path):
    rs = list(saved["results"].values())
    try:
        small = list(json.loads((d8.OUT / "21_sonuclar.json").read_text())["results"].values())
    except FileNotFoundError:
        small = None
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    def below(ax):
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    def by_n(ax, fn, small_fn, ylabel, title):
        if small:
            ns = [1, 5, 10, 25, 50]
            for v, label in ((JOINT, "0.5B: birlikte"), (ORACLE, "0.5B: kâhin (12-23)")):
                xs = [n for n in ns if f"{n}|{v}" in small[0]["fc"]]
                ax.plot(xs, [100 * small_fn(small, n, v) for n in xs], "o--" if v == JOINT else "s--", color="#b8b8b8",
                        mfc="white" if v == ORACLE else "#b8b8b8", lw=1.3, ms=5, label=label)
        for v in [ORACLE, JOINT, ONE_PASS, REREAD]:
            xs = [n for n in SIZES if f"{n}|{v}" in rs[0]["fc"]]
            ys = [100 * fn(rs, n, v) for n in xs]
            if v == ORACLE:
                ax.plot(xs, ys, "-", color=COLORS[v], lw=7, alpha=0.3, solid_capstyle="round")
                ax.plot(xs, ys, "s", color=COLORS[v], ms=11, mfc="none", mew=1.5, label="4B: " + NAMES[v])
            else:
                ax.plot(xs, ys, "o-", color=COLORS[v], lw=2, ms=6, label="4B: " + NAMES[v])
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50], ["1", "5", "10", "25", "50"])
        ax.minorticks_off()
        ax.set_xlabel("bağlamdaki olgu sayısı N (log ölçek)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, loc="left")
        below(ax)

    small_fc = lambda r, n, v: float(np.mean([x["fc"][f"{n}|{v}"]["excess"] for x in r]))
    small_rec = lambda r, n, v: float(np.mean([x["recall"][f"{n}|{v}"] for x in r]))
    by_n(axes[0, 0], mean_fc, small_fc, "içinden bölge: ülke içi şansın üstü (puan)", "A. Birleştirme: 4B ve 0.5B")
    axes[0, 0].axhline(0, color="#bbbbbb", lw=0.8)
    by_n(axes[0, 1], mean_recall, small_rec, "soru-cevapta şehir (%)", "B. Hatırlama: 4B ve 0.5B")
    axes[0, 1].set_ylim(0, 103)

    ax = axes[1, 0]
    shades = {5: "#9fd9c3", 25: "#1baf7a", 50: "#0b6b49"}
    for n in SIZES[1:]:
        ax.plot(range(N_LAYERS), 100 * sel_layers(rs, n), "o-", color=shades[n], lw=1.8, ms=3.5, label=f"bölge sorusu, N = {n}")
    ax.plot(range(N_LAYERS), 100 * sel_layers(rs, 50, [QA]), ":", color="#7a5cd6", lw=1.5, label="şehir sorusu, N = 50")
    ax.axvline(L_STAR, color="#555555", lw=0.9, ls="--")
    ax.axvline(GATE_START, color="#8c8c8c", lw=0.9, ls=":")
    ax.text(L_STAR + 0.3, 4, f"karar katmanı ({L_STAR})", fontsize=8.5, color="#555555")
    ax.text(GATE_START + 0.3, 12, f"kapının başı ({GATE_START})", fontsize=8.5, color="#8c8c8c")
    ax.set_xlim(-0.5, N_LAYERS - 0.5)
    ax.set_ylim(0, 103)
    ax.set_xlabel("dikkati okunan katman (36 katman)")
    ax.set_ylabel("en çok dikkat alan olgu hedef (%)")
    ax.set_title("C. Hangi katmanın dikkati doğru olguyu seçiyor? (4B)", fontsize=11, loc="left")
    below(ax)

    ax = axes[1, 1]
    xs = np.arange(len(LAYOUTS))
    w = 0.26
    tones = {JOINT: "#2a78d6", GATE: "#8c8c8c", GATE_ALL: "#5a3fc0"}
    labels = {JOINT: "4B: birlikte", GATE: "4B: öteki olgu 15-35. katmanda gizli", GATE_ALL: "4B: öteki olgu her katmanda gizli"}
    small_keys = {JOINT: JOINT, GATE: d21.GATE, GATE_ALL: d21.GATE_ALL}
    for j, v in enumerate(REPEAT_VARIANTS):
        ys = [100 * rep(rs, lay, v, "recall") for lay in LAYOUTS]
        ax.bar(xs + (j - 1) * w, ys, w * 0.92, color=tones[v], label=labels[v])
        for x, y, lay in zip(xs + (j - 1) * w, ys, LAYOUTS):  # çubuğun içinde bölge seçim fazlası
            ax.text(x, 55, f"bölge\n{100 * rep(rs, lay, v, 'excess'):+.0f}", ha="center", va="center", fontsize=8,
                    color="white")
        if small:
            sm = [100 * float(np.mean([r["repeat"][f"{lay}|{small_keys[v]}"]["recall"] for r in small])) for lay in LAYOUTS]
            ax.scatter(xs + (j - 1) * w, sm, marker="_", s=260, color="#111111", lw=2.2, zorder=3,
                       label="0.5B (Deney 21)" if j == 0 else None)
    ax.set_xticks(xs, ["öteki aynı şehirde,\nönce o, sonra hedef", "öteki başka bölgede,\nönce o, sonra hedef",
                       "öteki aynı şehirde,\nönce hedef, sonra o"], fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("soru-cevapta hedefin şehri (%)")
    ax.set_title("D. Tekrar testi: soru-cevap, 4B (çubuk, içinde bölge fazlası) ve 0.5B (çizgi)", fontsize=11, loc="left")
    below(ax)
    fig.suptitle(f"Deney 22: büyük model (Qwen3-4B-Base, {len(rs)} tohum; gri ve siyah: Qwen2.5-0.5B, Deney 21)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def finish(results):
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    print("\nAna koşudan önce yazılan ölçütler:")
    crit = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": list(results), "sizes": SIZES, "L*": L_STAR, "G": GATE_START, "criteria": crit,
                                   "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))
    plot(json.loads(RESULTS.read_text()), FIGURE)


def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        return
    if "--yeniden" in sys.argv:
        results = {}
        for seed in SEEDS:
            with open(d8.OUT / f"22_kayitlar{SUFFIX}_t{seed}.pkl", "rb") as fh:
                saved = pickle.load(fh)
            results[seed] = summarize_seed(saved["people"], saved["records"])
        finish(results)
        return
    diag = json.loads(OUT_DIAG.read_text())
    assert (diag["L*"], diag["G"]) == (L_STAR, GATE_START), "teşhisin seçtiği katmanlarla uyuşmuyor"
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:5.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = load()
    results = {}
    for seed in SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]]
        items, _, _ = d18.build_items(tok, people, np.random.default_rng(1800 + seed))  # Deney 18-21'in bağlamları
        contexts = d21.extend_items(people, items, seed)
        if d8.TRIAL:
            people, items, contexts = people[:TRIAL_PEOPLE], items[:TRIAL_PEOPLE], contexts[:TRIAL_PEOPLE]
        stamp(f"Tohum {seed}: {len(people)} kişi")
        records = []
        for i, (p, it, ctx) in enumerate(zip(people, items, contexts)):
            records.append(run_target(model, tok, p, ctx, d21.repeat_layouts(p, it), repeat=seed == 0))
            if i % 10 == 0 or i == len(people) - 1:
                stamp(f"Tohum {seed}: {i + 1}/{len(people)} kişi")
                d10.free_memory()
        with open(d8.OUT / f"22_kayitlar{SUFFIX}_t{seed}.pkl", "wb") as fh:
            pickle.dump({"people": people, "records": records}, fh)
        res = summarize_seed(people, records)
        results[seed] = res
        stamp(f"Tohum {seed}: N = 50 " + "; ".join(f"{v} {100 * res['fc'][f'50|{v}']['excess']:+.0f}" for v in VARIANTS)
              + f"; {L_STAR}. katmanla seçim " + ", ".join(f"{k} %{100 * res['selection']['50'][k][L_STAR]:.0f}" for k in PROMPTS))
        d10.free_memory()
    finish(results)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    if "--teshis" in sys.argv:
        diagnose()
    else:
        main()
