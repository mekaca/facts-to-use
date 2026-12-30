# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 25: Karma yazım. Aynı olgu iki kullanımla birlikte yazılınca öğretilmeyen üçüncü bir kullanıma geçiyor mu?

Deney 24: Qwen3-4B-Base'e LoRA ile yazılan olgu yalnızca yazıldığı kullanımda işe yarıyor. Açık yazım (zengin yazım,
"X lives in" -> şehir) soru-cevapta %97, ama şehrin bağlamdaki rengini bulma görevinde %12 (yazımdan önce %9). Dolaylı
yazım (o renk görevi) renk görevinde %96, ama soru-cevapta %5. İçinden bölge iki yazımda da modelsiz gömme benzerliği
tabanında ya da altında (+19 ve +25; taban +29). Aynı olgu bağlamdayken üç kullanımı da yapıyor: hatırlama %100, bölge
+68, renk görevi %94. Soru: ağırlıktaki bağ, tek kullanımla öğretildiği için mi dar? Lampinen ve ark. (2025) ince ayarla
öğretilen bilginin daha büyük bir bilgi yapısına gömülünce daha iyi genellediğini, Allen-Zhu ve Li (Part 3.1)
çeşitlendirilmiş verinin bilgiyi çıkarılabilir kıldığını buldu.

Kurulum: Deney 24'ün modeli, kişileri (tohum başına 48), çekimleri, koruma terimi ve ölçümleri. Tek yeni koşul:
  karma yazım: her adımda iki parti; ikisinin kaybı ayrı geri yayılıyor, gradyanlar toplanıp tek adım atılıyor.
    açık parça   : Deney 24'ün zengin yazımının verisinden 16 örnek (6 kalıp x 4 önek, kişi başına 24);
    dolaylı parça: Deney 24'ün dolaylı yazımı gibi 16 taze çekim (3 renk kalıbı ve çoktan seçmeli kalıp).
  Her parçanın koruma terimi kendi kalıplarında, Deney 24'teki istemlerden her adımda 16'sıyla. LoRA rank 16, alfa 32,
  öğrenme hızı 2e-4 (iki yazımla aynı). Durdurma: iki ölçüm aynı anda eşikte (açık örneklerden 256'sında ilk token %99;
  sabit taze çekim kümesinde %97), 20 adımda bir ölçülüyor; en fazla 2000 adım. Bölge hiçbir eğitim örneğinde yok.
Karşılaştırma: Deney 24'ün zengin ve dolaylı yazımları; aynı tohum, kişi, çekim ve ölçümler (24_sonuclar.json). Yazımdan
önceki model bu deneyde yeniden ölçülüyor (ölçüt 0).
Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Yeniden üretim: her tohumda yazımdan önce içinden bölge, bağlamda bölge ve renk görevi Deney 24'tekinden en fazla 2
     puan farklı. Tutmazsa Deney 24'le karşılaştırma (ölçüt 3) geçersiz.
  1. Yazım iki kullanımda da çalışıyor: öğretilen kalıpta en az %95, soru-cevap en az %80, renk görevinde (taze çekim) en
     az %95.
  2. Ana ölçüt: içinden bölge hem yazımdan önce bağlamdakinin en az yarısı, hem modelsiz gömme benzerliği tabanının en az
     10 puan üstünde (Deney 24'teki eşik).
  3. Tek yazımlardan iyi: içinden bölge Deney 24'ün zengin ve dolaylı yazımlarının her birinden en az 8 puan yüksek.
  4. Eski bilgi: bilinen başkentlerin en az %90'ı korunuyor; şehir -> bölge doğruluğu öncekinin en az %90'ı.
  5. Yerine koyma değil: kimlik yoklamasında şehir seçimi en fazla %10.
Ölçüt olmadan raporlananlar: bölge sorusunda şehrin en iyi bölgeyi geçme oranı (refleks); bağlamda bölge, öğretilen ve
öğretilmeyen kişilerle; iki parçanın eşiğe ilk ulaştığı adım (Deney 24'te tek başına zengin yazım 80/80/100, dolaylı yazım
200/220/180 adımda durdu).
Yorum:
  - 1 ve 2 tutarsa iki kullanımla yazılan olgu öğretilmeyen bir kullanıma geçiyor: ağırlık tarafında eksik olan bir
    bileşen değil, kullanım çeşitliliği.
  - 2 tutmayıp 3 tutarsa çeşitlilik kısmen yardım ediyor, ama bağlam düzeyine yaklaşmıyor.
  - 2 ve 3 tutmazsa iki kullanımla yazılan bilgi de bağlı kalıyor. Bu iki şeyden biri olabilir: iki kullanım ayrı ayrı
    yazılıyor, ya da ortak bir bağ var ama modelin kendi bölge okuması onu kullanamıyor. Bunları ayırmak bir aktarım testi
    ister (renk görevini kişilerin yalnızca yarısına öğretip öbür yarıda ölçmek).
  - Şehir öne oranı düşük kalıp soru-cevap yüksekse refleks açık yazımın kaçınılmaz sonucu değil.
  - Bir parça Deney 24'tekinden belirgin erken eşiğe ulaşırsa iki kullanım bir şey paylaşıyor olabilir; geç ulaşması iki
    ayrı yazımın aynı LoRA'da yarıştığına işaret edebilir. Adam her parametrenin adımını iki parçanın toplam gradyanına
    göre ölçeklediği için bu yalnızca bir ipucu.
Uyarı: karma yazım daha çok veri görüyor ve açık parça kendi eşiğine ulaştıktan sonra da eğitiliyor. Deney 24'te yavaş
yazım (100-140 adım) zengin yazımla aynı içinden bölgeyi verdi; yine de bir düşüş bu fazla eğitimden gelebilir.
Beklentimiz: 2 tutmayacak. Allen-Zhu ve Li'de (Part 3.2) çıkarılabilen bilgide bile basit bir işlem (ay paritesi) düşünce
zinciri olmadan zayıf kalıyor; Balesni ve ark.'nda ince ayarla yazılan olgular içinden ancak kısmen birleşiyor.

Deneme koşusundan sonra (tohum 0, 24 kişi; results/25_kayit_deneme.txt):
  - Yazımdan önce Deney 24'ün denemesiyle aynı (en büyük fark 0,0 puan). Açık parça 60., dolaylı parça 120. adımda eşikte;
    koşu 120 adımda durdu. Karma yazım: soru-cevap %100, renk görevi %97, içinden bölge +47 (şehir öne %83), bağlamda +86
    (yazımdan önce +83), başkent %98, kimlik %0. Ölçüt 2 bu tohumda tuttu (eşik +42), beklentimizin tersine. Deney 24'ün
    denemesinde aynı tohum ve kişilerle dolaylı yazım +22, yavaş yazım +24 vermişti (o denemenin tasarımı son hâlinden
    farklıydı).
  - Fark ettiğimiz bir açık: iki tek yazım bölgeyi kişilerin farklı kısımlarında bulduruyorsa, karma yazım ortak bir bağ
    olmadan da ikisinin birleşimine ulaşır. Deney 24'ün sayılarıyla bu bağımsız birleşim +39 (tohumlar +38/+39/+39):
    ölçüt 2'nin eşiğine çok yakın, ölçüt 3'ün eşiklerinin üstünde. Yani 2 ve 3 tutsa da ortak bir bağ gösterilmiş olmaz.
    Ölçütleri değiştirmedik; bağımsız birleşim tahmini ölçütsüz raporlanıyor (independent_union). Karma yazım bu tahminin
    belirgin üstündeyse iki kullanım bir şey paylaşıyor olabilir; yakınındaysa iki ayrı yol yetiyor. Kesin ayrım aktarım
    testini ister.
  - Denemede GPU belleği 13,4'ten 16,4 GB'a çıktı, adım 13 saniyeden 24-53 saniyeye uzadı (makinede takas alanı neredeyse
    doluydu). Artık her ölçümden sonra önbellek boşaltılıyor; hesap değişmiyor. Grafiğe bağımsız birleşim eklendi.

Çalıştırma: uv run --python 3.13 code/25_karma_yazim.py [--deneme] [--grafik]
"""
import importlib
import json
import re
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

d24 = importlib.import_module("24_yazim_bicimi")
d23 = d24.d23
d22, d14, d8, d10 = d24.d22, d24.d14, d24.d8, d24.d10

SEEDS = d23.SEEDS
N_PEOPLE = d24.N_PEOPLE
MAX_STEPS = d24.MAX_STEPS
BASE, RICH, IMPLICIT, MIXED = d24.BASE, d24.RICH, d24.IMPLICIT, "karma yazım"
CONDITIONS = [BASE, RICH, IMPLICIT, MIXED]  # zengin ve dolaylı yazım Deney 24'ten
EXPLICIT_PART, IMPLICIT_PART = "açık parça", "dolaylı parça"
MARGIN = 0.08
SUFFIX = d23.SUFFIX
RESULTS, FIGURE = d8.OUT / f"25_sonuclar{SUFFIX}.json", d8.OUT / f"25_karma_yazim{SUFFIX}.png"
REF_RESULTS = d8.OUT / ("24_sonuclar_deneme_ilk.json" if d8.TRIAL else "24_sonuclar.json")
REF_LOG = d8.OUT / "24_kayit.txt"


# --- Eğitim ----------------------------------------------------------------------------------

def train_mixed(model, tok, mods, parts, seed, stamp):
    """Her adımda her parçadan bir parti: kelime kaybı (cevapta) ve koruma terimi ayrı geri yayılıyor, gradyanlar
    toplanıp tek Adam adımı atılıyor. Bütün parçaların durdurma ölçümü aynı anda eşikteyse ya da MAX_STEPS'te duruyor."""
    d10.free_memory()
    for m in mods:
        m.reset()
    params = [prm for m in mods for prm in (m.A, m.B)]
    opt = torch.optim.Adam(params, lr=d23.LR)
    rng = np.random.default_rng(seed)
    pad = tok.pad_token_id
    names = [p["name"] for p in parts]
    history, reached, accs = {n: [] for n in names}, {n: None for n in names}, {n: 0.0 for n in names}
    losses, kls = {}, {}
    model.train()
    step, last = 0, time.time()
    for step in range(1, MAX_STEPS + 1):
        opt.zero_grad()
        for part in parts:
            batch = part["batch_of"](rng)
            ids, att, labels = d23.collate(batch, range(len(batch)), pad)
            rows = [part["guard"][i] for i in rng.choice(len(part["guard"]), d23.BATCH, replace=False)]
            d23.lora_on(mods, False)
            with torch.no_grad():
                before = d23.slot_logprobs(model, rows, pad)
            d23.lora_on(mods, True)
            loss = model(input_ids=ids, attention_mask=att, labels=labels, use_cache=False).loss
            loss.backward()
            kl = (before.exp() * (before - d23.slot_logprobs(model, rows, pad))).sum(-1).mean()
            (d23.KL_WEIGHT * kl).backward()
            losses[part["name"]], kls[part["name"]] = loss.item(), kl.item()
            del ids, att, labels, before, loss, kl
        opt.step()
        if step % d23.EVAL_EVERY == 0:
            model.eval()
            for part in parts:
                n = part["name"]
                accs[n] = d23.first_token_acc(model, part["probe"], list(range(len(part["probe"]))), pad)
                history[n].append([step, accs[n]])
                if reached[n] is None and accs[n] >= part["target"]:
                    reached[n] = step
            model.train()
            mem = torch.mps.driver_allocated_memory() / 2 ** 30 if d23.DEVICE == "mps" else 0.0
            stamp(f"    adım {step}: " + "; ".join(f"{n} kayıp {losses[n]:.3f}, koruma {kls[n]:.3f}, ölçüm "
                                                 f"%{100 * accs[n]:.0f}" for n in names)
                  + f" ({(time.time() - last) / d23.EVAL_EVERY:.1f} sn/adım, GPU {mem:.1f} GB)")
            if all(accs[p["name"]] >= p["target"] for p in parts):
                break
            d10.free_memory()  # denemeden sonra: önbellek büyüyüp adımları yavaşlatıyordu; hesabı değiştirmiyor
            last = time.time()
    model.eval()
    del opt
    d10.free_memory()
    return {"steps": step, "reached": reached, "final": dict(accs), "history": history, "kl": dict(kls)}


# --- Deney 24'ün kayıtları -------------------------------------------------------------------

def d24_curves():
    """Deney 24'ün günlüğünden tek başına yazımların durdurma ölçümü: {tohum: {koşul: [[adım, doğruluk], ...]}}."""
    head = re.compile(r"Tohum (\d+), (zengin yazım|dolaylı yazım|yavaş yazım) \(rank")
    row = re.compile(r"adım (\d+): .*durdurma ölçümü %(\d+)")
    curves, cur = {}, None
    for line in REF_LOG.read_text().splitlines():
        m = head.search(line)
        if m:
            cur = m.groups()
            curves.setdefault(cur[0], {})[cur[1]] = []
            continue
        m = row.search(line)
        if m and cur:
            curves[cur[0]][cur[1]].append([int(m.group(1)), int(m.group(2)) / 100])
        elif "Tohum" in line:
            cur = None
    return {s: {c: v for c, v in cc.items() if c in (RICH, IMPLICIT)} for s, cc in curves.items()}


# --- Özet, ölçütler, grafik ------------------------------------------------------------------

mean_of = d24.mean_of


def capital_retention(rs, cond):
    """Yazımdan önce bilinen başkentlerden yazımdan sonra da bilinenlerin oranı. Deney 24'ün koşullarında önceki durum
    Deney 24'ün kendi yazımdan önceki ölçümü."""
    kept = []
    for r in rs:
        before = np.array(r[cond].get("base_capitals", r[BASE]["capitals"]))
        kept.append(np.array(r[cond]["capitals"])[before].mean() if before.any() else np.nan)
    return float(np.nanmean(kept))


def present(rs):
    return [c for c in CONDITIONS if c in rs[0]]


def chance_of(v):
    return v["latent"]["fc"] - v["latent"]["excess"]


def independent_union(r):
    """Denemeden sonra, tam koşudan önce eklendi; ölçüt değil. Kişilerin bir kısmı olgu sayesinde doğru, geri kalanı
    şansla cevaplanıyor sayılırsa olgu sayesinde doğru cevaplanan oran k = fazla / (1 - şans). İki tek yazımın bu
    kişileri birbirinden bağımsız olsaydı karma yazımda k = 1 - (1 - k_zengin)(1 - k_dolaylı) olurdu. Fazlaya iki tek
    yazımın ortalama şansıyla çevriliyor; böylece tahmin karma yazımın sonucundan önce sabit."""
    ks = [min(max(r[c]["latent"]["excess"] / (1 - chance_of(r[c])), 0.0), 1.0) for c in (RICH, IMPLICIT)]
    return (1 - (1 - ks[0]) * (1 - ks[1])) * (1 - np.mean([chance_of(r[c]) for c in (RICH, IMPLICIT)]))


def summarize(results):
    rs = list(results.values())
    print("\n  koşul                       öğretilen  soru-cevap  renk (taze)  içinden bölge (şehir öne)  bağlamda (yeni"
          " kişiler)  şehir->bölge  başkent  kimlik")
    for c in present(rs):
        tag = f"{c} (Deney 24)" if c in (RICH, IMPLICIT) else c
        print(f"  {tag:26s}   %{100 * mean_of(rs, c, 'recall_trained'):3.0f}       %{100 * mean_of(rs, c, 'recall_qa'):3.0f}"
              f"        %{100 * mean_of(rs, c, 'color_fresh'):3.0f}      {100 * mean_of(rs, c, 'latent', 'excess'):+4.0f} "
              f"(%{100 * mean_of(rs, c, 'latent', 'city_wins'):3.0f})"
              f"              {100 * mean_of(rs, c, 'context', 'excess'):+4.0f} ({100 * mean_of(rs, c, 'context_new', 'excess'):+4.0f})"
              f"            %{100 * mean_of(rs, c, 'city_region'):3.0f}"
              f"       %{100 * capital_retention(rs, c):3.0f}    %{100 * mean_of(rs, c, 'identity_city'):3.0f}")
    print(f"  modelsiz gömme benzerliği: {100 * mean_of(rs, BASE, 'embedding'):+.0f} (tohumlar "
          + "/".join(f"{100 * r[BASE]['embedding']:+.0f}" for r in rs) + ")")
    tr = [r["_train"][MIXED] for r in rs]
    print("  karma yazım, durduğu adım: " + "/".join(str(t["steps"]) for t in tr) + "; eşiğe ilk ulaştığı adım: "
          + "; ".join(f"{p} " + "/".join(str(t["reached"][p]) for t in tr) for p in (EXPLICIT_PART, IMPLICIT_PART)))
    if RICH in rs[0]:
        print("  Deney 24, tek başına durduğu adım: "
              + "; ".join(f"{c} " + "/".join(str(r['_train'][c]['steps']) for r in rs) for c in (RICH, IMPLICIT)))
    for c in present(rs):
        print(f"  {c}, tohumlar, içinden bölge: " + "/".join(f"{100 * r[c]['latent']['excess']:+.0f}" for r in rs)
              + "; şehir öne: " + "/".join(f"%{100 * r[c]['latent']['city_wins']:.0f}" for r in rs))
    if RICH in rs[0]:
        us = [independent_union(r) for r in rs]
        print(f"  iki tek yazım bağımsız birleşseydi (denemeden sonra eklendi, ölçüt değil): içinden bölge "
              f"{100 * np.mean(us):+.0f} (tohumlar " + "/".join(f"{100 * u:+.0f}" for u in us) + f"); karma yazım "
              f"{100 * mean_of(rs, MIXED, 'latent', 'excess'):+.0f}")
    print("  örnek soru-cevap (karma yazım):", rs[0][MIXED]["samples_qa"])


def criteria(results, ref):
    rs = list(results.values())
    lines = []
    diffs = []
    for s, r in results.items():
        b = ref["results"][str(s)][BASE]
        diffs.append(max(abs(r[BASE]["latent"]["excess"] - b["latent"]["excess"]),
                         abs(r[BASE]["context"]["excess"] - b["context"]["excess"]),
                         abs(r[BASE]["color_fresh"] - b["color_fresh"])))
    lines.append((max(diffs) <= 0.02, f"0. yeniden üretim: yazımdan önce {REF_RESULTS.name} ile en büyük fark "
                                      f"{100 * max(diffs):.1f} puan (eşik 2)"))
    t, q, cf = (mean_of(rs, MIXED, k) for k in ("recall_trained", "recall_qa", "color_fresh"))
    lines.append((t >= 0.95 and q >= 0.80 and cf >= 0.95,
                  f"1. iki kullanım: öğretilen kalıpta %{100 * t:.0f} (eşik %95), soru-cevap %{100 * q:.0f} (eşik %80), "
                  f"renk görevi %{100 * cf:.0f} (eşik %95)"))
    ctx0, emb = mean_of(rs, BASE, "context", "excess"), mean_of(rs, BASE, "embedding")
    thr = max(0.5 * ctx0, emb + 0.10)
    lat = mean_of(rs, MIXED, "latent", "excess")
    lines.append((lat >= thr, f"2. içinden bölge {100 * lat:+.0f}; eşik {100 * thr:+.0f} (bağlamdakinin yarısı "
                              f"{50 * ctx0:+.0f}, gömme tabanı + 10 = {100 * emb + 10:+.0f})"))
    if RICH in rs[0]:
        singles = {c: mean_of(rs, c, "latent", "excess") for c in (RICH, IMPLICIT)}
        lines.append((all(lat >= v + MARGIN for v in singles.values()),
                      f"3. tek yazımlardan iyi: karma {100 * lat:+.0f}; " + ", ".join(f"{c} {100 * v:+.0f}" for c, v in
                                                                                    singles.items())
                      + f" (eşik her birinin {100 * MARGIN:.0f} puan üstü)"))
    else:
        print("  [--] 3. tek yazımlardan iyi: denemede Deney 24'ün aynı tasarımla koşulmuş tek yazımları yok")
    cap, cr, cr0 = capital_retention(rs, MIXED), mean_of(rs, MIXED, "city_region"), mean_of(rs, BASE, "city_region")
    lines.append((cap >= 0.90 and cr >= 0.90 * cr0, f"4. eski bilgi: başkent %{100 * cap:.0f} (eşik %90), şehir->bölge "
                                                    f"%{100 * cr:.0f} (eşik %{90 * cr0:.0f})"))
    ident = mean_of(rs, MIXED, "identity_city")
    lines.append((ident <= 0.10, f"5. kimlik: şehir seçimi %{100 * ident:.0f} (eşik %10)"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


TONES = {BASE: "#b0b0b0", RICH: "#2a78d6", IMPLICIT: "#2e9e6a", MIXED: "#9c3d99"}
LABELS = {BASE: "yazımdan önce", RICH: "zengin yazım (Deney 24)", IMPLICIT: "dolaylı yazım (Deney 24)",
          MIXED: "karma yazım"}
SHORT = {BASE: "yazımdan\nönce", RICH: "zengin\n(Deney 24)", IMPLICIT: "dolaylı\n(Deney 24)", MIXED: "karma"}


def plot(saved, path):
    rs = list(saved["results"].values())
    conds = present(rs)
    fig, axes = plt.subplots(2, 3, figsize=(21, 11.5))

    def bars(ax, metrics, title, ylabel, ylim=None, signed=False):
        xs = np.arange(len(metrics))
        w = 0.8 / len(conds)
        for j, c in enumerate(conds):
            ys = [100 * fn(rs, c) for _, fn in metrics]
            off = (j - (len(conds) - 1) / 2) * w
            ax.bar(xs + off, ys, w * 0.92, color=TONES[c], label=LABELS[c])
            for x, y in zip(xs + off, ys):
                ax.text(x, max(y, 0) + 1.5, f"{y:+.0f}" if signed else f"{y:.0f}", ha="center", fontsize=8)
        ax.set_xticks(xs, [m for m, _ in metrics], fontsize=9)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        ax.set_title(title, fontsize=11, loc="left")
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    bars(axes[0, 0], [("öğretilen kalıp\n(Note: X lives in)", lambda r, c: mean_of(r, c, "recall_trained")),
                      ("soru-cevap\n(Where does X live?)", lambda r, c: mean_of(r, c, "recall_qa")),
                      ("renk görevi\n(taze çekim)", lambda r, c: mean_of(r, c, "color_fresh"))],
         "A. İki öğretilen kullanım", "doğru (%)", (0, 112))

    ax = axes[0, 1]
    vals = [100 * mean_of(rs, c, "latent", "excess") for c in conds]
    ax.bar(range(len(conds)), vals, 0.6, color=[TONES[c] for c in conds])
    for x, y in enumerate(vals):
        ax.text(x, max(y, 0) + 1.5, f"{y:+.0f}", ha="center", fontsize=9)
    ctx0, emb = 100 * mean_of(rs, BASE, "context", "excess"), 100 * mean_of(rs, BASE, "embedding")
    ax.axhline(ctx0, color="#555555", lw=1.2, label=f"olgu bağlamda, yazımdan önce ({ctx0:+.0f})")
    ax.axhline(max(ctx0 / 2, emb + 10), color="#555555", lw=1.0, ls=":",
               label=f"ölçüt 2 eşiği ({max(ctx0 / 2, emb + 10):+.0f})")
    ax.axhline(emb, color="#eb6834", lw=1.2, ls="--", label=f"modelsiz gömme benzerliği ({emb:+.0f})")
    if RICH in conds:
        u = 100 * np.mean([independent_union(r) for r in rs])
        xm = conds.index(MIXED)
        ax.hlines(u, xm - 0.38, xm + 0.38, color="#222222", lw=2.2, ls=(0, (2, 1.5)),
                  label=f"iki tek yazım bağımsız birleşseydi ({u:+.0f})")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(len(conds)), [f"{SHORT[c]}\nşehir öne %{100 * mean_of(rs, c, 'latent', 'city_wins'):.0f}"
                                      for c in conds], fontsize=9)
    ax.set_ylabel("içinden bölge seçim fazlası (puan)")
    ax.set_ylim(min(-5, min(vals) - 5), ctx0 + 28)
    ax.set_title("B. Üçüncü kullanım: içinden bölge", fontsize=11, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")

    bars(axes[0, 2], [("şehir -> bölge\n(şehir soruda)", lambda r, c: mean_of(r, c, "city_region")),
                      ("bilinen başkentler\nkorunuyor", lambda r, c: capital_retention(r, c)),
                      ("'kişi mi şehir mi'\nşehir seçimi", lambda r, c: mean_of(r, c, "identity_city")),
                      ("bölge sorusunda\nşehir öne geçiyor", lambda r, c: mean_of(r, c, "latent", "city_wins"))],
         "C. Eski bilgi, kimlik ve cevabın şehre kayması", "%", (0, 112))
    bars(axes[1, 0], [("bölge, olgu bağlamda\n(öğretilen kişiler)", lambda r, c: mean_of(r, c, "context", "excess")),
                      ("bölge, olgu bağlamda\n(öğretilmeyen kişiler)", lambda r, c: mean_of(r, c, "context_new", "excess"))],
         "D. Yazımdan sonra bağlamdaki birleştirme", "bölge seçim fazlası (puan)", signed=True)

    ax = axes[1, 1]
    for r in rs:
        h = r["_train"][MIXED]["history"]
        for part, ls in ((EXPLICIT_PART, "-"), (IMPLICIT_PART, "--")):
            if h[part]:
                xs, ys = zip(*h[part])
                ax.plot(xs, [100 * y for y in ys], color=TONES[MIXED], ls=ls, lw=1.8)
    handles = [Line2D([], [], color=TONES[MIXED], ls="-", lw=1.8, label="karma: açık parça"),
               Line2D([], [], color=TONES[MIXED], ls="--", lw=1.8, label="karma: dolaylı parça")]
    for cc in (saved.get("d24_curves") or {}).values():
        for c, ls in ((RICH, "-"), (IMPLICIT, "--")):
            if cc.get(c):
                xs, ys = zip(*cc[c])
                ax.plot(xs, [100 * y for y in ys], color=TONES[c], ls=ls, lw=1.2, alpha=0.85)
    if saved.get("d24_curves"):
        handles += [Line2D([], [], color=TONES[RICH], ls="-", lw=1.2, label="zengin yazım tek başına (Deney 24)"),
                    Line2D([], [], color=TONES[IMPLICIT], ls="--", lw=1.2, label="dolaylı yazım tek başına (Deney 24)")]
    ax.axhline(99, color="#999999", lw=0.8, ls=":")
    ax.axhline(97, color="#999999", lw=0.8, ls=":")
    ax.set_ylim(0, 105)
    ax.set_xlabel("eğitim adımı")
    ax.set_ylabel("durdurma ölçümü (%)")
    ax.set_title("E. Öğrenme eğrileri (her çizgi bir tohum; eşikler %99 ve %97)", fontsize=11, loc="left")
    ax.legend(handles=handles, fontsize=8.5, frameon=False, loc="lower right")

    ax = axes[1, 2]
    cols = [("gömme\ntabanı", lambda r: r[BASE]["embedding"])] + \
           [(SHORT[c], lambda r, c=c: r[c]["latent"]["excess"]) for c in conds if c not in (BASE, MIXED)]
    if RICH in conds:
        cols.append(("bağımsız\nbirleşim\n(tahmin)", independent_union))
    cols.append((SHORT[MIXED], lambda r: r[MIXED]["latent"]["excess"]))
    top = -100.0
    for k, (s, r) in enumerate(saved["results"].items()):
        ys = [100 * fn(r) for _, fn in cols]
        top = max(top, *ys)
        ax.plot(range(len(cols)), ys, color="#555555", lw=1.0, marker="os^"[k % 3], ms=7, label=f"tohum {s}")
    ax.axhline(max(ctx0 / 2, emb + 10), color="#555555", lw=1.0, ls=":", label="ölçüt 2 eşiği (ortalama)")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(len(cols)), [n for n, _ in cols], fontsize=9)
    ax.set_xlim(-0.4, len(cols) - 0.6)
    ax.set_ylim(min(-5, ax.get_ylim()[0]), top + 15)
    ax.set_ylabel("içinden bölge seçim fazlası (puan)")
    ax.set_title("F. Tohum başına içinden bölge", fontsize=11, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    fig.suptitle(f"Deney 25: karma yazım (Qwen3-4B-Base; {len(rs)} tohum x {saved['people']} kişi)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Ana akış --------------------------------------------------------------------------------

def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:5.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    pool = d24.city_pool(saved)
    cities = sorted(pool)
    ref = json.loads(REF_RESULTS.read_text())
    tok, model = d22.load()
    mods = d23.add_lora(model)
    setting = {"rank": d23.RANK, "alpha": d23.ALPHA, "lr": d23.LR}
    assert setting == d24.SETTINGS[RICH] == d24.SETTINGS[IMPLICIT], setting
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stamp(f"{d22.MODEL_NAME}; {len(pool)} şehirlik havuz; tohum başına {N_PEOPLE} kişi; karşılaştırma {REF_RESULTS.name}")
    capitals = list(d8.CAPITALS.items())
    pad = tok.pad_token_id
    results = {}

    def write(final, crit=None, curves=None):
        RESULTS.write_text(json.dumps({"seeds": SEEDS, "people": N_PEOPLE, "final": final, "criteria": crit,
                                       "settings": setting, "reference": REF_RESULTS.name, "d24_curves": curves,
                                       "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))

    for seed in SEEDS:
        torch.manual_seed(seed)
        people = [dict(p) for p in saved["people"][str(seed)]][:N_PEOPLE]
        embed = d14.embedding_choice(model, tok, people)["fc_excess"]
        neighbors, new_people = d23.outsiders(people, seed)
        # Deney 24'le aynı çekimler: ölçüm (taze), durdurma ölçümü ve dolaylı koruma istemleri aynı sırayla
        rng = np.random.default_rng(2400 + seed)
        fresh = d24.implicit_examples(tok, people, pool, np.random.default_rng(2450 + seed), 1)
        pool_probe = d24.implicit_examples(tok, people, pool, np.random.default_rng(2470 + seed), 2)
        implicit_probe = [pool_probe[i] for i in rng.choice(len(pool_probe), min(d23.PROBE, len(pool_probe)), replace=False)]
        res = {"_train": {}}
        d23.lora_on(mods, False)
        res[BASE] = d23.evaluate(model, tok, people, new_people, capitals, embed)
        res[BASE]["color_fresh"] = d23.first_token_acc(model, fresh, list(range(len(fresh))), pad)
        stamp(f"Tohum {seed}, {BASE}: içinden bölge {100 * res[BASE]['latent']['excess']:+.0f}, bağlamda "
              f"{100 * res[BASE]['context']['excess']:+.0f} (yeni kişiler {100 * res[BASE]['context_new']['excess']:+.0f}), "
              f"renk görevi %{100 * res[BASE]['color_fresh']:.0f}")
        data = d23.examples(tok, people, d23.RICH_T)
        explicit = {"name": EXPLICIT_PART, "target": d23.TARGET,
                    "batch_of": lambda r, data=data: [data[i] for i in r.choice(len(data), d23.BATCH, replace=False)],
                    "probe": [data[i] for i in np.random.default_rng(seed).choice(len(data), min(d23.PROBE, len(data)),
                                                                                 replace=False)],
                    "guard": [tok(prefix + tpl.format(name=n)).input_ids
                              for n in neighbors for tpl in d23.RICH_T for prefix in d23.PREFIXES]}

        def implicit_batch(r, people=people):
            picks = [(people[int(r.integers(len(people)))], int(r.integers(len(d24.COLOR_T) + 1)))
                     for _ in range(d23.BATCH)]
            return [d24.encode(tok, *d24.implicit_item(r, p["name"], p["city"], pool, t)) for p, t in picks]

        implicit = {"name": IMPLICIT_PART, "target": d24.IMPLICIT_TARGET, "batch_of": implicit_batch,
                    "probe": implicit_probe,
                    "guard": [tok(d24.implicit_item(rng, n, str(rng.choice(cities)), pool, t)[0]).input_ids
                              for n in neighbors for t in range(len(d24.COLOR_T) + 1)]}
        stamp(f"Tohum {seed}, {MIXED}: açık parça {len(data)} örnek ({len(explicit['guard'])} koruma istemi), dolaylı "
              f"parça her adımda taze çekim ({len(implicit['guard'])} koruma istemi); eşikler %{100 * d23.TARGET:.0f} "
              f"ve %{100 * d24.IMPLICIT_TARGET:.0f}")
        t1 = time.time()
        res["_train"][MIXED] = train_mixed(model, tok, mods, [explicit, implicit], seed, stamp)
        res["_train"][MIXED]["seconds"] = time.time() - t1
        res[MIXED] = d23.evaluate(model, tok, people, new_people, capitals, embed)
        res[MIXED]["color_fresh"] = d23.first_token_acc(model, fresh, list(range(len(fresh))), pad)
        kept = np.array(res[MIXED]["capitals"])[np.array(res[BASE]["capitals"])].mean()
        stamp(f"Tohum {seed}, {MIXED}: öğretilen %{100 * res[MIXED]['recall_trained']:.0f}, soru-cevap "
              f"%{100 * res[MIXED]['recall_qa']:.0f}, renk görevi %{100 * res[MIXED]['color_fresh']:.0f}, içinden bölge "
              f"{100 * res[MIXED]['latent']['excess']:+.0f} (şehir öne %{100 * res[MIXED]['latent']['city_wins']:.0f}), "
              f"bağlamda {100 * res[MIXED]['context']['excess']:+.0f} (yeni kişiler "
              f"{100 * res[MIXED]['context_new']['excess']:+.0f}), şehir->bölge %{100 * res[MIXED]['city_region']:.0f}, "
              f"başkent %{100 * kept:.0f}, kimlik 'şehir' %{100 * res[MIXED]['identity_city']:.0f}")
        d23.lora_on(mods, False)
        d10.free_memory()
        if not d8.TRIAL:  # Deney 24'ün tek yazımları: aynı tohum, kişi ve çekimler
            for c in (RICH, IMPLICIT):
                res[c] = dict(ref["results"][str(seed)][c], kaynak="Deney 24",
                              base_capitals=ref["results"][str(seed)][BASE]["capitals"])
                res["_train"][c] = ref["results"][str(seed)]["_train"][c]
        results[seed] = res
        write(final=False)  # ara kayıt
    curves = None if d8.TRIAL else d24_curves()
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results, ref)
    write(final=True, crit=crit, curves=curves)
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
