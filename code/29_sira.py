# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 29: Sıra. Olgular renk görevi öğretilmeden önce yazılınca (toplam açık yazım aşağı yukarı aynı kalarak), A'da
öğrenilen renk görevi B'nin olgularını daha iyi okuyabiliyor mu?

Neden: Deney 28'de açık yazım 4'e 1 dozla verilince B'ye özgü aktarım dar yazımda +13'ten +27'ye, çeşitli yazımda +26'dan
+38'e çıktı. Ama kişi başına cümle ancak iki katına çıktı; olgular da renk eğitiminin başında yazılmış oldu (açık parça
20. turda %91-97). Ölçütsüz gözlemler, artışın daha çok cümleden değil olguların erken yazılmasından gelebileceğini
düşündürüyordu. Literatür ise ters yönü gösteriyor. Allen-Zhu ve Li'de (3.1) olgular önce, kullanım sonra öğretilince
kullanım öbür kişilere çok az geçti; ikisi karışık öğretilince geçti. Jiang ve arkadaşlarında soru-cevap belgelerden önce
öğretilince yeni belgelerin bilgisi daha iyi kullanıldı, sonra öğretilince daha kötü. İki açıklama ters şey öngörüyor:
  - zamanlama: kullanım, olgular yazılmışken öğrenilirse olguyu okumayı öğreniyor; olgular yazılmadan başlarsa kişiden
    renge ezbere kayıyor. Öngörü: önce yazım aktarımı artırır.
  - eşzamanlılık: yazım, kullanım öğrenilirken yapılırsa olgu o kullanıma uygun biçimde saklanıyor (Deney 28'de ek yazımın
    hepsi renk eğitimiyle iç içeydi). Öngörü: önce yazım aktarımı artırmaz; ikinci evre kısalırsa azaltabilir.

Kurulum: Deney 26-27 birebir (model, kişiler, yarılar, çekimler, renk görevi yalnızca A'ya, koruma terimleri, ölçümler);
tek fark eğitimin başına eklenen bir ön yazım evresi. Seçilen kurulum: ikinci evre Deney 26-27'nin karma
eğitimi; dar ve çeşitli yazımla.
  - 1. evre (ön yazım): yalnızca açık parça (Deney 26 ya da 27'nin; 16 örnek ve kendi koruma terimi), durdurma ölçümü
    eşiğe (%99) gelene kadar; ölçüm her 20 adımda bir, en fazla 500 adım. Bu evrenin ayrı bir Adam durumu var (Deney
    28'in ek adımları gibi). A'nın renk görevi ve B'nin izlenen renk görevi bu evrede de ölçülüyor, eğitilmiyor.
  - 2. evre: Deney 26-27'nin karma eğitimi aynen. Her adımda açık parça ve A'nın renk görevi, gradyanlar toplanıyor; taze
    bir Adam; durdurma iki parça aynı ölçümde eşikte (%99 ve %97); en fazla 2000 adım. LoRA birinci evreden devam ediyor
    ve iki koşulda aynı başlangıçla kuruluyor (torch.manual_seed(tohum)).
  - Koşullar: çeşitli yazım, önce yazım (Deney 27'nin açık parçası) ve dar yazım, önce yazım (Deney 26'nın). Açık parçanın
    koruma terimi ve durdurma ölçümü Deney 28'deki gibi.
  - Karşılaştırma aynı tohum, kişi, yarı ve çekimlerle: birlikte (Deney 26 ve 27; 27_sonuclar.json) ve 4 kat doz (Deney
    28; 28_sonuclar.json). Böylece 2 x 3: yazım (dar, çeşitli) x sıra (birlikte, önce, 4 kat doz).
  - Renk güncellemesi sayısı ikinci evrenin adım sayısı; kişi başına açık cümle iki evrenin toplamı.

Ana ölçü: B'ye özgü aktarım (Deney 26-28): hücre içinde B'nin fazlası eksi yazılmayan kişilerin fazlası, B'nin örnek
sayısıyla ağırlıklı. Farklar: sıra etkisi = önce - birlikte (aynı yazımda); önce - 4 kat (aynı yazımda); etkileşim =
çeşitli yazımdaki sıra etkisi - dar yazımdaki sıra etkisi. Aralıklar: her tohumda kişiler 10000 kez yeniden örnekleniyor,
altı koşulda aynı örneklemeyle; tohumlar sabit.

Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Yeniden üretim: her tohumda yazımdan önceki içinden bölge, bağlamda bölge, renk görevi ve yarı başına renk görevi
     fazlası Deney 27'dekinden en fazla 2 puan farklı.
  1. Yazım çalışıyor (iki koşulda da): ön yazım her tohumda eşiğe varıyor; öğretilen kalıpta en az %95; soru-cevap bütün
     kişilerde ve B'de en az %80; A'da renk görevi en az %95.
  2. Ana ölçüt, önce yazım çeşitli yazımda aktarımı artırıyor: B'ye özgü aktarım (çeşitli, önce) Deney 27'dekinden en az
     10 puan yüksek ve eşleştirilmiş farkın %95 aralığı sıfırın üstünde.
  3. Dar yazımda da artırıyor: sıra etkisinin (dar) %95 aralığı sıfırın üstünde.
  4. Önce yazım dozun yerini tutmuyor: iki yazımda da önce - 4 kat farkının %95 aralığı sıfırın altında.
  5. Eski bilgi (iki koşulda da): bilinen başkentlerin en az %90'ı ve şehir -> bölge doğruluğunun en az %90'ı korunuyor.
  6. Yerine koyma değil (iki koşulda da): kimlik yoklamasında şehir seçimi en fazla %10.
Denetim (iki koşulda da):
  - yazılmayan kişilerde renk görevi fazlası +10'u geçerse olgudan bağımsız bir kestirme var; o koşulun sonuçları
    yorumlanmaz.
  - miktar: kişi başına açık cümle (tohum ortalaması) aynı yazımın birlikte koşulunun 1,5 katını geçerse sıra etkisi
    miktardan ayrılamaz; zamanlama yorumu yapılmaz.
Ölçüt olmadan raporlananlar: etkileşim; önce yazımda çeşitli - dar farkı; B'deki fazla ve kişi düzeyinde eşleştirilmiş
farkları; kalıp başına ve tohum başına renk görevi; ön yazımın süresi ve sonunda A ile B'nin renk görevi; B'nin eğitim
boyunca renk görevi; aynı sayıda renk güncellemesinde A'nın durdurma ölçümü ve B'nin izlenen renk görevi (altı koşulda);
yarı başına içinden bölge; bağlamda bölge; durduğu adım ve kişi başına açık cümle (renk eğitiminden önce ve sırasında).

Yorum:
  - 2 ve 3 tutarsa zamanlama: olgu, kullanım öğrenilmeden önce yazılınca kullanım olguyu okumayı öğreniyor; Deney 28'deki
    artışın en azından bir kısmı buradan. 4 de tutmazsa dozun etkisi büyük ölçüde zamanlamadan.
  - 2 tutmaz ve 4 tutarsa olguların önceden yazılmış olması tek başına yetmiyor; Deney 28'in etkisi miktardan ya da
    yazımın renk eğitimiyle iç içe olmasından (eşzamanlılık). Sıra etkisinin aralığı sıfırın altındaysa literatürün yönü:
    önce yazım zararlı.
  - 2 ile 3 farklı çıkarsa sıranın etkisi yazıma bağlı; etkileşim bunu gösterir.
Bir karışıklık: önce yazımda renk görevi daha hızlı öğrenilirse ikinci evre kısalır; kişi başına toplam cümle değişir ve
renk eğitimiyle iç içe yazım azalır. Miktar denetimi ve aynı sayıda renk güncellemesindeki karşılaştırma bunu izliyor.

Koşudan önce yazdığımız beklenti: 2 ve 3 tutmayacak, sıra etkisi sıfıra yakın olacak; 4 tutacak. Deney 28'den sonra
zamanlamayı düşünüyorduk. Ama literatürdeki iki çalışma eşzamanlılık yönünde; biri (Jiang ve arkadaşları) bizimkine yakın
bir kurulumda: önceden eğitilmiş bir modele yeni belgeler.

Deneme koşusundan sonra (tohum 0, 24 kişi, yarı başına 12; results/29_kayit_deneme.txt; karşılaştırma Deney 26-28'in
denemeleri):
  - Ölçüt 0 tuttu (en büyük fark 0,0 puan). Ön yazım çeşitli yazımda 60, dar yazımda 80 adımda eşiğe vardı. Bu evrede
    renk görevi şans düzeyinde kaldı: ön yazımın sonunda A %7 ve %15, B %6 ve %15.
  - İkinci evrede renk görevi çok hızlı öğrenildi. A'nın durdurma ölçümü 20 güncellemede %94 (çeşitli) ve %89 (dar);
    birlikte %25 ve %32, 4 kat %70 ve %54. İki koşul da 40 güncellemede durdu. Kişi başına açık cümle 67 ve 80; birlikte
    67. Miktar denetimi tamam (1,00 ve 1,20 kat).
  - B'ye özgü aktarım: dar önce +28,2 (birlikte +7,4, 4 kat +10,4); çeşitli önce +14,1 (birlikte +9,2, 4 kat +26,7).
    Sıra etkisi dar yazımda +20,8 [%95: +2,3, +39,3], çeşitli yazımda +4,9 [-14,8, +24,7]; etkileşim -15,9 [-36,4,
    +5,8]. Denemede ölçüt 2 tutmadı, 3 tuttu, 4 tutmadı. Deney 28'in denemesi etkileşimi yanlış göstermişti; tek tohum
    ve 12 B kişisiyle bu sayılar yorumlanmıyor.
  - B'nin izlenen renk görevi 20 ve 40 güncellemede dar önce %44 ve %39, çeşitli önce %40 ve %34; birlikte %18-21.
  - Dar yazımda ikinci evrede açık parçanın koruma terimi yükseldi: 20. adımda 0,39, 40. adımda 0,95; ön yazımın sonunda
    0,12. Ölçülebilir bir zarar görünmedi: başkentler %98, kimlik %0, yazılmayan kişilerde fazla +1. Tam koşuda izlenecek.
  - Tek değişiklik grafikte: B panelinin sağdaki etiketleri çerçeveye taşıyordu, sağ kenar genişletildi. Eğitim, ölçümler
    ve ölçütler değişmedi.
  - Süre 38 dakika (duraklama yok); ön yazım adımı 4,5-5,6 sn, karma adım 12-13 sn.

Çalıştırma: uv run --python 3.13 code/29_sira.py [--deneme] [--grafik]
"""
import importlib
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import torch

d28 = importlib.import_module("28_doz")
d27, d26, d26t = d28.d27, d28.d26, d28.d26t
d24, d23, d22, d14, d8, d10 = d28.d24, d28.d23, d28.d22, d28.d14, d28.d8, d28.d10

SEEDS, N_PEOPLE = d26.SEEDS, d26.N_PEOPLE
BASE, RICH, MIXED, TRANSFER, DIVERSE = d26.BASE, d26.RICH, d26.MIXED, d26.TRANSFER, d27.DIVERSE
NARROW4, DIVERSE4 = d28.NARROW4, d28.DIVERSE4
NARROW_FIRST, DIVERSE_FIRST = "dar yazım, önce yazım", "çeşitli yazım, önce yazım"
OURS = (DIVERSE_FIRST, NARROW_FIRST)  # koşulma sırası
ALL = (TRANSFER, NARROW_FIRST, NARROW4, DIVERSE, DIVERSE_FIRST, DIVERSE4)  # 2 x 3
EXPLICIT_PART, IMPLICIT_PART, WATCH_PART = d26.EXPLICIT_PART, d26.IMPLICIT_PART, d26.WATCH_PART
HALVES, NEW, N_T = d26.HALVES, d26.NEW, d26.N_T
SUFFIX = d23.SUFFIX
RESULTS, FIGURE = d8.OUT / f"29_sonuclar{SUFFIX}.json", d8.OUT / f"29_sira{SUFFIX}.png"
REF27 = d28.REF_RESULTS  # Deney 27 ve içindeki Deney 26: ölçüt 0 ve birlikte koşulları
REF28 = d28.RESULTS  # Deney 28: 4 kat doz koşulları
MAX_PRE = 500  # ön yazım en fazla
MAX_STEPS = d26.MAX_STEPS  # karma eğitim en fazla (Deney 26-27'deki gibi)
REPS = 10000
CONTRASTS = {  # ad: (koşul, eksi koşul)
    "sıra, dar": (NARROW_FIRST, TRANSFER),
    "sıra, çeşitli": (DIVERSE_FIRST, DIVERSE),
    "önce - 4 kat, dar": (NARROW_FIRST, NARROW4),
    "önce - 4 kat, çeşitli": (DIVERSE_FIRST, DIVERSE4),
    "çeşitlilik, önce": (DIVERSE_FIRST, NARROW_FIRST),
}
INTERACTION = "etkileşim"  # sıra, çeşitli - sıra, dar
PARTNER = {NARROW_FIRST: TRANSFER, DIVERSE_FIRST: DIVERSE}  # aynı yazımın birlikte koşulu
FOUR = {NARROW_FIRST: NARROW4, DIVERSE_FIRST: DIVERSE4}

# Deney 26'nın özet işlevi altı koşulla
d26.transfers = lambda rs: [c for c in ALL if c in rs[0]]
d26.OWN = DIVERSE_FIRST


# --- Eğitim ----------------------------------------------------------------------------------

def train_first(model, tok, mods, parts, watch, seed, stamp):
    """Önce yalnızca açık parça, durdurma ölçümü eşiğe gelene kadar (kendi Adam'ı); sonra Deney 26'nın train_transfer'ı
    (açık parça ve A'nın renk görevi, gradyanlar toplanıyor; taze bir Adam). LoRA iki evrede aynı."""
    d10.free_memory()
    for m in mods:
        m.reset()
    params = [prm for m in mods for prm in (m.A, m.B)]
    opt_pre = torch.optim.Adam(params, lr=d23.LR)  # 1. evre: ön yazım
    opt = torch.optim.Adam(params, lr=d23.LR)  # 2. evre: Deney 26-27'deki iyileştirici
    rng = np.random.default_rng(seed)
    pad = tok.pad_token_id
    explicit = parts[0]
    assert explicit["name"] == EXPLICIT_PART
    names = [p["name"] for p in parts]
    pre_history = {n: [] for n in names + [watch["name"]]}
    history = {n: [] for n in names + [watch["name"]]}
    reached, accs = {n: None for n in names}, {n: 0.0 for n in names}
    losses, kls, pre_losses, pre_kls = {}, {}, [], []

    def backward_part(part):
        # Deney 26'daki sırayla: örnekler, koruma istemleri, yazımsız olasılıklar, kayıp, koruma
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
        return loss.item(), kl.item()

    def evaluate(step, hist):
        model.eval()
        for part in parts:
            accs[part["name"]] = d23.first_token_acc(model, part["probe"], list(range(len(part["probe"]))), pad)
            hist[part["name"]].append([step, accs[part["name"]]])
        w = d23.first_token_acc(model, watch["probe"], list(range(len(watch["probe"]))), pad)
        hist[watch["name"]].append([step, w])
        model.train()
        return w

    def gpu():
        return torch.mps.driver_allocated_memory() / 2 ** 30 if d23.DEVICE == "mps" else 0.0

    model.train()
    pre, last = 0, time.time()
    for pre in range(1, MAX_PRE + 1):
        opt_pre.zero_grad()
        lo, kl = backward_part(explicit)
        opt_pre.step()
        pre_losses.append(lo)
        pre_kls.append(kl)
        if pre % d23.EVAL_EVERY == 0:
            w = evaluate(pre, pre_history)
            stamp(f"    ön yazım {pre}: açık parça kayıp {np.mean(pre_losses[-d23.EVAL_EVERY:]):.3f}, koruma "
                  f"{np.mean(pre_kls[-d23.EVAL_EVERY:]):.3f}, ölçüm %{100 * accs[EXPLICIT_PART]:.0f}; "
                  f"{IMPLICIT_PART} %{100 * accs[IMPLICIT_PART]:.0f}; {watch['name']} %{100 * w:.0f} "
                  f"({(time.time() - last) / d23.EVAL_EVERY:.1f} sn/adım, GPU {gpu():.1f} GB)")
            if accs[EXPLICIT_PART] >= explicit["target"]:
                break
            d10.free_memory()
            last = time.time()
    pre_reached = accs[EXPLICIT_PART] >= explicit["target"]
    pre_final = dict(accs) | {watch["name"]: pre_history[watch["name"]][-1][1] if pre_history[watch["name"]] else None}
    del opt_pre
    d10.free_memory()
    step, last = 0, time.time()
    for step in range(1, MAX_STEPS + 1):
        opt.zero_grad()
        for part in parts:
            losses[part["name"]], kls[part["name"]] = backward_part(part)
        opt.step()
        if step % d23.EVAL_EVERY == 0:
            w = evaluate(step, history)
            for part in parts:
                n = part["name"]
                if reached[n] is None and accs[n] >= part["target"]:
                    reached[n] = step
            stamp(f"    adım {step}: " + "; ".join(f"{n} kayıp {losses[n]:.3f}, koruma {kls[n]:.3f}, ölçüm "
                                             f"%{100 * accs[n]:.0f}" for n in names)
                  + f"; {watch['name']} %{100 * w:.0f} ({(time.time() - last) / d23.EVAL_EVERY:.1f} sn/adım, "
                    f"GPU {gpu():.1f} GB)")
            if all(accs[p["name"]] >= p["target"] for p in parts):
                break
            d10.free_memory()
            last = time.time()
    model.eval()
    del opt
    d10.free_memory()
    return {"pre_steps": pre, "pre_reached": bool(pre_reached), "pre_final": pre_final, "pre_history": pre_history,
            "steps": step, "extra": 0, "explicit_examples": (pre + step) * d23.BATCH,
            "stopped": all(accs[n] >= p["target"] for n, p in zip(names, parts)),
            "reached": reached, "final": dict(accs), "history": history, "kl": dict(kls)}


def sentences(train, n_people):
    """Kişi başına görülen açık cümle: (renk eğitiminden önce, renk eğitimi sırasında). Deney 26-27'de adım x 16,
    Deney 28'de tur x 64, burada ön yazım adımı x 16 + karma adım x 16."""
    before = train.get("pre_steps", 0) * d23.BATCH / n_people
    during = train["steps"] * (train.get("extra", 0) + 1) * d23.BATCH / n_people
    return before, during


# --- Ana ölçü: altı koşulda B'ye özgü aktarım ----------------------------------------------------

def contrasts_of(e):
    out = {k: e[a] - e[b] for k, (a, b) in CONTRASTS.items()}
    out[INTERACTION] = out["sıra, çeşitli"] - out["sıra, dar"]
    return out


def specific(saved):
    """Deney 26 teşhisinin hücre içi ölçüsü altı koşulda; farkların aralıkları altı koşulda aynı yeniden örneklemeyle."""
    people_all = json.loads((d8.OUT / "14_sonuclar.json").read_text())["people"]
    after = {c: {s: v["sonra"] for s, v in d26t.item_cells(saved, people_all, c).items()} for c in ALL}
    before = {s: v["önce"] for s, v in d26t.item_cells(saved, people_all, DIVERSE_FIRST).items()}
    seeds = list(after[DIVERSE_FIRST])
    est = {c: d26t.stratified(after[c])[0] for c in ALL}
    per_seed = {c: [d26t.stratified({s: after[c][s]})[0] for s in seeds] for c in ALL}
    point = contrasts_of(est)
    rng = np.random.default_rng(0)
    boots = {k: [] for k in point}
    for _ in range(REPS):
        pick = {s: {h: rng.integers(0, len(g), len(g)) for h, g in after[DIVERSE_FIRST][s].items()} for s in seeds}
        e = {c: d26t.stratified({s: {h: [after[c][s][h][j] for j in pick[s][h]] for h in after[c][s]}
                                 for s in seeds})[0] for c in ALL}
        for k, v in contrasts_of(e).items():
            boots[k].append(v)
    # B'deki fazla, kişi düzeyinde eşleştirilmiş (ölçüt değil)
    ex = {c: [] for c in ALL}
    for s in saved["seeds"]:
        R = saved["results"][str(s)]
        n = len(R[BASE]["persons"]["trained"])
        for c in ALL:
            per = d26t.per_person(R[c]["color_rows"]["kişiler"], n)
            ex[c].append(np.array([per[i] for i in R["halves"]["B"]]))
    plain = contrasts_of({c: float(np.mean(np.concatenate(ex[c]))) for c in ALL})
    pboots = {k: [] for k in plain}
    for _ in range(REPS):
        idx = [rng.integers(0, len(x), len(x)) for x in ex[DIVERSE_FIRST]]
        e = {c: float(np.mean(np.concatenate([x[j] for x, j in zip(ex[c], idx)]))) for c in ALL}
        for k, v in contrasts_of(e).items():
            pboots[k].append(v)
    pct = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {"est": est, "per_seed": per_seed, "before": d26t.stratified(before)[0],
            "before_per_seed": [d26t.stratified({s: before[s]})[0] for s in seeds],
            "contrasts": point, "contrast_ci": {k: pct(v) for k, v in boots.items()},
            "contrast_per_seed": [contrasts_of({c: per_seed[c][k] for c in ALL}) for k in range(len(seeds))],
            "plain": plain, "plain_ci": {k: pct(v) for k, v in pboots.items()}}


def report_specific(sp):
    print(f"\n  B'ye özgü aktarım (hücre içi B - yazılmayan fazla farkı): yazımdan önce {100 * sp['before']:+.1f} "
          f"(tohumlar " + "/".join(f"{100 * x:+.1f}" for x in sp["before_per_seed"]) + ")")
    for c in ALL:
        print(f"    {c:36s} {100 * sp['est'][c]:+5.1f} (tohumlar "
              + "/".join(f"{100 * x:+.1f}" for x in sp["per_seed"][c]) + ")")
    print("  Farklar [%95 aralığı] (tohumlar):")
    for k in list(CONTRASTS) + [INTERACTION]:
        lo, hi = sp["contrast_ci"][k]
        print(f"    {k:22s} {100 * sp['contrasts'][k]:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] ("
              + "/".join(f"{100 * x[k]:+.1f}" for x in sp["contrast_per_seed"]) + ")")
    print("  B'deki fazla, kişi düzeyinde eşleştirilmiş farklar (ölçüt değil): " + "; ".join(
        f"{k} {100 * sp['plain'][k]:+.1f} [{100 * sp['plain_ci'][k][0]:+.1f}, {100 * sp['plain_ci'][k][1]:+.1f}]"
        for k in list(CONTRASTS) + [INTERACTION]))


def report_order(results):
    rs = list(results.values())
    print("\n  Sıra ve miktar (renk güncellemesi: Deney 26-27 ve 29'da karma adım, Deney 28'de tur):")
    for c in ALL:
        tr = [r["_train"][c] for r in rs]
        sent = [sentences(t, N_PEOPLE) for t in tr]
        pre = (f"ön yazım " + "/".join(f"{t['pre_steps']}{'' if t['pre_reached'] else '!'}" for t in tr) + " adım; "
               if "pre_steps" in tr[0] else "")
        print(f"    {c:36s} {pre}renk güncellemesi " + "/".join(str(t["steps"]) for t in tr)
              + "; açık parça eşikte " + "/".join(str(t["reached"][EXPLICIT_PART]) for t in tr)
              + ", A'nın renk görevi eşikte " + "/".join(str(t["reached"][IMPLICIT_PART]) for t in tr)
              + f"; kişi başına açık cümle {np.mean([a + b for a, b in sent]):.0f} (renk eğitiminden önce "
              + f"{np.mean([a for a, _ in sent]):.0f}; tohumlar " + "/".join(f"{a + b:.0f}" for a, b in sent) + ")")
    for c in OURS:
        pf = [r["_train"][c]["pre_final"] for r in rs]
        print(f"    {c}, ön yazımın sonunda: açık parça %{100 * np.mean([p[EXPLICIT_PART] for p in pf]):.0f}, "
              f"A'nın renk görevi %{100 * np.mean([p[IMPLICIT_PART] for p in pf]):.0f}, B'nin renk görevi "
              f"%{100 * np.mean([p[WATCH_PART] for p in pf]):.0f}")

    def at_updates(c, part):
        cells = []
        for x in (20, 40, 60, 80, 100):
            v = [dict((int(a), b) for a, b in r["_train"][c]["history"][part]).get(x) for r in rs]
            v = [y for y in v if y is not None]
            cells.append(f"{x}: %{100 * np.mean(v):.0f}" if v else f"{x}: -")
        return "  ".join(cells)

    print("  A'nın durdurma ölçümü aynı sayıda renk güncellemesinde (tohum ortalaması; o noktaya varmayan tohum yok "
          "sayılıyor):")
    for c in ALL:
        print(f"    {c:36s} " + at_updates(c, IMPLICIT_PART))
    print("  B'nin izlenen renk görevi aynı sayıda renk güncellemesinde:")
    for c in ALL:
        print(f"    {c:36s} " + at_updates(c, WATCH_PART))


# --- Ölçütler --------------------------------------------------------------------------------

SHORT = {TRANSFER: "dar birlikte", NARROW_FIRST: "dar önce", NARROW4: "dar 4 kat", DIVERSE: "çeşitli birlikte",
         DIVERSE_FIRST: "çeşitli önce", DIVERSE4: "çeşitli 4 kat"}


def criteria(results, ref, sp):
    rs = list(results.values())
    mean_of = d26.mean_of
    lines = []
    diffs = []
    for s, r in results.items():
        b = ref["results"][str(s)][BASE]
        diffs.append(max([abs(r[BASE]["latent"]["excess"] - b["latent"]["excess"]),
                          abs(r[BASE]["context"]["excess"] - b["context"]["excess"]),
                          abs(r[BASE]["color_fresh"] - b["color_fresh"])]
                         + [abs(r[BASE]["color"][g]["excess"] - b["color"][g]["excess"]) for g in (*HALVES, NEW)]))
    lines.append((max(diffs) <= 0.02, f"0. yeniden üretim: yazımdan önce {REF27.name} ile en büyük fark "
                                      f"{100 * max(diffs):.1f} puan (eşik 2)"))
    ok, txt = True, []
    for c in OURS:
        pre = all(r["_train"][c]["pre_reached"] for r in rs)
        t, q = mean_of(rs, c, "recall_trained"), mean_of(rs, c, "recall_qa")
        qb, ca = mean_of(rs, c, "halves", "B", "recall_qa"), mean_of(rs, c, "color", "A", "acc")
        ok &= pre and t >= 0.95 and q >= 0.80 and qb >= 0.80 and ca >= 0.95
        txt.append(f"{SHORT[c]}: ön yazım {'her tohumda eşikte' if pre else 'EŞİĞE VARMAYAN TOHUM VAR'}, öğretilen "
                   f"%{100 * t:.0f}, soru-cevap %{100 * q:.0f} (B %{100 * qb:.0f}), A'da renk görevi %{100 * ca:.0f}")
    lines.append((ok, "1. yazım çalışıyor (eşikler %95, %80, %80, %95): " + "; ".join(txt)))
    d, (lo, hi) = sp["contrasts"]["sıra, çeşitli"], sp["contrast_ci"]["sıra, çeşitli"]
    lines.append((d >= 0.10 and lo > 0,
                  f"2. önce yazım çeşitli yazımda aktarımı artırıyor: B'ye özgü aktarım "
                  f"{100 * sp['est'][DIVERSE_FIRST]:+.1f}, Deney 27 {100 * sp['est'][DIVERSE]:+.1f}; fark {100 * d:+.1f} "
                  f"(eşik +10), %95 aralığı [{100 * lo:+.1f}, {100 * hi:+.1f}] (sıfırın üstünde olmalı)"))
    d, (lo, hi) = sp["contrasts"]["sıra, dar"], sp["contrast_ci"]["sıra, dar"]
    lines.append((lo > 0, f"3. dar yazımda da artırıyor: B'ye özgü aktarım {100 * sp['est'][NARROW_FIRST]:+.1f}, Deney 26 "
                          f"{100 * sp['est'][TRANSFER]:+.1f}; fark {100 * d:+.1f} [%95: {100 * lo:+.1f}, {100 * hi:+.1f}] "
                          f"(sıfırın üstünde olmalı)"))
    ok, txt = True, []
    for k in ("önce - 4 kat, dar", "önce - 4 kat, çeşitli"):
        d, (lo, hi) = sp["contrasts"][k], sp["contrast_ci"][k]
        ok &= hi < 0
        txt.append(f"{k} {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    lines.append((ok, "4. önce yazım dozun yerini tutmuyor (iki aralık da sıfırın altında olmalı): " + "; ".join(txt)))
    ok, txt = True, []
    cr0 = mean_of(rs, BASE, "city_region")
    for c in OURS:
        cap, cr = d26.capital_retention(rs, c), mean_of(rs, c, "city_region")
        ok &= cap >= 0.90 and cr >= 0.90 * cr0
        txt.append(f"{SHORT[c]}: başkent %{100 * cap:.0f}, şehir->bölge %{100 * cr:.0f}")
    lines.append((ok, f"5. eski bilgi (eşikler %90 ve %{90 * cr0:.0f}): " + "; ".join(txt)))
    ok, txt = True, []
    for c in OURS:
        ident = mean_of(rs, c, "identity_city")
        ok &= ident <= 0.10
        txt.append(f"{SHORT[c]} %{100 * ident:.0f}")
    lines.append((ok, "6. kimlik, şehir seçimi (eşik %10): " + "; ".join(txt)))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    out = [{"ok": bool(ok), "text": text} for ok, text in lines]
    for c in OURS:
        xn = mean_of(rs, c, "color", NEW, "excess")
        text = f"denetim ({SHORT[c]}): yazılmayan kişilerde fazla {100 * xn:+.0f} puan (+10'u geçerse yorumlanmaz)"
        print(f"  [{'tamam' if xn <= 0.10 else 'SORUN'}] {text}")
        out.append({"ok": bool(xn <= 0.10), "text": text})
        own = np.mean([sum(sentences(r["_train"][c], N_PEOPLE)) for r in rs])
        ref_c = np.mean([sum(sentences(r["_train"][PARTNER[c]], N_PEOPLE)) for r in rs])
        text = (f"miktar ({SHORT[c]}): kişi başına açık cümle {own:.0f}, birlikte koşulunda {ref_c:.0f} "
                f"({own / ref_c:.2f} kat; 1,5 katı geçerse zamanlama yorumu yapılmaz)")
        print(f"  [{'tamam' if own <= 1.5 * ref_c else 'SORUN'}] {text}")
        out.append({"ok": bool(own <= 1.5 * ref_c), "text": text})
    return out


# --- Grafik ----------------------------------------------------------------------------------

TONES = {BASE: "#b0b0b0", TRANSFER: "#d07a1f", NARROW_FIRST: "#b8336a", NARROW4: "#8f4a12",
         DIVERSE: "#1a9e8f", DIVERSE_FIRST: "#b57ad8", DIVERSE4: "#0a6aa0"}
LABELS = {BASE: "yazımdan önce", TRANSFER: "dar yazım, birlikte (Deney 26)", NARROW_FIRST: "dar yazım, önce yazım",
          NARROW4: "dar yazım, 4 kat doz (Deney 28)", DIVERSE: "çeşitli yazım, birlikte (Deney 27)",
          DIVERSE_FIRST: "çeşitli yazım, önce yazım", DIVERSE4: "çeşitli yazım, 4 kat doz (Deney 28)"}
TICKS = {BASE: "yazımdan\nönce", TRANSFER: "dar\nbirlikte\n(D26)", NARROW_FIRST: "dar\nönce", NARROW4: "dar\n4 kat\n(D28)",
         DIVERSE: "çeşitli\nbirlikte\n(D27)", DIVERSE_FIRST: "çeşitli\nönce", DIVERSE4: "çeşitli\n4 kat\n(D28)"}
XS = {BASE: 0.0, TRANSFER: 1.3, NARROW_FIRST: 2.1, NARROW4: 2.9, DIVERSE: 4.2, DIVERSE_FIRST: 5.0, DIVERSE4: 5.8}
GROUP_LABELS = d26.GROUP_LABELS
MARKS = ["o", "s", "^"]
carried = d28.carried


def plot(saved, path):
    rs = list(saved["results"].values())
    sp = saved.get("specific")
    mean_of = d26.mean_of
    conds = [BASE] + list(ALL)
    fig, axes = plt.subplots(2, 3, figsize=(21, 11.5))

    def style(c, g):
        if g == "A":
            return dict(color=TONES[c])
        return dict(color="white", edgecolor=TONES[c], hatch="///", linewidth=1.2)

    def seed_marks(ax, x, seeds, ms=7):
        for k, s in enumerate(seeds):
            ax.plot(x + (k - (len(seeds) - 1) / 2) * 0.15, s, marker=MARKS[k % 3], ms=ms, ls="none",
                    color="#222222", mfc="white", mew=1.3)

    # A: ana ölçü
    ax = axes[0, 0]
    if sp:
        vals = []
        for c, x in XS.items():
            v = sp["before"] if c == BASE else sp["est"][c]
            seeds = sp["before_per_seed"] if c == BASE else sp["per_seed"][c]
            ax.bar(x, 100 * v, 0.62, color=TONES[c])
            seed_marks(ax, x, [100 * s for s in seeds])
            pts = [100 * v] + [100 * s for s in seeds]
            vals += pts
            if v >= 0:
                ax.text(x, max(pts) + 2, f"{100 * v:+.1f}", ha="center", va="bottom", fontsize=10)
            else:
                ax.text(x, min(pts) - 2, f"{100 * v:+.1f}", ha="center", va="top", fontsize=10)
        thr = 100 * (sp["est"][DIVERSE] + 0.10)
        ax.hlines(thr, XS[DIVERSE_FIRST] - 0.4, XS[DIVERSE_FIRST] + 0.4, color="#222222", lw=1.2, ls=":")
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        handles = [Line2D([], [], color="#222222", marker=MARKS[k % 3], ms=7, ls="none", mfc="white", mew=1.3,
                          label=f"tohum {saved['seeds'][k]}") for k in range(len(sp["per_seed"][DIVERSE_FIRST]))]
        handles.append(Line2D([], [], color="#222222", lw=1.2, ls=":",
                              label=f"ölçüt 2 eşiği: Deney 27 + 10 ({thr:+.1f})"))
        ax.legend(handles=handles, fontsize=8, loc="upper left", frameon=False)
        ax.set_ylim(min(-15, min(vals) - 10), max(vals + [thr]) + 22)
    ax.set_xticks(list(XS.values()), [TICKS[c] for c in XS], fontsize=8)
    ax.set_xlim(-0.6, 6.4)
    ax.set_ylabel("hücre içi fazla farkı, B - yazılmayan (puan)")
    ax.set_title("A. Ana ölçü: B'ye özgü aktarım (şehir önceliği ayıklanmış)", loc="left")

    # B: farklar
    ax = axes[0, 1]
    rows = [("sıra, dar", "sıra etkisi, dar yazım\n(önce - Deney 26; ölçüt 3)"),
            ("sıra, çeşitli", "sıra etkisi, çeşitli yazım\n(önce - Deney 27; ölçüt 2)"),
            (INTERACTION, "etkileşim: çeşitli eksi dar\nsıra etkisi"),
            ("önce - 4 kat, dar", "önce - 4 kat doz, dar\n(Deney 28; ölçüt 4)"),
            ("önce - 4 kat, çeşitli", "önce - 4 kat doz, çeşitli\n(Deney 28; ölçüt 4)"),
            ("çeşitlilik, önce", "çeşitlilik etkisi, önce yazım\n(çeşitli - dar)")]
    if sp:
        lo_all, hi_all = [], []
        for y, (k, _) in enumerate(rows):
            v = 100 * sp["contrasts"][k]
            lo, hi = (100 * x for x in sp["contrast_ci"][k])
            seeds = [100 * x[k] for x in sp["contrast_per_seed"]]
            ax.hlines(y, lo, hi, color="#222222", lw=2)
            ax.plot(v, y, "o", color="#222222", ms=9)
            for j, s in enumerate(seeds):
                ax.plot(s, y + 0.25, marker=MARKS[j % 3], ms=6, ls="none", color="#555555", mfc="white", mew=1.1)
            lo_all += [lo] + seeds
            hi_all += [hi] + seeds
            ax.text(max([hi] + seeds) + 1.5, y, f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=9)
        ax.plot([10], [1], marker="|", ms=22, mew=1.5, color="#222222", ls="none")
        ax.set_xlim(min(-10, min(lo_all) - 5), max(max(hi_all), 10) + 32)  # sağdaki etiketler çerçeveye taşmasın
        handles = [Line2D([], [], color="#222222", marker="o", ms=8, lw=2, label="tohumların birleşiği, %95 aralığı"),
                   Line2D([], [], color="#222222", marker="|", ms=14, mew=1.5, ls="none", label="ölçüt 2 eşiği (+10)")]
        handles += [Line2D([], [], color="#555555", marker=MARKS[k % 3], ms=6, ls="none", mfc="white", mew=1.1,
                           label=f"tohum {saved['seeds'][k]}") for k in range(len(sp["contrast_per_seed"]))]
        ax.legend(handles=handles, fontsize=8, loc="lower right", ncol=2, frameon=True, facecolor="white",
                  edgecolor="none", framealpha=1)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=9)
    ax.set_ylim(len(rows) + 0.5, -0.6)
    ax.set_xlabel("B'ye özgü aktarım farkı (puan; aynı kişi ve çekimlerle eşleştirilmiş)")
    ax.set_title("B. Sıra, doz ve çeşitlilik", loc="left")

    # C: renk görevi, yarı başına
    ax = axes[0, 2]
    groups = list(HALVES) + [NEW]
    xs_g, w = np.arange(len(groups)), 0.84 / len(conds)
    for j, c in enumerate(conds):
        for x, g in zip(xs_g, groups):
            xo = x + (j - (len(conds) - 1) / 2) * w
            acc, ch = 100 * mean_of(rs, c, "color", g, "acc"), 100 * mean_of(rs, c, "color", g, "chance")
            ax.bar(xo, acc, w * 0.92, color=TONES[c], label=LABELS[c] if x == 0 else None)
            ax.hlines(ch, xo - w * 0.42, xo + w * 0.42, color="#222222", lw=2, ls=(0, (2, 1.5)))
            ax.text(xo, max(acc, ch) + 1.5, f"{acc:.0f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(xs_g, [GROUP_LABELS[g] for g in groups], fontsize=9)
    ax.set_ylim(0, 150)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("doğru (%)")
    ax.set_title("C. Renk görevi (yeni taze çekimler)", loc="left")
    hs, ls_ = ax.get_legend_handles_labels()
    chance = Line2D([], [], color="#222222", lw=2, ls=(0, (2, 1.5)))
    ax.legend(hs + [chance], ls_ + ["seçenek içi şans"], fontsize=8, loc="upper center", ncol=2, frameon=False)

    # D: öğrenme eğrileri, renk güncellemesine göre
    ax = axes[1, 0]
    top = max(r["_train"][c]["steps"] for r in rs for c in ALL)
    grid = np.arange(d23.EVAL_EVERY, top + 1, d23.EVAL_EVERY)
    for c in ALL:
        # eğri, koşulun son tohumunun durduğu yerde bitiyor; erken duran tohum son değeriyle sayılıyor
        grid_c = grid[grid <= max(r["_train"][c]["steps"] for r in rs)]
        for n, ls, lw in ((IMPLICIT_PART, "--", 1.3), (WATCH_PART, "-", 2.2 if c in OURS else 1.6)):
            ys = np.mean([carried(r["_train"][c]["history"][n], grid_c) for r in rs], 0)
            ax.plot(grid_c, 100 * ys, color=TONES[c], ls=ls, lw=lw, marker="o" if len(grid_c) < 3 else None, ms=4)
    ax.axhline(100 * d24.IMPLICIT_TARGET, color="#999999", lw=0.8, ls=":")
    handles = [Line2D([], [], color="#555555", ls="--", lw=1.3, label="renk görevi, A (öğretilen)"),
               Line2D([], [], color="#555555", ls="-", lw=2, label="renk görevi, B (yalnızca izleniyor)")]
    handles += [Line2D([], [], color=TONES[c], lw=3, label=LABELS[c]) for c in ALL]
    ax.legend(handles=handles, fontsize=8, loc="upper center", ncol=2, frameon=False)
    ax.set_xlabel("renk görevi güncellemesi\n(Deney 26-27 ve 29: karma adım; Deney 28: tur = 3 ek açık adım + 1 karma "
                  "adım)", fontsize=9)
    ax.set_ylabel("durdurma ölçümü (%; tohum ortalaması)\nerken duran tohum son değeriyle sayılıyor", fontsize=9)
    ax.set_ylim(0, 140)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("D. Renk görevinin öğrenilmesi (önce yazımda ön yazımdan sonra)", loc="left")

    # E: içinden bölge
    ax = axes[1, 1]
    bars = [(BASE, None, XS[BASE])] + [(c, g, XS[c] + (k - 0.5) * 0.34) for c in ALL for k, g in enumerate(HALVES)]
    for c, half, x in bars:
        v = 100 * (mean_of(rs, c, "latent", "excess") if half is None
                   else mean_of(rs, c, "halves", half, "latent", "excess"))
        ax.bar(x, v, 0.62 if half is None else 0.3, **(style(c, half) if half else dict(color=TONES[c])))
        ax.text(x, max(v, 0) + 1.5, f"{v:+.0f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ctx, emb = 100 * mean_of(rs, BASE, "context", "excess"), 100 * mean_of(rs, BASE, "embedding")
    ax.axhline(ctx, color="#555555", lw=1.4, label=f"olgu bağlamda, yazımdan önce ({ctx:+.0f})")
    ax.axhline(emb, color="#555555", lw=1.4, ls="-.", label=f"modelsiz gömme benzerliği ({emb:+.0f})")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(list(XS.values()), [TICKS[c] for c in XS], fontsize=8)
    ax.set_xlim(-0.6, 6.4)
    ax.set_ylim(min(-5, ax.get_ylim()[0]), max(ctx, emb) + 18)
    ax.set_ylabel("içinden bölge seçim fazlası (puan)")
    ax.set_title("E. Öğretilmeyen kullanım: içinden bölge (dolu: A, taralı: B)", loc="left")
    ax.legend(fontsize=8, loc="upper left", frameon=False)

    # F: kişi başına açık cümle, renk eğitiminden önce ve sırasında
    ax = axes[1, 2]
    tops = []
    for c in ALL:
        x = XS[c]
        sent = [sentences(r["_train"][c], N_PEOPLE) for r in rs]
        b, d = np.mean([a for a, _ in sent]), np.mean([z for _, z in sent])
        if b > 0:
            ax.bar(x, b, 0.62, color="white", edgecolor=TONES[c], hatch="///", linewidth=1.2)
        ax.bar(x, d, 0.62, bottom=b, color=TONES[c], edgecolor="white", linewidth=1.0)
        totals = [a + z for a, z in sent]
        seed_marks(ax, x, totals, ms=6)
        upd = np.mean([r["_train"][c]["steps"] for r in rs])
        tops.append(max([b + d] + totals))
        ax.text(x, max([b + d] + totals) + 3, f"{b + d:.0f}\n({upd:.0f})", ha="center", va="bottom", fontsize=8)
    ax.set_xticks([XS[c] for c in ALL], [TICKS[c] for c in ALL], fontsize=8)
    ax.set_xlim(0.7, 6.4)
    ax.set_ylim(0, max(tops) * 1.35 + 10)
    ax.set_ylabel("kişi başına görülen açık cümle")
    ax.set_title("F. Yazımın miktarı ve sırası", loc="left")
    handles = [Patch(facecolor="white", edgecolor="#555555", hatch="///", label="renk eğitiminden önce (ön yazım)"),
               Patch(facecolor="#555555", label="renk eğitimi sırasında"),
               Line2D([], [], color="#222222", marker="o", ms=6, ls="none", mfc="white", mew=1.3,
                      label="tohumlar (toplam)")]
    ax.legend(handles=handles, fontsize=8, loc="upper left", frameon=False,
              title="sayılar: toplam (renk güncellemesi)", title_fontsize=8)

    n = saved["people"]
    fig.suptitle(f"Deney 29: sıra (Qwen3-4B-Base; {len(rs)} tohum x {n} kişi, yarı başına {n // 2})", fontsize=14)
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
    ref27, ref28 = json.loads(REF27.read_text()), json.loads(REF28.read_text())
    assert ref27["final"] and ref28["final"], "karşılaştırma dosyalarından biri henüz bitmemiş"
    tok, model = d22.load()
    mods = d23.add_lora(model)
    setting = {"rank": d23.RANK, "alpha": d23.ALPHA, "lr": d23.LR}
    assert setting == ref27["settings"] == ref28["settings"], setting
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stamp(f"{d22.MODEL_NAME}; {len(pool)} şehirlik havuz; tohum başına {N_PEOPLE} kişi; koşullar: {', '.join(OURS)} "
          f"(ön yazım en fazla {MAX_PRE} adım, ardından Deney 26-27'nin karma eğitimi); karşılaştırma {REF27.name}, "
          f"{REF28.name}")
    capitals = list(d8.CAPITALS.items())
    pad = tok.pad_token_id
    results = {}

    def write(final, crit=None, sp=None):
        RESULTS.write_text(json.dumps({"seeds": SEEDS, "people": N_PEOPLE, "final": final, "criteria": crit,
                                       "conditions": list(OURS), "max_pre": MAX_PRE, "specific": sp,
                                       "settings": setting, "reference": [REF27.name, REF28.name],
                                       "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))

    for seed in SEEDS:
        torch.manual_seed(seed)
        people = [dict(p) for p in saved["people"][str(seed)]][:N_PEOPLE]
        halves = d26.halves_of(len(people), seed)
        m27, m28 = ref27["results"][str(seed)], ref28["results"][str(seed)]
        assert m27["halves"] == halves == m28["halves"], "yarılar Deney 27-28'dekiyle aynı değil"
        embed = d14.embedding_choice(model, tok, people)["fc_excess"]
        neighbors, new_people = d23.outsiders(people, seed)
        # Deney 26-28'le aynı çekimler ve aynı dolaylı koruma istemleri
        rng = np.random.default_rng(2400 + seed)
        std = d26.color_set(tok, people, pool, np.random.default_rng(2450 + seed), 1)
        pool_probe = d26.color_set(tok, people, pool, np.random.default_rng(2470 + seed), 2)
        rng.choice(len(pool_probe), min(d23.PROBE, len(pool_probe)), replace=False)  # Deney 25'in durdurma kümesi seçimi
        probe_of = {h: [it["data"] for it in pool_probe if it["i"] in set(idx)] for h, idx in halves.items()}
        sets = {"std": std, "fresh": d26.color_set(tok, people, pool, np.random.default_rng(2650 + seed), d26.DRAWS),
                "new": d26.color_set(tok, new_people, pool, np.random.default_rng(2680 + seed), d26.NEW_DRAWS)}
        res = {"_train": {}, "halves": halves}
        results[seed] = res
        d23.lora_on(mods, False)
        res[BASE] = d26.measure(model, tok, people, new_people, capitals, embed, halves, sets, pad)
        cb = res[BASE]["color"]
        stamp(f"Tohum {seed}, {BASE}: içinden bölge {100 * res[BASE]['latent']['excess']:+.0f}, bağlamda "
              f"{100 * res[BASE]['context']['excess']:+.0f}, renk görevi %{100 * res[BASE]['color_fresh']:.0f}; yeni "
              f"çekimlerde fazla A {100 * cb['A']['excess']:+.0f}, B {100 * cb['B']['excess']:+.0f}, yazılmayan "
              f"{100 * cb[NEW]['excess']:+.0f}")
        rich = d23.examples(tok, people, d23.RICH_T)  # Deney 26'nın 24 cümlesi; iki koşulda da durdurma ölçümü
        probe = [rich[i] for i in np.random.default_rng(seed).choice(len(rich), min(d23.PROBE, len(rich)),
                                                                     replace=False)]
        g = np.random.default_rng(2700 + seed)
        explicit_of = {
            DIVERSE_FIRST: {"name": EXPLICIT_PART, "target": d23.TARGET, "probe": probe,  # Deney 27'nin açık parçası
                            "batch_of": lambda r: [d27.diverse_example(tok, r, people[int(r.integers(len(people)))])
                                                   for _ in range(d23.BATCH)],
                            "guard": [tok(d27.diverse_prompt(g, n)).input_ids for n in neighbors
                                      for _ in range(d27.GUARD_PER_NAME)]},
            NARROW_FIRST: {"name": EXPLICIT_PART, "target": d23.TARGET, "probe": probe,  # Deney 26'nın açık parçası
                           "batch_of": lambda r, data=rich: [data[i] for i in r.choice(len(data), d23.BATCH,
                                                                                       replace=False)],
                           "guard": [tok(prefix + tpl.format(name=n)).input_ids
                                     for n in neighbors for tpl in d23.RICH_T for prefix in d23.PREFIXES]}}
        group_a = [people[i] for i in halves["A"]]

        def implicit_batch(r, group=group_a):
            picks = [(group[int(r.integers(len(group)))], int(r.integers(N_T))) for _ in range(d23.BATCH)]
            return [d24.encode(tok, *d24.implicit_item(r, p["name"], p["city"], pool, t)) for p, t in picks]

        implicit = {"name": IMPLICIT_PART, "target": d24.IMPLICIT_TARGET, "batch_of": implicit_batch,
                    "probe": probe_of["A"],
                    "guard": [tok(d24.implicit_item(rng, n, str(rng.choice(cities)), pool, t)[0]).input_ids
                              for n in neighbors for t in range(N_T)]}
        watch = {"name": WATCH_PART, "probe": probe_of["B"]}
        for cond in OURS:
            explicit = explicit_of[cond]
            torch.manual_seed(seed)  # iki koşulda aynı LoRA başlangıcı
            stamp(f"Tohum {seed}, {cond}: önce yalnızca açık parça (bütün kişiler, koruma {len(explicit['guard'])} "
                  f"istem, ayrı Adam) %{100 * d23.TARGET:.0f}'a kadar; sonra karma eğitim, renk görevi yalnızca A "
                  f"({len(group_a)} kişi); eşikler %{100 * d23.TARGET:.0f} ve %{100 * d24.IMPLICIT_TARGET:.0f}")
            t1 = time.time()
            res["_train"][cond] = train_first(model, tok, mods, [explicit, implicit], watch, seed, stamp)
            res["_train"][cond]["seconds"] = time.time() - t1
            res[cond] = d26.measure(model, tok, people, new_people, capitals, embed, halves, sets, pad)
            r, tr = res[cond], res["_train"][cond]
            kept = np.array(r["capitals"])[np.array(res[BASE]["capitals"])].mean()
            b, d = sentences(tr, N_PEOPLE)
            ref_c = m27[PARTNER[cond]]
            stamp(f"Tohum {seed}, {cond}: ön yazım {tr['pre_steps']} adım"
                  f"{'' if tr['pre_reached'] else ' (EŞİĞE VARMADI)'}, renk güncellemesi {tr['steps']}"
                  f"{'' if tr['stopped'] else ' (EŞİĞE VARMADAN DURDU)'}; kişi başına açık cümle {b + d:.0f} (önce "
                  f"{b:.0f}); renk görevi A %{100 * r['color']['A']['acc']:.0f} (fazla "
                  f"{100 * r['color']['A']['excess']:+.0f}), B %{100 * r['color']['B']['acc']:.0f} (fazla "
                  f"{100 * r['color']['B']['excess']:+.0f}; birlikte {100 * ref_c['color']['B']['excess']:+.0f}, 4 kat "
                  f"{100 * m28[FOUR[cond]]['color']['B']['excess']:+.0f}), yazılmayan "
                  f"%{100 * r['color'][NEW]['acc']:.0f} (fazla {100 * r['color'][NEW]['excess']:+.0f}); öğretilen "
                  f"%{100 * r['recall_trained']:.0f}, soru-cevap %{100 * r['recall_qa']:.0f} (B "
                  f"%{100 * r['halves']['B']['recall_qa']:.0f}), içinden bölge {100 * r['latent']['excess']:+.0f} (A "
                  f"{100 * r['halves']['A']['latent']['excess']:+.0f}, B {100 * r['halves']['B']['latent']['excess']:+.0f}), "
                  f"bağlamda {100 * r['context']['excess']:+.0f}, şehir->bölge %{100 * r['city_region']:.0f}, başkent "
                  f"%{100 * kept:.0f}, kimlik 'şehir' %{100 * r['identity_city']:.0f}")
            d23.lora_on(mods, False)
            d10.free_memory()
            write(final=False)  # ara kayıt
        # Deney 26-28: aynı tohum, kişi, yarı ve çekimler
        for c in (TRANSFER, DIVERSE):
            res[c], res["_train"][c] = m27[c], m27["_train"][c]
        for c in (NARROW4, DIVERSE4):
            res[c], res["_train"][c] = m28[c], m28["_train"][c]
        for c in (RICH, MIXED):
            if c in m27:
                res[c] = m27[c]
        write(final=False)
    print("\nÖzet: tohumların ortalaması")
    d26.summarize(results)
    report_order(results)
    write(final=False)
    sp = specific(json.loads(RESULTS.read_text()))
    report_specific(sp)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results, ref27, sp)
    write(final=True, crit=crit, sp=sp)
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
