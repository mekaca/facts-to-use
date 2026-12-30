# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 28: Doz. Açık yazım kişi başına yaklaşık dört kat cümleyle yapılınca, A'da öğrenilen renk görevi B'nin
olgularını daha iyi okuyabiliyor mu? Bir artış varsa çeşitliliğe mi bağlı, yoksa olgunun yalnızca daha çok yazılmasına mı?

Neden: Deney 27'de açık yazım aynı miktarda (kişi başına yaklaşık 50 cümle) ama çeşitli cümlelerle yapılınca B'ye özgü
aktarım +13'ten +26'ya çıktı. Yine de A'nın (+98) dörtte biri. Allen-Zhu ve Li'de bilginin çıkarılabilmesi kişi başına
çeşitli yazılışlar ve uzun bir ön eğitim istiyor; Berglund ve arkadaşlarında açıklama başına yüzlerce yazılış vardı.
Deney 27'nin 50 cümlesi az olabilir. Soru: doz artınca aktarım A'ya yaklaşıyor mu, bir tavanda mı duruyor? Bir artış
varsa kaynağı daha çok farklı cümle mi, yoksa olgunun daha çok (ve renk eğitimine göre daha erken) yazılması mı?

Kurulum: Deney 27 birebir (model, kişiler, yarılar, çekimler, renk görevi yalnızca A'ya, koruma terimleri, durdurma
kuralı, ölçümler); tek fark açık yazımın dozu. Seçilen kurulum: karışık 4'e 1 ve aynı dozda dar yazım.
  - Her karma adımın (Deney 26-27'deki adım: açık parça ve A'nın renk görevi, gradyanlar toplanıyor) önüne açık parçayla
    üç ek adım geliyor: 4'e 1. Bu dört adıma bir tur diyoruz. Ek adımlar Deney 26-27'nin açık parçasıyla aynı (16 örnek
    ve kendi koruma terimi). Kişi başına görülen açık cümle sayısı yaklaşık dört katına çıkıyor (tur x 64 / 48).
    [Denemede böyle olmadı: eğitim erken durdu, doz 1,6 ve 3,2 kat; aşağıda "Deneme koşusundan sonra".]
  - Ek adımlar ayrı bir Adam durumuyla yapılıyor. Böylece karma adımın iyileştiricisi, Deney 26-27'deki gibi, yalnızca
    karma adımın gradyanlarını görüyor. Tek bir Adam'da ek adımlar ikinci moment kestirimini seyreltir ve renk
    adımlarının etkin büyüklüğünü değiştirirdi. LoRA iki koşulda da aynı başlangıçla kuruluyor (torch.manual_seed(tohum)).
  - Ölçüm her 20 turda bir (Deney 26-27'de her 20 adımda; yani renk görevi aynı sayıda güncellemede ölçülüyor).
    Durdurma aynı: iki parça aynı ölçümde eşikte (%99 ve %97). En fazla 500 tur (Deney 26-27 en geç 200. adımda durdu).
  - İki koşul:
      çeşitli yazım, 4 kat doz: açık parça Deney 27'nin çeşitli cümleleri (her adımda şablonlardan yeni cümleler);
      dar yazım, 4 kat doz: açık parça Deney 26'nın 24 cümlesi (kişi başına aynı 24 cümle).
    Açık parçanın koruma terimi ve durdurma ölçümü her koşulda kendi 1 katlık karşılığınınki.
  - Karşılaştırma (aynı tohum, kişi, yarı ve çekimler; 27_sonuclar.json): çeşitli yazım, 1 kat (Deney 27) ve dar
    yazım, 1 kat (Deney 26'nın korumalı koşulu). Böylece 2 x 2 bir düzen: yazım (dar, çeşitli) x doz (1, 4 kat).

Ana ölçü: B'ye özgü aktarım (Deney 26 teşhisinin hücre içi ölçüsü; Deney 27'de önceden yazıldı). Taze çekimler doğru
şehrin bir A şehri olup olmadığına ve kaç çeldiricinin A şehri olduğuna göre hücrelere ayrılıyor; hücre içinde B'nin
fazlası eksi yazılmayan kişilerin fazlası, B'nin örnek sayısıyla ağırlıklı. Deney 26'da +13, Deney 27'de +26. Farkların
aralıkları: her tohumda kişiler 10000 kez yeniden örnekleniyor, dört koşulda aynı örneklemeyle; tohumlar sabit.
  doz etkisi = 4 kat - 1 kat (aynı yazımda); etkileşim = çeşitli yazımdaki doz etkisi - dar yazımdaki doz etkisi.

Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Yeniden üretim: her tohumda yazımdan önceki içinden bölge, bağlamda bölge, renk görevi ve yarı başına renk görevi
     fazlası Deney 27'dekinden en fazla 2 puan farklı.
  1. Yazım çalışıyor (iki koşulda da): öğretilen kalıpta en az %95; soru-cevap bütün kişilerde ve B'de en az %80; A'da
     renk görevi en az %95.
  2. Ana ölçüt, doz çeşitli yazımda aktarımı artırıyor: B'ye özgü aktarım (çeşitli, 4 kat) Deney 27'dekinden en az 10
     puan yüksek ve eşleştirilmiş farkın %95 aralığı sıfırın üstünde.
  3. Doz etkisi çeşitliliğe bağlı: etkileşimin %95 aralığı sıfırın üstünde.
  4. Güçlü aktarım: çeşitli yazım, 4 kat dozda B'deki renk görevi fazlası A'dakinin en az yarısı.
  5. Eski bilgi (iki koşulda da): bilinen başkentlerin en az %90'ı ve şehir -> bölge doğruluğunun en az %90'ı korunuyor.
  6. Yerine koyma değil (iki koşulda da): kimlik yoklamasında şehir seçimi en fazla %10.
Denetim (iki koşulda da): yazılmayan kişilerde renk görevi fazlası +10'u geçerse olgudan bağımsız bir kestirme var; o
koşulun sonuçları yorumlanmaz.
Ölçüt olmadan raporlananlar: dar yazımdaki doz etkisi; 4 kat dozda çeşitli - dar farkı; B'deki fazla ve kişi düzeyinde
eşleştirilmiş farkları; kalıp başına ve tohum başına renk görevi; B'nin eğitim boyunca renk görevi; yarı başına içinden
bölge; bağlamda bölge; durduğu tur ve kişi başına açık cümle sayısı; renk görevinin öğrenme hızı (aynı sayıda renk
güncellemesinde A'nın durdurma ölçümü, Deney 26-27'yle).

Yorum:
  - 2 tutarsa çeşitli yazımda doz aktarımı artırıyor; Deney 27'deki dörtte birlik aktarım, dozun azlığından da geliyordu.
    2 ve 4 birlikte tutarsa okuma büyük ölçüde genelleşiyor: bu kurulumda ağırlığa yazılan olgunun yazıldığı kullanıma
    bağlı kalması, verinin (çeşitlilik ve doz) bir sonucu.
  - 3 tutarsa artış daha çok farklı cümleden geliyor (Allen-Zhu'nun çeşitleme açıklaması). 3 tutmaz ama dar yazımda da
    artış varsa, artış olgunun daha çok ve daha erken yazılmasından geliyor olabilir.
  - 2 tutmazsa bu dozda bir tavan var: çeşitleme aktarımı ikiye katlıyor, ama doz artınca ilerlemiyor. Sınır o zaman
    renk tarafında olabilir: A'da öğrenilen okuma olgu başına kalıyor.
Bir karışıklık: doz artınca olgular renk eğitiminin daha başında yazılmış oluyor (Deney 27'de açık parça eşiğe 100-160.
adımda ulaştı). Bu doz etkisinin bir parçası. Dar yazımda da aynı olduğu için etkileşim onu ayıklıyor.

Koşudan önce yazdığımız beklenti: 2 tutacak. Dar yazımda da artış olacak, çünkü olgular renk eğitiminin başında
yazılmış olacak; bu yüzden 3 tutmayacak. 4 de tutmayacak.

Deneme koşusundan sonra (tohum 0, 24 kişi, yarı başına 12; results/28_kayit_deneme.txt; karşılaştırma Deney 26-27'nin
denemeleri):
  - Ölçüt 0 tuttu (en büyük fark 0,0 puan). İki koşulda da öğretilen kalıp ve soru-cevap %100 (B'de de); A'da renk
    görevi %97 (çeşitli) ve %100 (dar); başkentler %95 ve %98, şehir -> bölge %100, kimlik %0. Denetim tamam (+1, +6).
  - Doz beklenen kadar artmadı. Açık parça iki koşulda da 20. turda eşikteydi (1 katta 100. adımda). A'nın renk görevi de
    daha hızlı öğrenildi: durdurma ölçümü 20 renk güncellemesinde %70 (çeşitli) ve %54 (dar); 1 katta %25 ve %32. Bu
    yüzden eğitim 40. ve 80. turda durdu (1 katta 100. adımda). Kişi başına açık cümle 107 ve 213, 1 katta 67: doz
    çeşitli yazımda 1,6, dar yazımda 3,2 kat. "4 kat" tur başına oran oldu. Durdurma kuralını değiştirmedik:
    seçilen kurulumun parçası ve Deney 26-27'yle aynı. Gerçek doz zaten ölçütsüz raporlananlar arasında.
  - Bunun bir sonucu: renk görevi de koşullar arasında farklı sayıda güncellendi (çeşitli 4 kat 40, dar 4 kat 80, 1 katlar
    100). Bunun için ölçütsüz bir rapor ekledik: B'nin izlenen renk görevi aynı sayıda renk güncellemesinde (20, 40, ...;
    tohum ortalaması). Denemede 20 güncellemede dar 1 kat %20, çeşitli 1 kat %19, dar 4 kat %24, çeşitli 4 kat %53; 40
    güncellemede %21, %18, %22, %40.
  - B'ye özgü aktarım: çeşitli 4 kat +26,7 (çeşitli 1 kat +9,2), dar 4 kat +10,4 (dar 1 kat +7,4). Doz etkisi çeşitli
    yazımda +17,5 [%95: -2,3, +37,6], dar yazımda +3,0 [-10,2, +16,5]; etkileşim +14,5 [-5,0, +36,6]. Tek tohum ve 12 B
    kişisiyle aralıklar geniş.
  - Grafik: B panelinin açıklaması son satırın etiketine biniyordu, altta boş bir satıra taşındı. D panelinin eksen
    yazıları taşıyordu, ikiye bölündü; eğriler artık her koşulun son tohumunun durduğu yerde bitiyor (önceden en uzun
    koşulun sonuna kadar uzatılıyordu). E panelinin etiketleri üst üste biniyordu; çubuk çiftleri koşul adıyla
    etiketlendi. F panelinin açıklaması ve değerleri taşıyordu; açıklama iki sütun, değerler dikine, etiketler kısa.
    Eğitim, ölçümler ve ölçütler değişmedi.
  - Süre: tur başına 29 sn (çeşitli) ve 23 sn (dar). Deneme 3 sa 32 dk sürdü; 2 sa 33 dk'sı başka bir iş için duraklama.

Çalıştırma: uv run --python 3.13 code/28_doz.py [--deneme] [--grafik]
"""
import importlib
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

d27 = importlib.import_module("27_cesitlemeli_aktarim")
d26, d26t = d27.d26, d27.d26t
d24, d23, d22, d14, d8, d10 = d27.d24, d27.d23, d27.d22, d27.d14, d27.d8, d27.d10

SEEDS, N_PEOPLE = d26.SEEDS, d26.N_PEOPLE
BASE, RICH, MIXED, TRANSFER, DIVERSE = d26.BASE, d26.RICH, d26.MIXED, d26.TRANSFER, d27.DIVERSE
DIVERSE4, NARROW4 = "çeşitli yazım, 4 kat doz", "dar yazım, 4 kat doz"
OURS = (DIVERSE4, NARROW4)  # koşulma sırası
ALL = (TRANSFER, NARROW4, DIVERSE, DIVERSE4)  # 2 x 2: dar 1, dar 4, çeşitli 1, çeşitli 4
EXPLICIT_PART, IMPLICIT_PART, WATCH_PART = d26.EXPLICIT_PART, d26.IMPLICIT_PART, d26.WATCH_PART
HALVES, NEW, N_T = d26.HALVES, d26.NEW, d26.N_T
SUFFIX = d23.SUFFIX
RESULTS, FIGURE = d8.OUT / f"28_sonuclar{SUFFIX}.json", d8.OUT / f"28_doz{SUFFIX}.png"
REF_RESULTS = d8.OUT / f"27_sonuclar{SUFFIX}.json"  # Deney 27 ve içindeki Deney 26: ölçüt 0 ve karşılaştırma
EXTRA = 3  # karma adım başına ek açık adım: 4'e 1
MAX_ROUNDS = 500
REPS = 10000
CONTRASTS = {  # ad: (koşul, eksi koşul)
    "doz, dar": (NARROW4, TRANSFER),
    "doz, çeşitli": (DIVERSE4, DIVERSE),
    "çeşitlilik, 1 kat": (DIVERSE, TRANSFER),
    "çeşitlilik, 4 kat": (DIVERSE4, NARROW4),
}
INTERACTION = "etkileşim"  # doz, çeşitli - doz, dar

# Deney 26'nın özet işlevi dört koşulla
d26.transfers = lambda rs: [c for c in ALL if c in rs[0]]
d26.OWN = DIVERSE4


# --- Eğitim ----------------------------------------------------------------------------------

def train_dose(model, tok, mods, parts, watch, seed, stamp, extra=EXTRA):
    """Deney 26'nın train_transfer'ı, her karma adımın önünde açık parçayla `extra` ek adım. Ek adımların ayrı bir Adam
    durumu var; karma adımın iyileştiricisi yalnızca karma adımın gradyanlarını görüyor. Ölçüm ve durdurma turda bir."""
    d10.free_memory()
    for m in mods:
        m.reset()
    params = [prm for m in mods for prm in (m.A, m.B)]
    opt = torch.optim.Adam(params, lr=d23.LR)  # karma adım (Deney 26-27'deki iyileştirici)
    opt_extra = torch.optim.Adam(params, lr=d23.LR)  # ek açık adımlar
    rng = np.random.default_rng(seed)
    pad = tok.pad_token_id
    explicit = parts[0]
    assert explicit["name"] == EXPLICIT_PART
    names = [p["name"] for p in parts]
    history = {n: [] for n in names + [watch["name"]]}
    reached, accs = {n: None for n in names}, {n: 0.0 for n in names}
    losses, kls, extra_losses = {}, {}, []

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

    model.train()
    rnd, last = 0, time.time()
    for rnd in range(1, MAX_ROUNDS + 1):
        for _ in range(extra):
            opt_extra.zero_grad()
            extra_losses.append(backward_part(explicit)[0])
            opt_extra.step()
        opt.zero_grad()
        for part in parts:
            losses[part["name"]], kls[part["name"]] = backward_part(part)
        opt.step()
        if rnd % d23.EVAL_EVERY == 0:
            model.eval()
            for part in parts:
                n = part["name"]
                accs[n] = d23.first_token_acc(model, part["probe"], list(range(len(part["probe"]))), pad)
                history[n].append([rnd, accs[n]])
                if reached[n] is None and accs[n] >= part["target"]:
                    reached[n] = rnd
            w = d23.first_token_acc(model, watch["probe"], list(range(len(watch["probe"]))), pad)
            history[watch["name"]].append([rnd, w])
            model.train()
            mem = torch.mps.driver_allocated_memory() / 2 ** 30 if d23.DEVICE == "mps" else 0.0
            stamp(f"    tur {rnd}: ek açık adımlar kayıp {np.mean(extra_losses[-extra * d23.EVAL_EVERY:]):.3f}; "
                  + "; ".join(f"{n} kayıp {losses[n]:.3f}, koruma {kls[n]:.3f}, ölçüm %{100 * accs[n]:.0f}"
                              for n in names)
                  + f"; {watch['name']} %{100 * w:.0f} ({(time.time() - last) / d23.EVAL_EVERY:.1f} sn/tur, "
                    f"GPU {mem:.1f} GB)")
            if all(accs[p["name"]] >= p["target"] for p in parts):
                break
            d10.free_memory()
            last = time.time()
    model.eval()
    del opt, opt_extra
    d10.free_memory()
    return {"steps": rnd, "rounds": rnd, "extra": extra, "explicit_examples": rnd * (extra + 1) * d23.BATCH,
            "stopped": all(accs[n] >= p["target"] for n, p in zip(names, parts)),
            "reached": reached, "final": dict(accs), "history": history, "kl": dict(kls)}


def per_person_sentences(train, n_people):
    """Kişi başına görülen açık cümle (ortalama): Deney 26-27'de adım x 16, burada tur x 64."""
    k = train.get("extra", 0) + 1
    return train["steps"] * k * d23.BATCH / n_people


# --- Ana ölçü: dört koşulda B'ye özgü aktarım ---------------------------------------------------

def contrasts_of(e):
    out = {k: e[a] - e[b] for k, (a, b) in CONTRASTS.items()}
    out[INTERACTION] = out["doz, çeşitli"] - out["doz, dar"]
    return out


def specific(saved):
    """Deney 26 teşhisinin hücre içi ölçüsü dört koşulda; farkların aralıkları dört koşulda aynı yeniden örneklemeyle."""
    people_all = json.loads((d8.OUT / "14_sonuclar.json").read_text())["people"]
    after = {c: {s: v["sonra"] for s, v in d26t.item_cells(saved, people_all, c).items()} for c in ALL}
    before = {s: v["önce"] for s, v in d26t.item_cells(saved, people_all, DIVERSE4).items()}
    seeds = list(after[DIVERSE4])
    est = {c: d26t.stratified(after[c])[0] for c in ALL}
    per_seed = {c: [d26t.stratified({s: after[c][s]})[0] for s in seeds] for c in ALL}
    point = contrasts_of(est)
    rng = np.random.default_rng(0)
    boots = {k: [] for k in point}
    for _ in range(REPS):
        pick = {s: {h: rng.integers(0, len(g), len(g)) for h, g in after[DIVERSE4][s].items()} for s in seeds}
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
        idx = [rng.integers(0, len(x), len(x)) for x in ex[DIVERSE4]]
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
        print(f"    {c:32s} {100 * sp['est'][c]:+5.1f} (tohumlar "
              + "/".join(f"{100 * x:+.1f}" for x in sp["per_seed"][c]) + ")")
    print("  Farklar [%95 aralığı] (tohumlar):")
    for k in list(CONTRASTS) + [INTERACTION]:
        lo, hi = sp["contrast_ci"][k]
        print(f"    {k:20s} {100 * sp['contrasts'][k]:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] ("
              + "/".join(f"{100 * x[k]:+.1f}" for x in sp["contrast_per_seed"]) + ")")
    print("  B'deki fazla, kişi düzeyinde eşleştirilmiş farklar (ölçüt değil): " + "; ".join(
        f"{k} {100 * sp['plain'][k]:+.1f} [{100 * sp['plain_ci'][k][0]:+.1f}, {100 * sp['plain_ci'][k][1]:+.1f}]"
        for k in list(CONTRASTS) + [INTERACTION]))


def report_dose(results):
    rs = list(results.values())
    print("\n  Doz ve durma (Deney 26-27'de adım, Deney 28'de tur; renk görevi ikisinde de birde bir güncelleniyor):")
    for c in ALL:
        tr = [r["_train"][c] for r in rs]
        sent = [per_person_sentences(t, N_PEOPLE) for t in tr]
        print(f"    {c:32s} durdu " + "/".join(str(t["steps"]) for t in tr) + "; açık parça eşikte "
              + "/".join(str(t["reached"][EXPLICIT_PART]) for t in tr) + ", A'nın renk görevi eşikte "
              + "/".join(str(t["reached"][IMPLICIT_PART]) for t in tr)
              + f"; kişi başına açık cümle {np.mean(sent):.0f} (" + "/".join(f"{x:.0f}" for x in sent) + ")")
    def at_updates(c, part):
        cells = []
        for x in (20, 40, 60, 80, 100):
            v = [dict((int(a), b) for a, b in r["_train"][c]["history"][part]).get(x) for r in rs]
            v = [y for y in v if y is not None]
            cells.append(f"{x}: %{100 * np.mean(v):.0f}" if v else f"{x}: -")
        return "  ".join(cells)

    print("  Renk görevinin öğrenme hızı, A'nın durdurma ölçümü aynı sayıda renk güncellemesinde (tohum ortalaması; "
          "o noktaya varmayan tohum yok sayılıyor):")
    for c in ALL:
        print(f"    {c:32s} " + at_updates(c, IMPLICIT_PART))
    print("  B'nin izlenen renk görevi aynı sayıda renk güncellemesinde (denemeden sonra eklendi; tohum ortalaması; "
          "o noktaya varmayan tohum yok sayılıyor):")
    for c in ALL:
        print(f"    {c:32s} " + at_updates(c, WATCH_PART))


# --- Ölçütler --------------------------------------------------------------------------------

SHORT = {TRANSFER: "dar 1 kat", NARROW4: "dar 4 kat", DIVERSE: "çeşitli 1 kat", DIVERSE4: "çeşitli 4 kat"}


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
    lines.append((max(diffs) <= 0.02, f"0. yeniden üretim: yazımdan önce {REF_RESULTS.name} ile en büyük fark "
                                      f"{100 * max(diffs):.1f} puan (eşik 2)"))
    ok, txt = True, []
    for c in OURS:
        t, q = mean_of(rs, c, "recall_trained"), mean_of(rs, c, "recall_qa")
        qb, ca = mean_of(rs, c, "halves", "B", "recall_qa"), mean_of(rs, c, "color", "A", "acc")
        ok &= t >= 0.95 and q >= 0.80 and qb >= 0.80 and ca >= 0.95
        txt.append(f"{SHORT[c]}: öğretilen %{100 * t:.0f}, soru-cevap %{100 * q:.0f} (B %{100 * qb:.0f}), A'da renk "
                   f"görevi %{100 * ca:.0f}")
    lines.append((ok, "1. yazım çalışıyor (eşikler %95, %80, %80, %95): " + "; ".join(txt)))
    d, (lo, hi) = sp["contrasts"]["doz, çeşitli"], sp["contrast_ci"]["doz, çeşitli"]
    lines.append((d >= 0.10 and lo > 0,
                  f"2. doz çeşitli yazımda aktarımı artırıyor: B'ye özgü aktarım {100 * sp['est'][DIVERSE4]:+.1f}, "
                  f"Deney 27 {100 * sp['est'][DIVERSE]:+.1f}; fark {100 * d:+.1f} (eşik +10), %95 aralığı "
                  f"[{100 * lo:+.1f}, {100 * hi:+.1f}] (sıfırın üstünde olmalı)"))
    it, (ilo, ihi) = sp["contrasts"][INTERACTION], sp["contrast_ci"][INTERACTION]
    lines.append((ilo > 0, f"3. doz etkisi çeşitliliğe bağlı: doz etkisi çeşitli yazımda "
                           f"{100 * sp['contrasts']['doz, çeşitli']:+.1f}, dar yazımda "
                           f"{100 * sp['contrasts']['doz, dar']:+.1f}; etkileşim {100 * it:+.1f} [%95: {100 * ilo:+.1f}, "
                           f"{100 * ihi:+.1f}] (sıfırın üstünde olmalı)"))
    xa, xb = mean_of(rs, DIVERSE4, "color", "A", "excess"), mean_of(rs, DIVERSE4, "color", "B", "excess")
    lines.append((xb >= 0.5 * xa, f"4. güçlü aktarım (çeşitli 4 kat): B'deki fazla {100 * xb:+.0f}, A'daki "
                                  f"{100 * xa:+.0f} (eşik {50 * xa:+.0f})"))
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
    for c in (TRANSFER, DIVERSE):
        print(f"  (ölçüt değil) {c}: B'de fazla {100 * mean_of(rs, c, 'color', 'B', 'excess'):+.0f}, A'da "
              f"{100 * mean_of(rs, c, 'color', 'A', 'excess'):+.0f}, yazılmayan kişilerde "
              f"{100 * mean_of(rs, c, 'color', NEW, 'excess'):+.0f}")
    return out


# --- Grafik ----------------------------------------------------------------------------------

TONES = {BASE: "#b0b0b0", TRANSFER: "#d07a1f", NARROW4: "#8f4a12", DIVERSE: "#1a9e8f", DIVERSE4: "#0a6aa0"}
LABELS = {BASE: "yazımdan önce", TRANSFER: "dar yazım, 1 kat (Deney 26)", NARROW4: "dar yazım, 4 kat doz",
          DIVERSE: "çeşitli yazım, 1 kat (Deney 27)", DIVERSE4: "çeşitli yazım, 4 kat doz"}
TICKS = {BASE: "yazımdan\nönce", TRANSFER: "dar\n1 kat\n(Deney 26)", NARROW4: "dar\n4 kat",
         DIVERSE: "çeşitli\n1 kat\n(Deney 27)", DIVERSE4: "çeşitli\n4 kat"}
GROUP_LABELS = d26.GROUP_LABELS
MARKS = ["o", "s", "^"]


def carried(history, grid):
    """Bir öğrenme eğrisi ızgarada; eğitim durduktan sonra son değer korunuyor."""
    h = dict((int(a), b) for a, b in history)
    last, out = 0.0, []
    for x in grid:
        last = h.get(int(x), last)
        out.append(last)
    return np.array(out)


def plot(saved, path):
    rs = list(saved["results"].values())
    sp = saved.get("specific")
    mean_of = d26.mean_of
    conds = [BASE] + list(ALL)
    fig, axes = plt.subplots(2, 3, figsize=(21, 11.5))

    def style(c, g):
        if g == "A":
            return dict(color=TONES[c])
        return dict(color="white", edgecolor=TONES[c], hatch="///" if g == "B" else "..", linewidth=1.2)

    # A: ana ölçü
    ax = axes[0, 0]
    xs = {BASE: 0.0, TRANSFER: 1.3, NARROW4: 2.1, DIVERSE: 3.4, DIVERSE4: 4.2}
    if sp:
        vals = []
        for c, x in xs.items():
            v = sp["before"] if c == BASE else sp["est"][c]
            seeds = sp["before_per_seed"] if c == BASE else sp["per_seed"][c]
            ax.bar(x, 100 * v, 0.62, color=TONES[c])
            for k, s in enumerate(seeds):
                ax.plot(x + (k - (len(seeds) - 1) / 2) * 0.15, 100 * s, marker=MARKS[k % 3], ms=7, ls="none",
                        color="#222222", mfc="white", mew=1.3)
            pts = [100 * v] + [100 * s for s in seeds]
            vals += pts
            if v >= 0:
                ax.text(x, max(pts) + 2, f"{100 * v:+.1f}", ha="center", va="bottom", fontsize=10)
            else:
                ax.text(x, min(pts) - 2, f"{100 * v:+.1f}", ha="center", va="top", fontsize=10)
        thr = 100 * (sp["est"][DIVERSE] + 0.10)
        ax.hlines(thr, 3.0, 4.6, color="#222222", lw=1, ls=":")
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        handles = [Line2D([], [], color="#222222", marker=MARKS[k % 3], ms=7, ls="none", mfc="white", mew=1.3,
                          label=f"tohum {saved['seeds'][k]}") for k in range(len(sp["per_seed"][DIVERSE4]))]
        handles.append(Line2D([], [], color="#222222", lw=1, ls=":", label=f"ölçüt 2 eşiği: Deney 27 + 10 ({thr:+.1f})"))
        ax.legend(handles=handles, fontsize=8, loc="upper left", frameon=False)
        ax.set_ylim(min(-15, min(vals) - 10), max(vals + [thr]) + 22)
    ax.set_xticks(list(xs.values()), [TICKS[c] for c in xs], fontsize=9)
    ax.set_xlim(-0.6, 4.8)
    ax.set_ylabel("hücre içi fazla farkı, B - yazılmayan (puan)")
    ax.set_title("A. Ana ölçü: B'ye özgü aktarım (şehir önceliği ayıklanmış)", loc="left")

    # B: farklar
    ax = axes[0, 1]
    rows = [("doz, dar", "doz etkisi, dar yazım\n(dar 4 kat - Deney 26)"),
            ("doz, çeşitli", "doz etkisi, çeşitli yazım\n(çeşitli 4 kat - Deney 27; ölçüt 2)"),
            (INTERACTION, "etkileşim: çeşitli eksi dar\ndoz etkisi (ölçüt 3)"),
            ("çeşitlilik, 1 kat", "çeşitlilik etkisi, 1 kat\n(Deney 27 - Deney 26)"),
            ("çeşitlilik, 4 kat", "çeşitlilik etkisi, 4 kat\n(çeşitli 4 kat - dar 4 kat)")]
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
        ax.set_xlim(min(-10, min(lo_all) - 5), max(hi_all) + 22)
        handles = [Line2D([], [], color="#222222", marker="o", ms=8, lw=2, label="tohumların birleşiği, %95 aralığı"),
                   Line2D([], [], color="#222222", marker="|", ms=14, mew=1.5, ls="none", label="ölçüt 2 eşiği (+10)")]
        handles += [Line2D([], [], color="#555555", marker=MARKS[k % 3], ms=6, ls="none", mfc="white", mew=1.1,
                           label=f"tohum {saved['seeds'][k]}") for k in range(len(sp["contrast_per_seed"]))]
        # açıklama, satırların altındaki boş şeritte; sıfır çizgisini örtsün diye beyaz zeminli
        ax.legend(handles=handles, fontsize=8, loc="lower right", ncol=2, frameon=True, facecolor="white",
                  edgecolor="none", framealpha=1)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=9)
    ax.set_ylim(len(rows) + 0.5, -0.6)
    ax.set_xlabel("B'ye özgü aktarım farkı (puan; aynı kişi ve çekimlerle eşleştirilmiş)")
    ax.set_title("B. Doz ve çeşitlilik etkileri", loc="left")

    # C: renk görevi, yarı başına
    ax = axes[0, 2]
    groups = list(HALVES) + [NEW]
    xs_g, w = np.arange(len(groups)), 0.8 / len(conds)
    for j, c in enumerate(conds):
        for x, g in zip(xs_g, groups):
            xo = x + (j - (len(conds) - 1) / 2) * w
            acc, ch = 100 * mean_of(rs, c, "color", g, "acc"), 100 * mean_of(rs, c, "color", g, "chance")
            ax.bar(xo, acc, w * 0.92, color=TONES[c], label=LABELS[c] if x == 0 else None)
            ax.hlines(ch, xo - w * 0.42, xo + w * 0.42, color="#222222", lw=2, ls=(0, (2, 1.5)))
            ax.text(xo, max(acc, ch) + 1.5, f"{acc:.0f}", ha="center", fontsize=8)
    ax.set_xticks(xs_g, [GROUP_LABELS[g] for g in groups], fontsize=9)
    ax.set_ylim(0, 135)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("doğru (%)")
    ax.set_title("C. Renk görevi (yeni taze çekimler)", loc="left")
    hs, ls_ = ax.get_legend_handles_labels()
    chance = Line2D([], [], color="#222222", lw=2, ls=(0, (2, 1.5)))
    ax.legend(hs + [chance], ls_ + ["seçenek içi şans"], fontsize=8, loc="upper center", ncol=2, frameon=False)

    # D: öğrenme eğrileri
    ax = axes[1, 0]
    top = max(r["_train"][c]["steps"] for r in rs for c in ALL)
    grid = np.arange(d23.EVAL_EVERY, top + 1, d23.EVAL_EVERY)
    for c in ALL:
        # eğri, koşulun son tohumunun durduğu yerde bitiyor; erken duran tohum son değeriyle sayılıyor
        grid_c = grid[grid <= max(r["_train"][c]["steps"] for r in rs)]
        for n, ls in ((EXPLICIT_PART, "-"), (IMPLICIT_PART, "--"), (WATCH_PART, ":")):
            ys = np.mean([carried(r["_train"][c]["history"][n], grid_c) for r in rs], 0)
            ax.plot(grid_c, 100 * ys, color=TONES[c], ls=ls, lw=2.0 if c in OURS else 1.4,
                    marker="o" if len(grid_c) < 3 else None, ms=4)
    for y in (100 * d23.TARGET, 100 * d24.IMPLICIT_TARGET):
        ax.axhline(y, color="#999999", lw=0.8, ls=":")
    handles = [Line2D([], [], color="#555555", ls="-", label="açık parça (durdurma ölçümü)"),
               Line2D([], [], color="#555555", ls="--", label="renk görevi, A (öğretilen)"),
               Line2D([], [], color="#555555", ls=":", label="renk görevi, B (yalnızca izleniyor)")]
    handles += [Line2D([], [], color=TONES[c], lw=3, label=LABELS[c]) for c in ALL]
    ax.legend(handles=handles, fontsize=8, loc="upper center", ncol=2, frameon=False)
    ax.set_xlabel("renk görevi güncellemesi\n(Deney 26-27: adım; Deney 28: tur = 3 ek açık adım + 1 karma adım)",
                  fontsize=9)
    ax.set_ylabel("durdurma ölçümü (%; tohum ortalaması)\nerken duran tohum son değeriyle sayılıyor", fontsize=9)
    ax.set_ylim(0, 132)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("D. Öğrenme eğrileri", loc="left")

    # E: içinden bölge
    ax = axes[1, 1]
    # yazımdan önce tek çubuk; her koşul bir çift (dolu A, taralı B), çift koşul adıyla etiketli
    centers = {BASE: 0.0} | {c: 1.5 + i * 1.8 for i, c in enumerate(ALL)}
    bars = [(BASE, None, 0.0)] + [(c, g, centers[c] + (k - 0.5) * 0.72) for c in ALL for k, g in enumerate(HALVES)]
    for c, half, x in bars:
        v = 100 * (mean_of(rs, c, "latent", "excess") if half is None
                   else mean_of(rs, c, "halves", half, "latent", "excess"))
        ax.bar(x, v, 0.66, **(style(c, half) if half else dict(color=TONES[c])))
        ax.text(x, max(v, 0) + 1.5, f"{v:+.0f}", ha="center", fontsize=9)
    ctx, emb = 100 * mean_of(rs, BASE, "context", "excess"), 100 * mean_of(rs, BASE, "embedding")
    ax.axhline(ctx, color="#555555", lw=1.4, label=f"olgu bağlamda, yazımdan önce ({ctx:+.0f})")
    ax.axhline(emb, color="#555555", lw=1.4, ls="-.", label=f"modelsiz gömme benzerliği ({emb:+.0f})")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(list(centers.values()), [TICKS[c] for c in centers], fontsize=8)
    ax.set_xlim(-0.7, centers[ALL[-1]] + 0.9)
    ax.set_ylim(min(-5, ax.get_ylim()[0]), max(ctx, emb) + 18)
    ax.set_ylabel("içinden bölge seçim fazlası (puan)")
    ax.set_title("E. Öğretilmeyen kullanım: içinden bölge (dolu: A, taralı: B)", loc="left")
    ax.legend(fontsize=8, loc="upper left", frameon=False)

    # F: soru-cevap, eski bilgi, kimlik, şehre kayma
    ax = axes[1, 2]
    metrics = [("soru-cevap\nA yarısı", lambda c: mean_of(rs, c, "halves", "A", "recall_qa")),
               ("soru-cevap\nB yarısı", lambda c: mean_of(rs, c, "halves", "B", "recall_qa")),
               ("şehir\n-> bölge", lambda c: mean_of(rs, c, "city_region")),
               ("başkentler\nkorunuyor", lambda c: d26.capital_retention(rs, c)),
               ("kimlik:\nşehir\nseçimi", lambda c: mean_of(rs, c, "identity_city")),
               ("bölge\nsorusunda\nşehir önde", lambda c: mean_of(rs, c, "latent", "city_wins"))]
    xs_m, w = np.arange(len(metrics)), 0.84 / len(conds)
    for j, c in enumerate(conds):
        for x, (_, fn) in zip(xs_m, metrics):
            v = 100 * fn(c)
            xo = x + (j - (len(conds) - 1) / 2) * w
            ax.bar(xo, v, w * 0.92, color=TONES[c], label=LABELS[c] if x == 0 else None)
            ax.text(xo, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(xs_m, [m for m, _ in metrics], fontsize=8)
    ax.set_ylim(0, 150)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("%")
    ax.set_title("F. Soru-cevap, eski bilgi, kimlik ve cevabın şehre kayması", loc="left")
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)

    n = saved["people"]
    fig.suptitle(f"Deney 28: doz (Qwen3-4B-Base; {len(rs)} tohum x {n} kişi, yarı başına {n // 2})", fontsize=14)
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
    assert ref["final"], f"{REF_RESULTS.name} henüz bitmemiş"
    tok, model = d22.load()
    mods = d23.add_lora(model)
    setting = {"rank": d23.RANK, "alpha": d23.ALPHA, "lr": d23.LR}
    assert setting == ref["settings"], setting
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stamp(f"{d22.MODEL_NAME}; {len(pool)} şehirlik havuz; tohum başına {N_PEOPLE} kişi; koşullar: {', '.join(OURS)} "
          f"(karma adım başına {EXTRA} ek açık adım, en fazla {MAX_ROUNDS} tur); karşılaştırma {REF_RESULTS.name}")
    capitals = list(d8.CAPITALS.items())
    pad = tok.pad_token_id
    results = {}

    def write(final, crit=None, sp=None):
        RESULTS.write_text(json.dumps({"seeds": SEEDS, "people": N_PEOPLE, "final": final, "criteria": crit,
                                       "conditions": list(OURS), "extra": EXTRA, "specific": sp, "settings": setting,
                                       "reference": REF_RESULTS.name,
                                       "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))

    for seed in SEEDS:
        torch.manual_seed(seed)
        people = [dict(p) for p in saved["people"][str(seed)]][:N_PEOPLE]
        halves = d26.halves_of(len(people), seed)
        m = ref["results"][str(seed)]
        assert m["halves"] == halves, "yarılar Deney 27'dekiyle aynı değil"
        embed = d14.embedding_choice(model, tok, people)["fc_excess"]
        neighbors, new_people = d23.outsiders(people, seed)
        # Deney 26-27'yle aynı çekimler ve aynı dolaylı koruma istemleri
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
            DIVERSE4: {"name": EXPLICIT_PART, "target": d23.TARGET, "probe": probe,  # Deney 27'nin açık parçası
                       "batch_of": lambda r: [d27.diverse_example(tok, r, people[int(r.integers(len(people)))])
                                              for _ in range(d23.BATCH)],
                       "guard": [tok(d27.diverse_prompt(g, n)).input_ids for n in neighbors
                                 for _ in range(d27.GUARD_PER_NAME)]},
            NARROW4: {"name": EXPLICIT_PART, "target": d23.TARGET, "probe": probe,  # Deney 26'nın açık parçası
                      "batch_of": lambda r, data=rich: [data[i] for i in r.choice(len(data), d23.BATCH, replace=False)],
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
            stamp(f"Tohum {seed}, {cond}: karma adım başına {EXTRA} ek açık adım (ayrı Adam), açık parça bütün kişiler "
                  f"(koruma {len(explicit['guard'])} istem), renk görevi yalnızca A ({len(group_a)} kişi); eşikler "
                  f"%{100 * d23.TARGET:.0f} ve %{100 * d24.IMPLICIT_TARGET:.0f}")
            t1 = time.time()
            res["_train"][cond] = train_dose(model, tok, mods, [explicit, implicit], watch, seed, stamp)
            res["_train"][cond]["seconds"] = time.time() - t1
            res[cond] = d26.measure(model, tok, people, new_people, capitals, embed, halves, sets, pad)
            r, tr = res[cond], res["_train"][cond]
            kept = np.array(r["capitals"])[np.array(res[BASE]["capitals"])].mean()
            ref_c = DIVERSE if cond == DIVERSE4 else TRANSFER
            stamp(f"Tohum {seed}, {cond}: {tr['rounds']} tur (kişi başına {per_person_sentences(tr, N_PEOPLE):.0f} "
                  f"açık cümle{'' if tr['stopped'] else '; EŞİĞE VARMADAN DURDU'}); renk görevi A "
                  f"%{100 * r['color']['A']['acc']:.0f} (fazla {100 * r['color']['A']['excess']:+.0f}), B "
                  f"%{100 * r['color']['B']['acc']:.0f} (fazla {100 * r['color']['B']['excess']:+.0f}; 1 katta "
                  f"{100 * m[ref_c]['color']['B']['excess']:+.0f}), yazılmayan %{100 * r['color'][NEW]['acc']:.0f} "
                  f"(fazla {100 * r['color'][NEW]['excess']:+.0f}); öğretilen %{100 * r['recall_trained']:.0f}, "
                  f"soru-cevap %{100 * r['recall_qa']:.0f} (B %{100 * r['halves']['B']['recall_qa']:.0f}), içinden "
                  f"bölge {100 * r['latent']['excess']:+.0f} (A {100 * r['halves']['A']['latent']['excess']:+.0f}, B "
                  f"{100 * r['halves']['B']['latent']['excess']:+.0f}), bağlamda {100 * r['context']['excess']:+.0f}, "
                  f"şehir->bölge %{100 * r['city_region']:.0f}, başkent %{100 * kept:.0f}, kimlik 'şehir' "
                  f"%{100 * r['identity_city']:.0f}")
            d23.lora_on(mods, False)
            d10.free_memory()
            write(final=False)  # ara kayıt
        # Deney 26-27: aynı tohum, kişi, yarı ve çekimler (zengin ve karma yazım da onun dosyasından)
        for c in (TRANSFER, DIVERSE):
            res[c], res["_train"][c] = m[c], m["_train"][c]
        for c in (RICH, MIXED):
            if c in m:
                res[c] = m[c]
        write(final=False)
    print("\nÖzet: tohumların ortalaması")
    d26.summarize(results)
    report_dose(results)
    write(final=False)
    sp = specific(json.loads(RESULTS.read_text()))
    report_specific(sp)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results, ref, sp)
    write(final=True, crit=crit, sp=sp)
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
