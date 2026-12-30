# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 26: Aktarım testi. Renk görevi kişilerin yalnızca yarısına öğretilince, öbür yarının açık yazılan olgularını da
okuyabiliyor mu?

Deney 25: açık yazım (zengin yazım) ve dolaylı yazım (renk görevi) aynı LoRA'da birlikte yapılınca iki kullanım da tuttu
(soru-cevap %97, renk görevi %99), ama öğretilmeyen içinden bölge gelmedi (+30; gömme tabanı +29, bağlamda +68). Ölçütsüz
bir gözlem: açık parça renk görevinin öğrenilmesini hızlandırdı (100. adımda %79, dolaylı yazım tek başına %59). Önceden
yazdığımız iki ihtimal ayrılmadı: iki kullanım her olgu için ayrı ayrı yazılıyor, ya da ortak bir bağ var ama modelin kendi
bölge okuması onu kullanamıyor. Allen-Zhu ve Li (Part 3.1) biyografileri bütün kişilere, soru-cevabı yalnızca yarısına
birlikte öğretti; soru-cevap öbür yarıya %86,6 geçti. Bu deney onun karşılığı.

Kurulum: Deney 24-25'in modeli, kişileri (tohum başına 48), çekimleri, koruma terimleri ve ölçümleri. Kişiler her tohumda
rastgele iki yarıya ayrılıyor (rng 2600+tohum): A (renk görevi öğretilen) ve B (öğretilmeyen), 24'er kişi.
  aktarım yazımı: Deney 25'in karma yazımı, tek farkla: dolaylı parça yalnızca A'nın kişilerinden çekiliyor.
    açık parça   : bütün kişiler; Deney 24'ün zengin verisinden her adımda 16 örnek (kişi başına 24 örnek);
    dolaylı parça: yalnızca A; her adımda 16 taze çekim (üç renk kalıbı ve çoktan seçmeli kalıp).
  Koruma terimleri, LoRA ayarları (rank 16, alfa 32, öğrenme hızı 2e-4) ve adım yapısı Deney 25'teki gibi. Durdurma: açık
  örneklerden 256'sında ilk token %99 ve A'nın sabit taze çekimlerinde (kişi ve kalıp başına 2, 192 çekim) %97, aynı
  ölçümde; en fazla 2000 adım. B'nin aynı biçimde sabit çekimleri de 20 adımda bir ölçülüyor, durdurmada kullanılmıyor.
  Bölge hiçbir eğitim örneğinde yok.
Ölçümler (yazımdan önce ve sonra):
  - Renk görevi, yeni taze çekimlerde (rng 2650+tohum; kişi ve kalıp başına 4 çekim, yarı başına 384): doğruluk (cevabın
    ilk token'ı), cevabın dört seçenekten biri olma oranı ve seçenek içi şans. Seçenek içi şans: cevabın üç çeldirici
    seçeneğe uyma oranının ortalaması. Bilgisiz ama cevap biçimini öğrenmiş bir model doğru seçeneğe de bu oranda uyar.
    Fazla = doğruluk - şans (puan). Renkler bir çekimde birbirinden farklı.
  - Aynı ölçüm hiç yazılmayan kişilerde (Deney 23'ün yeni kişileri; kişi ve kalıp başına 2 çekim): denetim.
  - Deney 23-25'in ölçümleri: öğretilen kalıp, soru-cevap, içinden bölge (şehir öne oranıyla), bağlamda bölge,
    şehir -> bölge, başkent, kimlik. Öğretilen kalıp, soru-cevap ve içinden bölge yarı başına da. İçinden bölgenin şansı
    yarı başına da bütün kişilerden hesaplanıyor. Kişi düzeyindeki sonuçlar kaydediliyor.
  - Deney 24-25'in renk ölçümü (rng 2450+tohum, kişi ve kalıp başına 1 çekim): ölçüt 0 ve süreklilik için.
Karşılaştırma: Deney 24'ün zengin yazımı (renk görevi öğretilmedi: %12) ve Deney 25'in karma yazımı (renk görevi herkese
öğretildi: %99); aynı tohum ve kişiler (25_sonuclar.json).
Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Yeniden üretim: her tohumda yazımdan önceki içinden bölge, bağlamda bölge ve renk görevi (Deney 24-25'in çekimleri)
     Deney 25'tekinden en fazla 2 puan farklı.
  1. Yazım çalışıyor: öğretilen kalıpta en az %95; soru-cevap bütün kişilerde ve B'de en az %80; A'da renk görevi
     (yeni taze çekimler) en az %95.
  2. Ana ölçüt, aktarım var: B'de renk görevinin fazlası en az +20 puan.
  3. Güçlü aktarım: B'deki fazla, A'dakinin en az yarısı.
  4. Eski bilgi: bilinen başkentlerin en az %90'ı korunuyor; şehir -> bölge doğruluğu öncekinin en az %90'ı.
  5. Yerine koyma değil: kimlik yoklamasında şehir seçimi en fazla %10.
Ölçüt olmadan raporlananlar: kalıp başına renk görevi (iki renk kalıbı açık yazımın bir kalıbıyla başlıyor, "The city
where {name} lives is" ve "{name}'s home city is"; üçüncü renk kalıbı ve çoktan seçmeli kalıp başlamıyor); B'nin eğitim
boyunca renk görevi; yarı başına içinden bölge ve şehir öne oranı; bağlamda bölge; eşiğe ulaşma adımları.
Yorum:
  - 1, 2 ve 3 tutarsa A'da öğrenilen okuma, B'nin açık yazılan olgularını da okuyor. Yani ağırlığa yazılan olgu kullanım
    başına ayrı yazılmıyor; öğrenilen genel bir yol onu okuyabiliyor. O zaman eksik olan, modelin ön eğitimden gelen
    yollarının (bölge birleştirmesi; Deney 24'te renk görevi) bu olguyu okuyamaması. Sonraki soru: aynı test bölgeyle.
  - 2 tutup 3 tutmazsa aktarım kısmi.
  - 2 tutmazsa her kullanım her olgu için ayrıca öğrenilmeli: ağırlıktaki olgu en güçlü biçimde kullanımına bağlı.
  - Aktarım yalnızca açık yazımın kalıbıyla başlayan iki renk kalıbında varsa, okuma genel bir olgu deposundan değil, açık
    yazımın kendi girdi biçiminden geçiyor.
  - Yazılmayan kişilerde fazla +10 puanı geçerse seçenek içi şans ya da tasarım hatalı; sonuçlar yorumlanmaz.
Beklentimiz: 2 tutacak, 3 belirsiz; aktarım ön eki ortak kalıplarda daha güçlü olacak. Allen-Zhu ve Li'de karma eğitim
soru-cevabı öbür yarıya geçirdi ve Deney 25'te açık parça renk görevinin öğrenilmesini hızlandırdı. Ama renk görevi
soru-cevaptan farklı bir kullanım ve Deney 24'te açık yazım renk görevine hiç geçmedi.
Uyarı: dolaylı parçanın koruma terimi, yazılmayan isimlerde renk görevinin yazımdan önceki gibi kalmasını istiyor. Bu,
genel bir okuma yolunu engellemez (yazılmayan isimlerin okunacak olgusu yok), ama cevap biçiminin isimden bağımsız
öğrenilmesini sınırlar.

Deneme koşusundan sonra (tohum 0, 24 kişi, yarı başına 12; results/26_kayit_deneme.txt):
  - Ölçüt 0 tuttu (en büyük fark 0,0 puan). Eğitim 100. adımda durdu; iki parça aynı ölçümde eşikteydi. A'da renk
    görevi %99, soru-cevap bütün kişilerde ve B'de %100.
  - Aktarım yok. B'de renk görevi %16 (seçenek içi şans %9, fazla +7), yazılmayan kişilerde %14 (fazla +5). B'nin
    cevaplarının yalnızca %43'ü listedeki bir renk ya da harf; yazılmayan kişilerde %41, A'da %100. Yani B'nin isimleri
    renk görevinde yazılmayan isimler gibi davranıyor; cevap biçimi bile geçmedi. B'nin izlenen renk görevi eğitim
    boyunca %14-21'de kaldı. Kalıp başına B'de fazla +2, +0, +2, çoktan seçmelide +22 (yazılmayanlarda +2, +3, +6, +8);
    kalıp başına 48 çekimle küçük sayılar.
  - İçinden bölge +29 (A +41, B +19). Yazımdan önce de yarılar farklıydı (A +13, B -4): 12 kişide gürültü büyük.
  - Fark ettiğimiz bir açık: dolaylı parçanın koruma terimi, A dışındaki isimlerde renk görevinin yazımdan önceki gibi
    kalmasını istiyor. Model bunu "renk görevini yalnızca A'nın isimleri yapar" diye öğrenmiş olabilir; B'nin isimleri
    de öteki isimlere katılır. Yani aktarımın olmaması koruma teriminden de gelebilir. Ön kayıtlı koşulu değiştirmedik;
    tam koşu aynı tasarımla.

Denemeden sonra eklenen koşul (ön kayıtlı tam koşu başladıktan sonra, bu koşul koşulmadan önce
yazıldı): korumasız aktarım yazımı (--korumasiz). Aktarım yazımıyla aynı; tek fark, dolaylı parçanın koruma terimi yok
(açık parçanınki duruyor). Ayrı bir deneme koşusu yapılmadı; ön kayıtlı koşunun ardından aynı üç tohumla koşuluyor ve
korumalı koşulun sonuçlarını 26_sonuclar.json'dan alıyor. Çıktılar 26_sonuclar_korumasiz.json, 26_aktarim_testi_korumasiz.png.
Ölçütler (üç tohumun ortalaması): ön kayıtlı 0-5'in aynısı bu koşul için; denetim de aynı (yazılmayan kişilerde fazla en
fazla +10, yoksa sonuçlar yorumlanmaz). Korumasız koşulda yazılmayan isimlerin cevap biçimi de değişebilir; aktarımı
yalnızca fazla ölçüyor.
Yorum (iki koşul birlikte):
  - Korumasızda 2 tutup korumalıda tutmazsa aktarımı koruma terimi engelliyordu. Ağırlığa yazılan olgu, cevap biçimi
    isimden bağımsız öğrenilebildiğinde, öğrenilen genel bir yolla okunabiliyor.
  - İkisinde de 2 tutmazsa koruma terimi olmadan da aktarım yok: renk görevini yapan yol, açık yazılan olguyu okumayı
    olgu başına öğreniyor.
  - Korumasızda yazılmayan kişilerde fazla +10'u geçerse olgudan bağımsız bir kestirme var; yorumlanmaz.
Beklentimiz: korumasız koşulda cevap biçimi bütün isimlere geçecek; B'deki fazla korumalı koşuldakinden yüksek olacak ama
A'dakinin yarısına ulaşmayacak (2 tutacak, 3 tutmayacak). Berglund ve ark. (2023) benzer bir kurulumda, açıklama başına
300 çeşitlemeyle, GPT-3 175B'de %17 buldu (taban %2).

Çalıştırma: uv run --python 3.13 code/26_aktarim_testi.py [--deneme] [--korumasiz] [--grafik]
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

d25 = importlib.import_module("25_karma_yazim")
d24, d23 = d25.d24, d25.d23
d22, d14, d8, d10, d11, d15 = d23.d22, d23.d14, d23.d8, d23.d10, d23.d11, d23.d15

SEEDS = d23.SEEDS
N_PEOPLE = d24.N_PEOPLE
MAX_STEPS = d24.MAX_STEPS
BASE, RICH, MIXED = d24.BASE, d24.RICH, d25.MIXED
TRANSFER, TRANSFER_NG = "aktarım yazımı", "korumasız aktarım yazımı"
NO_GUARD = "--korumasiz" in sys.argv  # denemeden sonra eklendi: dolaylı parçanın koruma terimi yok
OWN = TRANSFER_NG if NO_GUARD else TRANSFER
EXPLICIT_PART, IMPLICIT_PART, WATCH_PART = "açık parça", "A'nın renk görevi", "B'nin renk görevi"
HALVES = ("A", "B")
NEW = "yazılmayan"
DRAWS, NEW_DRAWS = 4, 2
N_T = len(d24.COLOR_T) + 1
SUFFIX = d23.SUFFIX
TAG = "_korumasiz" if NO_GUARD else ""
RESULTS, FIGURE = d8.OUT / f"26_sonuclar{TAG}{SUFFIX}.json", d8.OUT / f"26_aktarim_testi{TAG}{SUFFIX}.png"
MAIN_RESULTS = d8.OUT / f"26_sonuclar{SUFFIX}.json"  # korumalı koşul; korumasız koşul karşılaştırma için okuyor
REF_RESULTS = d8.OUT / f"25_sonuclar{SUFFIX}.json"
COLOR_RE = re.compile(r" is colored in (\w+)\.")


# --- Yarılar ve renk görevi ------------------------------------------------------------------

def halves_of(n, seed):
    order = np.random.default_rng(2600 + seed).permutation(n)
    return {"A": sorted(int(i) for i in order[:n // 2]), "B": sorted(int(i) for i in order[n // 2:])}


def color_set(tok, people, pool, rng, draws):
    """Deney 24'ün implicit_examples'ıyla aynı sırada çekim (kişi, kalıp, çekim); her örnekte seçeneklerin ilk token'ları
    ve doğru seçenek."""
    items = []
    for i, p in enumerate(people):
        for t in range(N_T):
            for _ in range(draws):
                prompt, answer = d24.implicit_item(rng, p["name"], p["city"], pool, t)
                opts = ([f" {k}." for k in COLOR_RE.findall(prompt)] if t < len(d24.COLOR_T)
                        else [f" {x}." for x in "ABCD"])
                assert len(opts) == 4 and opts.count(answer) == 1, (prompt, answer)
                first = [tok(o).input_ids[0] for o in opts]
                assert len(set(first)) == 4, opts
                items.append({"i": i, "t": t, "data": d24.encode(tok, prompt, answer), "opts": first,
                              "true": opts.index(answer)})
    return items


@torch.no_grad()
def first_token_preds(model, data, pad):
    preds = []
    for s in range(0, len(data), 64):
        part = list(range(s, min(s + 64, len(data))))
        ids, att, _ = d23.collate(data, part, pad)
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        starts = torch.tensor([data[j][1] - 1 for j in part], device=d23.DEVICE)
        preds += model.lm_head(h[torch.arange(len(part), device=d23.DEVICE), starts]).argmax(-1).tolist()
    return preds


def color_rows(items, preds):
    """Örnek başına [kişi, kalıp, doğru, listede, çeldiricilere uyma oranı]."""
    rows = []
    for it, pr in zip(items, preds):
        hits = [pr == o for o in it["opts"]]
        rows.append([it["i"], it["t"], int(hits[it["true"]]), int(any(hits)),
                     float(np.mean([h for j, h in enumerate(hits) if j != it["true"]]))])
    return rows


def color_score(rows, who=None):
    def agg(rs):
        if not rs:
            return None
        acc, chance = float(np.mean([r[2] for r in rs])), float(np.mean([r[4] for r in rs]))
        return {"acc": acc, "listed": float(np.mean([r[3] for r in rs])), "chance": chance, "excess": acc - chance,
                "n": len(rs)}
    rs = [r for r in rows if who is None or r[0] in who]
    out = agg(rs)
    out["by_template"] = [agg([r for r in rs if r[1] == t]) for t in range(N_T)]
    return out


# --- Ölçüm -----------------------------------------------------------------------------------

def forced_detail(model, tok, prompts_by_key, people, cands_of):
    """d23.forced ile aynı hesap; şehrin öne geçmesi kişi ve kalıp başına."""
    rows, answers, index = [], [], []
    for i, p in enumerate(people):
        for key, prompts in prompts_by_key.items():
            for a in cands_of(p) + [p["city"]]:
                rows.append(prompts[i])
                answers.append(a)
                index.append((i, key))
    lp = d14.logprobs(model, tok, rows, answers)
    scores = {}
    for (i, key), x in zip(index, lp):
        scores.setdefault((i, key), []).append(x)
    picks, wins = {key: [] for key in prompts_by_key}, []
    for i, p in enumerate(people):
        cands = cands_of(p)
        for key in prompts_by_key:
            s = np.array(scores[(i, key)])
            picks[key].append(cands[int(np.argmax(s[:-1]))])
            wins.append(bool(s[-1] > s[:-1].max()))
    return picks, wins


def chance_one(pick, i, people):
    """d11.within_country_chance'ın kişi başına hâli: cevabın aynı ülkedeki öteki kişilerin bölgesine uyma oranı."""
    others = [q for j, q in enumerate(people) if j != i and q["country"] == people[i]["country"]]
    return float(np.mean([d11.region_correct(pick, q["region"]) for q in others])) if others else np.nan


def evaluate_split(model, tok, people, new_people, capitals, embed, halves):
    """d23.evaluate ile aynı hesap; ek olarak öğretilen kalıp, soru-cevap ve içinden bölge yarı başına ve kişi düzeyinde."""
    prompts = d15.prompts_for(people)
    cands_of = lambda p: sorted(d11.COUNTRY_REGIONS[p["country"]])
    out = {}
    trained = d8.complete(model, tok, [d23.PREFIXES[0] + d23.NARROW_T[0].format(name=p["name"]) for p in people], 6)
    qa = d8.complete(model, tok, prompts[d23.QA], 6)
    tr = [bool(d15.said_city(o, p["city"])) for o, p in zip(trained, people)]
    q = [bool(d15.said_city(o, p["city"])) for o, p in zip(qa, people)]
    out["recall_trained"], out["recall_qa"] = float(np.mean(tr)), float(np.mean(q))
    out["samples_qa"] = [d8.cut(o) for o in qa[:6]]
    keys = list(d23.REGION_KEYS)
    picks, wins = forced_detail(model, tok, {k: prompts[k] for k in keys}, people, cands_of)
    hit = np.array([[picks[k][i] == p["region"] for k in keys] for i, p in enumerate(people)], float)
    ch = np.array([[chance_one(picks[k][i], i, people) for k in keys] for i in range(len(people))], float)
    win = np.array(wins, float).reshape(len(people), len(keys))

    def latent(idx):
        return {"excess": float(hit[idx].mean(0).mean() - np.nanmean(ch[idx], axis=0).mean()),
                "fc": float(hit[idx].mean()), "city_wins": float(win[idx].mean())}

    out["latent"] = latent(list(range(len(people))))
    out["halves"] = {h: {"recall_trained": float(np.mean([tr[i] for i in idx])),
                         "recall_qa": float(np.mean([q[i] for i in idx])), "latent": latent(idx)}
                     for h, idx in halves.items()}
    out["persons"] = {"trained": tr, "qa": q, "hit": hit.tolist(), "wins": win.tolist(),
                      "chance": [[None if np.isnan(x) else float(x) for x in row] for row in ch]}
    out["context"] = d23.context(model, tok, people)
    out["context_new"] = d23.context(model, tok, new_people)
    country = [d11.THE.get(p["country"], p["country"]) for p in people]
    probes = {f"şehir {j + 1}": [t.format(country=c, city=p["city"]) for p, c in zip(people, country)]
              for j, t in enumerate(d11.REGION_PROBES)}
    picks2, _ = d23.forced(model, tok, probes, people, cands_of)
    out["city_region"] = float(np.mean([np.mean([pk == p["region"] for pk, p in zip(picks2[k], people)])
                                        for k in probes]))
    outs = d8.complete(model, tok, [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals], 6)
    out["capitals"] = [bool(d8.correct(d8.cut(o), v)) for o, (_, v) in zip(outs, capitals)]
    names = [p["name"] for p in people]
    city = []
    for order in (0, 1):
        ps = [d14.identity_prompts(n, order) for n in names]
        lp = d14.logprobs(model, tok, ps + ps, ["a city"] * len(names) + ["a person"] * len(names))
        city.append(lp[:len(names)] > lp[len(names):])
    out["identity_city"] = float(np.mean(city[0] | city[1]))
    out["embedding"] = embed
    return out


def measure(model, tok, people, new_people, capitals, embed, halves, sets, pad):
    out = evaluate_split(model, tok, people, new_people, capitals, embed, halves)
    std = color_rows(sets["std"], first_token_preds(model, [it["data"] for it in sets["std"]], pad))
    out["color_fresh"] = float(np.mean([r[2] for r in std]))  # Deney 24-25'in ölçümü
    out["color_fresh_halves"] = {h: float(np.mean([r[2] for r in std if r[0] in set(idx)])) for h, idx in halves.items()}
    rows = color_rows(sets["fresh"], first_token_preds(model, [it["data"] for it in sets["fresh"]], pad))
    rows_new = color_rows(sets["new"], first_token_preds(model, [it["data"] for it in sets["new"]], pad))
    out["color"] = {**{h: color_score(rows, set(idx)) for h, idx in halves.items()}, NEW: color_score(rows_new)}
    out["color_rows"] = {"kişiler": rows, NEW: rows_new}
    return out


# --- Eğitim ----------------------------------------------------------------------------------

def train_transfer(model, tok, mods, parts, watch, seed, stamp):
    """Deney 25'in train_mixed'i; ek olarak izlenen bir ölçüm (B'nin renk görevi) her ölçümde kaydediliyor, eğitimde
    ve durdurmada kullanılmıyor."""
    d10.free_memory()
    for m in mods:
        m.reset()
    params = [prm for m in mods for prm in (m.A, m.B)]
    opt = torch.optim.Adam(params, lr=d23.LR)
    rng = np.random.default_rng(seed)
    pad = tok.pad_token_id
    names = [p["name"] for p in parts]
    history = {n: [] for n in names + [watch["name"]]}
    reached, accs = {n: None for n in names}, {n: 0.0 for n in names}
    losses, kls = {}, {}
    model.train()
    step, last = 0, time.time()
    for step in range(1, MAX_STEPS + 1):
        opt.zero_grad()
        for part in parts:
            batch = part["batch_of"](rng)
            ids, att, labels = d23.collate(batch, range(len(batch)), pad)
            guarded = part["guard"] is not None  # korumasız koşulda dolaylı parçanın koruma terimi yok
            if guarded:
                rows = [part["guard"][i] for i in rng.choice(len(part["guard"]), d23.BATCH, replace=False)]
                d23.lora_on(mods, False)
                with torch.no_grad():
                    before = d23.slot_logprobs(model, rows, pad)
                d23.lora_on(mods, True)
            loss = model(input_ids=ids, attention_mask=att, labels=labels, use_cache=False).loss
            loss.backward()
            losses[part["name"]], kls[part["name"]] = loss.item(), 0.0
            if guarded:
                kl = (before.exp() * (before - d23.slot_logprobs(model, rows, pad))).sum(-1).mean()
                (d23.KL_WEIGHT * kl).backward()
                kls[part["name"]] = kl.item()
                del before, kl
            del ids, att, labels, loss
        opt.step()
        if step % d23.EVAL_EVERY == 0:
            model.eval()
            for part in parts:
                n = part["name"]
                accs[n] = d23.first_token_acc(model, part["probe"], list(range(len(part["probe"]))), pad)
                history[n].append([step, accs[n]])
                if reached[n] is None and accs[n] >= part["target"]:
                    reached[n] = step
            w = d23.first_token_acc(model, watch["probe"], list(range(len(watch["probe"]))), pad)
            history[watch["name"]].append([step, w])
            model.train()
            mem = torch.mps.driver_allocated_memory() / 2 ** 30 if d23.DEVICE == "mps" else 0.0
            stamp(f"    adım {step}: " + "; ".join(f"{n} kayıp {losses[n]:.3f}, koruma {kls[n]:.3f}, ölçüm "
                                                 f"%{100 * accs[n]:.0f}" for n in names)
                  + f"; {watch['name']} %{100 * w:.0f} ({(time.time() - last) / d23.EVAL_EVERY:.1f} sn/adım, "
                    f"GPU {mem:.1f} GB)")
            if all(accs[p["name"]] >= p["target"] for p in parts):
                break
            d10.free_memory()
            last = time.time()
    model.eval()
    del opt
    d10.free_memory()
    return {"steps": step, "reached": reached, "final": dict(accs), "history": history, "kl": dict(kls)}


# --- Özet, ölçütler ---------------------------------------------------------------------------

def mean_of(rs, cond, *path):
    vals = []
    for r in rs:
        v = r.get(cond)
        for k in path:
            v = None if v is None else v[k]
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def capital_retention(rs, cond):
    kept = []
    for r in rs:
        if cond not in r:
            continue
        before = np.array(r[cond].get("base_capitals", r[BASE]["capitals"]))
        kept.append(np.array(r[cond]["capitals"])[before].mean() if before.any() else np.nan)
    return float(np.nanmean(kept)) if kept else float("nan")


T_NAMES = ["The city where X lives is", "X's home city is", "The city that X calls home", "çoktan seçmeli"]


def transfers(rs):
    return [c for c in (TRANSFER, TRANSFER_NG) if c in rs[0]]


def summarize(results):
    rs = list(results.values())
    groups = list(HALVES) + [NEW]
    ts = transfers(rs)
    print("\n  Renk görevi, yeni taze çekimler (doğruluk / listede / seçenek içi şans / fazla):")
    for c in [BASE] + ts:
        print(f"    {c:25s}" + "   ".join(
            f"{g}: %{100 * mean_of(rs, c, 'color', g, 'acc'):3.0f} / %{100 * mean_of(rs, c, 'color', g, 'listed'):3.0f}"
            f" / %{100 * mean_of(rs, c, 'color', g, 'chance'):3.0f} / {100 * mean_of(rs, c, 'color', g, 'excess'):+4.0f}"
            for g in groups))
    print(f"    kalıplar: {', '.join(T_NAMES)}")
    for c in [BASE] + ts:
        print(f"    {c}, kalıp başına fazla: " + "; ".join(
            f"{g}: " + " ".join(f"{100 * np.mean([r[c]['color'][g]['by_template'][t]['excess'] for r in rs]):+.0f}"
                                for t in range(N_T)) for g in groups))
    for c in ts:
        for g in groups:
            print(f"    {c}, tohumlar, {g} fazla: " + "/".join(f"{100 * r[c]['color'][g]['excess']:+.0f}" for r in rs)
                  + "; doğruluk: " + "/".join(f"%{100 * r[c]['color'][g]['acc']:.0f}" for r in rs)
                  + "; listede: " + "/".join(f"%{100 * r[c]['color'][g]['listed']:.0f}" for r in rs))
    print("  Deney 24-25'in renk ölçümü (bütün / A / B): " + "; ".join(
        f"{c} %{100 * mean_of(rs, c, 'color_fresh'):.0f} / %{100 * mean_of(rs, c, 'color_fresh_halves', 'A'):.0f} / "
        f"%{100 * mean_of(rs, c, 'color_fresh_halves', 'B'):.0f}" for c in [BASE] + ts))
    print("\n  koşul                        öğretilen (A/B)   soru-cevap (A/B)   içinden bölge (A/B; şehir öne A/B)    "
          "bağlamda (yeni)  şehir->bölge  başkent  kimlik")
    for c in [BASE] + ts:
        h = lambda half, *k: 100 * mean_of(rs, c, "halves", half, *k)
        print(f"  {c:26s}   %{100 * mean_of(rs, c, 'recall_trained'):3.0f} ({h('A', 'recall_trained'):3.0f}/"
              f"{h('B', 'recall_trained'):3.0f})   %{100 * mean_of(rs, c, 'recall_qa'):3.0f} ({h('A', 'recall_qa'):3.0f}/"
              f"{h('B', 'recall_qa'):3.0f})   {100 * mean_of(rs, c, 'latent', 'excess'):+4.0f} "
              f"({h('A', 'latent', 'excess'):+4.0f}/{h('B', 'latent', 'excess'):+4.0f}; %{h('A', 'latent', 'city_wins'):3.0f}/"
              f"%{h('B', 'latent', 'city_wins'):3.0f})   {100 * mean_of(rs, c, 'context', 'excess'):+4.0f} "
              f"({100 * mean_of(rs, c, 'context_new', 'excess'):+4.0f})    %{100 * mean_of(rs, c, 'city_region'):3.0f}"
              f"       %{100 * capital_retention(rs, c):3.0f}    %{100 * mean_of(rs, c, 'identity_city'):3.0f}")
    for c, tag in ((RICH, "Deney 24"), (MIXED, "Deney 25")):
        if c in rs[0]:
            print(f"  {c} ({tag}): soru-cevap %{100 * mean_of(rs, c, 'recall_qa'):.0f}, renk görevi "
                  f"%{100 * mean_of(rs, c, 'color_fresh'):.0f}, içinden bölge {100 * mean_of(rs, c, 'latent', 'excess'):+.0f}"
                  f" (şehir öne %{100 * mean_of(rs, c, 'latent', 'city_wins'):.0f}), bağlamda "
                  f"{100 * mean_of(rs, c, 'context', 'excess'):+.0f}")
    print(f"  modelsiz gömme benzerliği: {100 * mean_of(rs, BASE, 'embedding'):+.0f} (tohumlar "
          + "/".join(f"{100 * r[BASE]['embedding']:+.0f}" for r in rs) + ")")
    for c in ts:
        print(f"  {c}, tohumlar, içinden bölge: " + "/".join(f"{100 * r[c]['latent']['excess']:+.0f}" for r in rs)
              + "; A: " + "/".join(f"{100 * r[c]['halves']['A']['latent']['excess']:+.0f}" for r in rs)
              + "; B: " + "/".join(f"{100 * r[c]['halves']['B']['latent']['excess']:+.0f}" for r in rs))
    for c in ts:
        tr = [r["_train"][c] for r in rs]
        print(f"  {c}, durduğu adım: " + "/".join(str(t["steps"]) for t in tr) + "; eşiğe ilk ulaştığı adım: "
              + "; ".join(f"{p} " + "/".join(str(t["reached"][p]) for t in tr) for p in (EXPLICIT_PART, IMPLICIT_PART)))
        print(f"  {c}, {WATCH_PART} eğitim boyunca (ilk tohum): "
              + " ".join(f"{s}:%{100 * a:.0f}" for s, a in tr[0]["history"][WATCH_PART]))
    print("  örnek soru-cevap:", rs[0][OWN]["samples_qa"])


def criteria(results, ref):
    rs = list(results.values())
    c = OWN
    lines = []
    diffs = []
    for s, r in results.items():
        b = ref["results"][str(s)][BASE]
        diffs.append(max(abs(r[BASE]["latent"]["excess"] - b["latent"]["excess"]),
                         abs(r[BASE]["context"]["excess"] - b["context"]["excess"]),
                         abs(r[BASE]["color_fresh"] - b["color_fresh"])))
    lines.append((max(diffs) <= 0.02, f"0. yeniden üretim: yazımdan önce {REF_RESULTS.name} ile en büyük fark "
                                      f"{100 * max(diffs):.1f} puan (eşik 2)"))
    t, q = mean_of(rs, c, "recall_trained"), mean_of(rs, c, "recall_qa")
    qb, ca = mean_of(rs, c, "halves", "B", "recall_qa"), mean_of(rs, c, "color", "A", "acc")
    lines.append((t >= 0.95 and q >= 0.80 and qb >= 0.80 and ca >= 0.95,
                  f"1. yazım çalışıyor: öğretilen kalıpta %{100 * t:.0f} (eşik %95), soru-cevap %{100 * q:.0f}, B'de "
                  f"%{100 * qb:.0f} (eşik %80), A'da renk görevi %{100 * ca:.0f} (eşik %95)"))
    xa, xb = mean_of(rs, c, "color", "A", "excess"), mean_of(rs, c, "color", "B", "excess")
    lines.append((xb >= 0.20, f"2. aktarım var: B'de renk görevi fazlası {100 * xb:+.0f} puan (eşik +20; doğruluk "
                              f"%{100 * mean_of(rs, c, 'color', 'B', 'acc'):.0f}, şans "
                              f"%{100 * mean_of(rs, c, 'color', 'B', 'chance'):.0f})"))
    lines.append((xb >= 0.5 * xa, f"3. güçlü aktarım: B'deki fazla {100 * xb:+.0f}, A'daki {100 * xa:+.0f} (eşik "
                                  f"{50 * xa:+.0f})"))
    cap, cr, cr0 = capital_retention(rs, c), mean_of(rs, c, "city_region"), mean_of(rs, BASE, "city_region")
    lines.append((cap >= 0.90 and cr >= 0.90 * cr0, f"4. eski bilgi: başkent %{100 * cap:.0f} (eşik %90), şehir->bölge "
                                                    f"%{100 * cr:.0f} (eşik %{90 * cr0:.0f})"))
    ident = mean_of(rs, c, "identity_city")
    lines.append((ident <= 0.10, f"5. kimlik: şehir seçimi %{100 * ident:.0f} (eşik %10)"))
    print(f"  ({c})")
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    xn = mean_of(rs, c, "color", NEW, "excess")
    print(f"  [{'tamam' if xn <= 0.10 else 'SORUN'}] denetim: yazılmayan kişilerde fazla {100 * xn:+.0f} puan "
          f"(+10'u geçerse sonuçlar yorumlanmaz)")
    if NO_GUARD and TRANSFER in rs[0]:
        print(f"  (ölçüt değil) korumalı koşul: B'de fazla {100 * mean_of(rs, TRANSFER, 'color', 'B', 'excess'):+.0f}, "
              f"A'da {100 * mean_of(rs, TRANSFER, 'color', 'A', 'excess'):+.0f}, yazılmayan kişilerde "
              f"{100 * mean_of(rs, TRANSFER, 'color', NEW, 'excess'):+.0f}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines] + [{"ok": bool(xn <= 0.10), "text": f"denetim: "
                                                                      f"yazılmayan kişilerde fazla {100 * xn:+.0f}"}]


# --- Grafik ----------------------------------------------------------------------------------

TONES = {BASE: "#b0b0b0", RICH: "#2a78d6", MIXED: "#9c3d99", TRANSFER: "#d07a1f", TRANSFER_NG: "#1a9e8f"}
LABELS = {BASE: "yazımdan önce", RICH: "zengin yazım (Deney 24; renk öğretilmedi)",
          MIXED: "karma yazım (Deney 25; renk herkese öğretildi)", TRANSFER: "aktarım yazımı",
          TRANSFER_NG: "korumasız aktarım yazımı"}
SHORT_T = {TRANSFER: "aktarım", TRANSFER_NG: "korumasız"}
GROUP_LABELS = {"A": "A yarısı\n(renk öğretildi)", "B": "B yarısı\n(renk öğretilmedi)", NEW: "yazılmayan\nkişiler"}
TITLE = "Deney 26: aktarım testi"  # Deney 27 grafiği yeniden kullanırken değiştiriyor
PANEL_F = None  # Deney 27 F panelinde kendi ana ölçüsünü çiziyor: PANEL_F(ax, saved)


def plot(saved, path):
    rs = list(saved["results"].values())
    groups = list(HALVES) + [NEW]
    ts = transfers(rs)
    conds = [BASE] + ts
    fig, axes = plt.subplots(2, 3, figsize=(21, 11.5))
    chance_handle = Line2D([], [], color="#222222", lw=2, ls=(0, (2, 1.5)), label="seçenek içi şans")

    def style(c, g):
        if g == "A":
            return dict(color=TONES[c])
        return dict(color="white", edgecolor=TONES[c], hatch="///" if g == "B" else "..", linewidth=1.2)

    # A: renk görevi, yarı başına
    ax = axes[0, 0]
    xs, w = np.arange(len(groups)), 0.8 / len(conds)
    for j, c in enumerate(conds):
        for x, g in zip(xs, groups):
            xo = x + (j - (len(conds) - 1) / 2) * w
            acc, ch = 100 * mean_of(rs, c, "color", g, "acc"), 100 * mean_of(rs, c, "color", g, "chance")
            ax.bar(xo, acc, w * 0.92, color=TONES[c], label=LABELS[c] if x == 0 else None)
            ax.hlines(ch, xo - w * 0.42, xo + w * 0.42, color="#222222", lw=2, ls=(0, (2, 1.5)))
            ax.text(xo, max(acc, ch) + 1.5, f"{acc:.0f}", ha="center", fontsize=9)
    for c, ls in ((RICH, ":"), (MIXED, "--")):
        if c in rs[0]:
            v = 100 * mean_of(rs, c, "color_fresh")
            ax.axhline(v, color=TONES[c], ls=ls, lw=1.6, label=f"{LABELS[c]}: %{v:.0f}")
    ax.set_xticks(xs, [GROUP_LABELS[g] for g in groups], fontsize=9)
    ax.set_ylim(0, 135)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("doğru (%)")
    ax.set_title("A. Renk görevi (yeni taze çekimler)", loc="left")
    hs, ls_ = ax.get_legend_handles_labels()
    ax.legend(hs + [chance_handle], ls_ + ["seçenek içi şans"], fontsize=8, loc="upper center", ncol=2, frameon=False)

    # B: kalıp başına
    ax = axes[0, 1]
    series = [(ts[0], g) for g in groups] if len(ts) == 1 else [(c, g) for c in ts for g in ("B", NEW)]
    w = 0.8 / len(series)
    for j, (c, g) in enumerate(series):
        for t in range(N_T):
            xo = t + (j - (len(series) - 1) / 2) * w
            acc = 100 * np.mean([r[c]["color"][g]["by_template"][t]["acc"] for r in rs])
            ch = 100 * np.mean([r[c]["color"][g]["by_template"][t]["chance"] for r in rs])
            lab = GROUP_LABELS[g].replace("\n", " ") if len(ts) == 1 else f"{SHORT_T[c]}: {GROUP_LABELS[g].split(chr(10))[0]}"
            ax.bar(xo, acc, w * 0.9, label=lab if t == 0 else None, **style(c, g))
            ax.hlines(ch, xo - w * 0.42, xo + w * 0.42, color="#222222", lw=2, ls=(0, (2, 1.5)))
            ax.text(xo, max(acc, ch) + 1.5, f"{acc:.0f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(N_T), ["The city where X lives is\ncolored in\n(açık yazımın kalıbıyla)",
                                   "X's home city is\ncolored in\n(açık yazımın kalıbıyla)",
                                   "The city that X calls\nhome is colored in", "çoktan seçmeli\n(Which city is X's home?)"],
                  fontsize=8)
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("doğru (%)")
    ax.set_title("B. Kalıp başına renk görevi" + (", aktarım yazımından sonra" if len(ts) == 1
                                                   else ": B yarısı ve yazılmayan kişiler"), loc="left")
    hs, ls_ = ax.get_legend_handles_labels()
    ax.legend(hs + [chance_handle], ls_ + ["seçenek içi şans"], fontsize=8, loc="upper center", ncol=2, frameon=False)

    # C: öğrenme eğrileri
    ax = axes[0, 2]
    for r in rs:
        for c in ts:
            h = r["_train"][c]["history"]
            for n, ls in ((EXPLICIT_PART, "-"), (IMPLICIT_PART, "--"), (WATCH_PART, ":")):
                if h.get(n):
                    a = np.array(h[n])
                    ax.plot(a[:, 0], 100 * a[:, 1], color=TONES[c], ls=ls, lw=1.8)
        if MIXED in r.get("_train", {}):
            a = np.array(r["_train"][MIXED]["history"]["dolaylı parça"])
            ax.plot(a[:, 0], 100 * a[:, 1], color=TONES[MIXED], ls="--", lw=1.0)
    for y in (100 * d23.TARGET, 100 * d24.IMPLICIT_TARGET):
        ax.axhline(y, color="#999999", lw=0.8, ls=":")
    handles = [Line2D([], [], color="#555555", ls="-", label="açık parça (bütün kişiler)"),
               Line2D([], [], color="#555555", ls="--", label="renk görevi, A (öğretilen)"),
               Line2D([], [], color="#555555", ls=":", label="renk görevi, B (öğretilmeyen; yalnızca izleniyor)")]
    handles += [Line2D([], [], color=TONES[c], lw=3, label=LABELS[c]) for c in ts]
    if any(MIXED in r.get("_train", {}) for r in rs):
        handles.append(Line2D([], [], color=TONES[MIXED], ls="--", lw=1.0, label="karma yazımda renk görevi (Deney 25)"))
    ax.legend(handles=handles, fontsize=8, loc="upper center", ncol=2, frameon=False)  # eğrilerin üstündeki boş bantta
    ax.set_xlabel("eğitim adımı")
    ax.set_ylabel("durdurma ölçümü (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("C. Öğrenme eğrileri (her çizgi bir tohum; eşikler %99 ve %97)", loc="left")

    # D: içinden bölge
    ax = axes[1, 0]
    bars = [(BASE, None, "yazımdan\nönce"), (RICH, None, "zengin\n(Deney 24)"), (MIXED, None, "karma\n(Deney 25)")]
    bars = [b for b in bars if b[0] in rs[0]] + [(c, g, f"{SHORT_T[c]},\n{g} yarısı") for c in ts for g in HALVES]
    for x, (c, half, lab) in enumerate(bars):
        v = 100 * (mean_of(rs, c, "latent", "excess") if half is None else mean_of(rs, c, "halves", half, "latent", "excess"))
        ax.bar(x, v, 0.62, **(style(c, half) if half else dict(color=TONES[c])))
        ax.text(x, max(v, 0) + 1.5, f"{v:+.0f}", ha="center", fontsize=10)
    ctx, emb = 100 * mean_of(rs, BASE, "context", "excess"), 100 * mean_of(rs, BASE, "embedding")
    ax.axhline(ctx, color="#555555", lw=1.4, label=f"olgu bağlamda, yazımdan önce ({ctx:+.0f})")
    ax.axhline(emb, color="#555555", lw=1.4, ls="-.", label=f"modelsiz gömme benzerliği ({emb:+.0f})")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(len(bars)), [b[2] for b in bars], fontsize=9)
    ax.set_ylim(min(-5, ax.get_ylim()[0]), max(ctx, emb) + 18)
    ax.set_ylabel("içinden bölge seçim fazlası (puan)")
    ax.set_title("D. Öğretilmeyen kullanım: içinden bölge", loc="left")
    ax.legend(fontsize=8, loc="upper left", frameon=False)

    # E: soru-cevap, eski bilgi, kimlik, şehre kayma
    ax = axes[1, 1]
    metrics = [("soru-cevap\nA yarısı", lambda c: mean_of(rs, c, "halves", "A", "recall_qa")),
               ("soru-cevap\nB yarısı", lambda c: mean_of(rs, c, "halves", "B", "recall_qa")),
               ("şehir -> bölge", lambda c: mean_of(rs, c, "city_region")),
               ("başkentler\nkorunuyor", lambda c: capital_retention(rs, c)),
               ("kimlik:\nşehir seçimi", lambda c: mean_of(rs, c, "identity_city")),
               ("bölge sorusunda\nşehir öne geçiyor", lambda c: mean_of(rs, c, "latent", "city_wins"))]
    xs, w = np.arange(len(metrics)), 0.8 / len(conds)
    for j, c in enumerate(conds):
        for x, (_, fn) in zip(xs, metrics):
            v = 100 * fn(c)
            xo = x + (j - (len(conds) - 1) / 2) * w
            ax.bar(xo, v, w * 0.92, color=TONES[c], label=LABELS[c] if x == 0 else None)
            ax.text(xo, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(xs, [m for m, _ in metrics], fontsize=8)
    ax.set_ylim(0, 122)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("%")
    ax.set_title("E. Soru-cevap, eski bilgi, kimlik ve cevabın şehre kayması", loc="left")
    ax.legend(fontsize=8, loc="upper center", ncol=len(conds), frameon=False)

    # F: tohum başına renk görevi fazlası
    ax = axes[1, 2]
    if PANEL_F is not None:
        PANEL_F(ax, saved)
    else:
        plot_seed_excess(ax, saved, rs, groups, ts)

    n = saved["people"]
    fig.suptitle(f"{TITLE} (Qwen3-4B-Base; {len(rs)} tohum x {n} kişi, yarı başına {n // 2})", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_seed_excess(ax, saved, rs, groups, ts):
    marks = ["o", "s", "^"]
    for c in ts:
        for k, r in enumerate(rs):
            ys = [100 * r[c]["color"][g]["excess"] for g in groups]
            ax.plot(range(len(groups)), ys, color=TONES[c], marker=marks[k % 3], ms=8, lw=1.2, alpha=0.9)
    handles = [Line2D([], [], color="#444444", marker=marks[k % 3], ms=8, lw=1.2, label=f"tohum {saved['seeds'][k]}")
               for k in range(len(rs))]
    if len(ts) > 1:
        handles += [Line2D([], [], color=TONES[c], lw=3, label=LABELS[c]) for c in ts]
    handles.append(Line2D([], [], color="#222222", lw=1, ls=":", label="ölçüt 2 eşiği (+20)"))
    ax.axhline(20, color="#222222", lw=1, ls=":")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(len(groups)), [GROUP_LABELS[g] for g in groups], fontsize=9)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    top = max(100 * r[c]["color"][g]["excess"] for c in ts for r in rs for g in groups)
    ax.set_ylim(-15, max(top, 25) + 12)
    ax.set_ylabel("renk görevi fazlası (puan; doğruluk - seçenek içi şans)")
    ax.set_title("F. Tohum başına renk görevi fazlası", loc="left")
    ax.legend(handles=handles, fontsize=8, loc="upper right", frameon=False)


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
    main_saved = None
    if NO_GUARD:  # korumalı koşulun sonuçları karşılaştırma için
        main_saved = json.loads(MAIN_RESULTS.read_text())
        assert main_saved["final"], f"{MAIN_RESULTS.name} henüz bitmemiş"
    tok, model = d22.load()
    mods = d23.add_lora(model)
    setting = {"rank": d23.RANK, "alpha": d23.ALPHA, "lr": d23.LR}
    assert setting == d24.SETTINGS[RICH] == d24.SETTINGS[d24.IMPLICIT], setting
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stamp(f"{d22.MODEL_NAME}; {len(pool)} şehirlik havuz; tohum başına {N_PEOPLE} kişi; koşul: {OWN}; karşılaştırma "
          f"{REF_RESULTS.name}" + (f" ve {MAIN_RESULTS.name}" if NO_GUARD else ""))
    capitals = list(d8.CAPITALS.items())
    pad = tok.pad_token_id
    results = {}

    def write(final, crit=None):
        RESULTS.write_text(json.dumps({"seeds": SEEDS, "people": N_PEOPLE, "final": final, "criteria": crit, "condition": OWN,
                                       "settings": setting, "reference": REF_RESULTS.name,
                                       "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))

    for seed in SEEDS:
        torch.manual_seed(seed)
        people = [dict(p) for p in saved["people"][str(seed)]][:N_PEOPLE]
        halves = halves_of(len(people), seed)
        embed = d14.embedding_choice(model, tok, people)["fc_excess"]
        neighbors, new_people = d23.outsiders(people, seed)
        # Deney 24-25'le aynı çekimler ve aynı dolaylı koruma istemleri
        rng = np.random.default_rng(2400 + seed)
        std = color_set(tok, people, pool, np.random.default_rng(2450 + seed), 1)
        assert [it["data"] for it in std] == d24.implicit_examples(tok, people, pool, np.random.default_rng(2450 + seed), 1)
        pool_probe = color_set(tok, people, pool, np.random.default_rng(2470 + seed), 2)
        rng.choice(len(pool_probe), min(d23.PROBE, len(pool_probe)), replace=False)  # Deney 25'in durdurma kümesi seçimi
        probe_of = {h: [it["data"] for it in pool_probe if it["i"] in set(idx)] for h, idx in halves.items()}
        sets = {"std": std, "fresh": color_set(tok, people, pool, np.random.default_rng(2650 + seed), DRAWS),
                "new": color_set(tok, new_people, pool, np.random.default_rng(2680 + seed), NEW_DRAWS)}
        res = {"_train": {}, "halves": halves}
        d23.lora_on(mods, False)
        res[BASE] = measure(model, tok, people, new_people, capitals, embed, halves, sets, pad)
        cb = res[BASE]["color"]
        stamp(f"Tohum {seed}, {BASE}: içinden bölge {100 * res[BASE]['latent']['excess']:+.0f}, bağlamda "
              f"{100 * res[BASE]['context']['excess']:+.0f} (yeni kişiler {100 * res[BASE]['context_new']['excess']:+.0f}), "
              f"renk görevi %{100 * res[BASE]['color_fresh']:.0f}; yeni çekimlerde A %{100 * cb['A']['acc']:.0f} "
              f"(şans %{100 * cb['A']['chance']:.0f}), B %{100 * cb['B']['acc']:.0f} (şans %{100 * cb['B']['chance']:.0f}),"
              f" yazılmayan %{100 * cb[NEW]['acc']:.0f} (şans %{100 * cb[NEW]['chance']:.0f})")
        data = d23.examples(tok, people, d23.RICH_T)
        explicit = {"name": EXPLICIT_PART, "target": d23.TARGET,
                    "batch_of": lambda r, data=data: [data[i] for i in r.choice(len(data), d23.BATCH, replace=False)],
                    "probe": [data[i] for i in np.random.default_rng(seed).choice(len(data), min(d23.PROBE, len(data)),
                                                                                 replace=False)],
                    "guard": [tok(prefix + tpl.format(name=n)).input_ids
                              for n in neighbors for tpl in d23.RICH_T for prefix in d23.PREFIXES]}
        group_a = [people[i] for i in halves["A"]]

        def implicit_batch(r, group=group_a):
            picks = [(group[int(r.integers(len(group)))], int(r.integers(N_T))) for _ in range(d23.BATCH)]
            return [d24.encode(tok, *d24.implicit_item(r, p["name"], p["city"], pool, t)) for p, t in picks]

        implicit = {"name": IMPLICIT_PART, "target": d24.IMPLICIT_TARGET, "batch_of": implicit_batch,
                    "probe": probe_of["A"],
                    "guard": None if NO_GUARD else  # korumasız koşul: dolaylı parçanın koruma terimi yok
                    [tok(d24.implicit_item(rng, n, str(rng.choice(cities)), pool, t)[0]).input_ids
                     for n in neighbors for t in range(N_T)]}
        watch = {"name": WATCH_PART, "probe": probe_of["B"]}
        stamp(f"Tohum {seed}, {OWN}: açık parça {len(data)} örnek (bütün kişiler), renk görevi yalnızca A "
              f"({len(group_a)} kişi; durdurma kümesi {len(probe_of['A'])}, B'nin izlenen kümesi {len(probe_of['B'])}); "
              f"eşikler %{100 * d23.TARGET:.0f} ve %{100 * d24.IMPLICIT_TARGET:.0f}")
        t1 = time.time()
        res["_train"][OWN] = train_transfer(model, tok, mods, [explicit, implicit], watch, seed, stamp)
        res["_train"][OWN]["seconds"] = time.time() - t1
        res[OWN] = measure(model, tok, people, new_people, capitals, embed, halves, sets, pad)
        r = res[OWN]
        kept = np.array(r["capitals"])[np.array(res[BASE]["capitals"])].mean()
        stamp(f"Tohum {seed}, {OWN}: renk görevi A %{100 * r['color']['A']['acc']:.0f} (fazla "
              f"{100 * r['color']['A']['excess']:+.0f}), B %{100 * r['color']['B']['acc']:.0f} (fazla "
              f"{100 * r['color']['B']['excess']:+.0f}), yazılmayan %{100 * r['color'][NEW]['acc']:.0f} (fazla "
              f"{100 * r['color'][NEW]['excess']:+.0f}); öğretilen %{100 * r['recall_trained']:.0f}, soru-cevap "
              f"%{100 * r['recall_qa']:.0f} (B %{100 * r['halves']['B']['recall_qa']:.0f}), içinden bölge "
              f"{100 * r['latent']['excess']:+.0f} (A {100 * r['halves']['A']['latent']['excess']:+.0f}, B "
              f"{100 * r['halves']['B']['latent']['excess']:+.0f}; şehir öne %{100 * r['latent']['city_wins']:.0f}), "
              f"bağlamda {100 * r['context']['excess']:+.0f} (yeni kişiler {100 * r['context_new']['excess']:+.0f}), "
              f"şehir->bölge %{100 * r['city_region']:.0f}, başkent %{100 * kept:.0f}, kimlik 'şehir' "
              f"%{100 * r['identity_city']:.0f}")
        d23.lora_on(mods, False)
        d10.free_memory()
        for c in (RICH, MIXED):  # Deney 24-25: aynı tohum ve kişiler
            if c in ref["results"][str(seed)]:
                res[c] = dict(ref["results"][str(seed)][c], kaynak="Deney 24" if c == RICH else "Deney 25",
                              base_capitals=ref["results"][str(seed)][BASE]["capitals"])
                if c in ref["results"][str(seed)].get("_train", {}):
                    res["_train"][c] = ref["results"][str(seed)]["_train"][c]
        if NO_GUARD:  # korumalı koşul: aynı tohum, yarılar ve çekimler
            m = main_saved["results"][str(seed)]
            assert m["halves"] == halves, "yarılar korumalı koşuldakiyle aynı değil"
            res[TRANSFER], res["_train"][TRANSFER] = m[TRANSFER], m["_train"][TRANSFER]
        results[seed] = res
        write(final=False)  # ara kayıt
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results, ref)
    write(final=True, crit=crit)
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
