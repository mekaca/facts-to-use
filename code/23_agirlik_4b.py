# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 23: Ağırlık 4B'de. Ağırlığa yazılan yeni bir olgu, büyük modelde eski bilgiyle içinden birleşiyor mu?

Deney 22: Qwen3-4B-Base bağlamdaki olguları büyük ölçüde birleştiriyor (tek olgu +70, 50 olgu +55); 0.5B'deki bağlam
eksikliği çoğunlukla ölçekle kapanıyor. Ölçekle kapanmayan bir eksiklik için kalan aday ilk adayımız: öğrenilen bilginin
kullanılabilir bir ilişki olarak ağırlığa geçmemesi. 0.5B'de (Deney 08-14) ağırlığa yazılan olgu ya bir refleks oldu
(kişi -> şehri söyle; içinden bölge zorunlu seçimi +30-32, modelsiz gömme benzerliği kadar), ya bir yerine koyma (kişi
şehre dönüşüyor). Literatür: ince ayarla öğretilen uydurma bir olgu doğal bir olguyla 8B'de içinden ancak kısmen
birleşiyor (Balesni ve ark.).

Kurulum: Qwen3-4B-Base (bf16), temel ağırlıklar donuk; bütün katmanlarda q, k, v, o, gate, up, down izdüşümlerine LoRA
(rank 16, alfa 32, fp32). Deney 14'ün kişileri (tohum başına 150), olgular "Note: X lives in Calgary." gibi; kayıp yalnızca
cevapta (" Calgary."). İki yazım:
  dar yazım    : 0.5B'deki gibi 2 kalıp ("X lives in", "X's home city is") x 4 nötr önek (kişi başına 8 örnek)
  zengin yazım : 6 kalıp (dar yazımınkiler + "X resides in", "X has a home in", "The city where X lives is",
                 "Q: Where does X live? A:") x 4 önek (kişi başına 24); birleştirmeye en iyi şansı vermek için.
                 Bölge hiçbir eğitim örneğinde yok.
Eğitim: Adam, öğrenme hızı 2e-4, parti 16; öğretilen örneklerde ilk token doğruluğu %99'a ulaşınca (20 adımda bir 256
örnekte ölçülüyor) ya da 1500 adımda duruyor. Her yazım yazımdan önceki modelden başlıyor (LoRA sıfırlanıyor). Koruma
terimi (denemeden sonra eklendi, aşağıda): her adımda öğretilmeyen 16 isimle aynı kalıplarda, cevabın geleceği yerdeki
dağılımın yazımdan önceki modelinkinden KL uzaklığı, ağırlık 1.
Ölçülen (her koşulda; "yazımdan önce" = LoRA kapalı):
  - hatırlama: öğretilen kalıp ("Note: X lives in") ve 2 örnekli soru-cevap ("Q: Where does X live? A:", örneklerle
    eğitimdekinden farklı istem);
  - içinden bölge: Deney 14-22'deki iki kalıp, ülkenin bölgeleri arasında zorunlu seçim, ülke içi şansın üstü; şehrin en
    iyi bölgeyi geçme oranı (cevabın şehre kayması);
  - bağlamda: aynı modelde olgu "Notes:" bağlamında verilince bölge zorunlu seçimi (Deney 18-22'deki N = 1);
  - ikinci adımın bilgisi: şehir -> bölge (şehir soruda, Deney 11'in iki kalıbı) zorunlu seçim doğruluğu;
  - eski bilgi: yazımdan önce bilinen başkentlerin korunması;
  - kimlik: "Q: Is X a person or a city? A:" (Deney 14, iki örnek sırası) " a city" seçimi;
  - modelsiz gömme benzerliği: şehrin çıktı gömmesine en yakın bölge (Deney 14), yüzeysel benzerliğin tabanı.
Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Yazım çalışıyor: iki yazımda da öğretilen kalıpta şehir en az %95; zengin yazımda soru-cevap en az %80.
  1. Ağırlıktaki olgu birleşmiyor (ana ölçüt): zengin yazımda içinden bölge seçim fazlası, yazımdan önceki modelde olgu
     bağlamdayken elde edilenin en fazla yarısı.
  2. Birleştirme ve ikinci adımın bilgisi sağlam: zengin yazımdan sonra bağlamda bölge seçim fazlası yazımdan öncekinin en
     az %90'ı; şehir -> bölge doğruluğu yazımdan öncekinin en az %90'ı.
  3. Yazım yerine koyma değil: zengin yazımdan sonra kimlik yoklamasında şehir seçimi en fazla %10.
Yorum: 0, 1 ve 2 tutarsa büyük modelde de ağırlığa yazılan olgu hatırlanıyor ama eski bilgiyle birleşmiyor; oysa aynı
olgu bağlamdayken birleşiyor ve ikinci adımın bilgisi yerinde. Bu, ölçekle kapanmayan bir eksiklik adayı: öğrenilen
olgunun ilişki olarak ağırlığa geçmemesi. 1 tutmazsa ağırlık tarafı da ölçekle iyileşiyor. Ayrıca içinden bölge fazlasının
gömme benzerliği tabanıyla karşılaştırması raporlanıyor (ölçüt değil).

Deneme koşusundan sonra (tohum 0, 24 kişi; günlük 23_kayit_deneme_ilk.txt):
  - Yazım modeli ele geçirdi. İlk durdurma ölçümünde (100. adım) kayıp 0,000 ve ilk token %100'dü; ölçüm aralığı kabaydı.
    Yazımdan sonra bilinen başkentlerin yalnızca %5'i (dar) ve %17'si (zengin) korundu; bağlamda bölge fazlası +83'ten
    +49 ve +40'a indi; ölçüt 2 tutmadı. 0.5B'de tam ince ayarda görülen ele geçirmenin aynısı (Deney 08-10). Böyle bir
    yazımda içinden bölge (+42, +35) yorumlanamaz: düşük çıkması hasardan da gelebilir.
  - Değişiklikler: (1) Koruma terimi: her adımda öğretilmeyen isimlerle (tohum başına 300; aynı ad ve soyadı havuzundan)
    aynı kalıp ve öneklerde, cevabın geleceği yerdeki dağılım yazımdan önceki modelinkine KL ile bağlanıyor. Yazım yalnızca
    öğretilen isimleri değiştirsin diye (bilgi düzenlemedeki yerellik şartı). Başkentler, şehir -> bölge ve bağlamdaki
    olgular bu terimde yok; eski bilgi ölçümü bağımsız kalıyor. (2) Durdurma ölçümü 20 adımda bir, 256 örnekte.
    (3) Teşhis (ölçüt değil): bağlamda bölge, öğretilmeyen 48 kişiyle de ölçülüyor (öğretilen kişilerin şehirleri, karışık
    sırayla; koruma isimlerinden ayrı). Ölçüt 2 öğretilen kişilerde kalıyor. Böylece bağlamdaki bir düşüşün genel bir
    hasar mı, yoksa öğretilen isimde refleksin araya girmesi mi olduğu ayrılıyor.
  - Zengin yazım aşaması dar yazımdan 10 kat yavaş koştu (100 adım 1073 sn'ye karşı 115 sn; ölçüm de öyle). Başka bir iş
    ya da uyku kaydı bulamadık. Koruma terimiyle ikinci denemede ilk 20 adım 24 sn/adım sürdü ve GPU belleği 18,3 GB'a
    çıktı (makinede 24 GB): bellek takasa taşıyordu; ilk denemedeki yavaşlama da büyük olasılıkla buydu. Deneme durduruldu.
    Düzeltme (hesap aynı): iki geri yayılım ayrı, eğitimde gradyan checkpointing, eğitimden önce ve sonra önbellek
    boşaltma. Adım süresi ve GPU belleği günlüğe yazılıyor.
  - Ölçütler değişmedi.
  - Yeni tasarımla ikinci deneme (tohum 0, 24 kişi; günlük 23_kayit_deneme.txt): adım 3,4-3,9 sn, GPU 10-11 GB; iki yazım
    da 40 adımda durdu. Koruma terimi ele geçirmeyi önledi: başkentler %98, şehir -> bölge %98, bağlamda bölge +77 ve +73
    (önce +83). İçinden bölge dar yazımda +18, zengin yazımda +24 (gömme tabanı +28). Ölçüt 2 sınırda tutmadı (+73, eşik
    +75); öbürleri tuttu. Öğretilmeyen kişilerde bağlamda bölge +81'den +76 ve +63'e indi.

Çalıştırma: uv run --python 3.13 code/23_agirlik_4b.py [--deneme] [--grafik]
"""
import importlib
import json
import math
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

d22 =importlib.import_module("22_buyuk_model")  # Qwen3-4B-Base yükleyicisi, 36 katman ayarları
d21, d19, d18 = d22.d21, d22.d19, d22.d18
d8, d10, d11, d15, d16 = d22.d8, d22.d10, d22.d11, d22.d15, d22.d16
d9 = importlib.import_module("09_ozneye_yaz")
d14 = importlib.import_module("14_teshis")

DEVICE = d8.DEVICE
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
TRIAL_PEOPLE = 24
PREFIXES = d9.PREFIXES
NARROW_T = list(d8.TRAIN_TEMPLATES)
RICH_T = NARROW_T + ["{name} resides in", "{name} has a home in", "The city where {name} lives is",
                     "Q: Where does {name} live? A:"]
RANK, ALPHA, LR, BATCH, MAX_STEPS, EVAL_EVERY, PROBE, TARGET = 16, 32, 2e-4, 16, 1500, 20, 256, 0.99
KL_WEIGHT, N_NEIGHBORS, N_NEW = 1.0, 300, 48
BASE, NARROW, RICH = "yazımdan önce", "dar yazım", "zengin yazım"
CONDITIONS = [BASE, NARROW, RICH]
QA, REGION_KEYS, PROMPTS, JOINT = d19.QA, d19.REGION_KEYS, d19.PROMPTS, d19.JOINT
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"23_sonuclar{SUFFIX}.json", d8.OUT / f"23_agirlik_4b{SUFFIX}.png"


# --- LoRA ------------------------------------------------------------------------------

class LoRA(torch.nn.Module):
    """Donuk bir doğrusal katmanın yanına düşük ranklı fp32 eklenti; kapalıyken katman olduğu gibi."""

    def __init__(self, base):
        super().__init__()
        self.base, self.scale, self.on = base, ALPHA / RANK, False
        self.A = torch.nn.Parameter(torch.empty(RANK, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))
        self.reset()

    def reset(self):
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        torch.nn.init.zeros_(self.B)

    def forward(self, x):
        y = self.base(x)
        if self.on:
            y = y + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(y.dtype)
        return y


def add_lora(model):
    mods = []
    for layer in model.model.layers:
        for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                              (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for name in names:
                m = LoRA(getattr(parent, name))
                setattr(parent, name, m)
                mods.append(m)
    return mods


def lora_on(mods, on):
    for m in mods:
        m.on = on


# --- Eğitim ------------------------------------------------------------------------------

def examples(tok, people, templates):
    """(token'lar, cevabın başladığı konum); kayıp yalnızca cevapta (" Şehir.")."""
    data = []
    for p in people:
        answer = tok(f" {p['city']}.").input_ids
        for tpl in templates:
            for prefix in PREFIXES:
                prompt = tok(prefix + tpl.format(name=p["name"])).input_ids
                data.append((prompt + answer, len(prompt)))
    return data


def outsiders(people, seed):
    """Öğretilmeyen isimler, iki ayrık küme: koruma terimi için komşular ve bağlam teşhisi için yeni kişiler.
    Yeni kişilere öğretilen kişilerin şehirleri karışık sırayla veriliyor."""
    rng = np.random.default_rng(2300 + seed)
    taken = {p["name"] for p in people}
    pool = [f"{f} {l}" for f in d8.FIRST for l in d8.LAST if f"{f} {l}" not in taken]
    order = rng.permutation(len(pool))
    homes = rng.permutation(len(people))[:N_NEW]
    new = [{"name": pool[i], **{k: people[h][k] for k in ("city", "country", "region")}}
           for i, h in zip(order[N_NEIGHBORS:], homes)]
    return [pool[i] for i in order[:N_NEIGHBORS]], new


def slot_logprobs(model, rows, pad):
    """Her istemin son konumunda (cevabın geleceği yer) sonraki token'ın log-olasılıkları."""
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad)
    att = torch.zeros_like(ids)
    for i, r in enumerate(rows):
        ids[i, :len(r)], att[i, :len(r)] = torch.tensor(r), 1
    h = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), use_cache=False).last_hidden_state
    last = torch.tensor([len(r) - 1 for r in rows], device=DEVICE)
    return F.log_softmax(model.lm_head(h[torch.arange(len(rows), device=DEVICE), last]).float(), -1)


def collate(data, idx, pad):
    rows = [data[i] for i in idx]
    width = max(len(x) for x, _ in rows)
    ids = torch.full((len(rows), width), pad)
    att = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for r, (x, start) in enumerate(rows):
        ids[r, :len(x)] = torch.tensor(x)
        att[r, :len(x)] = 1
        labels[r, start:len(x)] = torch.tensor(x[start:])
    return ids.to(DEVICE), att.to(DEVICE), labels.to(DEVICE)


@torch.no_grad()
def first_token_acc(model, data, idx, pad):
    hits = []
    for i in range(0, len(idx), 64):
        part = idx[i:i + 64]
        ids, att, _ = collate(data, part, pad)
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        starts = torch.tensor([data[j][1] - 1 for j in part], device=DEVICE)
        pred = model.lm_head(h[torch.arange(len(part), device=DEVICE), starts]).argmax(-1).tolist()
        hits += [pr == data[j][0][data[j][1]] for pr, j in zip(pred, part)]
    return float(np.mean(hits))


def train(model, tok, mods, data, guard, seed, stamp):
    """Kelime kaybı (cevapta) + koruma terimi: öğretilmeyen isimlerde (guard) cevap yerindeki dağılım yazımdan önceki
    gibi kalsın."""
    d10.free_memory()
    for m in mods:
        m.reset()
    params = [prm for m in mods for prm in (m.A, m.B)]
    opt = torch.optim.Adam(params, lr=LR)
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(data), min(PROBE, len(data)), replace=False)
    pad = tok.pad_token_id
    model.train()
    acc, step, last = 0.0, 0, time.time()
    for step in range(1, MAX_STEPS + 1):
        ids, att, labels = collate(data, rng.choice(len(data), BATCH, replace=False), pad)
        rows = [guard[i] for i in rng.choice(len(guard), BATCH, replace=False)]
        lora_on(mods, False)
        with torch.no_grad():
            before = slot_logprobs(model, rows, pad)
        lora_on(mods, True)
        opt.zero_grad()
        # iki geri yayılım ayrı (gradyanlar toplanıyor): tepe bellek ikisinin toplamı değil, büyüğü kadar
        loss = model(input_ids=ids, attention_mask=att, labels=labels, use_cache=False).loss
        loss.backward()
        kl = (before.exp() * (before - slot_logprobs(model, rows, pad))).sum(-1).mean()
        (KL_WEIGHT * kl).backward()
        opt.step()
        if step % EVAL_EVERY == 0:
            model.eval()
            acc = first_token_acc(model, data, probe, pad)
            model.train()
            mem = torch.mps.driver_allocated_memory() / 2 ** 30 if DEVICE == "mps" else 0.0
            stamp(f"    adım {step}: kayıp {loss.item():.3f}, koruma {kl.item():.3f}, ilk token %{100 * acc:.0f} "
                  f"({(time.time() - last) / EVAL_EVERY:.1f} sn/adım, GPU {mem:.1f} GB)")
            last = time.time()
            if acc >= TARGET:
                break
    model.eval()
    del opt
    d10.free_memory()
    return {"steps": step, "first_token": acc, "kl": kl.item()}


# --- Ölçüm --------------------------------------------------------------------------------

def forced(model, tok, prompts_by_key, people, cands_of):
    """İki kalıpta zorunlu seçim: seçilen bölgeler, isabet, şehir en iyi bölgeyi geçiyor mu."""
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
    picks = {key: [] for key in prompts_by_key}
    wins = []
    for i, p in enumerate(people):
        cands = cands_of(p)
        for key in prompts_by_key:
            s = np.array(scores[(i, key)])
            picks[key].append(cands[int(np.argmax(s[:-1]))])
            wins.append(bool(s[-1] > s[:-1].max()))
    return picks, float(np.mean(wins))


def context(model, tok, people):
    """Olgu "Notes:" bağlamında (Deney 18-22'deki N = 1): bölge seçim fazlası ve şehri söyleme."""
    recs = []
    for i in range(0, len(people), 16):
        part = people[i:i + 16]
        encs = [d18.spans(tok, [d16.FACT.format(name=p["name"], city=p["city"])])[0] for p in part]
        kvs = d16.encode(model, tok, encs)
        for p, ids, kv in zip(part, encs, kvs):
            recs.append(d21.measure(model, tok, (kv, len(ids)), p, {JOINT: {k: None for k in PROMPTS}}))
    ex, _, _, said = d21.score(people, recs, JOINT)
    return {"excess": ex, "recall": float(said.mean())}


def evaluate(model, tok, people, new_people, capitals, embed):
    prompts = d15.prompts_for(people)
    cands_of = lambda p: sorted(d11.COUNTRY_REGIONS[p["country"]])
    out = {}
    trained = d8.complete(model, tok, [PREFIXES[0] + NARROW_T[0].format(name=p["name"]) for p in people], 6)
    qa = d8.complete(model, tok, prompts[QA], 6)
    out["recall_trained"] = float(np.mean([bool(d15.said_city(o, p["city"])) for o, p in zip(trained, people)]))
    out["recall_qa"] = float(np.mean([bool(d15.said_city(o, p["city"])) for o, p in zip(qa, people)]))
    out["samples_qa"] = [d8.cut(o) for o in qa[:6]]
    picks, wins = forced(model, tok, {k: prompts[k] for k in REGION_KEYS}, people, cands_of)
    acc = [np.mean([pk == p["region"] for pk, p in zip(picks[k], people)]) for k in REGION_KEYS]
    within = [d11.within_country_chance(picks[k], people) for k in REGION_KEYS]
    out["latent"] = {"excess": float(np.mean(acc) - np.mean(within)), "fc": float(np.mean(acc)), "city_wins": wins}
    # bağlamda: öğretilen kişiler (ölçüt 2) ve öğretilmeyen kişiler (teşhis)
    out["context"] = context(model, tok, people)
    out["context_new"] = context(model, tok, new_people)
    # ikinci adımın bilgisi: şehir soruda
    country = [d11.THE.get(p["country"], p["country"]) for p in people]
    probes = {f"şehir {j + 1}": [t.format(country=c, city=p["city"]) for p, c in zip(people, country)]
              for j, t in enumerate(d11.REGION_PROBES)}
    picks, _ = forced(model, tok, probes, people, cands_of)
    out["city_region"] = float(np.mean([np.mean([pk == p["region"] for pk, p in zip(picks[k], people)]) for k in probes]))
    # eski bilgi: başkentler
    outs = d8.complete(model, tok, [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals], 6)
    out["capitals"] = [bool(d8.correct(d8.cut(o), v)) for o, (_, v) in zip(outs, capitals)]
    # kimlik
    names = [p["name"] for p in people]
    city = []
    for order in (0, 1):
        ps = [d14.identity_prompts(n, order) for n in names]
        lp = d14.logprobs(model, tok, ps + ps, ["a city"] * len(names) + ["a person"] * len(names))
        city.append(lp[:len(names)] > lp[len(names):])
    out["identity_city"] = float(np.mean(city[0] | city[1]))
    out["embedding"] = embed
    return out


# --- Özet, ölçütler, grafik ------------------------------------------------------------------

def mean_of(rs, cond, *path):
    vals = []
    for r in rs:
        x = r[cond]
        for k in path:
            x = x[k]
        vals.append(x)
    return float(np.mean(vals))


def capital_retention(rs, cond):
    """Yazımdan önce bilinen başkentlerden yazımdan sonra da bilinenlerin oranı."""
    kept = []
    for r in rs:
        before = np.array(r[BASE]["capitals"])
        kept.append(np.array(r[cond]["capitals"])[before].mean() if before.any() else np.nan)
    return float(np.nanmean(kept))


def summarize(results):
    rs = list(results.values())
    print("\n  koşul            öğretilen  soru-cevap  içinden bölge (şehir öne)  bağlamda bölge (yeni kişiler)"
          "  şehir->bölge  başkent  kimlik")
    for c in CONDITIONS:
        print(f"  {c:16s}   %{100 * mean_of(rs, c, 'recall_trained'):3.0f}       %{100 * mean_of(rs, c, 'recall_qa'):3.0f}"
              f"        {100 * mean_of(rs, c, 'latent', 'excess'):+4.0f} (%{100 * mean_of(rs, c, 'latent', 'city_wins'):3.0f})"
              f"               {100 * mean_of(rs, c, 'context', 'excess'):+4.0f} "
              f"({100 * mean_of(rs, c, 'context_new', 'excess'):+4.0f})"
              f"                 %{100 * mean_of(rs, c, 'city_region'):3.0f}"
              f"       %{100 * capital_retention(rs, c):3.0f}    %{100 * mean_of(rs, c, 'identity_city'):3.0f}")
    print(f"  modelsiz gömme benzerliği: {100 * float(np.mean([r[BASE]['embedding'] for r in rs])):+.0f}")
    print("  eğitim adımları: " + "; ".join(f"{c} " + "/".join(str(r['_train'][c]['steps']) for r in rs) for c in (NARROW, RICH)))
    print("  zengin yazım, tohumlar, içinden bölge: " + "/".join(f"{100 * r[RICH]['latent']['excess']:+.0f}" for r in rs))
    print("  örnek soru-cevap (zengin yazım):", rs[0][RICH]["samples_qa"])


def criteria(results):
    rs = list(results.values())
    lines = []
    t = {c: mean_of(rs, c, "recall_trained") for c in (NARROW, RICH)}
    q = mean_of(rs, RICH, "recall_qa")
    lines.append((all(x >= 0.95 for x in t.values()) and q >= 0.80,
                  "0. yazım: öğretilen kalıpta " + ", ".join(f"{c} %{100 * x:.0f}" for c, x in t.items())
                  + f" (eşik %95); zengin yazımda soru-cevap %{100 * q:.0f} (eşik %80)"))
    lat, ctx0 = mean_of(rs, RICH, "latent", "excess"), mean_of(rs, BASE, "context", "excess")
    lines.append((lat <= 0.5 * ctx0, f"1. zengin yazımda içinden bölge {100 * lat:+.0f}; yazımdan önce bağlamda {100 * ctx0:+.0f} "
                                     f"(eşik {50 * ctx0:+.0f})"))
    ctx1 = mean_of(rs, RICH, "context", "excess")
    cr0, cr1 = mean_of(rs, BASE, "city_region"), mean_of(rs, RICH, "city_region")
    lines.append((ctx1 >= 0.9 * ctx0 and cr1 >= 0.9 * cr0,
                  f"2. zengin yazımdan sonra bağlamda bölge {100 * ctx1:+.0f} (eşik {90 * ctx0:+.0f}); şehir->bölge "
                  f"%{100 * cr1:.0f} (önce %{100 * cr0:.0f}, eşik %{90 * cr0:.0f})"))
    ident = mean_of(rs, RICH, "identity_city")
    lines.append((ident <= 0.10, f"3. kimlik: zengin yazımdan sonra 'şehir' seçimi %{100 * ident:.0f} (eşik %10)"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


TONES = {BASE: "#b0b0b0", NARROW: "#7aa7e0", RICH: "#2a78d6"}


def plot(saved, path):
    rs = list(saved["results"].values())
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    def bars(ax, metrics, title, ylabel, ylim=None):
        xs = np.arange(len(metrics))
        w = 0.26
        for j, c in enumerate(CONDITIONS):
            ys = [100 * fn(rs, c) for _, fn in metrics]
            ax.bar(xs + (j - 1) * w, ys, w * 0.92, color=TONES[c], label=c)
            for x, y in zip(xs + (j - 1) * w, ys):
                ax.text(x, max(y, 0) + 1.5, f"{y:+.0f}" if "fazla" in ylabel else f"{y:.0f}", ha="center", fontsize=8)
        ax.set_xticks(xs, [m for m, _ in metrics], fontsize=9)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        ax.set_title(title, fontsize=11, loc="left")
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

    bars(axes[0, 0], [("öğretilen kalıp\n(Note: X lives in)", lambda r, c: mean_of(r, c, "recall_trained")),
                      ("soru-cevap\n(Where does X live?)", lambda r, c: mean_of(r, c, "recall_qa"))],
         "A. Hatırlama", "kişinin şehri (%)", (0, 110))
    bars(axes[0, 1], [("içinden bölge\n(olgu ağırlıkta)", lambda r, c: mean_of(r, c, "latent", "excess")),
                      ("bölge, olgu bağlamda\n(öğretilen kişiler)", lambda r, c: mean_of(r, c, "context", "excess")),
                      ("bölge, olgu bağlamda\n(öğretilmeyen kişiler)", lambda r, c: mean_of(r, c, "context_new", "excess"))],
         "B. Birleştirme: ağırlıktaki olgu ve bağlamdaki olgu", "bölge seçim fazlası (puan)")
    emb = 100 * float(np.mean([r[BASE]["embedding"] for r in rs]))
    axes[0, 1].axhline(emb, color="#eb6834", lw=1.2, ls="--", label=f"modelsiz gömme benzerliği ({emb:+.0f})")
    axes[0, 1].legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    bars(axes[1, 0], [("şehir -> bölge\n(şehir soruda)", lambda r, c: mean_of(r, c, "city_region")),
                      ("bilinen başkentler\nkorunuyor", lambda r, c: capital_retention(r, c)),
                      ("'kişi mi şehir mi'\nşehir seçimi", lambda r, c: mean_of(r, c, "identity_city")),
                      ("bölge sorusunda\nşehir öne geçiyor", lambda r, c: mean_of(r, c, "latent", "city_wins"))],
         "C. Eski bilgi, kimlik ve cevabın şehre kayması", "%", (0, 110))

    ax = axes[1, 1]
    labels = ["0.5B\nağırlıkta\n(Deney 13-14)", "0.5B\nbağlamda\n(Deney 21)", "4B\nağırlıkta,\nzengin yazım",
              "4B\nbağlamda\n(yazımdan önce)"]
    vals = [32, 47, 100 * mean_of(rs, RICH, "latent", "excess"), 100 * mean_of(rs, BASE, "context", "excess")]
    colors = ["#b8cbe8", "#c9c9c9", "#2a78d6", "#555555"]
    ax.bar(range(4), vals, 0.6, color=colors)
    for x, y in enumerate(vals):
        ax.text(x, y + 1.5, f"{y:+.0f}", ha="center", fontsize=9)
    # modelsiz gömme benzerliği tabanı, ağırlık çubuklarının üstünde: 0.5B'de +30 (Deney 14), 4B'de bu deney
    for x, y in ((0, 30), (2, emb)):
        line, = ax.plot([x - 0.36, x + 0.36], [y, y], color="#eb6834", lw=1.5, ls="--")
    line.set_label(f"modelsiz gömme benzerliği (0.5B +30, 4B {emb:+.0f})")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(4), labels, fontsize=9)
    ax.set_ylabel("içinden bölge seçim fazlası (puan)")
    ax.set_title("D. İki ölçekte: ağırlıktaki olgu ve bağlamdaki olgu", fontsize=11, loc="left")
    fig.suptitle(f"Deney 23: ağırlığa yazılan olgu büyük modelde (Qwen3-4B-Base, LoRA; {len(rs)} tohum)", fontsize=13)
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
    tok, model = d22.load()
    mods = add_lora(model)
    # eğitimde katman çıktılarını saklamak yerine geri yayılımda yeniden hesapla (yalnızca model.train() kipinde)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stamp(f"{d22.MODEL_NAME}, {len(mods)} LoRA eklentisi "
          f"({sum(m.A.numel() + m.B.numel() for m in mods) / 1e6:.1f} milyon parametre)")
    lora_on(mods, False)
    capitals = list(d8.CAPITALS.items())
    results = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        people = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        embed = d14.embedding_choice(model, tok, people)["fc_excess"]
        neighbors, new_people = outsiders(people, seed)
        res = {"_train": {}, "_outsiders": {"neighbors": neighbors, "new_people": new_people}}
        lora_on(mods, False)
        res[BASE] = evaluate(model, tok, people, new_people, capitals, embed)
        stamp(f"Tohum {seed}, {BASE}: soru-cevap %{100 * res[BASE]['recall_qa']:.0f}, içinden bölge "
              f"{100 * res[BASE]['latent']['excess']:+.0f}, bağlamda {100 * res[BASE]['context']['excess']:+.0f} "
              f"(yeni kişiler {100 * res[BASE]['context_new']['excess']:+.0f})")
        for cond, templates in ((NARROW, NARROW_T), (RICH, RICH_T)):
            data = examples(tok, people, templates)
            guard = [tok(prefix + tpl.format(name=n)).input_ids for n in neighbors for tpl in templates for prefix in PREFIXES]
            stamp(f"Tohum {seed}, {cond}: {len(data)} örnek, koruma için {len(guard)} istem")
            res["_train"][cond] = train(model, tok, mods, data, guard, seed, stamp)
            res[cond] = evaluate(model, tok, people, new_people, capitals, embed)
            kept = np.array(res[cond]["capitals"])[np.array(res[BASE]["capitals"])].mean()
            stamp(f"Tohum {seed}, {cond}: öğretilen %{100 * res[cond]['recall_trained']:.0f}, soru-cevap "
                  f"%{100 * res[cond]['recall_qa']:.0f}, içinden bölge {100 * res[cond]['latent']['excess']:+.0f} "
                  f"(şehir öne %{100 * res[cond]['latent']['city_wins']:.0f}), bağlamda {100 * res[cond]['context']['excess']:+.0f} "
                  f"(yeni kişiler {100 * res[cond]['context_new']['excess']:+.0f}), şehir->bölge "
                  f"%{100 * res[cond]['city_region']:.0f}, başkent %{100 * kept:.0f}, kimlik 'şehir' "
                  f"%{100 * res[cond]['identity_city']:.0f}")
            lora_on(mods, False)
            d10.free_memory()
        results[seed] = res
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": SEEDS, "criteria": crit, "results": {str(s): r for s, r in results.items()}},
                                  ensure_ascii=False))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
