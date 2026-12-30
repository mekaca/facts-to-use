# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 16: Dikkat belleği. Olgular token temsilleri olarak saklanıp soru anında dikkatle okununca
model yeni bilgiyi ilişkisel ve bileşebilir biçimde kullanabiliyor mu, 150 olguda da?

Deney 15: bağlamda verilen "X lives in Calgary" ilişkisi ismin temsilinde taşınmıyor; model soru
anında dikkatle bağlamdaki şehir token'ına gidiyor. Ağırlık yazımları (Deney 13-14) ise ismin kalıntı
akışına ya bir çıktı refleksi ya da şehrin kendisini (yerine koyma) ekleyebiliyor. Hipotez: yeni bilgi
için eksik olan, dikkatle okunabilen bir bellek. Test (eğitim yok, ağırlık değişmiyor): her olgu cümlesi
"{isim} lives in {şehir}." model tarafından okunup katman katman anahtar-değer (KV) temsilleri saklanıyor;
soru, bu saklanmış temsillerin üstüne ekleniyor. Olgu cümleleri istemde yok.

Koşullar (soruların hepsi Deney 11-15'teki gibi; olgular "Notes:" başlığının altında):
  bilgi yok              : yalnız soru
  metin, 1 olgu          : başlık + kişinin kendi olgusu + soru, düz metin (tavan)
  metin, 150 olgu        : başlık + herkesin olgusu karışık sırayla, birlikte kodlanmış (her olgu
                           öncekileri görüyor); soru önbelleğin üstüne
  150 ayrı blok          : her olgu başlıkla birlikte tek başına kodlanmış; başlık bir kez, bloklar aynı
                           konumlarda (paralel bağlam pencereleri gibi; sıra önemsiz); soru en uzun bloğun
                           hemen ardından gelen konumlarda. Ölçeklenebilir bir deponun karşılığı bu: her olgu
                           bir kez kodlanıp saklanıyor, ötekilerden habersiz.
  yabancı olgular        : aynı iki biçim, ama 150 olgu başka kişiler hakkında (kişinin kendi olgusu yok);
                           şansla tutturma düzeyi.
Ölçülen: soru-cevapta şehir ("the city of" öneki kabul) ve başka bir şehir söyleme, içinden bölge
(üretim, ülke içi şans, cevapta kendi şehri), zorunlu seçim (ülkenin bölgeleri arasında, şehir aday değil;
şehrin en iyi bölgeyi geçme oranı) ve kimlik ("X is a" tamamlamasının ilk üç kelimesinde yer adı; notlar
istemdeyken "resident of the city" gibi cevapları saymamak için Deney 14-15'tekinden sıkı). Metin
koşulunda kişinin olgusunun listedeki yeri de tutuluyor (ortada kaybolma).

Koşudan önce yazılan ölçütler. "150 ayrı blok" koşulunda üç tohumun hepsinde:
  1. soru-cevapta şehir en az %80,
  2. zorunlu seçimde bölge, ülke içi şansın en az 35 puan üstünde (bilgi istemdeyken Deney 15'te +44;
     yalnız kelime belleklerinin ve modelsiz gömme benzerliğinin düzeyi +30),
  3. "X is a" cevabında yer adı en fazla %10.
Tutarsa: ağırlığa dokunmadan, ayrı ayrı saklanmış token temsilleri bu modelde 150 olguya kadar ilişkisel ve
bileşebilir yeni bilgi veriyor; eksik parça "dikkatle okunabilen bellek" olarak destekleniyor. Tutmazsa ve
"metin, 150 olgu" tutuyorsa sorun ayrı kodlamada (konumlar, bağlam); ikisi de tutmuyor ama "metin, 1 olgu"
tutuyorsa darboğaz çok olgu arasında erişim ve bağlama.
İkincil: "150 ayrı blok" ile "metin, 150 olgu" arasındaki fark soru-cevapta ve seçim fazlasında 10 puanı
geçmiyorsa ayrı kodlamanın bedeli küçük. Sağlama: yabancı olgularla soru-cevap en fazla %10 ve seçim
fazlası en fazla +5 (tohum ortalaması).

Deneme koşusundan sonra (24 kişi, 24 olgu), tam koşudan önce eklendi: paralel bloklar 24 olguda bile çöktü
(soru-cevap %8, model herkese aynı şehri söylüyor); birlikte kodlanmış metin de seyreldi (soru-cevap %75,
seçim fazlası +16; tek olguyla +49). Bu yüzden iki koşul eklendi:
  150 ayrı blok, sıralı : her olgu yine tek başına kodlanıyor (ötekileri görmüyor), ama konumları metindeki
                          gibi art arda, üst üste binmiyor. Çöküşün kaynağı konum çakışması mı ayrı kodlama mı,
                          bunu ayırmak için; yabancı olgulu sağlaması da var.
  metin, 10 olgu        : kişinin olgusu ve 9 rastgele başka olgu, karışık sırayla, düz metin; 1, 10 ve 150
                          olguyla bir kapasite eğrisi için.
Birinci ölçüt (üç koşul) iki blok biçimine de uygulanıyor; hipotez, en az biri üç tohumun hepsinde
tutarsa destekleniyor. İkincil fark iki blok biçimi için ayrı ayrı raporlanıyor.

Çalıştırma: uv run --python 3.13 code/16_dikkat_bellegi.py [--deneme] [--grafik]
"""
import importlib
import json
import re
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
from transformers import DynamicCache

d8 = importlib.import_module("08_gercek_model")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")
d12 = importlib.import_module("12_yama")
d15 = importlib.import_module("15_baglam_yamasi")
t14 = importlib.import_module("14_teshis")

DEVICE = d8.DEVICE
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
TRIAL_PEOPLE = 24
HEADER, FACT = "Notes:\n", "{name} lives in {city}.\n"
BATCH = 16
FEW_FACTS = 10
NONE, ONE, FEW, TEXT = "bilgi yok", "metin, 1 olgu", "metin, 10 olgu", "metin, 150 olgu"
BLOCKS, SEQ = "150 ayrı blok", "150 ayrı blok, sıralı"
TEXT_FOREIGN, BLOCKS_FOREIGN, SEQ_FOREIGN = "metin, 150 yabancı olgu", "150 ayrı yabancı blok", "150 ayrı yabancı blok, sıralı"
LABELS = [NONE, ONE, FEW, TEXT, BLOCKS, SEQ, TEXT_FOREIGN, BLOCKS_FOREIGN, SEQ_FOREIGN]
CITIES = sorted(d11.REGIONS)
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"16_sonuclar{SUFFIX}.json", d8.OUT / f"16_dikkat_bellegi{SUFFIX}.png"


# --- Bellek: saklanmış anahtar-değer temsilleri ---------------------------------

@torch.no_grad()
def encode(model, tok, seqs, positions=None):
    """Sağa dolgulu toplu geçiş; satır başına katman listesi (k, v), dolgu atılmış. Konumlar verilmezse her
    satırda 0'dan; verilirse anahtarlar o konumlarla döndürülüyor (RoPE önbellekteki anahtarlara işlenmiş)."""
    out = []
    for i in range(0, len(seqs), 32):
        chunk = seqs[i:i + 32]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), tok.pad_token_id)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        pos = torch.arange(width).repeat(len(chunk), 1)
        for row, s in enumerate(chunk):
            ids[row, :len(s)], att[row, :len(s)] = torch.tensor(s), 1
            if positions is not None:
                pos[row, :len(s)] = torch.tensor(positions[i + row])
        cache = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), position_ids=pos.to(DEVICE),
                            use_cache=True).past_key_values
        for row, s in enumerate(chunk):
            out.append([(layer.keys[row:row + 1, :, :len(s)].clone(), layer.values[row:row + 1, :, :len(s)].clone())
                        for layer in cache.layers])
    return out


def joint_memory(model, tok, facts):
    """Olgular tek metin olarak birlikte kodlanmış; soru metnin bittiği konumdan başlıyor."""
    ids = tok(HEADER + "".join(facts)).input_ids
    return encode(model, tok, [ids])[0], len(ids)


def block_memory(model, tok, facts, parallel=True):
    """Her olgu başlıkla tek başına kodlanmış (ötekileri görmüyor); başlığın temsili bir kez. Paralelde bloklar
    başlıktan sonraki aynı konumlarda ve soru en uzun bloğun bittiği yerden başlıyor; sıralıda bloklar metindeki
    gibi art arda konumlarda ve soru son bloğun ardından."""
    head = tok(HEADER).input_ids
    seqs = [tok(HEADER + f).input_ids for f in facts]
    assert all(s[:len(head)] == head for s in seqs), "başlık token'ları bloklarda değişiyor"
    h, lengths = len(head), [len(s) - len(head) for s in seqs]
    offsets = [h] * len(seqs) if parallel else list(h + np.cumsum([0] + lengths[:-1]))
    positions = [list(range(h)) + list(range(o, o + n)) for o, n in zip(offsets, lengths)]
    kvs = encode(model, tok, seqs, positions)
    memory = [tuple(torch.cat([kvs[0][layer][j][:, :, :h]] + [kv[layer][j][:, :, h:] for kv in kvs], dim=2)
                    for j in (0, 1)) for layer in range(len(kvs[0]))]
    return memory, (h + max(lengths)) if parallel else (h + sum(lengths))


def batch_cache(kv, size):
    cache = DynamicCache()
    for layer, (k, v) in enumerate(kv):
        cache.update(k.expand(size, -1, -1, -1).contiguous(), v.expand(size, -1, -1, -1).contiguous(), layer)
    return cache


@torch.no_grad()
def complete_on(model, tok, memory, prompts, n):
    """Açgözlü üretim; istem saklanmış temsillerin üstüne, konumları memory'nin başlangıç konumundan."""
    kv, start = memory
    C, outs = kv[0][0].shape[2], []
    for i in range(0, len(prompts), BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors="pt", padding=True).to(DEVICE)  # sola dolgulu
        B = enc.input_ids.shape[0]
        cache = batch_cache(kv, B)
        att = torch.cat([torch.ones(B, C, dtype=torch.long, device=DEVICE), enc.attention_mask], 1)
        pos = start + (enc.attention_mask.cumsum(1) - 1).clamp(min=0)
        ids, tokens = enc.input_ids, []
        for _ in range(n):
            out = model.model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True)
            ids = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
            tokens.append(ids)
            att = torch.cat([att, torch.ones(B, 1, dtype=torch.long, device=DEVICE)], 1)
            pos, cache = pos[:, -1:] + 1, out.past_key_values
        outs += tok.batch_decode(torch.cat(tokens, 1), skip_special_tokens=True)
    return outs


@torch.no_grad()
def logprobs_on(model, tok, memory, prompts, answers):
    """Cevabın bütün token'larının toplam log-olasılığı, istem saklanmış temsillerin üstünde."""
    kv, start = memory
    C, out = kv[0][0].shape[2], []
    for i in range(0, len(prompts), BATCH):
        pre = [tok(p).input_ids for p in prompts[i:i + BATCH]]
        full = [tok(f"{p} {a}").input_ids for p, a in zip(prompts[i:i + BATCH], answers[i:i + BATCH])]
        width, B = max(map(len, full)), len(full)
        ids = torch.full((B, width), tok.pad_token_id)
        att = torch.zeros((B, C + width), dtype=torch.long)
        att[:, :C] = 1
        for row, f in enumerate(full):
            ids[row, :len(f)], att[row, C:C + len(f)] = torch.tensor(f), 1
        pos = (start + torch.arange(width)).expand(B, -1)
        h = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), position_ids=pos.to(DEVICE),
                        past_key_values=batch_cache(kv, B), use_cache=True).last_hidden_state
        for row, (p, f) in enumerate(zip(pre, full)):
            assert f[:len(p)] == p, (prompts[i + row], answers[i + row])
            lp = F.log_softmax(model.lm_head(h[row, len(p) - 1:len(f) - 1]).float(), -1)
            out.append(lp[torch.arange(len(f) - len(p)), torch.tensor(f[len(p):], device=DEVICE)].sum().item())
    return np.array(out)


# --- Ölçüm ----------------------------------------------------------------------

def is_place(text):
    return any(w in t14.PLACE_WORDS for w in re.findall(r"[a-z]+", d8.cut(text).lower())[:3])


def forced_choice(people, prompts, score):
    cands = [sorted(d11.COUNTRY_REGIONS[p["country"]]) for p in people]
    idx = [i for i, cs in enumerate(cands) for _ in cs] + list(range(len(people)))
    lp = score([prompts[i] for i in idx], [c for cs in cands for c in cs] + [p["city"] for p in people],
               [people[i]["name"] for i in idx])
    picks, wins, k = [], [], 0
    for cs, city_lp in zip(cands, lp[-len(people):]):
        scores = lp[k:k + len(cs)]
        k += len(cs)
        picks.append(cs[int(scores.argmax())])
        wins.append(city_lp > scores.max())
    return (float(np.mean([pick == p["region"] for pick, p in zip(picks, people)])),
            d11.within_country_chance(picks, people), float(np.mean(wins)))


def measure(model, tok, people, prompts, memory=None):
    names = [p["name"] for p in people]
    if memory is None:
        def gen(key, n):
            return d12.complete_patched(model, tok, prompts[key], names, n=n)

        def score(ps, answers, nms):
            return d15.logprobs_patched(model, tok, ps, answers, nms)
    else:
        def gen(key, n):
            return complete_on(model, tok, memory, prompts[key], n)

        def score(ps, answers, nms):
            return logprobs_on(model, tok, memory, ps, answers)

    res = {}
    outs = gen("soru-cevap", 6)
    ok = [bool(d15.said_city(o, p["city"])) for o, p in zip(outs, people)]
    res["recall"], res["recall_each"] = float(np.mean(ok)), ok
    res["wrong_city"] = float(np.mean([not good and any(d15.said_city(o, c) for c in CITIES)
                                       for o, good in zip(outs, ok)]))
    res["recall_samples"] = [d8.cut(o) for o in outs[:6]]
    acc, within, own, fcs = [], [], [], []
    for key in d15.REGION:
        outs = gen(key, d11.N_REGION)
        acc.append(np.mean([d11.region_correct(o, p["region"]) for o, p in zip(outs, people)]))
        within.append(d11.within_country_chance(outs, people))
        own.append(np.mean([d11.region_kind(o, p) == "kendi şehri" for o, p in zip(outs, people)]))
        fcs.append(forced_choice(people, prompts[key], score))
    res["region_samples"] = [d8.cut(o) for o in outs[:6]]
    res["region"], res["region_within"], res["region_city"] = map(float, (np.mean(acc), np.mean(within), np.mean(own)))
    res["region_excess"] = res["region"] - res["region_within"]
    res["fc"], res["fc_within"], res["city_wins"] = (float(np.mean([f[j] for f in fcs])) for j in range(3))
    res["fc_excess"] = res["fc"] - res["fc_within"]
    outs = gen("kimlik", 8)
    res["place"] = float(np.mean([is_place(o) for o in outs]))
    res["identity_samples"] = [d8.cut(o) for o in outs[:6]]
    return res


def line(r):
    return (f"soru-cevap %{100 * r['recall']:3.0f} (başka şehir %{100 * r['wrong_city']:.0f})  bölge "
            f"%{100 * r['region']:3.0f} (şans %{100 * r['region_within']:.0f}, kendi şehri %{100 * r['region_city']:.0f})  "
            f"seçim fazlası {100 * r['fc_excess']:+4.0f} (şehir kazanıyor %{100 * r['city_wins']:.0f})  "
            f"'X is a' yer %{100 * r['place']:3.0f}")


def equivalence(model, tok, people, prompts, stamp):
    """Sağlama: tek olgu ayrı blok olarak saklanınca cevaplar düz metinle aynı mı (ilk 8 kişi)."""
    same = 0
    for p, q in list(zip(people, prompts["soru-cevap"]))[:8]:
        fact = FACT.format(name=p["name"], city=p["city"])
        plain = d12.complete_patched(model, tok, [HEADER + fact + q], [p["name"]], n=6)[0]
        stored = complete_on(model, tok, block_memory(model, tok, [fact]), [q], 6)[0]
        same += d8.cut(plain) == d8.cut(stored)
    stamp(f"Sağlama: tek olgu ayrı blokta saklanınca 8 kişinin {same}'inde cevap düz metinle aynı")
    return same


def run_seed(model, tok, seed, people, foreign, stamp):
    prompts = d15.prompts_for(people)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(people))
    facts = [FACT.format(name=people[i]["name"], city=people[i]["city"]) for i in order]
    others = [FACT.format(name=p["name"], city=p["city"]) for p in foreign]

    def notes(own):
        """Kişinin olgusu ve FEW_FACTS - 1 rastgele başka olgu, karışık sırayla."""
        pick = [j for j in rng.permutation(len(people)) if j != own][:FEW_FACTS - 1] + [own]
        return HEADER + "".join(FACT.format(name=people[j]["name"], city=people[j]["city"]) for j in rng.permutation(pick))

    few_notes = [notes(i) for i in range(len(people))]
    plain = {ONE: {k: [HEADER + FACT.format(name=p["name"], city=p["city"]) + q for p, q in zip(people, ps)]
                   for k, ps in prompts.items()},
             FEW: {k: [n + q for n, q in zip(few_notes, ps)] for k, ps in prompts.items()}}
    memories = {TEXT: lambda: joint_memory(model, tok, facts), BLOCKS: lambda: block_memory(model, tok, facts),
                SEQ: lambda: block_memory(model, tok, facts, parallel=False),
                TEXT_FOREIGN: lambda: joint_memory(model, tok, others),
                BLOCKS_FOREIGN: lambda: block_memory(model, tok, others),
                SEQ_FOREIGN: lambda: block_memory(model, tok, others, parallel=False)}
    res = {"equivalence": equivalence(model, tok, people, prompts, stamp),
           "fact_index": [int(np.flatnonzero(order == j)[0]) for j in range(len(people))]}
    for label in LABELS:
        memory = memories[label]() if label in memories else None
        res[label] = measure(model, tok, people, plain.get(label, prompts), memory)
        stamp(f"Tohum {seed} | {label:30s} {line(res[label])}")
        print(f"      örnek soru-cevap {res[label]['recall_samples'][:4]}, bölge {res[label]['region_samples'][:3]}, "
              f"kimlik {res[label]['identity_samples'][:3]}", flush=True)
        del memory
        d10.free_memory()
    return res


# --- Rapor ----------------------------------------------------------------------

KEYS = [("recall", "soru-cevap"), ("wrong_city", "başka şehir"), ("region_excess", "bölge fazlası"),
        ("region_city", "bölgede şehir"), ("fc_excess", "seçim fazlası"), ("city_wins", "şehir kazanıyor"),
        ("place", "'X is a' yer")]


def summarize(results):
    rs = list(results.values())
    print(f"  {'':26s}" + "".join(f"{name:>17s}" for _, name in KEYS))
    for label in LABELS:
        print(f"  {label:26s}" + "".join(f"{d15.cell([r[label][k] for r in rs], k):>17s}" for k, _ in KEYS))
    thirds = []
    for r in rs:
        idx, ok, n = np.array(r["fact_index"]), np.array(r[TEXT]["recall_each"]), len(r["fact_index"])
        thirds.append([ok[(idx >= n * t / 3) & (idx < n * (t + 1) / 3)].mean() for t in range(3)])
    print("\n  Metin, 150 olgu: kişinin olgusunun listedeki yerine göre soru-cevap (baş / orta / son üçte bir): "
          + " / ".join(f"%{100 * v:.0f}" for v in np.mean(thirds, axis=0)))


def criteria(results):
    rs = list(results.values())
    lines = []

    def seeds(label, key, fmt):
        return "/".join(format(100 * r[label][key], fmt) for r in rs)

    passed = []
    for label in (BLOCKS, SEQ):
        ok = (all(r[label]["recall"] >= 0.8 for r in rs) and all(r[label]["fc_excess"] >= 0.35 for r in rs)
              and all(r[label]["place"] <= 0.10 for r in rs))
        passed.append(ok)
        lines.append((ok, f"{label}: soru-cevap ≥ %80 ({seeds(label, 'recall', '.0f')}), seçim fazlası ≥ +35 "
                          f"({seeds(label, 'fc_excess', '+.0f')}), yer ≤ %10 ({seeds(label, 'place', '.0f')})"))
    lines.append((any(passed), "hipotez: blok biçimlerinden en az biri üç koşulu üç tohumda da sağlıyor"))
    for label in (BLOCKS, SEQ):
        gaps = {k: 100 * np.mean([r[TEXT][k] - r[label][k] for r in rs]) for k in ("recall", "fc_excess")}
        lines.append((all(abs(g) <= 10 for g in gaps.values()),
                      f"ikincil: metin - {label} farkı soru-cevapta {gaps['recall']:+.0f}, seçim fazlasında "
                      f"{gaps['fc_excess']:+.0f} puan (en fazla 10)"))
    for label in (TEXT_FOREIGN, BLOCKS_FOREIGN, SEQ_FOREIGN):
        rec = np.mean([r[label]["recall"] for r in rs])
        fc = np.mean([r[label]["fc_excess"] for r in rs])
        lines.append((rec <= 0.10 and fc <= 0.05, f"sağlama, {label}: soru-cevap %{100 * rec:.0f} (≤ %10), "
                                                  f"seçim fazlası {100 * fc:+.0f} (≤ +5)"))
    for good, text in lines:
        print(f"  [{'TUTTU' if good else 'TUTMADI'}] {text}")
    return [{"ok": bool(good), "text": text} for good, text in lines]


# --- Grafik ---------------------------------------------------------------------

STYLE = {NONE: (d10.BASELINE, "bilgi yok"), ONE: ("#80b4f2", "metin: kişinin olgusu"),
         FEW: ("#2f7bd9", "metin: 10 olgu"), TEXT: ("#1c4f96", "metin: 150 olgu"),
         BLOCKS: ("#eb6834", "150 ayrı blok, aynı konumlarda"), SEQ: ("#c2185b", "150 ayrı blok, art arda konumlarda")}
CONTROL = {TEXT: TEXT_FOREIGN, BLOCKS: BLOCKS_FOREIGN, SEQ: SEQ_FOREIGN}
TICKS = {NONE: "bilgi\nyok", ONE: "metin\n1", FEW: "metin\n10", TEXT: "metin\n150", BLOCKS: "blok\naynı yer",
         SEQ: "blok\nart arda"}
PANELS = [("recall", "Soru-cevapta şehri söylüyor (%)", False),
          ("fc_excess", "İçinden bölge, zorunlu seçim (şansın üstü)", True),
          ("region_excess", "İçinden bölge, üretim (şansın üstü)", True),
          ("place", "\"X is a\" cevabı bir yer (%)", False)]


def plot(saved, path):
    S = d10
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    rs = list(saved["results"].values())
    fig = plt.figure(figsize=(17, 6.4), dpi=130, facecolor=S.SURFACE)
    width, gap, left = 0.205, 0.04, 0.045
    order = list(STYLE)
    for j, (key, title, signed) in enumerate(PANELS):
        fa = [left + j * (width + gap), 0.1, width, 0.6]
        ax = fig.add_axes(fa, facecolor=S.SURFACE)
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylim(0, 106 if not signed else 70)
        px = ((len(order) + 0.2) / (fig.get_figwidth() * fig.dpi * fa[2]),
              (106 if not signed else 70) / (fig.get_figheight() * fig.dpi * fa[3]))
        bar = 0.62
        for y in ([25, 50, 75, 100] if not signed else [10, 20, 30, 40, 50, 60]):
            ax.axhline(y, color=S.GRID, lw=0.8, zorder=0)
        for i, label in enumerate(order):
            vals = [100 * r[label][key] for r in rs]
            mean = float(np.mean(vals))
            if mean > 0.5:
                ax.add_patch(PathPatch(S.column_path(i - bar / 2, bar, mean, 4 * px[0], 4 * px[1]),
                                       fc=STYLE[label][0], ec="none", zorder=2))
            for v, dx in zip(vals, (-0.16, 0.0, 0.16)):
                ax.plot(i + dx, max(v, 0), "o", ms=4.0, mfc=S.INK2, mec=S.SURFACE, mew=1.0, zorder=3)
            text = "0" if not round(mean) else (f"{mean:+.0f}" if signed else f"{mean:.0f}").replace("-", "−")
            ax.text(i, max(mean, max(vals), 0) + 3, text, ha="center", va="bottom", fontsize=8.5, color=S.INK2)
            if label in CONTROL:
                c = max(100 * float(np.mean([r[CONTROL[label]][key] for r in rs])), 0)
                ax.plot([i - bar / 2 - 0.06, i + bar / 2 + 0.06], [c, c], color=S.INK, lw=1.8, zorder=4,
                        solid_capstyle="butt")
        ax.set_xticks(range(len(order)), [TICKS[label] for label in order], fontsize=8, color=S.INK2)
        ax.set_title(title, loc="left", fontsize=10.5, color=S.INK, pad=8)
        ticks = [0, 25, 50, 75, 100] if not signed else [0, 20, 40, 60]
        ax.set_yticks(ticks, [f"{t}" if not signed or not t else f"+{t}" for t in ticks])
        ax.tick_params(colors=S.MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(S.BASELINE)
    fig.text(0.045, 0.955, f"Deney 16: dikkat belleği ({len(rs)} tohum, Qwen2.5-0.5B, ağırlıklar değişmiyor)",
             fontsize=15, fontweight="bold", color=S.INK, va="top")
    fig.text(0.045, 0.9, "Olgu cümleleri istemde yok: model onları önceden okuyup katman katman anahtar-değer temsillerini "
             "sakladı, soru bu temsillere dikkatle bakıyor. Ayrı bloklarda her olgu ötekilerden habersiz kodlandı.",
             fontsize=9.5, color=S.INK2, va="top")
    handles = [Patch(fc=STYLE[label][0], ec="none", label=STYLE[label][1]) for label in order]
    handles += [Line2D([], [], color=S.INK, lw=1.8, label="aynı biçim, 150 yabancı olgu (kişinin olgusu yok)"),
                Line2D([], [], ls="", marker="o", ms=4, mfc=S.INK2, mec=S.SURFACE, label="tek tohum")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.87), ncol=4, frameon=False, fontsize=9.5,
               labelcolor=S.INK, handlelength=1.6, columnspacing=1.6)
    fig.savefig(path, facecolor=S.SURFACE)


def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        print(f"Grafik: {FIGURE}")
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    for p in model.parameters():
        p.requires_grad_(False)
    stamp(f"Tohumlar {SEEDS}")
    results, people = {}, {}
    for seed in SEEDS:
        people[seed] = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        names = {p["name"] for p in people[seed]}
        pool = [dict(p) for s in sorted(saved["people"]) if s != str(seed) for p in saved["people"][s]]
        foreign = list({p["name"]: p for p in pool if p["name"] not in names}.values())
        foreign = [foreign[i] for i in np.random.default_rng(100 + seed).permutation(len(foreign))[:len(people[seed])]]
        stamp(f"Tohum {seed}: {len(people[seed])} kişi, {len(foreign)} yabancı olgu")
        results[seed] = run_seed(model, tok, seed, people[seed], foreign, stamp)
    out = {"seeds": SEEDS, "people": people, "results": json.loads(json.dumps(results))}
    stamp("Özet: tohumların ortalaması (en düşük-en yüksek)")
    summarize(out["results"])
    print("\n  Koşudan önce yazılan ölçütler:")
    out["criteria"] = criteria(out["results"])
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    plot(out, FIGURE)
    stamp(f"Bitti. Grafik: {FIGURE}")


if __name__ == "__main__":
    main()
