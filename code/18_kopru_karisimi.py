# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 18: Köprünün karışımı. Bağlamda birkaç olgu varken sorunun köprü temsili (kişinin şehri) bağlamdaki
şehirlerin bir karışımı mı, ve birleştirme 2-5 olguda bu yüzden mi sönüyor?

Deney 16-17: birlikte okunan N olguda soru-cevap yavaş düşüyor (N = 5'te %92), içinden bölge (zorunlu seçim
fazlası) hızla sönüyor (+47, +36, +16; N = 1, 2, 5). Hipotez: dikkatle okuma yumuşak; soru köprüyü kurarken öteki
olguların şehirlerini de katıyor ve ikinci adım (şehir -> bölge) bu karışımın üstünde çalışıyor. Sesli cevapta
model son katmanlara kadar tek şehre netleşebiliyor; içinden ikinci adım ise ara katmanlardaki köprüyü kullanıyor.

Kurulum (eğitim yok): Deney 14'ün kişileri (her tohumda 150), her biri bir kez hedef. Hedefin bağlamı "Notes:"
başlığı, kendi olgusu ve N - 1 çeldirici olgu: uydurma isim (hedefle ve birbiriyle ad ya da soyadı ortak değil),
hedefle aynı ülkede ama başka bölgede bir şehir (soru ülkeyi verdiği için çeldiriciler aynı ülkeden; Deney 17'nin
denemesinde başka ülkeden olgular ülke ipucuyla eleniyordu). Ülkede yeterince başka bölge şehri yoksa şehirler
tekrar ediyor. N = 1, 2, 3, 5; çeldiriciler iç içe (N = 3'ünkiler N = 5'inkilerin ilk ikisi), hedefin sırası her N
için rastgele. Olgular birlikte kodlanıyor; soru saklanmış KV temsillerinin üstünde (Deney 16'daki düzen).

Koşullar (N >= 2):
  birlikte              : soru bütün olguları görüyor (Deney 17'deki metin)
  yalnız hedef görünür  : aynı kodlama, ama soru her katmanda çeldirici olguların token'larına bakamıyor
                          (dikkat maskesi; konumlar aynı)
  hedef görünmez        : soru yalnız çeldiricileri görüyor (saf çeldirici etkisi)
  dolgu                 : çeldirici olgular aynı token uzunluğunda nötr cümlelerle değişmiş ("The red box is on the
                          shelf."); hedefin sırası ve uzaklığı aynı (yalnız uzunluk ve mesafe)
  katman engelleme (N = 5): çeldiriciler yalnız L'den önceki katmanlarda gizli (erken) ya da yalnız L ve sonrasında
                          gizli (geç), L = 4, 6, ..., 22; yalnız zorunlu seçim

Köprü okuması: logit merceği bu modelde ara katmanlarda kör (Deney 11), bu yüzden modelin kendi temsilleri
kullanılıyor. Her ülke için 8 aday şehir (bölge listesindeki şehirler, gerekirse birkaç ünlü şehir). 16 yoklama
ismiyle "Notes:\n{Z} lives in {C}.\n" ve soru okunuyor; son token'ın her katmandaki temsilinden, isim başına
şehirler üstünden ortalama çıkarılıp isimler üstünden ortalanınca her şehrin o katmandaki köprü yönü çıkıyor (aynı
soru, aynı konum; ismin kendisi yönlerde yok). Bir temsilin şehir puanı bu yöndeki izdüşümü. Hedef payı = hedefin
puanı - bağlamda olmayan şehirlerin ortalaması; çeldirici çekimi = çeldirici şehirlerin ortalama puanı - bağlamda
olmayan şehirlerin ortalaması. İkisi de tek olgu koşulundaki ortalama hedef payına bölünüyor (o katmanda, o soruda).
Bağlamda olmayan şehirlere hedefin ve çeldiricilerin bölgesindeki şehirler katılmıyor. Doğrusal bir karışımda hedef
payı hedefin ağırlığına, çekim çeldirici başına ağırlığa denk; N = 5'te düz karışım her birinde 0,2 demek.
Okuma penceresi W: tek olgu koşulunda (iki bölge sorusunun ortalaması) hedefin, başka bölgedeki adayların hepsinden
yüksek puan aldığı kişi oranının ilk kez %80'e ulaştığı katman L0 ve sonraki dört katman (köprünün ilk okunduğu yer;
ikinci adım buradan sonra çalışmak zorunda). Pencere tohumların ortalamasından.

Ölçülen: soru-cevapta şehir ve çeldirici şehri söyleme; içinden bölge zorunlu seçimi (Deney 14-17 gibi: ülkenin
bölgeleri arasında, şehir aday değil, ülke içi şans, iki kalıbın ortalaması) ve şehrin en iyi bölgeyi geçmesi; bölge
çekimi (seçimde olasılığın çeldiricilerin bölgelerine, öteki bölgelere göre aday başına kaç kat düştüğü); köprü
okuması (soru-cevap ve iki bölge sorusu, her katman).

Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Sağlamalar: tek olgu koşulunda bir katmanda okuma en az %80 (yoksa 1 değerlendirilemiyor); birlikte, N = 5'te
     seçim fazlası tek olgununkinin %60'ından az (düşüş yeniden üretiliyor; yoksa 2-3 anlamsız).
  1. Köprü karışık (N = 5, W, iki bölge sorusu): birlikte koşulunda çeldirici çekimi en az 0,08; yalnız hedef
     görünürken en fazla 0,03; soru-cevapta şehri doğru söylediği kişilerde de çekim, bütün kişilerdekinin en az %60'ı
     (cevap doğruyken de köprü karışık).
  2. Karışım birleştirmeyi bozuyor: (a) N = 5'te yalnız hedef görünürken seçim fazlası tek olgununkinin en az %80'i;
     (b) N = 5'te çeldiricileri yalnız W'nin sonuna kadar gizlemek (erken engelleme, L = W'den sonraki ilk çift
     katman) birlikte ile yalnız hedef arasındaki farkın en az yarısını geri getiriyor; (c) N = 3'te bölge çekimi
     birlikte koşulunda yalnız hedef görünürkenkinin en az 1,5 katı.
  3. İçeriğe özgü: N = 5'te dolguyla seçim fazlası tek olgununkinin en az %80'i.
Yorum: 1 ve 2 tutarsa köprü karışık ve birleştirme kaybının sebebi bu karışım; 3 de tutarsa kayıp benzer olgulardan,
uzunluktan değil. 2 tutup 1 tutmazsa kayıp çeldiricileri okumaktan, ama köprüde görünen bir şehir karışımından değil
(geç katmanlar ya da tek bir yanlış seçim; katman eğrileri gösteriyor). 2a tutmazsa kayıp soru anındaki okumadan değil
(kodlamada bozulma ya da mesafe; 3 ayırıyor).

Deneme koşusundan sonra (24 kişi, tek tohum), tam koşudan önce değiştirildi:
  - Dolgu havuzu: olgular 7-16 token, ilk havuz 8-13'tü; denemede 96 çeldiricinin 37'sinde uzunluk tutmadı. Havuz iki
    sıfatlı ve uzun yer öbekli cümlelerle 6-14 token'a genişletildi.
  - Ölçüt 1: çeldirici şehirler bölge listesinden geliyor, bağlamda olmayan şehirlerin bir kısmı ise ek adaylardan; iki
    grup eşdeğer değil. Denemede çeldiriciler hiç görünmezken bile çekim sıfırın altındaydı (N = 5, W: yalnız hedef
    görünür -0,075, dolgu -0,053). İlk yazılış raporlanıyor, karar kişi içi farkla: seçici çekim = birlikte - yalnız
    hedef görünür (aynı kişi, aynı şehirler). Eşik aynı (0,08); soru-cevap doğru kişilerdeki koşul da bu farkla.
    Denemede seçici çekim 0,10'du; yani bu, denemede görülen bir örüntünün üç tohumda sınanması.
  - Ölçüt 2b: W geç çıktı (katman 16-20; köprü bölge sorusunun son token'ında 16. katmandan önce okunmuyor). W'den sonraki
    ilk çift katman 22 olunca erken engelleme neredeyse "yalnız hedef görünür"ün aynısı, test boşa düşüyor. Yerine:
    çeldiricileri yalnız ikinci yarıda (katman 12-23) gizlemek, yalnız ilk yarıda (0-11) gizlemekten en az 10 puan yüksek
    seçim fazlası veriyor (zarar ikinci yarıda). Bu da denemede görülen bir örüntü (+31'e +10), üç tohumda sınanıyor.
  - Ek döküm (ölçüt değil): hedefin sırasına göre seçim fazlası; ve seçici çekimin "yalnız hedef görünür" yerine
    "çeldiriciler yalnız ikinci yarıda gizli" koşuluna göre hâli (bunun için o koşulda da okuma yapılıyor). Sebep: denemede
    çeldiricileri yalnız 8. ya da 10. katmandan sonra gizlemek her katmanda gizlemekten iyiydi (+40'a +28); erken
    katmanlarda maskelemek sorunun kendisini bozuyor olabilir.
  Öteki ölçütler (0, 2a, 2c, 3) değişmedi; denemede 2a (+28, eşik +39) ve 3 (+33, eşik +39) tutmadı, 2c tuttu (1,56).

Çalıştırma: uv run --python 3.13 code/18_kopru_karisimi.py [--deneme] [--grafik | --yeniden | --teshis]
  --yeniden: kaydedilmiş kişi kayıtlarından özet, ölçüt ve grafik; --teshis: kişi düzeyinde karışım ve kayıp
"""
import importlib
import json
import pickle
import sys
import time
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import modeling_utils
from transformers.integrations.sdpa_attention import sdpa_attention_forward

d8 = importlib.import_module("08_gercek_model")
d10 = importlib.import_module("10_uc_tohum")
d11 = importlib.import_module("11_bolge")
d15 = importlib.import_module("15_baglam_yamasi")
d16 = importlib.import_module("16_dikkat_bellegi")

DEVICE = d8.DEVICE
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
SIZES = [1, 2, 3, 5]
TRIAL_PEOPLE = 24
N_PROBE = 16
N_LAYERS = 24
BLOCK_AT = list(range(4, 24, 2))
BATCH = 64
ONE, JOINT, TARGET_ONLY, NO_TARGET, FILLER = "tek olgu", "birlikte", "yalnız hedef görünür", "hedef görünmez", "dolgu"
MAIN = [JOINT, TARGET_ONLY, NO_TARGET]
LABELS = [ONE, JOINT, TARGET_ONLY, NO_TARGET, FILLER]
EARLY, LATE = "erken engelleme", "geç engelleme"
SELECTIVE, SELECTIVE_LATE = "seçici", "seçici, ikinci yarı"  # kişi içinde birlikte - yalnız hedef (ya da - LATE12)
LATE12 = f"{LATE}|12"  # çeldiriciler yalnız katman 12-23'te gizli
MIX, MIX_LATE = "karışım", "karışım, ikinci yarı"  # birlikte koşulunun köprüsü, gizli koşulun hedef payına göre
QA, REGION_KEYS = "soru-cevap", list(d15.REGION)
PROMPTS = [QA] + REGION_KEYS
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"18_sonuclar{SUFFIX}.json", d8.OUT / f"18_kopru_karisimi{SUFFIX}.png"

# Okuma için ek adaylar (bağlama hiç girmiyorlar; yalnız bağlamda olmayan şehirlerin sayısını artırıyorlar)
EXTRA = {"Canada": {"Ottawa": "Ontario", "Edmonton": "Alberta", "Winnipeg": "Manitoba", "Halifax": "Nova Scotia"},
         "Mexico": {"Puebla": "Puebla", "Cancun": "Quintana Roo", "Merida": "Yucatán", "Acapulco": "Guerrero",
                    "Oaxaca": "Oaxaca"},
         "United States": {"Miami": "Florida", "Atlanta": "Georgia"},
         "Japan": {"Osaka": "Osaka", "Kyoto": "Kyoto", "Fukuoka": "Fukuoka", "Hiroshima": "Hiroshima"},
         "Spain": {"Valencia": "Valencian Community", "Madrid": "Community of Madrid"},
         "India": {"Hyderabad": "Telangana"},
         "China": {"Chongqing": "Chongqing", "Qingdao": "Shandong"}}
REGION_OF = {**d11.REGIONS, **{c: r for extra in EXTRA.values() for c, r in extra.items()}}
LISTED = {}  # ülke -> bölge listesindeki şehirler (çeldiriciler yalnız bunlardan)
for _c in d11.REGIONS:
    LISTED.setdefault(d11.CITY_COUNTRY[_c], []).append(_c)
CANDIDATES = {k: LISTED[k] + list(EXTRA.get(k, {})) for k in LISTED}

ADJ = ["red", "blue", "green", "old", "small", "heavy", "wooden", "empty", "broken", "yellow", "large", "white"]
NOUN = ["box", "lamp", "chair", "cup", "book", "bag", "coat", "bottle", "basket", "clock", "kettle", "blanket"]
WHERE = ["here", "upstairs", "on the shelf", "in the hall", "by the door", "under the desk", "near the window",
         "in the cupboard", "on the floor", "behind the sofa", "in the garden shed", "next to the old piano",
         "on the kitchen table", "under the bed in the guest room", "behind the door of the small office",
         "on the top shelf of the hall cupboard"]


# --- Dikkat maskesi: soru bazı katmanlarda bazı bağlam konumlarını göremiyor ----------

BLOCK = {}  # katman -> (satır x bağlam konumu) bool, True = soru o konumu göremez


def blocking_sdpa(module, query, key, value, attention_mask, **kwargs):
    hidden = BLOCK.get(module.layer_idx)
    if hidden is not None:
        B, q, n = query.shape[0], query.shape[2], key.shape[2]
        if attention_mask is None:  # maske atlanmışsa nedensel maskeyi kur (sağ alta hizalı)
            rows = torch.arange(q, device=query.device)[:, None] + (n - q)
            attention_mask = (torch.arange(n, device=query.device)[None] <= rows)[None, None].expand(B, 1, q, n)
        assert attention_mask.dtype == torch.bool and hidden.shape[0] == B
        visible = torch.ones(B, n, dtype=torch.bool, device=query.device)
        visible[:, :hidden.shape[1]] = ~hidden
        attention_mask = attention_mask & visible[:, None, None, :]
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


modeling_utils.ALL_ATTENTION_FUNCTIONS["sdpa"] = blocking_sdpa
ALL = range(N_LAYERS)


@contextmanager
def blocked(blocks, C):
    """blocks: satır başına None ya da (katmanlar, gizli konumlar)."""
    BLOCK.clear()
    rows = [(r, b) for r, b in enumerate(blocks) if b is not None]
    if rows:
        mask = torch.zeros(N_LAYERS, len(blocks), C, dtype=torch.bool)
        for r, (layers, positions) in rows:
            mask[torch.tensor(list(layers))[:, None], r, torch.tensor(list(positions))[None, :]] = True
        on = mask.to(DEVICE)
        for layer in sorted({l for _, (layers, _) in rows for l in layers}):
            BLOCK[layer] = on[layer]
    try:
        yield
    finally:
        BLOCK.clear()


# --- Saklanmış bağlamın üstünde soru ---------------------------------------------

@torch.no_grad()
def logprobs_on(model, tok, memory, prompts, answers, blocks):
    """Deney 16'daki gibi; satır başına engel."""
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
        with blocked(blocks[i:i + BATCH], C):
            h = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), position_ids=pos.to(DEVICE),
                            past_key_values=d16.batch_cache(kv, B), use_cache=True).last_hidden_state
        for row, (p, f) in enumerate(zip(pre, full)):
            assert f[:len(p)] == p, (prompts[i + row], answers[i + row])
            lp = F.log_softmax(model.lm_head(h[row, len(p) - 1:len(f) - 1]).float(), -1)
            out.append(lp[torch.arange(len(f) - len(p)), torch.tensor(f[len(p):], device=DEVICE)].sum().item())
    return np.array(out)


@torch.no_grad()
def complete_on(model, tok, memory, prompts, n, blocks):
    """Deney 16'daki açgözlü üretim; satır başına engel (üretilen token'lara da uygulanıyor)."""
    kv, start = memory
    C, outs = kv[0][0].shape[2], []
    for i in range(0, len(prompts), BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors="pt", padding=True).to(DEVICE)  # sola dolgulu
        B = enc.input_ids.shape[0]
        cache = d16.batch_cache(kv, B)
        att = torch.cat([torch.ones(B, C, dtype=torch.long, device=DEVICE), enc.attention_mask], 1)
        pos = start + (enc.attention_mask.cumsum(1) - 1).clamp(min=0)
        ids, tokens = enc.input_ids, []
        with blocked(blocks[i:i + BATCH], C):
            for _ in range(n):
                out = model.model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=cache,
                                  use_cache=True)
                ids = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
                tokens.append(ids)
                att = torch.cat([att, torch.ones(B, 1, dtype=torch.long, device=DEVICE)], 1)
                pos, cache = pos[:, -1:] + 1, out.past_key_values
        outs += tok.batch_decode(torch.cat(tokens, 1), skip_special_tokens=True)
    return outs


def capture(model):
    store = []
    hooks = [layer.register_forward_hook(lambda m, i, o: store.append(o[0] if isinstance(o, tuple) else o))
             for layer in model.model.layers]
    return store, hooks


@torch.no_grad()
def states_on(model, tok, memory, prompts, blocks):
    """Her katmanın çıktısı, istemin son token'ında: (istem x katman x boyut)."""
    kv, start = memory
    C, out = kv[0][0].shape[2], []
    store, hooks = capture(model)
    try:
        for i in range(0, len(prompts), BATCH):
            pre = [tok(p).input_ids for p in prompts[i:i + BATCH]]
            width, B = max(map(len, pre)), len(pre)
            ids = torch.full((B, width), tok.pad_token_id)
            att = torch.zeros((B, C + width), dtype=torch.long)
            att[:, :C] = 1
            for row, s in enumerate(pre):
                ids[row, :len(s)], att[row, C:C + len(s)] = torch.tensor(s), 1
            pos = (start + torch.arange(width)).expand(B, -1)
            store.clear()
            with blocked(blocks[i:i + BATCH], C):
                model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), position_ids=pos.to(DEVICE),
                            past_key_values=d16.batch_cache(kv, B), use_cache=True)
            last, rows = torch.tensor([len(s) - 1 for s in pre], device=DEVICE), torch.arange(B, device=DEVICE)
            out.append(torch.stack([h[rows, last] for h in store], 1).float().cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out).numpy()


@torch.no_grad()
def last_states(model, tok, seqs):
    """Tam diziler (token listeleri), sağa dolgulu; her katmanın çıktısı son token'da: (dizi x katman x boyut)."""
    out = []
    store, hooks = capture(model)
    try:
        for i in range(0, len(seqs), 32):
            chunk = seqs[i:i + 32]
            width = max(map(len, chunk))
            ids = torch.full((len(chunk), width), tok.pad_token_id)
            att = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, s in enumerate(chunk):
                ids[row, :len(s)], att[row, :len(s)] = torch.tensor(s), 1
            store.clear()
            model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE))
            last, rows = torch.tensor([len(s) - 1 for s in chunk], device=DEVICE), torch.arange(len(chunk), device=DEVICE)
            out.append(torch.stack([h[rows, last] for h in store], 1).float().cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out).numpy()


# --- Köprü yönleri ---------------------------------------------------------------

def directions(model, tok, probes, countries):
    """Soru -> ülke -> (katman x aday x boyut). İsim başına adaylar üstünden ortalama çıkarılıp isimler üstünden
    ortalanmış son token temsilleri. Güvenilirlik: yoklama isimlerinin iki yarısından çıkan yönlerin kosinüsü."""
    dirs, reliability = {k: {} for k in PROMPTS}, {k: [] for k in PROMPTS}
    for country in sorted(countries):
        cities = CANDIDATES[country]
        seqs = {k: [] for k in PROMPTS}
        for z in probes:
            prompts = d15.prompts_for([{"name": z, "country": country}])
            for c in cities:
                ctx = tok(d16.HEADER + d16.FACT.format(name=z, city=c)).input_ids
                for k in PROMPTS:
                    seqs[k].append(ctx + tok(prompts[k][0]).input_ids)
        for k in PROMPTS:
            H = last_states(model, tok, seqs[k]).reshape(len(probes), len(cities), N_LAYERS, -1)
            H = H - H.mean(1, keepdims=True)
            dirs[k][country] = H.mean(0).transpose(1, 0, 2).astype(np.float32)
            a, b = H[:len(probes) // 2].mean(0), H[len(probes) // 2:].mean(0)
            cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
            reliability[k].append(cos.mean(0))
    return dirs, {k: np.mean(v, 0).tolist() for k, v in reliability.items()}


def project(states, dirs):
    """(katman x boyut) temsil, (katman x aday x boyut) yönler -> (katman x aday) puanlar."""
    return np.einsum("ld,lcd->lc", states, dirs)


# --- Bağlamlar -------------------------------------------------------------------

def fact(p):
    return d16.FACT.format(name=p["name"], city=p["city"])


def filler_pool(tok):
    """Nötr cümleler, token uzunluğuna göre (olgular 7-16 token; bu havuz 6-14'ü kapsıyor)."""
    pool = {}
    for a in ADJ:
        for b in [None] + ADJ:
            if b == a:
                continue
            for n in NOUN:
                for w in WHERE:
                    s = f"The {a} {b} {n} is {w}.\n" if b else f"The {a} {n} is {w}.\n"
                    pool.setdefault(len(tok(s).input_ids), []).append(s)
    return pool


def distinct_names(pool, target, n, rng):
    """Hedefle ve birbiriyle adı ya da soyadı ortak olmayan n isim."""
    used_first, used_last, out = {target.split()[0]}, {target.split()[1]}, []
    for i in rng.permutation(len(pool)):
        first, last = pool[i].split()
        if first not in used_first and last not in used_last:
            out.append(pool[i])
            used_first.add(first)
            used_last.add(last)
            if len(out) == n:
                return out
    raise ValueError("isim havuzu yetmedi")


def build_items(tok, people, rng):
    """Kişi başına N -> olgular, hedefin sırası, çeldirici şehirler, dolgulu olgular. Yoklama isimleri ayrı."""
    taken = {p["name"] for p in people}
    free = [f"{a} {b}" for a in d8.FIRST for b in d8.LAST if f"{a} {b}" not in taken]
    order = rng.permutation(len(free))
    probes, pool = [free[i] for i in order[:N_PROBE]], [free[i] for i in order[N_PROBE:]]
    fills = filler_pool(tok)
    items, mismatch, repeats = [], 0, 0
    k = max(SIZES) - 1
    for p in people:
        options = [c for c in LISTED[p["country"]] if d11.REGIONS[c] != p["region"]]
        cities = []
        while len(cities) < k:
            cities += [options[i] for i in rng.permutation(len(options))]
        cities = cities[:k]
        repeats += len(set(cities)) < k
        names = distinct_names(pool, p["name"], k, rng)
        others = [d16.FACT.format(name=a, city=c) for a, c in zip(names, cities)]
        stand_ins = []
        for f in others:
            length = len(tok(f).input_ids)
            near = min(fills, key=lambda m: (abs(m - length), m))
            mismatch += near != length
            stand_ins.append(fills[near][int(rng.integers(len(fills[near])))])
        contexts = {}
        for n in SIZES:
            slot = int(rng.integers(n))
            contexts[n] = {"slot": slot, "cities": cities[:n - 1], "names": names[:n - 1],
                           "facts": others[:slot] + [fact(p)] + others[slot:n - 1],
                           "fillers": stand_ins[:slot] + [fact(p)] + stand_ins[slot:n - 1]}
        items.append(contexts)
    return items, probes, {"filler_mismatch": mismatch, "repeat_share": repeats / len(people)}


def spans(tok, facts):
    """Bağlamın token'ları ve her olgunun [baş, son) aralığı (önekler birleşik metnin önekleriyle aynı olmalı)."""
    ids = tok(d16.HEADER + "".join(facts)).input_ids
    bounds = []
    for i in range(len(facts) + 1):
        pre = tok(d16.HEADER + "".join(facts[:i])).input_ids
        assert ids[:len(pre)] == pre, "olgu sınırında token'lar birleşiyor"
        bounds.append(len(pre))
    return ids, list(zip(bounds, bounds[1:]))


# --- Ölçüm -----------------------------------------------------------------------

def measure_cache(model, tok, memory, p, variants, full, dirs):
    """variants: ad -> engel. Hepsinde zorunlu seçim log-olasılıkları; full'dakilerde soru-cevap ve okuma."""
    prompts = d15.prompts_for([p])
    cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
    rows, answers, blocks = [], [], []
    for b in variants.values():
        for key in REGION_KEYS:
            for a in cands + [p["city"]]:
                rows.append(prompts[key][0])
                answers.append(a)
                blocks.append(b)
    lp = logprobs_on(model, tok, memory, rows, answers, blocks).reshape(len(variants), len(REGION_KEYS), -1)
    res = {v: {"fc": {key: lp[i, j].tolist() for j, key in enumerate(REGION_KEYS)}} for i, v in enumerate(variants)}
    names = [v for v in variants if v in full]
    outs = complete_on(model, tok, memory, [prompts[QA][0]] * len(names), 6, [variants[v] for v in names])
    states = states_on(model, tok, memory, [prompts[k][0] for _ in names for k in PROMPTS],
                       [variants[v] for v in names for _ in PROMPTS])
    for i, v in enumerate(names):
        res[v]["answer"] = d8.cut(outs[i])
        res[v]["scores"] = {k: project(states[i * len(PROMPTS) + j], dirs[k][p["country"]])
                            for j, k in enumerate(PROMPTS)}
    return res


def run_target(model, tok, p, contexts, dirs, check=False):
    keys = [(n, "olgu") for n in SIZES] + [(n, "dolgu") for n in SIZES[1:]]
    enc = {(n, kind): spans(tok, contexts[n]["facts" if kind == "olgu" else "fillers"]) for n, kind in keys}
    kvs = dict(zip(keys, d16.encode(model, tok, [enc[k][0] for k in keys])))
    out = {1: measure_cache(model, tok, (kvs[(1, "olgu")], len(enc[(1, "olgu")][0])), p, {ONE: None}, {ONE}, dirs)}
    for n in SIZES[1:]:
        ids, sp = enc[(n, "olgu")]
        slot = contexts[n]["slot"]
        target = list(range(*sp[slot]))
        others = [x for j, s in enumerate(sp) if j != slot for x in range(*s)]
        variants = {JOINT: None, TARGET_ONLY: (ALL, others), NO_TARGET: (ALL, target)}
        if n == max(SIZES):
            for L in BLOCK_AT:
                variants[f"{EARLY}|{L}"] = (range(L), others)
                variants[f"{LATE}|{L}"] = (range(L, N_LAYERS), others)
        memory = (kvs[(n, "olgu")], len(ids))
        out[n] = measure_cache(model, tok, memory, p, variants, set(MAIN) | ({LATE12} if n == max(SIZES) else set()), dirs)
        filler_ids = enc[(n, "dolgu")][0]
        out[n].update(measure_cache(model, tok, (kvs[(n, "dolgu")], len(filler_ids)), p, {FILLER: None}, {FILLER}, dirs))
        if check and n == max(SIZES):
            out["denklik"] = equivalence(model, tok, p, memory, sp, slot, others)
    return out


def equivalence(model, tok, p, memory, sp, slot, others):
    """Yalnız hedef görünür: dikkat maskesiyle ve çeldiricileri önbellekten silerek aynı sonuç mu?"""
    kv, start = memory
    keep = [x for x in range(kv[0][0].shape[2]) if x not in set(others)]
    idx = torch.tensor(keep, device=DEVICE)
    cut = ([(k[:, :, idx], v[:, :, idx]) for k, v in kv], start)
    prompts = d15.prompts_for([p])
    cands = sorted(d11.COUNTRY_REGIONS[p["country"]]) + [p["city"]]
    rows = [prompts[key][0] for key in REGION_KEYS for _ in cands]
    ans = cands * len(REGION_KEYS)
    a = logprobs_on(model, tok, memory, rows, ans, [(ALL, others)] * len(rows))
    b = logprobs_on(model, tok, cut, rows, ans, [None] * len(rows))
    ga = complete_on(model, tok, memory, [prompts[QA][0]], 6, [(ALL, others)])[0]
    gb = complete_on(model, tok, cut, [prompts[QA][0]], 6, [None])[0]
    return {"max_fark": float(np.abs(a - b).max()), "aynı_cevap": d8.cut(ga) == d8.cut(gb)}


# --- Bir tohumun özeti --------------------------------------------------------------

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def item_chance(picks, people):
    """Deney 11'deki ülke içi şansın kişi başı hâli: seçilen bölgenin aynı ülkedeki öteki kişilerin bölgesine uyma oranı."""
    out = []
    for i, (o, p) in enumerate(zip(picks, people)):
        others = [q for j, q in enumerate(people) if j != i and q["country"] == p["country"]]
        out.append(float(np.mean([d11.region_correct(o, q["region"]) for q in others])) if others else None)
    return out


def summarize_seed(people, items, records):
    variants = {1: [ONE]}
    for n in SIZES[1:]:
        variants[n] = [v for v in records[0][n]]
    res = {"fc": {}, "recall": {}, "binding": {}, "attraction": {}, "readout": {}}
    for n, vs in variants.items():
        for v in vs:
            picks = {key: [] for key in REGION_KEYS}
            wins, att = [], []
            for p, it, rec in zip(people, items, records):
                cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
                regs_d = {d11.REGIONS[c] for c in it[n]["cities"]} if n > 1 else set()
                per = []
                for key in REGION_KEYS:
                    lp = np.array(rec[n][v]["fc"][key])
                    picks[key].append(cands[int(lp[:-1].argmax())])
                    wins.append(lp[-1] > lp[:-1].max())
                    pr = softmax(lp[:-1])
                    D = [i for i, c in enumerate(cands) if c in regs_d]
                    O = [i for i, c in enumerate(cands) if c != p["region"] and c not in regs_d]
                    if D and O:
                        per.append(np.log(pr[D].mean()) - np.log(pr[O].mean()))
                att.append(float(np.mean(per)) if per else None)
            acc = [np.mean([pk == p["region"] for pk, p in zip(picks[key], people)]) for key in REGION_KEYS]
            within = [d11.within_country_chance(picks[key], people) for key in REGION_KEYS]
            chance = [item_chance(picks[key], people) for key in REGION_KEYS]
            items_ex = [None if any(c[i] is None for c in chance) else float(np.mean(
                [(picks[key][i] == p["region"]) - c[i] for key, c in zip(REGION_KEYS, chance)]))
                for i, p in enumerate(people)]
            res["fc"][f"{n}|{v}"] = {"fc": float(np.mean(acc)), "within": float(np.mean(within)),
                                     "excess": float(np.mean(acc) - np.mean(within)), "wins": float(np.mean(wins)),
                                     "items": items_ex}
            if n > 1:
                res["attraction"][f"{n}|{v}"] = att
            if "answer" in records[0][n][v]:
                answers = [rec[n][v]["answer"] for rec in records]
                ok = [bool(d15.said_city(a, p["city"])) for a, p in zip(answers, people)]
                res["recall"][f"{n}|{v}"] = ok
                res["binding"][f"{n}|{v}"] = float(np.mean(
                    [not good and n > 1 and any(d15.said_city(a, c) for c in it[n]["cities"])
                     for a, good, it in zip(answers, ok, items)]))
                res.setdefault("samples", {})[f"{n}|{v}"] = answers[:4]
    # Köprü okuması: ham hedef payı ve çekim, tek olgudaki ortalama hedef payına bölünmüş
    for key in PROMPTS:
        g, top1 = [], []
        for p, rec in zip(people, records):
            cands = CANDIDATES[p["country"]]
            t = cands.index(p["city"])
            O = [j for j, c in enumerate(cands) if j != t and REGION_OF[c] != p["region"]]
            s = rec[1][ONE]["scores"][key]
            g.append(s[:, t] - s[:, O].mean(1))
            top1.append(s[:, t] > s[:, O].max(1))
        g = np.mean(g, 0)
        res["readout"][f"1|{ONE}|{key}"] = {"top1": np.mean(top1, 0).tolist(), "scale": g.tolist(),
                                           "margin": [1.0] * N_LAYERS}
        for n in SIZES[1:]:
            per = {v: {"margin": [], "pull": [], "sum": [], "top": []}
                   for v in MAIN + [FILLER] + ([LATE12] if n == max(SIZES) else [])}
            ok = []
            for p, it, rec in zip(people, items, records):
                cands = CANDIDATES[p["country"]]
                t = cands.index(p["city"])
                D = sorted({cands.index(c) for c in it[n]["cities"]})
                regs = {REGION_OF[cands[j]] for j in D} | {p["region"]}
                O = [j for j, c in enumerate(cands) if j != t and j not in D and REGION_OF[c] not in regs]
                if not O:
                    continue
                for v in per:
                    s = rec[n][v]["scores"][key]
                    per[v]["margin"].append((s[:, t] - s[:, O].mean(1)) / g)
                    per[v]["pull"].append((s[:, D].mean(1) - s[:, O].mean(1)) / g)
                    per[v]["sum"].append((s[:, D] - s[:, O].mean(1, keepdims=True)).sum(1) / g)
                    per[v]["top"].append(s[:, t] > np.maximum(s[:, D].max(1), s[:, O].max(1)))
                ok.append(bool(d15.said_city(rec[n][JOINT]["answer"], p["city"])))
            for v, d in per.items():
                res["readout"][f"{n}|{v}|{key}"] = {"margin": np.mean(d["margin"], 0).tolist(),
                                                   "pull": np.mean(d["pull"], 0).tolist(),
                                                   "target_top": np.mean(d["top"], 0).tolist(), "n": len(d["margin"])}
            # Seçici çekim: kişi içinde birlikte - yalnız hedef görünür (aynı çeldirici ve karşılaştırma şehirleri)
            ok = np.array(ok, dtype=bool)
            sel = np.array(per[JOINT]["pull"]) - np.array(per[TARGET_ONLY]["pull"])
            loss = np.array(per[TARGET_ONLY]["margin"]) - np.array(per[JOINT]["margin"])
            res["readout"][f"{n}|{SELECTIVE}|{key}"] = {
                "pull": sel.mean(0).tolist(), "margin": loss.mean(0).tolist(),
                "pull_qa_ok": sel[ok].mean(0).tolist() if ok.any() else None,
                "pull_qa_wrong": sel[~ok].mean(0).tolist() if (~ok).any() else None, "n_qa_wrong": int((~ok).sum())}
            if LATE12 in per:  # erken katmanları maskelemeden: birlikte - çeldiriciler yalnız ikinci yarıda gizli
                sel = np.array(per[JOINT]["pull"]) - np.array(per[LATE12]["pull"])
                loss = np.array(per[LATE12]["margin"]) - np.array(per[JOINT]["margin"])
                res["readout"][f"{n}|{SELECTIVE_LATE}|{key}"] = {"pull": sel.mean(0).tolist(), "margin": loss.mean(0).tolist()}
            # Karışım payları: birlikte koşulunda hedefin payı ve çeldiricilerin toplam payı, çeldiricilerin okunmadığı
            # koşuldaki hedef payının oranı olarak. Toplam 1'e yakınsa hedefin kaybettiği pay çeldiricilere gidiyor.
            for ref, name in ((TARGET_ONLY, MIX), (LATE12, MIX_LATE)):
                if ref in per:
                    mt = np.mean(per[ref]["margin"], 0)
                    res["readout"][f"{n}|{name}|{key}"] = {
                        "target": (np.mean(per[JOINT]["margin"], 0) / mt).tolist(),
                        "distractors": ((np.mean(per[JOINT]["sum"], 0) - np.mean(per[ref]["sum"], 0)) / mt).tolist()}
    return res


# --- Tohumlar üstünde -------------------------------------------------------------

def window(rs):
    top1 = np.mean([np.mean([r["readout"][f"1|{ONE}|{k}"]["top1"] for k in REGION_KEYS], 0) for r in rs], 0)
    valid = np.where(top1 >= 0.8)[0]
    if not len(valid):
        return None, top1
    return list(range(int(valid[0]), min(int(valid[0]) + 5, N_LAYERS))), top1


def readout_value(rs, n, v, field, layers, keys=REGION_KEYS):
    vals = [np.mean([np.array(r["readout"][f"{n}|{v}|{k}"][field])[layers] for k in keys]) for r in rs
            if all(r["readout"][f"{n}|{v}|{k}"][field] is not None for k in keys)]
    return float(np.mean(vals)) if vals else float("nan")


def excess(rs, n, v):
    return float(np.mean([r["fc"][f"{n}|{v}"]["excess"] for r in rs]))


def attraction_ratio(rs, n):
    diffs = []
    for r in rs:
        a, b = r["attraction"][f"{n}|{JOINT}"], r["attraction"][f"{n}|{TARGET_ONLY}"]
        diffs += [x - y for x, y in zip(a, b) if x is not None and y is not None]
    return float(np.exp(np.mean(diffs))) if diffs else float("nan"), len(diffs)


def block(rs, kind, L):
    return float(np.mean([r["fc"][f"5|{kind}|{L}"]["excess"] for r in rs]))


def criteria(results):
    """İlk yazılış ve denemeden sonra düzeltilen biçim yan yana (bkz. belge); karar düzeltilmiş biçimle."""
    rs = list(results.values())
    W, top1 = window(rs)
    one, joint5 = excess(rs, 1, ONE), excess(rs, 5, JOINT)
    lines = []
    ok0 = W is not None
    lines.append((ok0 and joint5 < 0.6 * one,
                  f"0. okuma geçerli: {'evet, W = katman ' + str(W[0]) + '-' + str(W[-1]) if ok0 else 'hayır'} "
                  f"(tek olguda en iyi katman %{100 * top1.max():.0f}); düşüş: birlikte N = 5 seçim fazlası "
                  f"{100 * joint5:+.0f}, tek olgu {100 * one:+.0f} (eşik {60 * one:+.0f})"))
    if ok0:
        pj, pt = readout_value(rs, 5, JOINT, "pull", W), readout_value(rs, 5, TARGET_ONLY, "pull", W)
        lines.append((pj >= 0.08 and pt <= 0.03, f"1, ilk yazılış: çekim birlikte {pj:.3f} (eşik 0,08), yalnız hedef "
                                                 f"{pt:.3f} (eşik 0,03); karşılaştırma şehirleri eşdeğer değil"))
        sel, sok = readout_value(rs, 5, SELECTIVE, "pull", W), readout_value(rs, 5, SELECTIVE, "pull_qa_ok", W)
        lines.append((sel >= 0.08 and sok >= 0.6 * sel,
                      f"1, denemeden sonra: seçici çekim (birlikte - yalnız hedef) {sel:.3f} (eşik 0,08); soru-cevap "
                      f"doğruyken {sok:.3f} (eşik {0.6 * sel:.3f})"))
    to5 = excess(rs, 5, TARGET_ONLY)
    lines.append((to5 >= 0.8 * one, f"2a. yalnız hedef görünür, N = 5: {100 * to5:+.0f} (eşik {80 * one:+.0f})"))
    later = [L for L in BLOCK_AT if ok0 and L >= W[-1] + 1]
    if later:
        eb = block(rs, EARLY, later[0])
        lines.append((eb - joint5 >= 0.5 * (to5 - joint5),
                      f"2b, ilk yazılış: çeldiriciler katman 0-{later[0] - 1}'de gizli {100 * eb:+.0f} (eşik "
                      f"{100 * (joint5 + 0.5 * (to5 - joint5)):+.0f})"))
    late, early = block(rs, LATE, 12), block(rs, EARLY, 12)
    lines.append((late - early >= 0.10, f"2b, denemeden sonra: çeldiriciler yalnız ikinci yarıda (12-23) gizli "
                                        f"{100 * late:+.0f}, yalnız ilk yarıda (0-11) gizli {100 * early:+.0f} (fark eşiği 10)"))
    ratio, count = attraction_ratio(rs, 3)
    lines.append((ratio >= 1.5, f"2c. N = 3 bölge çekimi oranı {ratio:.2f} (eşik 1,5; {count} kişi-tohum)"))
    fl = excess(rs, 5, FILLER)
    lines.append((fl >= 0.8 * one, f"3. içeriğe özgü: dolgu, N = 5: {100 * fl:+.0f} (eşik {80 * one:+.0f})"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines], W


def summarize(results):
    rs = list(results.values())
    print(f"\n  {'':28s}{'soru-cevap':>12s}{'çeldirici şehri':>17s}{'seçim fazlası':>15s}{'şehir kazanıyor':>17s}")
    for n in SIZES:
        for v in ([ONE] if n == 1 else MAIN + [FILLER]):
            k = f"{n}|{v}"
            rec = np.mean([np.mean(r["recall"][k]) for r in rs])
            bind = np.mean([r["binding"][k] for r in rs])
            ex = [r["fc"][k]["excess"] for r in rs]
            wins = np.mean([r["fc"][k]["wins"] for r in rs])
            print(f"  {f'N = {n}, {v}':28s}{100 * rec:11.0f}%{100 * bind:16.0f}%"
                  f"{100 * np.mean(ex):+10.0f} ({' '.join(f'{100 * x:+.0f}' for x in ex)}){100 * wins:9.0f}%")
    print("\n  Katman engelleme, N = 5, seçim fazlası (erken: çeldiriciler L'den önce gizli; geç: L'den sonra gizli):")
    for kind in (EARLY, LATE):
        print(f"    {kind:16s}" + "  ".join(f"L{L}: {100 * np.mean([r['fc'][f'5|{kind}|{L}']['excess'] for r in rs]):+.0f}"
                                         for L in BLOCK_AT))
    print("\n  Bölge çekimi (çeldirici bölgelerine / öteki bölgelere, aday başına; birlikte / yalnız hedef):")
    for n in SIZES[1:]:
        ratio, count = attraction_ratio(rs, n)
        print(f"    N = {n}: {ratio:.2f} kat ({count} kişi-tohum)")
    W, top1 = window(rs)
    print("\n  Köprü okuması, tek olgu: hedefin başka bölgelerdeki adayları geçme oranı (iki bölge sorusu / soru-cevap):")
    qa1 = np.mean([r["readout"][f"1|{ONE}|{QA}"]["top1"] for r in rs], 0)
    print("    " + "  ".join(f"L{L}: %{100 * top1[L]:.0f}/%{100 * qa1[L]:.0f}" for L in range(N_LAYERS)))
    if W is None:
        return
    print(f"\n  Pencere W = katman {W[0]}-{W[-1]}. Hedef payı ve çeldirici çekimi (W ortalaması; iki bölge sorusu | soru-cevap):")
    for n in SIZES[1:]:
        for v in MAIN + [FILLER]:
            print(f"    N = {n}, {v:22s} hedef {readout_value(rs, n, v, 'margin', W):5.2f} | "
                  f"{readout_value(rs, n, v, 'margin', W, [QA]):5.2f}   çekim {readout_value(rs, n, v, 'pull', W):6.3f} | "
                  f"{readout_value(rs, n, v, 'pull', W, [QA]):6.3f}   hedef önde %{100 * readout_value(rs, n, v, 'target_top', W):.0f}")
    print("\n  Seçici çekim (kişi içinde birlikte - yalnız hedef; çeldirici başına) ve hedef kaybı (yalnız hedef - birlikte),"
          " W ortalaması; iki bölge sorusu | soru-cevap:")
    for n in SIZES[1:]:
        wrong = sum(r["readout"][f"{n}|{SELECTIVE}|{REGION_KEYS[0]}"]["n_qa_wrong"] for r in rs)
        print(f"    N = {n}: çekim {readout_value(rs, n, SELECTIVE, 'pull', W):6.3f} | "
              f"{readout_value(rs, n, SELECTIVE, 'pull', W, [QA]):6.3f}   hedef kaybı {readout_value(rs, n, SELECTIVE, 'margin', W):5.2f} | "
              f"{readout_value(rs, n, SELECTIVE, 'margin', W, [QA]):5.2f}   soru-cevap doğru / yanlış kişilerde çekim "
              f"{readout_value(rs, n, SELECTIVE, 'pull_qa_ok', W):6.3f} / {readout_value(rs, n, SELECTIVE, 'pull_qa_wrong', W):6.3f}"
              f" ({wrong} yanlış kişi-tohum)")
    print(f"    N = 5, ikinci yarı maskesine göre (birlikte - {LATE12}): çekim "
          f"{readout_value(rs, 5, SELECTIVE_LATE, 'pull', W):6.3f} | {readout_value(rs, 5, SELECTIVE_LATE, 'pull', W, [QA]):6.3f}"
          f"   hedef kaybı {readout_value(rs, 5, SELECTIVE_LATE, 'margin', W):5.2f} | "
          f"{readout_value(rs, 5, SELECTIVE_LATE, 'margin', W, [QA]):5.2f}")
    print("\n  Karışım payları, W ortalaması (birlikte koşulunun köprüsü; çeldiricilerin okunmadığı koşuldaki hedef payına göre):")
    for n in SIZES[1:]:
        for name in (MIX, MIX_LATE):
            if f"{n}|{name}|{QA}" not in rs[0]["readout"]:
                continue
            cells = []
            for keys, tag in ((REGION_KEYS, "bölge"), ([QA], "soru-cevap")):
                t, d = readout_value(rs, n, name, "target", W, keys), readout_value(rs, n, name, "distractors", W, keys)
                cells.append(f"{tag}: hedef {t:.2f} + çeldiriciler {d:.2f} = {t + d:.2f}")
            print(f"    N = {n}, {name:22s}" + "   ".join(cells))
    print("\n  Katman katman, N = 5: hedef payı birlikte / yalnız hedef; seçici çekim bölge soruları / soru-cevap")
    for L in range(N_LAYERS):
        print(f"    L{L:2d}: {readout_value(rs, 5, JOINT, 'margin', [L]):6.2f} / {readout_value(rs, 5, TARGET_ONLY, 'margin', [L]):6.2f}"
              f"   {readout_value(rs, 5, SELECTIVE, 'pull', [L]):6.3f} / {readout_value(rs, 5, SELECTIVE, 'pull', [L], [QA]):6.3f}"
              f"   (tek olguda okuma %{100 * top1[L]:.0f})")
    print("\n  Hedefin sırasına göre seçim fazlası, N = 5 (sıra 1 = ilk olgu, 5 = soruya en yakın):")
    for v in (JOINT, TARGET_ONLY, FILLER):
        cells = []
        for slot in range(5):
            vals = [x for r in rs for x, s in zip(r["fc"][f"5|{v}"]["items"], r["slots"]["5"]) if s == slot and x is not None]
            cells.append(f"{slot + 1}: {100 * np.mean(vals):+.0f} ({len(vals)})")
        print(f"    {v:22s}" + "   ".join(cells))


# --- Grafik --------------------------------------------------------------------------

COLORS = {ONE: "#222222", JOINT: "#2a78d6", TARGET_ONLY: "#1baf7a", NO_TARGET: "#8c8c8c", FILLER: "#eb6834",
          EARLY: "#6250d6", LATE: "#e34948"}
NAMES = {ONE: "tek olgu", JOINT: "birlikte: soru bütün olguları görüyor",
         TARGET_ONLY: "yalnız hedef görünür (çeldiriciler her katmanda maskeli)",
         NO_TARGET: "hedef görünmez (yalnız çeldiriciler)", FILLER: "dolgu: çeldiriciler yerine aynı uzunlukta nötr cümleler"}


def plot(saved, path):
    rs = list(saved["results"].values())
    W = saved.get("window")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12.5))
    top1 = np.mean([np.mean([r["readout"][f"1|{ONE}|{k}"]["top1"] for k in REGION_KEYS], 0) for r in rs], 0)
    start = int(np.argmax(top1 >= 0.5)) if (top1 >= 0.5).any() else 0
    shown = np.arange(start, N_LAYERS)

    def below(ax):
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)

    ax = axes[0, 0]
    if W:
        ax.axvspan(W[0] - 0.5, W[-1] + 0.5, color="#ececec", zorder=0, label=f"okuma penceresi W (katman {W[0]}-{W[-1]})")
    ax.axhline(1, color=COLORS[TARGET_ONLY], lw=1.2, ls=":", label="hedefin payı, çeldiriciler okunmazken (= 1)")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    t = np.array([readout_value(rs, 5, MIX, "target", [L]) for L in shown])
    d = np.array([readout_value(rs, 5, MIX, "distractors", [L]) for L in shown])
    ax.plot(shown, t, "-", color=COLORS[JOINT], lw=2, label="hedefin payı, birlikte")
    ax.plot(shown, d, "--", color=COLORS[FILLER], lw=2, label="çeldiricilerin toplam payı, birlikte")
    ax.plot(shown, t + d, "-", color="#9a9a9a", lw=1.2, label="toplam")
    ax.set_xticks(shown)
    ax.set_xlabel("katman (bölge sorusunun son token'ı)")
    ax.set_title("A. Köprüdeki şehirler, N = 5", fontsize=11, loc="left")
    below(ax)

    ax = axes[0, 1]
    xs = np.arange(len(SIZES) - 1)
    tw = [readout_value(rs, n, MIX, "target", W) for n in SIZES[1:]]
    dw = [readout_value(rs, n, MIX, "distractors", W) for n in SIZES[1:]]
    ax.bar(xs, tw, 0.55, color=COLORS[JOINT], label="hedefin payı")
    ax.bar(xs, dw, 0.55, bottom=tw, color=COLORS[FILLER], label="çeldiricilerin toplam payı", edgecolor="white", lw=2)
    for x, a, b in zip(xs, tw, dw):
        ax.text(x, a / 2, f"{a:.2f}", ha="center", va="center", color="white", fontsize=10)
        ax.text(x, a + b / 2, f"{b:.2f}", ha="center", va="center", color="#222222", fontsize=10)
    ax.axhline(1, color=COLORS[TARGET_ONLY], lw=1.2, ls=":", label="çeldiriciler okunmazken hedefin payı (= 1)")
    ax.set_xticks(xs, [f"N = {n}" for n in SIZES[1:]])
    ax.set_title("B. Köprünün bileşimi, W ortalaması (birlikte koşulu)", fontsize=11, loc="left")
    below(ax)

    ax = axes[1, 0]
    one = np.mean([r["fc"][f"1|{ONE}"]["excess"] for r in rs]) * 100
    for v in [FILLER, TARGET_ONLY, JOINT, NO_TARGET]:
        ys = [one] + [100 * np.mean([r["fc"][f"{n}|{v}"]["excess"] for r in rs]) for n in SIZES[1:]]
        ax.plot(SIZES, ys, "o-", color=COLORS[v], lw=2, ms=6, label=NAMES[v])
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(SIZES)
    ax.set_xlabel("bağlamdaki olgu sayısı N")
    ax.set_title("C. İçinden bölge: ülke içi şansın üstü (puan)", fontsize=11, loc="left")
    below(ax)

    ax = axes[1, 1]
    if W:
        ax.axvspan(W[0] - 0.5, W[-1] + 0.5, color="#ececec", zorder=0)
    refs = [(ONE, "tek olgu", 1), (FILLER, "dolgu", 5), (TARGET_ONLY, "yalnız hedef görünür (her katmanda gizli)", 5),
            (JOINT, "birlikte (hiç gizlenmiyor)", 5)]
    for v, label, n in refs:
        ax.axhline(100 * np.mean([r["fc"][f"{n}|{v}"]["excess"] for r in rs]), color=COLORS[v], lw=1.2, ls=":",
                   label=label)
    for kind, label in ((LATE, "çeldiriciler yalnız L ve sonrasında gizli"),
                        (EARLY, "çeldiriciler yalnız L'den önce gizli")):
        ys = [100 * np.mean([r["fc"][f"5|{kind}|{L}"]["excess"] for r in rs]) for L in BLOCK_AT]
        ax.plot(BLOCK_AT, ys, "o-", color=COLORS[kind], lw=2, ms=5, label=label)
    ax.set_xticks(BLOCK_AT)
    ax.set_xlabel("L (katman sınırı)")
    ax.set_title("D. Çeldiriciler hangi katmanlarda zarar veriyor? (N = 5, seçim fazlası)", fontsize=11, loc="left")
    below(ax)
    fig.suptitle("Deney 18: köprünün karışımı (Qwen2.5-0.5B, "
                 f"{'üç tohum' if len(rs) == 3 else str(len(rs)) + ' tohum'}, tohum başına {len(rs[0]['slots']['1'])} kişi)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Teşhis: kişi düzeyinde karışım ve birleştirme kaybı ------------------------------

def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(x, y, rng, n_perm=5000):
    rx, ry = rank(np.asarray(x)), rank(np.asarray(y))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    return rho, float((np.abs(perm) >= abs(rho)).mean())


def diagnose():
    """Kişi başına: W'de köprüye giren çeldirici payı (birlikte - karşılaştırma koşulu) ile hedef bölgenin olasılığındaki
    değişim (log, ülkenin bölgeleri arasında, iki kalıbın ortalaması). Karşılaştırma: yalnız hedef görünür ve ikinci yarı
    maskesi. Karışım kaybı açıklıyorsa çeldirici payı büyüdükçe hedef bölgenin olasılığı daha çok düşmeli."""
    saved = json.loads(RESULTS.read_text())
    W = saved["window"]
    rng = np.random.default_rng(18)
    rows = {n: [] for n in SIZES[1:]}
    for seed in SEEDS:
        with open(d8.OUT / f"18_kayitlar{SUFFIX}_t{seed}.pkl", "rb") as fh:
            data = pickle.load(fh)
        people, items, records = data["people"], data["items"], data["records"]
        g = {}
        for key in REGION_KEYS:
            vals = []
            for p, rec in zip(people, records):
                cands = CANDIDATES[p["country"]]
                t = cands.index(p["city"])
                O = [j for j, c in enumerate(cands) if j != t and REGION_OF[c] != p["region"]]
                s = rec[1][ONE]["scores"][key]
                vals.append(s[:, t] - s[:, O].mean(1))
            g[key] = np.mean(vals, 0)
        for n in SIZES[1:]:
            for p, it, rec in zip(people, items, records):
                cands = CANDIDATES[p["country"]]
                t = cands.index(p["city"])
                D = sorted({cands.index(c) for c in it[n]["cities"]})
                regs = {REGION_OF[cands[j]] for j in D} | {p["region"]}
                O = [j for j, c in enumerate(cands) if j != t and j not in D and REGION_OF[c] not in regs]
                if not O:
                    continue

                def bridge(v):
                    share, target = [], []
                    for key in REGION_KEYS:
                        s = rec[n][v]["scores"][key][W]
                        base = s[:, O].mean(1, keepdims=True)
                        share.append(((s[:, D] - base).sum(1) / g[key][W]).mean())
                        target.append(((s[:, t] - base[:, 0]) / g[key][W]).mean())
                    return np.mean(share), np.mean(target)

                def region_logp(v):
                    regions = sorted(d11.COUNTRY_REGIONS[p["country"]])
                    out = []
                    for key in REGION_KEYS:
                        lp = np.array(rec[n][v]["fc"][key][:-1])
                        out.append(lp[regions.index(p["region"])] - np.log(np.exp(lp - lp.max()).sum()) - lp.max())
                    return float(np.mean(out))

                row = {"seed": seed, "slot": it[n]["slot"], "joint": bridge(JOINT), "to": bridge(TARGET_ONLY),
                       "lp_joint": region_logp(JOINT), "lp_to": region_logp(TARGET_ONLY), "lp_one": region_logp_one(rec, p)}
                if n == max(SIZES):
                    row["late"], row["lp_late"] = bridge(LATE12), region_logp(LATE12)
                rows[n].append(row)
    print(f"Teşhis: W = katman {W[0]}-{W[-1]}, iki bölge sorusu; Spearman sıra korelasyonu, permütasyon p (5000)")
    out = {}
    for n, rs_ in rows.items():
        refs = [("to", "lp_to", TARGET_ONLY)] + ([("late", "lp_late", LATE12)] if n == max(SIZES) else [])
        for ref, lp_ref, label in refs:
            share = [r["joint"][0] - r[ref][0] for r in rs_]
            target = [r["joint"][1] - r[ref][1] for r in rs_]
            loss = [r["lp_joint"] - r[lp_ref] for r in rs_]
            rho_s, p_s = spearman(share, loss, rng)
            rho_t, p_t = spearman(target, loss, rng)
            q = np.quantile(share, [1 / 3, 2 / 3])
            thirds = [float(np.mean([l for s_, l in zip(share, loss) if lo <= s_ <= hi]))
                      for lo, hi in ((-np.inf, q[0]), (q[0], q[1]), (q[1], np.inf))]
            out[f"{n}|{label}"] = {"n": len(rs_), "rho_share": rho_s, "p_share": p_s, "rho_target": rho_t,
                                   "p_target": p_t, "loss_by_share_third": thirds,
                                   "mean_share": float(np.mean(share)), "mean_loss": float(np.mean(loss))}
            print(f"  N = {n}, karşılaştırma: {label:22s} ({len(rs_)} kişi-tohum) çeldirici payı ort. {np.mean(share):.2f}, "
                  f"hedef bölge log-olasılık değişimi ort. {np.mean(loss):+.2f}")
            print(f"      çeldirici payı ~ değişim: rho {rho_s:+.2f} (p {p_s:.4f}); hedef payı değişimi ~ değişim: rho {rho_t:+.2f} "
                  f"(p {p_t:.4f}); çeldirici payının üçte birlerinde (az / orta / çok) değişim "
                  + " / ".join(f"{x:+.2f}" for x in thirds))
    (d8.OUT / f"18_teshis{SUFFIX}.json").write_text(json.dumps({"window": W, "results": out}, ensure_ascii=False, indent=1))


def region_logp_one(rec, p):
    regions = sorted(d11.COUNTRY_REGIONS[p["country"]])
    out = []
    for key in REGION_KEYS:
        lp = np.array(rec[1][ONE]["fc"][key][:-1])
        out.append(lp[regions.index(p["region"])] - lp.max() - np.log(np.exp(lp - lp.max()).sum()))
    return float(np.mean(out))


# --- Ana akış -------------------------------------------------------------------

def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        return
    if "--teshis" in sys.argv:
        diagnose()
        return
    if "--yeniden" in sys.argv:  # kaydedilmiş kişi kayıtlarından özeti, ölçütleri ve grafiği yeniden üret
        old = json.loads(RESULTS.read_text())
        results = {}
        for seed in SEEDS:
            with open(d8.OUT / f"18_kayitlar{SUFFIX}_t{seed}.pkl", "rb") as fh:
                saved = pickle.load(fh)
            res = summarize_seed(saved["people"], saved["items"], saved["records"])
            for k in ("info", "reliability", "equivalence"):
                res[k] = old["results"][str(seed)][k]
            res["slots"] = {str(n): [it[n]["slot"] for it in saved["items"]] for n in SIZES}
            results[seed] = res
        print("Özet: tohumların ortalaması (parantezde tohumlar), kaydedilmiş kayıtlardan")
        summarize(results)
        print("\nKoşudan önce yazılan ölçütler:")
        crit, W = criteria(results)
        RESULTS.write_text(json.dumps({"seeds": SEEDS, "window": W, "criteria": crit,
                                       "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))
        plot(json.loads(RESULTS.read_text()), FIGURE)
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:5.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
    for prm in model.parameters():
        prm.requires_grad_(False)
    results = {}
    for seed in SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        rng = np.random.default_rng(1800 + seed)
        items, probes, info = build_items(tok, people, rng)
        dirs, reliability = directions(model, tok, probes, {p['country'] for p in people})
        stamp(f"Tohum {seed}: {len(people)} kişi; dolgu uzunluğu tutmayan {info['filler_mismatch']}, "
              f"N = 5'te şehri tekrar eden %{100 * info['repeat_share']:.0f}; yön güvenilirliği (iki yarı kosinüsü, "
              f"L4/L8/L12/L16/L20): " + "; ".join(f"{k} " + " ".join(f"{reliability[k][L]:.2f}" for L in (4, 8, 12, 16, 20))
                                                  for k in PROMPTS))
        stamp(f"Örnek bağlam (N = 5): {items[0][5]['facts']}  dolgu: {items[0][5]['fillers']}")
        records, checks = [], []
        for i, (p, it) in enumerate(zip(people, items)):
            rec = run_target(model, tok, p, it, dirs, check=i < 3)
            if "denklik" in rec:
                checks.append(rec.pop("denklik"))
            records.append(rec)
            if i % 25 == 0 or i == len(people) - 1:
                stamp(f"Tohum {seed}: {i + 1}/{len(people)} kişi")
                d10.free_memory()
        stamp(f"Tohum {seed}: maske ile silme denkliği {checks}")
        with open(d8.OUT / f"18_kayitlar{SUFFIX}_t{seed}.pkl", "wb") as fh:  # özet çökerse yeniden koşmamak için
            pickle.dump({"people": people, "items": items, "records": records}, fh)
        res = summarize_seed(people, items, records)
        res["info"], res["reliability"], res["equivalence"] = info, reliability, checks
        res["slots"] = {str(n): [it[n]["slot"] for it in items] for n in SIZES}
        for n in SIZES:
            for v in ([ONE] if n == 1 else MAIN + [FILLER]):
                k = f"{n}|{v}"
                stamp(f"Tohum {seed} | N = {n} | {v:22s} soru-cevap %{100 * np.mean(res['recall'][k]):3.0f}  çeldirici "
                      f"şehri %{100 * res['binding'][k]:3.0f}  seçim fazlası {100 * res['fc'][k]['excess']:+4.0f}  "
                      f"şehir kazanıyor %{100 * res['fc'][k]['wins']:3.0f}  örnek {res['samples'][k][:3]}")
        results[seed] = res
        np.savez_compressed(d8.OUT / f"18_ham{SUFFIX}_t{seed}.npz",
                            **{f"{i}|{n}|{v}|{k}": rec[n][v]["scores"][k] for i, rec in enumerate(records)
                               for n in SIZES for v in rec[n] if "scores" in rec[n][v] for k in PROMPTS})
        d10.free_memory()
    print("\nÖzet: tohumların ortalaması (parantezde tohumlar)")
    summarize(results)
    print("\nKoşudan önce yazılan ölçütler:")
    crit, W = criteria(results)
    out = {"seeds": SEEDS, "window": W, "criteria": crit,
           "results": {str(s): {k: v for k, v in r.items()} for s, r in results.items()}}
    RESULTS.write_text(json.dumps(out, ensure_ascii=False))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
