# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 19: Keskin okuma. Bağlamdaki benzer olgular köprüye karışıyor (Deney 18); okumayı kâhinsiz biçimde
seçici yapmak birleştirmeyi geri getiriyor mu?

Deney 18: bölge sorusu şehri son token'a 16. katmanda getiriyor; 5 olguda köprünün yaklaşık dörtte biri çeldirici
şehirlerden geliyor (dışbükey karışım). Çeldiricileri yalnız ikinci yarıda (12-23. katmanlar) gizlemek birleştirmeyi
+16'dan +40'a çıkarıyor (tek olgu +47, dolgu +43). Ama bu bir kâhindi: hangi olgunun ilgili olduğunu biz söyledik.
Eksik parça adayı "seçici erişim" ise modelin kendi okumasını seçici yapmak, kâhin olmadan da işe yaramalı.

Kurulum: Deney 18'in bağlamları birebir (aynı kişiler, çeldiriciler, sıra; N = 1, 2, 3, 5), birlikte kodlanmış, soru
saklanmış KV temsillerinin üstünde. Müdahaleler yalnızca soru token'larında ve 12-23. katmanlarda:
  birlikte            : müdahale yok (Deney 18'i yeniden üretmeli)
  keskin β            : soru token'larının olgu token'larına verdiği dikkat, olgulara giden toplam pay korunarak
                        olgular arasında keskinleştiriliyor: p_k ∝ p_k^β (β = 2, 4); β = ∞'da her baş, her sorgu için
                        yalnızca en çok baktığı olgu token'ını tutuyor. Başlık ("Notes:") ve sorunun kendi token'ları
                        olduğu gibi. Hangi olgunun ilgili olduğunu müdahale bilmiyor.
  seçim: şehir sorusu : model aynı bağlamda "Q: Where does X live? A:" sorusunu okuyor; son token'ın 12-15.
                        katmanlardaki dikkati (başlar ve katmanlar üstünden toplam) en çok hangi olguya gidiyorsa o
                        seçiliyor; bölge sorusunda öteki olgular 12-23. katmanlarda gizleniyor. (Ayrı bir "kim" sorgusu,
                        sonra temiz bir çalışma bağlamında akıl yürütme.)
  seçim: bölge sorusu : aynı, ama seçim bölge sorusunun kendi dikkatinden (her kalıp kendi seçimiyle)
  kâhin               : çeldiriciler 12-23. katmanlarda gizli (Deney 18'deki geç engelleme, L = 12)
Ölçülen: içinden bölge zorunlu seçimi (ülke içi şansın üstü, iki kalıp), soru-cevapta şehir (aynı müdahaleyle),
seçimin doğruluğu (seçilen olgu hedef mi), köprü okuması (Deney 18'in şehir yönleri ve W = 16-20 penceresi).

Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Sağlama: birlikte ve kâhin koşulları N = 5'te Deney 18'in değerlerini 2 puan içinde yeniden üretiyor.
  1. Keskinleştirme işe yarıyor: birincil β (aşağıda) ile N = 5'te seçim fazlası birlikte ile kâhinin ortasına en azından
     ulaşıyor; tek olguda (N = 1) seçim fazlası müdahalesizden en fazla 5 puan düşük; N = 5'te soru-cevap en az %90.
     Birincil β deneme koşusunda seçiliyor: N = 1'i en fazla 5 puan bozanlar arasında N = 5'te en yüksek seçimi veren;
     hiçbiri değilse β = 2. Bütün β değerleri raporlanıyor.
  2. Kendi kendine seçim işe yarıyor: şehir sorusuyla seçimin doğruluğu N = 5'te en az %90 ve seçim fazlası kâhinin en
     fazla 5 puan altında.
  3. Bölge sorusunun kendi okuması daha az seçici: N = 5'te bölge sorusuyla seçimin doğruluğu (iki kalıbın ortalaması)
     şehir sorusuyla seçiminkinden düşük.
  4. Mekanizma: birincil β ile N = 5'te köprüdeki çeldirici payı (W, kâhine göre) birlikte koşulundakinin en fazla yarısı.
Yorum: 1 tutarsa daha keskin dikkat tek başına karışımı ve birleştirme kaybını gideriyor. 2 tutarsa ayrı bir "kim" sorgusu
ilgili olguyu seçebiliyor ve temiz bağlamda ikinci adım çalışıyor (önce getir, sonra akıl yürüt). 1 tutmayıp 2 tutarsa
yumuşak keskinleştirme yetmiyor, olgu düzeyinde sert seçim gerekiyor. 3, Deney 18'deki "bölge sorusu ülke adıyla aynı
ülkeli bütün şehirleri çekiyor" açıklamasıyla uyumlu.

Deneme koşusundan sonra (24 kişi, tek tohum), tam koşudan önce:
  - Birincil β kurala göre 2 seçildi: üç β da tek olguyu bozmadı (+49'a +51/+51/+55); N = 5'te +27/+25/+24.
  - Şehir sorusunun 12-15. katmanlardaki toplam dikkati N = 5'te hedef olguyu yalnız %75 seçti (sesli cevap %96 doğru).
    Ölçüt 2 olduğu gibi duruyor. Ek koşul: "seçim: sesli cevap": modelin birlikte okumada sesli söylediği şehrin geçtiği
    olgu seçiliyor (eşleşme yoksa şehir sorusunun dikkati), sonra bölge sorusu öteki olgular 12-23. katmanlarda gizliyken
    okunuyor. Açık bir erişim adımı, ardından içinden akıl yürütme. Ölçüt 2' (denemeden sonra yazıldı, ayrıca
    işaretleniyor): bu seçimin doğruluğu N = 5'te en az %90 ve seçim fazlası kâhinin en fazla 5 puan altında.

Çalıştırma: uv run --python 3.13 code/19_keskin_okuma.py [--deneme] [--grafik | --teshis]
  --teshis: tohum 0'da her başın en çok baktığı olgu (bölge sorusu ve şehir sorusu, N = 2 ve 5)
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

d18 = importlib.import_module("18_kopru_karisimi")
d8, d10, d11, d15, d16 = d18.d8, d18.d10, d18.d11, d18.d15, d18.d16

DEVICE = d8.DEVICE
SEEDS = [0] if d8.TRIAL else [0, 1, 2]
SIZES = [1, 2, 3, 5]
TRIAL_PEOPLE = 24
N_LAYERS = 24
LATE = list(range(12, 24))
SELECT_LAYERS = [12, 13, 14, 15]
W = list(range(16, 21))
BETAS = [2.0, 4.0, float("inf")]
PRIMARY_BETA = 2.0  # deneme koşusunda kurala göre seçildi (bkz. belge)
BATCH = 64
QA, REGION_KEYS, PROMPTS = d18.QA, d18.REGION_KEYS, d18.PROMPTS
JOINT, ORACLE, SEL_QA, SEL_REGION = "birlikte", "kâhin", "seçim: şehir sorusu", "seçim: bölge sorusu"
SEL_ANSWER = "seçim: sesli cevap"  # denemeden sonra eklendi


def sharp_name(b):
    return f"keskin β={'∞' if b == float('inf') else int(b)}"


SHARP = [sharp_name(b) for b in BETAS]
SUFFIX = "_deneme" if d8.TRIAL else ""
RESULTS, FIGURE = d8.OUT / f"19_sonuclar{SUFFIX}.json", d8.OUT / f"19_keskin_okuma{SUFFIX}.png"


# --- Dikkat: gizleme, keskinleştirme, okuma ---------------------------------------

STATE = {"hide": {}, "sharp": {}, "capture": set(), "store": {}, "context": 0}


def repeat_kv(x, n):
    if n == 1:
        return x
    B, H, T, D = x.shape
    return x[:, :, None].expand(B, H, n, T, D).reshape(B, H * n, T, D)


def attention19(module, query, key, value, attention_mask, **kwargs):
    """Deney 18'deki gizleme maskesi, üstüne olgular arasında keskinleştirme ve dikkat ağırlıklarını okuma."""
    L = module.layer_idx
    hide, sharp, cap = STATE["hide"].get(L), STATE["sharp"].get(L), L in STATE["capture"]
    if hide is None and sharp is None and not cap:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    B, q, n = query.shape[0], query.shape[2], key.shape[2]
    if attention_mask is None:
        rows = torch.arange(q, device=query.device)[:, None] + (n - q)
        attention_mask = (torch.arange(n, device=query.device)[None] <= rows)[None, None].expand(B, 1, q, n)
    assert attention_mask.dtype == torch.bool
    if hide is not None:
        visible = torch.ones(B, n, dtype=torch.bool, device=query.device)
        visible[:, :hide.shape[1]] = ~hide
        attention_mask = attention_mask & visible[:, None, None, :]
    if sharp is None and not cap:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    groups = query.shape[1] // key.shape[1]
    k, v = repeat_kv(key, groups), repeat_kv(value, groups)
    scaling = kwargs.get("scaling") or module.scaling
    scores = torch.matmul(query, k.transpose(2, 3)) * scaling
    scores = scores.masked_fill(~attention_mask, float("-inf"))
    w = torch.softmax(scores.float(), dim=-1)
    if cap:
        STATE["store"].setdefault(L, []).append(w[..., :STATE["context"]].detach())
    if sharp is not None:
        beta, facts = sharp
        Fm = torch.zeros(B, n, dtype=torch.bool, device=w.device)
        Fm[:, :facts.shape[1]] = facts
        Fm = Fm[:, None, None, :] & attention_mask
        mass = (w * Fm).sum(-1, keepdim=True)
        logw = torch.log(w.clamp_min(1e-30))
        b = beta.view(B, 1, 1, 1)
        finite = torch.isfinite(b)
        z = torch.where(Fm, torch.where(finite, b, torch.ones_like(b)) * logw, torch.full_like(logw, float("-inf")))
        p = torch.where(finite, torch.softmax(z, dim=-1), F.one_hot(z.argmax(-1), n).to(w.dtype))
        p = torch.nan_to_num(p, nan=0.0)
        w = torch.where(Fm & Fm.any(-1, keepdim=True), mass * p, w)
    out = torch.matmul(w.to(v.dtype), v)
    return out.transpose(1, 2).contiguous(), None


modeling_utils.ALL_ATTENTION_FUNCTIONS["sdpa"] = attention19


@contextmanager
def prepared(specs, C, capture=()):
    """specs: satır başına None ya da {"hide": (katmanlar, konumlar), "sharp": (katmanlar, β, olgu konumları)}."""
    B = len(specs)
    hide = torch.zeros(N_LAYERS, B, C, dtype=torch.bool)
    beta = torch.ones(N_LAYERS, B)
    facts = torch.zeros(N_LAYERS, B, C, dtype=torch.bool)
    used_h, used_s = set(), set()
    for r, s in enumerate(specs):
        if not s:
            continue
        if s.get("hide"):
            layers, pos = s["hide"]
            hide[torch.tensor(list(layers))[:, None], r, torch.tensor(list(pos))[None, :]] = True
            used_h |= set(layers)
        if s.get("sharp"):
            layers, b, pos = s["sharp"]
            idx = torch.tensor(list(layers))
            beta[idx, r] = b
            facts[idx[:, None], r, torch.tensor(list(pos))[None, :]] = True
            used_s |= set(layers)
    STATE.update(hide={}, sharp={}, capture=set(capture), store={}, context=C)
    if used_h:
        on = hide.to(DEVICE)
        for layer in used_h:
            STATE["hide"][layer] = on[layer]
    if used_s:
        b_on, f_on = beta.to(DEVICE), facts.to(DEVICE)
        for layer in used_s:
            STATE["sharp"][layer] = (b_on[layer], f_on[layer])
    try:
        yield STATE["store"]
    finally:
        STATE.update(hide={}, sharp={}, capture=set())


# --- Saklanmış bağlamın üstünde soru (Deney 18'dekiler, satır başına müdahaleyle) -----

def padded(tok, prompts, answers=None):
    pre = [tok(p).input_ids for p in prompts]
    full = pre if answers is None else [tok(f"{p} {a}").input_ids for p, a in zip(prompts, answers)]
    return pre, full


@torch.no_grad()
def logprobs_on(model, tok, memory, prompts, answers, specs):
    kv, start = memory
    C, out = kv[0][0].shape[2], []
    for i in range(0, len(prompts), BATCH):
        pre, full = padded(tok, prompts[i:i + BATCH], answers[i:i + BATCH])
        width, B = max(map(len, full)), len(full)
        ids = torch.full((B, width), tok.pad_token_id)
        att = torch.zeros((B, C + width), dtype=torch.long)
        att[:, :C] = 1
        for row, f in enumerate(full):
            ids[row, :len(f)], att[row, C:C + len(f)] = torch.tensor(f), 1
        pos = (start + torch.arange(width)).expand(B, -1)
        with prepared(specs[i:i + BATCH], C):
            h = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), position_ids=pos.to(DEVICE),
                            past_key_values=d16.batch_cache(kv, B), use_cache=True).last_hidden_state
        for row, (p, f) in enumerate(zip(pre, full)):
            assert f[:len(p)] == p
            lp = F.log_softmax(model.lm_head(h[row, len(p) - 1:len(f) - 1]).float(), -1)
            out.append(lp[torch.arange(len(f) - len(p)), torch.tensor(f[len(p):], device=DEVICE)].sum().item())
    return np.array(out)


@torch.no_grad()
def complete_on(model, tok, memory, prompts, n, specs):
    kv, start = memory
    C, outs = kv[0][0].shape[2], []
    for i in range(0, len(prompts), BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors="pt", padding=True).to(DEVICE)  # sola dolgulu
        B = enc.input_ids.shape[0]
        cache = d16.batch_cache(kv, B)
        att = torch.cat([torch.ones(B, C, dtype=torch.long, device=DEVICE), enc.attention_mask], 1)
        pos = start + (enc.attention_mask.cumsum(1) - 1).clamp(min=0)
        ids, tokens = enc.input_ids, []
        with prepared(specs[i:i + BATCH], C):
            for _ in range(n):
                out = model.model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=cache,
                                  use_cache=True)
                ids = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
                tokens.append(ids)
                att = torch.cat([att, torch.ones(B, 1, dtype=torch.long, device=DEVICE)], 1)
                pos, cache = pos[:, -1:] + 1, out.past_key_values
        outs += tok.batch_decode(torch.cat(tokens, 1), skip_special_tokens=True)
    return outs


@torch.no_grad()
def states_on(model, tok, memory, prompts, specs, capture=()):
    """Her katmanın çıktısı istemin son token'ında (istem x katman x boyut); capture verilirse o katmanlarda son
    token'ın bağlama dikkati de (istem x katman x bağlam konumu, başlar üstünden toplam)."""
    kv, start = memory
    C, out, attn = kv[0][0].shape[2], [], []
    store, hooks = d18.capture(model)
    try:
        for i in range(0, len(prompts), BATCH):
            pre, _ = padded(tok, prompts[i:i + BATCH])
            width, B = max(map(len, pre)), len(pre)
            ids = torch.full((B, width), tok.pad_token_id)
            att = torch.zeros((B, C + width), dtype=torch.long)
            att[:, :C] = 1
            for row, s in enumerate(pre):
                ids[row, :len(s)], att[row, C:C + len(s)] = torch.tensor(s), 1
            pos = (start + torch.arange(width)).expand(B, -1)
            store.clear()
            with prepared(specs[i:i + BATCH], C, capture) as weights:
                model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), position_ids=pos.to(DEVICE),
                            past_key_values=d16.batch_cache(kv, B), use_cache=True)
            last, rows = torch.tensor([len(s) - 1 for s in pre], device=DEVICE), torch.arange(B, device=DEVICE)
            out.append(torch.stack([h[rows, last] for h in store], 1).float().cpu())
            if capture:
                attn.append(torch.stack([torch.cat(weights[L], 0)[rows, :, last, :].sum(1) for L in capture], 1).cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out).numpy(), (torch.cat(attn).numpy() if capture else None)


# --- Bir kişi -----------------------------------------------------------------------

def measure(model, tok, memory, p, variants, dirs):
    """variants: ad -> istem anahtarı -> müdahale. Zorunlu seçim, soru-cevap ve köprü okuması."""
    prompts = d15.prompts_for([p])
    cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
    rows, answers, specs = [], [], []
    for v in variants:
        for key in REGION_KEYS:
            for a in cands + [p["city"]]:
                rows.append(prompts[key][0])
                answers.append(a)
                specs.append(variants[v][key])
    lp = logprobs_on(model, tok, memory, rows, answers, specs).reshape(len(variants), len(REGION_KEYS), -1)
    res = {v: {"fc": {key: lp[i, j].tolist() for j, key in enumerate(REGION_KEYS)}} for i, v in enumerate(variants)}
    names = list(variants)
    outs = complete_on(model, tok, memory, [prompts[QA][0]] * len(names), 6, [variants[v][QA] for v in names])
    states, _ = states_on(model, tok, memory, [prompts[k][0] for _ in names for k in PROMPTS],
                          [variants[v][k] for v in names for k in PROMPTS])
    for i, v in enumerate(names):
        res[v]["answer"] = d8.cut(outs[i])
        res[v]["scores"] = {k: d18.project(states[i * len(PROMPTS) + j], dirs[k][p["country"]])
                            for j, k in enumerate(PROMPTS)}
    return res


def run_target(model, tok, p, contexts, dirs):
    keys = list(SIZES)
    enc = {n: d18.spans(tok, contexts[n]["facts"]) for n in keys}
    kvs = dict(zip(keys, d16.encode(model, tok, [enc[n][0] for n in keys])))
    prompts = d15.prompts_for([p])
    out = {}
    for n in SIZES:
        ids, sp = enc[n]
        slot = contexts[n]["slot"]
        facts = [x for a, e in sp for x in range(a, e)]

        def except_fact(j):
            return {"hide": (LATE, [x for i, (a, e) in enumerate(sp) if i != j for x in range(a, e)])}

        def same(spec):
            return {k: spec for k in PROMPTS}

        memory = (kvs[n], len(ids))
        variants = {JOINT: same(None)}
        for b, name in zip(BETAS, SHARP):
            variants[name] = same({"sharp": (LATE, b, facts)})
        picks = None
        if n > 1:
            variants[ORACLE] = same(except_fact(slot))
            _, att = states_on(model, tok, memory, [prompts[k][0] for k in PROMPTS], [None] * len(PROMPTS),
                               capture=SELECT_LAYERS)
            mass = att.sum(1)  # istem x bağlam konumu
            picks = {k: int(np.argmax([mass[j, a:e].sum() for a, e in sp])) for j, k in enumerate(PROMPTS)}
            variants[SEL_QA] = same(except_fact(picks[QA]))
            variants[SEL_REGION] = {QA: except_fact(picks[REGION_KEYS[0]]),
                                    **{k: except_fact(picks[k]) for k in REGION_KEYS}}
            # sesli cevap: modelin birlikte okumada söylediği şehrin geçtiği olgu; eşleşme yoksa şehir sorusunun dikkati
            said = d8.cut(complete_on(model, tok, memory, [prompts[QA][0]], 6, [None])[0])
            cities = contexts[n]["cities"]
            fact_city = [cities[j] if j < slot else p["city"] if j == slot else cities[j - 1] for j in range(n)]
            match = [j for j in range(n) if d15.said_city(said, fact_city[j])]
            picks["sesli"] = match[0] if match else picks[QA]
            picks["sesli_eşleşme"] = bool(match)
            variants[SEL_ANSWER] = same(except_fact(picks["sesli"]))
        out[n] = measure(model, tok, memory, p, variants, dirs)
        out[n]["_seçim"] = picks
        out[n]["_hedef"] = slot
    return out


# --- Özet --------------------------------------------------------------------------

def summarize_seed(people, items, records):
    res = {"fc": {}, "recall": {}, "selection": {}, "readout": {}}
    for n in SIZES:
        variants = [v for v in records[0][n] if not v.startswith("_")]
        for v in variants:
            picks = {key: [] for key in REGION_KEYS}
            for p, rec in zip(people, records):
                cands = sorted(d11.COUNTRY_REGIONS[p["country"]])
                for key in REGION_KEYS:
                    picks[key].append(cands[int(np.argmax(rec[n][v]["fc"][key][:-1]))])
            acc = [np.mean([pk == p["region"] for pk, p in zip(picks[key], people)]) for key in REGION_KEYS]
            within = [d11.within_country_chance(picks[key], people) for key in REGION_KEYS]
            res["fc"][f"{n}|{v}"] = {"excess": float(np.mean(acc) - np.mean(within)), "fc": float(np.mean(acc))}
            res["recall"][f"{n}|{v}"] = float(np.mean([bool(d15.said_city(rec[n][v]["answer"], p["city"]))
                                                      for p, rec in zip(people, records)]))
        if n > 1:
            res["selection"][str(n)] = {k: float(np.mean([rec[n]["_seçim"][k] == rec[n]["_hedef"] for rec in records]))
                                        for k in PROMPTS + ["sesli"]}
            res["selection"][str(n)]["sesli_eşleşme"] = float(np.mean([rec[n]["_seçim"]["sesli_eşleşme"] for rec in records]))
    # köprü okuması: Deney 18'deki gibi, kâhine göre karışım payları
    for key in PROMPTS:
        g = []
        for p, rec in zip(people, records):
            cands = d18.CANDIDATES[p["country"]]
            t = cands.index(p["city"])
            O = [j for j, c in enumerate(cands) if j != t and d18.REGION_OF[c] != p["region"]]
            s = rec[1][JOINT]["scores"][key]
            g.append(s[:, t] - s[:, O].mean(1))
        g = np.mean(g, 0)
        for n in SIZES[1:]:
            variants = [v for v in records[0][n] if not v.startswith("_")]
            margin, total = {v: [] for v in variants}, {v: [] for v in variants}
            for p, it, rec in zip(people, items, records):
                cands = d18.CANDIDATES[p["country"]]
                t = cands.index(p["city"])
                D = sorted({cands.index(c) for c in it[n]["cities"]})
                regs = {d18.REGION_OF[cands[j]] for j in D} | {p["region"]}
                O = [j for j, c in enumerate(cands) if j != t and j not in D and d18.REGION_OF[c] not in regs]
                if not O:
                    continue
                for v in variants:
                    s = rec[n][v]["scores"][key]
                    base = s[:, O].mean(1, keepdims=True)
                    margin[v].append((s[:, t] - base[:, 0]) / g)
                    total[v].append((s[:, D] - base).sum(1) / g)
            ref_m = np.mean(margin[ORACLE], 0)
            for v in variants:
                res["readout"][f"{n}|{v}|{key}"] = {
                    "target": (np.mean(margin[v], 0) / ref_m).tolist(),
                    "distractors": ((np.mean(total[v], 0) - np.mean(total[ORACLE], 0)) / ref_m).tolist()}
    return res


def mean_fc(rs, n, v):
    return float(np.mean([r["fc"][f"{n}|{v}"]["excess"] for r in rs]))


def mix(rs, n, v, field):
    return float(np.mean([np.mean([np.array(r["readout"][f"{n}|{v}|{k}"][field])[W] for k in REGION_KEYS]) for r in rs]))


def choose_beta(rs):
    """Kural: N = 1'i en fazla 5 puan bozanlar arasında N = 5'te en yüksek seçimi veren β; hiçbiri değilse 2."""
    base = mean_fc(rs, 1, JOINT)
    ok = [b for b in BETAS if mean_fc(rs, 1, sharp_name(b)) >= base - 0.05]
    return max(ok, key=lambda b: mean_fc(rs, 5, sharp_name(b))) if ok else BETAS[0]


def summarize(results):
    rs = list(results.values())
    variants = [JOINT] + SHARP + [SEL_QA, SEL_REGION, SEL_ANSWER, ORACLE]
    print(f"\n  İçinden bölge, zorunlu seçim (ülke içi şansın üstü) | soru-cevapta şehir")
    print("  " + f"{'':24s}" + "".join(f"{f'N = {n}':>16s}" for n in SIZES))
    for v in variants:
        cells = []
        for n in SIZES:
            if f"{n}|{v}" in rs[0]["fc"]:
                ex = [r["fc"][f"{n}|{v}"]["excess"] for r in rs]
                rec = np.mean([r["recall"][f"{n}|{v}"] for r in rs])
                cells.append(f"{100 * np.mean(ex):+5.0f} | %{100 * rec:3.0f}")
            else:
                cells.append("")
        print(f"  {v:24s}" + "".join(f"{c:>16s}" for c in cells))
    print("\n  N = 5, tohumlar: " + "; ".join(f"{v} " + "/".join(f"{100 * r['fc'][f'5|{v}']['excess']:+.0f}" for r in rs)
                                          for v in variants))
    print("\n  Seçimin doğruluğu (seçilen olgu hedef mi), şehir sorusu | bölge 1 | bölge 2:")
    for n in SIZES[1:]:
        s = {k: np.mean([r["selection"][str(n)][k] for r in rs]) for k in PROMPTS}
        sesli = np.mean([r["selection"][str(n)]["sesli"] for r in rs])
        eslesme = np.mean([r["selection"][str(n)]["sesli_eşleşme"] for r in rs])
        print(f"    N = {n}: %{100 * s[QA]:.0f} | %{100 * s[REGION_KEYS[0]]:.0f} | %{100 * s[REGION_KEYS[1]]:.0f}"
              f"   (şans %{100 / n:.0f});  sesli cevapla %{100 * sesli:.0f} (cevap bir olguyla eşleşti %{100 * eslesme:.0f})")
    print("\n  Köprünün bileşimi, N = 5, W ortalaması, iki bölge sorusu (kâhine göre): hedef + çeldiriciler")
    for v in variants:
        print(f"    {v:24s} {mix(rs, 5, v, 'target'):.2f} + {mix(rs, 5, v, 'distractors'):.2f}")


def criteria(results, primary):
    rs = list(results.values())
    lines = []
    old = json.loads((d8.OUT / "18_sonuclar.json").read_text())["results"]
    seeds = [str(s) for s in results]
    j18 = float(np.mean([old[s]["fc"]["5|birlikte"]["excess"] for s in seeds]))
    o18 = float(np.mean([old[s]["fc"]["5|geç engelleme|12"]["excess"] for s in seeds]))
    j5, o5 = mean_fc(rs, 5, JOINT), mean_fc(rs, 5, ORACLE)
    lines.append((abs(j5 - j18) <= 0.02 and abs(o5 - o18) <= 0.02,
                  f"0. yeniden üretim: birlikte {100 * j5:+.1f} (Deney 18 {100 * j18:+.1f}), kâhin {100 * o5:+.1f} "
                  f"(Deney 18 {100 * o18:+.1f})"))
    name = sharp_name(primary)
    s5, s1, b1 = mean_fc(rs, 5, name), mean_fc(rs, 1, name), mean_fc(rs, 1, JOINT)
    rec5 = float(np.mean([r["recall"][f"5|{name}"] for r in rs]))
    mid = (j5 + o5) / 2
    lines.append((s5 >= mid and s1 >= b1 - 0.05 and rec5 >= 0.9,
                  f"1. keskinleştirme ({name}): N = 5 {100 * s5:+.0f} (eşik {100 * mid:+.0f}); N = 1 {100 * s1:+.0f} "
                  f"(eşik {100 * (b1 - 0.05):+.0f}); N = 5 soru-cevap %{100 * rec5:.0f} (eşik %90)"))
    acc_qa = float(np.mean([r["selection"]["5"][QA] for r in rs]))
    acc_rg = float(np.mean([np.mean([r["selection"]["5"][k] for k in REGION_KEYS]) for r in rs]))
    q5 = mean_fc(rs, 5, SEL_QA)
    lines.append((acc_qa >= 0.9 and q5 >= o5 - 0.05,
                  f"2. şehir sorusuyla seçim: doğruluk %{100 * acc_qa:.0f} (eşik %90); seçim fazlası {100 * q5:+.0f} "
                  f"(eşik {100 * (o5 - 0.05):+.0f})"))
    acc_an = float(np.mean([r["selection"]["5"]["sesli"] for r in rs]))
    a5 = mean_fc(rs, 5, SEL_ANSWER)
    lines.append((acc_an >= 0.9 and a5 >= o5 - 0.05,
                  f"2', denemeden sonra: sesli cevapla seçim: doğruluk %{100 * acc_an:.0f} (eşik %90); seçim fazlası "
                  f"{100 * a5:+.0f} (eşik {100 * (o5 - 0.05):+.0f})"))
    lines.append((acc_rg < acc_qa, f"3. bölge sorusuyla seçim daha az doğru: %{100 * acc_rg:.0f} ve %{100 * acc_qa:.0f}"))
    dj, dp = mix(rs, 5, JOINT, "distractors"), mix(rs, 5, name, "distractors")
    lines.append((dp <= 0.5 * dj, f"4. karışım: çeldirici payı birlikte {dj:.2f}, {name} {dp:.2f} (eşik {0.5 * dj:.2f})"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


# --- Grafik ---------------------------------------------------------------------------

COLORS = {JOINT: "#2a78d6", ORACLE: "#8c8c8c", SEL_QA: "#1baf7a", SEL_REGION: "#eb6834", SEL_ANSWER: "#e34948",
          SHARP[0]: "#b9a9f0", SHARP[1]: "#8a72e3", SHARP[2]: "#5a3fc0"}


def plot(saved, path):
    rs = list(saved["results"].values())
    primary = saved.get("primary_beta")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    def below(ax):
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    def line(ax, v, label, style="o-"):
        xs = [n for n in SIZES if f"{n}|{v}" in rs[0]["fc"]]
        ax.plot(xs, [100 * mean_fc(rs, n, v) for n in xs], style, color=COLORS[v], lw=2, ms=6, label=label)

    ax = axes[0, 0]
    line(ax, JOINT, "birlikte (müdahale yok)")
    for b, v in zip(BETAS, SHARP):
        line(ax, v, v + (" (birincil)" if primary is not None and b == primary else ""))
    line(ax, ORACLE, "kâhin: çeldiriciler 12-23. katmanda gizli", "s--")
    ax.set_xticks(SIZES)
    ax.set_xlabel("bağlamdaki olgu sayısı N")
    ax.set_title("A. Olgular arasında dikkati keskinleştirmek (12-23. katman)", fontsize=11, loc="left")
    below(ax)

    ax = axes[0, 1]
    line(ax, JOINT, "birlikte")
    line(ax, SEL_QA, "seçim: şehir sorusunun dikkati, sonra yalnız seçilen olgu")
    line(ax, SEL_REGION, "seçim: bölge sorusunun kendi dikkati")
    line(ax, SEL_ANSWER, "seçim: modelin sesli söylediği şehrin olgusu")
    line(ax, ORACLE, "kâhin", "s--")
    ax.set_xticks(SIZES)
    ax.set_xlabel("bağlamdaki olgu sayısı N")
    ax.set_title("B. Önce ilgili olguyu seç, sonra yalnız onunla oku", fontsize=11, loc="left")
    below(ax)
    lo = min(min(a.get_ylim()[0] for a in axes[0]), 0)
    hi = max(a.get_ylim()[1] for a in axes[0])
    for a in axes[0]:
        a.set_ylim(lo, hi)
        a.axhline(0, color="#bbbbbb", lw=0.8)
        a.set_ylabel("içinden bölge: ülke içi şansın üstü (puan)")

    ax = axes[1, 0]
    ns = SIZES[1:]
    ax.plot(ns, [100 * np.mean([r["selection"][str(n)][QA] for r in rs]) for n in ns], "o-", color=COLORS[SEL_QA], lw=2,
            label="şehir sorusunun dikkati")
    ax.plot(ns, [100 * np.mean([np.mean([r["selection"][str(n)][k] for k in REGION_KEYS]) for r in rs]) for n in ns],
            "o-", color=COLORS[SEL_REGION], lw=2, label="bölge sorusunun dikkati")
    ax.plot(ns, [100 * np.mean([r["selection"][str(n)]["sesli"] for r in rs]) for n in ns], "o-",
            color=COLORS[SEL_ANSWER], lw=2, label="modelin sesli cevabı")
    ax.plot(ns, [100 / n for n in ns], ":", color="#8c8c8c", label="şans (1/N)")
    ax.set_xticks(ns)
    ax.set_ylim(0, 105)
    ax.set_xlabel("bağlamdaki olgu sayısı N")
    ax.set_ylabel("seçilen olgu hedef (%)")
    ax.set_title("C. Seçilen olgu hedef mi?", fontsize=11, loc="left")
    below(ax)

    ax = axes[1, 1]
    order = [JOINT] + SHARP + [SEL_QA, SEL_REGION, SEL_ANSWER]
    xs = np.arange(len(order))
    tw = [mix(rs, 5, v, "target") for v in order]
    dw = [mix(rs, 5, v, "distractors") for v in order]
    ax.bar(xs, tw, 0.6, color="#2a78d6", label="hedefin payı")
    ax.bar(xs, dw, 0.6, bottom=tw, color="#eb6834", edgecolor="white", lw=2, label="çeldiricilerin toplam payı")
    for x, a, b in zip(xs, tw, dw):
        ax.text(x, a / 2, f"{a:.2f}", ha="center", va="center", color="white", fontsize=9)
        ax.text(x, a + max(b, 0) / 2 if b > 0.04 else a + 0.04, f"{b:.2f}", ha="center", va="center", fontsize=9)
    ax.axhline(1, color="#8c8c8c", lw=1.2, ls=":", label="kâhinde hedefin payı (= 1)")
    ax.set_xticks(xs, [v.replace("seçim: ", "seçim:\n") for v in order], fontsize=8.5)
    ax.set_title("D. N = 5'te köprünün bileşimi (16-20. katman, kâhine göre)", fontsize=11, loc="left")
    below(ax)
    fig.suptitle(f"Deney 19: keskin okuma (Qwen2.5-0.5B, {len(rs)} tohum, Deney 18'in bağlamları)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Teşhis: her baş hangi olguya bakıyor? ---------------------------------------------

@torch.no_grad()
def head_choices(model, tok, memory, prompts):
    """Her istemin son token'ında, 12-23. katmanlarda her başın olgulara giden toplam dikkati ve en çok baktığı token
    (istem x katman x baş x bağlam konumu)."""
    kv, start = memory
    C = kv[0][0].shape[2]
    pre, _ = padded(tok, prompts)
    width, B = max(map(len, pre)), len(pre)
    ids = torch.full((B, width), tok.pad_token_id)
    att = torch.zeros((B, C + width), dtype=torch.long)
    att[:, :C] = 1
    for row, s_ in enumerate(pre):
        ids[row, :len(s_)], att[row, C:C + len(s_)] = torch.tensor(s_), 1
    pos = (start + torch.arange(width)).expand(B, -1)
    with prepared([None] * B, C, LATE) as weights:
        model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), position_ids=pos.to(DEVICE),
                    past_key_values=d16.batch_cache(kv, B), use_cache=True)
    last, rows = torch.tensor([len(s_) - 1 for s_ in pre], device=DEVICE), torch.arange(B, device=DEVICE)
    return torch.stack([torch.cat(weights[L], 0)[rows, :, last, :] for L in LATE], 1).cpu().numpy()


def diagnose():
    """Tohum 0, N = 2 ve 5, birlikte koşulu: her baş ve katmanda en çok bakılan olgu token'ı hedefin olgusunda mı?
    Başlar olgulara giden dikkatleriyle ağırlıklanıyor. Bölge sorusu ve şehir sorusu karşılaştırılıyor."""
    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    seed = 0
    people = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
    items, _, _ = d18.build_items(tok, people, np.random.default_rng(1800 + seed))
    out = {}
    for n in (2, 5):
        stats = {k: {"agirlikli": [], "guclu": [], "kutle": [], "secim": []} for k in (QA, REGION_KEYS[0])}
        for p, it in zip(people, items):
            ids, sp = d18.spans(tok, it[n]["facts"])
            kv = d16.encode(model, tok, [ids])[0]
            prompts = d15.prompts_for([p])
            w = head_choices(model, tok, (kv, len(ids)), [prompts[QA][0], prompts[REGION_KEYS[0]][0]])
            owner = np.full(w.shape[-1], -1)
            for j, (a, e) in enumerate(sp):
                owner[a:e] = j
            fact_cols = owner >= 0
            for row, key in enumerate((QA, REGION_KEYS[0])):
                x = w[row][..., fact_cols]                      # katman x baş x olgu token'ı
                mass = x.sum(-1)                                # katman x baş
                top = owner[fact_cols][x.argmax(-1)]            # katman x baş: en çok bakılan token'ın olgusu
                hit = (top == it[n]["slot"]).astype(float)
                stats[key]["agirlikli"].append((mass * hit).sum(-1) / mass.sum(-1))   # katman
                strong = mass > 0.2
                stats[key]["guclu"].append(np.where(strong.any(-1), (hit * strong).sum(-1) / np.maximum(strong.sum(-1), 1),
                                                    np.nan))
                stats[key]["kutle"].append(mass.mean(-1))
                per_fact = np.stack([w[row][..., a:e].sum(-1).sum(-1) for a, e in sp], -1)   # katman x olgu
                stats[key]["secim"].append((per_fact.argmax(-1) == it[n]["slot"]).astype(float))  # katman
        out[n] = {k: {f: np.nanmean(v[f], 0).tolist() for f in v} for k, v in stats.items()}
        print(f"N = {n} (şans %{100 / n:.0f}); katman: şehir sorusu | bölge sorusu")
        for i, L in enumerate(LATE):
            q, r = out[n][QA], out[n][REGION_KEYS[0]]
            print(f"  L{L:2d}: ağırlıklı hedef payı %{100 * q['agirlikli'][i]:3.0f} | %{100 * r['agirlikli'][i]:3.0f}   "
                  f"güçlü başlarda (olgulara >0,2) %{100 * q['guclu'][i]:3.0f} | %{100 * r['guclu'][i]:3.0f}   "
                  f"olgulara ortalama dikkat {q['kutle'][i]:.2f} | {r['kutle'][i]:.2f}   tek katmanla seçim "
                  f"%{100 * q['secim'][i]:3.0f} | %{100 * r['secim'][i]:3.0f}")
    (d8.OUT / f"19_teshis{SUFFIX}.json").write_text(json.dumps(out, ensure_ascii=False))


# --- Ana akış --------------------------------------------------------------------------

def main():
    if "--grafik" in sys.argv:
        plot(json.loads(RESULTS.read_text()), FIGURE)
        return
    if "--teshis" in sys.argv:
        diagnose()
        return
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:5.0f} sn] {msg}", flush=True)

    saved = json.loads((d8.OUT / "14_sonuclar.json").read_text())
    tok, model = d8.load()
    assert model.config._attn_implementation == "sdpa"
    for prm in model.parameters():
        prm.requires_grad_(False)
    results = {}
    for seed in SEEDS:
        people = [dict(p) for p in saved["people"][str(seed)]][:TRIAL_PEOPLE if d8.TRIAL else None]
        items, probes, info = d18.build_items(tok, people, np.random.default_rng(1800 + seed))  # Deney 18'in bağlamları
        dirs, _ = d18.directions(model, tok, probes, {p["country"] for p in people})
        stamp(f"Tohum {seed}: {len(people)} kişi; ilk bağlam (N = 5): {items[0][5]['facts']}")
        records = []
        for i, (p, it) in enumerate(zip(people, items)):
            records.append(run_target(model, tok, p, it, dirs))
            if i % 25 == 0 or i == len(people) - 1:
                stamp(f"Tohum {seed}: {i + 1}/{len(people)} kişi")
                d10.free_memory()
        with open(d8.OUT / f"19_kayitlar{SUFFIX}_t{seed}.pkl", "wb") as fh:
            pickle.dump({"people": people, "items": items, "records": records}, fh)
        res = summarize_seed(people, items, records)
        results[seed] = res
        stamp(f"Tohum {seed}: N = 5 " + "; ".join(f"{v} {100 * res['fc'][f'5|{v}']['excess']:+.0f}"
                                                 for v in [JOINT] + SHARP + [SEL_QA, SEL_REGION, ORACLE])
              + f"; seçim doğruluğu {res['selection']['5']}")
        d10.free_memory()
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    rs = list(results.values())
    primary = PRIMARY_BETA if PRIMARY_BETA is not None else choose_beta(rs)
    print(f"\n  Birincil β: {sharp_name(primary)}" + (" (denemede kurala göre seçilecek değer)" if PRIMARY_BETA is None else ""))
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results, primary)
    RESULTS.write_text(json.dumps({"seeds": SEEDS, "primary_beta": primary, "criteria": crit,
                                   "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
