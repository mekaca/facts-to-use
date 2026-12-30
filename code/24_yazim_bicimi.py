# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 24: Yazım biçimi. Deney 23'ün olumsuz sonucu yazım biçimine mi bağlı?

Deney 23: Qwen3-4B-Base'e LoRA ile yazılan olgu %99 hatırlanıyor, ama içinden bölge +18; modelsiz gömme benzerliği tabanı
+28, aynı model olgu bağlamdayken +70. İki çalışma yazım biçiminin belirleyici olabileceğini söylüyor:
  - Zhang, Li ve Wu (NeurIPS 2024): düz olgu cümleleri bir eş zamanlı geçme (co-occurrence) istatistiği öğretiyor ve akıl
    yürütmeye genellemiyor. Hedef varlığın yalnızca cümleye özgü bir özellikle anıldığı "dolaylı" metin (rastgele şehirlere
    renk verilip "X'in şehrinin rengi" sorulur) iki adımlı doğruluğu 38,8'den 92,5'e çıkarıyor (LLaMA-3-8B).
  - Feng, Russell ve Steinhardt (ICML 2025): OLMo-7B'de düşük öğrenme hızıyla tam ince ayar, ön eğitimden gelen ikinci
    adıma genelliyor; öğrenme hızı 1e-5 olunca belirgin kötüleşiyor.

Kurulum: Deney 23'ün modeli, kişileri, koruma terimi ve ölçümleri. Deney 23'ün zengin yazımından (LoRA rank 16, alfa 32,
öğrenme hızı 2e-4; 6 kalıp x 4 önek) her biri tek bir yönde ayrılan iki yazım:
  dolaylı yazım : LoRA ve öğrenme hızı aynı; veri değişiyor. Her örnekte kişinin şehri ve 3 çeldirici şehir (önce aynı
                  ülkeden en fazla 2, gerisi başka ülkelerden; Deney 14'ün 37 şehrinden) rastgele sırayla, her birine 8 renkten
                  rastgele biri: "Toronto is colored in red. Calgary is colored in green. ... The city where X lives is
                  colored in" -> " green.". Üç renk kalıbı ("The city where X lives is", "X's home city is", "The city that X
                  calls home is") ve bir çoktan seçmeli kalıp ("Which city is X's home? A) .. B) .. C) .. D) ... Answer:" ->
                  " B."). Kişi ile şehri hiçbir cümlede yan yana değil; "lives in" ya da bölge hiçbir örnekte yok. Kayıp
                  yalnızca cevapta.
  yavaş yazım   : veri Deney 23'ün zengin yazımıyla aynı; optimizasyon değişiyor: LoRA rank 64 (alfa 128, aynı ölçek),
                  öğrenme hızı 5e-5 (4 kat düşük).
Koruma terimi (Deney 23): öğretilmeyen 300 isimle aynı kalıplarda (dolaylı yazımda rastgele çekimlerle) cevap yerindeki
dağılım yazımdan önceki modele KL ile bağlı. Eğitim durdurma ölçümünde ilk token eşiğe ulaşınca ya da 2000 adımda duruyor.
Her yazım yazımdan önceki modelden başlıyor.
Ölçülen: Deney 23'ün bütün ölçümleri (hatırlama; içinden bölge ve "şehir öne"; bağlamda bölge, öğretilen ve öğretilmeyen
kişilerle; şehir -> bölge; başkentler; kimlik; gömme benzerliği tabanı). Ayrıca her koşulda renk görevi taze çekimlerle
(eğitimde görülmemiş çeldirici ve renkler; kişi başına kalıp başına 1): dolaylı yazımda öğrenmenin ölçüsü, öbür koşullarda
aktarım. Karşılaştırma: Deney 23'ün zengin yazımı.
Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Yeniden üretim: her tohumda yazımdan önce içinden bölge ve bağlamda bölge, Deney 23'tekinden en fazla 2 puan farklı.
  1. Yazımlar çalışıyor: dolaylı yazımda taze çekimlerde doğruluk en az %95; yavaş yazımda öğretilen kalıpta hatırlama en
     az %95 ve soru-cevap en az %80.
  2. Ana ölçüt, her yazım için ayrı (2a dolaylı, 2b yavaş): içinden bölge hem yazımdan önce bağlamdakinin en az yarısı, hem
     modelsiz gömme benzerliği tabanının en az 10 puan üstünde.
  3. Eski bilgi: her yazımda bilinen başkentlerin en az %90'ı korunuyor ve şehir -> bölge doğruluğu öncekinin en az %90'ı.
  4. Yerine koyma değil: her yazımda kimlik yoklamasında şehir seçimi en fazla %10.
Yorum: 2a tutarsa düz olgu cümleleri bir eş zamanlı geçme yazıyor, olguyu dolaylı kullanan veri ise ağırlıkta kullanılabilir
bir ilişki kuruyor: eksik olan bir bileşen değil, öğrenmenin olgudan istediği şey (birinci aşamadaki "birleştirme baskısı").
2b tutarsa hızlı LoRA bir kestirme seçiyor. İkisi de tutmazsa ağırlık tarafındaki eksiklik bu yazım biçimlerine dayanıklı.
2a tutup 4 tutmazsa yazım bir ilişki değil, bir yerine koyma (Deney 14'teki bağlantı belleği gibi). Uyarı: dolaylı yazımda
model cevap için şehrin bağlamdaki temsiline bakmak zorunda; şehrin eski bilgisi (bölgesi) yazım sırasında kişiye
geçebilir. Bir başarı, birleştirmenin soru anında değil yazım anında yapıldığını da gösterebilir.

Deneme koşusundan sonra (tohum 0, 24 kişi; günlük 24_kayit_deneme_ilk.txt):
  - Ölçüt 0 tuttu: yazımdan önce içinden bölge +3, bağlamda +83 (yeni kişiler +81); Deney 23'ün denemesiyle aynı.
  - Dolaylı yazım sabit örneklerle (kişi başına 16) 180 adımda eğitimdeki örneklerde %96-99'a ulaştı, ama taze çekimlerde
    %86'da kaldı: model örneklerin bir kısmını ezberledi; ölçüt 1 tutmadı. Soru-cevap %0, öğretilen kalıp %0; içinden bölge
    +22 (şehir öne %8); bağlamda +84 (yeni kişiler +84); başkent %100, kimlik %0.
  - Yavaş yazım (80 adım): öğretilen %100, soru-cevap %100, renk görevi %18; içinden bölge +24 (şehir öne %79); bağlamda +78
    (yeni kişiler +79); başkent %98. Ölçüt 2a ve 2b tutmadı; 3 ve 4 tuttu.
  - Dolaylı yazımda adım 9-10 sn (dizi 27-47 token); 150 kişide bu koşul tek başına tohum başına 3-4 saat sürerdi.
  Değişiklikler:
  (1) Dolaylı yazım her adımda taze çekimlerle eğitiliyor (rastgele kişi ve kalıp, yeni çeldirici ve renkler; aynı örnek
      tekrar görülmüyor). Durdurma ölçümü sabit bir taze çekim kümesinde (kişi başına kalıp başına 2 çekimden en fazla 256),
      eşik %97. Öbür yazımlarda durdurma Deney 23'teki gibi (öğretilen örneklerden 256'sında %99).
  (2) Tam koşu tohum başına 48 kişiyle (Deney 14 listelerinin ilk 48'i). Karşılaştırma için Deney 23'ün zengin yazımı aynı
      kişilerle bu deneyde yeniden koşuluyor (renk görevi de ölçülüyor). Ölçüt 0 tam koşuda kişi kümesi farklı olduğu için
      sınanamıyor; denemede tuttu.
  Öbür ölçütler değişmedi.

Çalıştırma: uv run --python 3.13 code/24_yazim_bicimi.py [--deneme] [--grafik]
"""
import importlib
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

d23 = importlib.import_module("23_agirlik_4b")
d22, d14, d8, d10 = d23.d22, d23.d14, d23.d8, d23.d10

SEEDS = d23.SEEDS
N_PEOPLE = d23.TRIAL_PEOPLE if d8.TRIAL else 48
BASE, RICH, IMPLICIT, SLOW = "yazımdan önce", "zengin yazım", "dolaylı yazım", "yavaş yazım"
CONDITIONS = [BASE, RICH, IMPLICIT, SLOW]
WRITES = [RICH, IMPLICIT, SLOW]
SETTINGS = {RICH: {"rank": 16, "alpha": 32, "lr": 2e-4}, IMPLICIT: {"rank": 16, "alpha": 32, "lr": 2e-4},
            SLOW: {"rank": 64, "alpha": 128, "lr": 5e-5}}
MAX_STEPS, IMPLICIT_TARGET = 2000, 0.97
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "brown"]
COLOR_T = ["The city where {name} lives is colored in", "{name}'s home city is colored in",
           "The city that {name} calls home is colored in"]
MC_T = "Which city is {name}'s home? A) {0} B) {1} C) {2} D) {3}. Answer:"
SUFFIX = d23.SUFFIX
RESULTS, FIGURE = d8.OUT / f"24_sonuclar{SUFFIX}.json", d8.OUT / f"24_yazim_bicimi{SUFFIX}.png"
REF_RESULTS = d8.OUT / "23_sonuclar_deneme.json"  # ölçüt 0, yalnızca denemede (aynı 24 kişi)


# --- Dolaylı yazımın verisi -----------------------------------------------------------------

def city_pool(saved):
    """Deney 14'ün kişilerinin şehirleri: şehir -> ülke."""
    return {p["city"]: p["country"] for ps in saved["people"].values() for p in ps}


def implicit_item(rng, name, city, pool, t):
    """(istem, cevap). Şehir ve 3 çeldirici (önce aynı ülkeden en fazla 2) karışık sırayla; t < 3 renk kalıbı, t = 3 çoktan
    seçmeli."""
    same = [c for c, k in pool.items() if k == pool[city] and c != city]
    other = [c for c, k in pool.items() if k != pool[city]]
    n_same = min(2, len(same))
    negs = [str(c) for c in rng.choice(same, n_same, replace=False)] + \
           [str(c) for c in rng.choice(other, 3 - n_same, replace=False)]
    cands = [city] + negs
    cands = [cands[i] for i in rng.permutation(4)]
    if t < len(COLOR_T):
        colors = [str(k) for k in rng.choice(COLORS, 4, replace=False)]
        ctx = " ".join(f"{c} is colored in {k}." for c, k in zip(cands, colors))
        return f"{ctx} {COLOR_T[t].format(name=name)}", f" {colors[cands.index(city)]}."
    return MC_T.format(*cands, name=name), f" {'ABCD'[cands.index(city)]}."


def encode(tok, prompt, answer):
    ids = tok(prompt).input_ids
    return ids + tok(answer).input_ids, len(ids)


def implicit_examples(tok, people, pool, rng, draws):
    return [encode(tok, *implicit_item(rng, p["name"], p["city"], pool, t))
            for p in people for t in range(len(COLOR_T) + 1) for _ in range(draws)]


# --- Eğitim ----------------------------------------------------------------------------------

def set_lora(model, rank, alpha):
    """Takılı eklentileri çıkarıp verilen rank ve alfayla yenilerini tak (kapalı)."""
    for layer in model.model.layers:
        for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                              (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for name in names:
                m = getattr(parent, name)
                if isinstance(m, d23.LoRA):
                    setattr(parent, name, m.base)
    d10.free_memory()
    d23.RANK, d23.ALPHA = rank, alpha
    return d23.add_lora(model)


def train(model, tok, mods, batch_of, probe, guard, seed, stamp, target):
    """Deney 23'ün eğitimi (kelime kaybı + koruma terimi); örnekler batch_of(rng) ile çekiliyor, durdurma ölçümü probe'da."""
    d10.free_memory()
    for m in mods:
        m.reset()
    params = [prm for m in mods for prm in (m.A, m.B)]
    opt = torch.optim.Adam(params, lr=d23.LR)
    rng = np.random.default_rng(seed)
    pad = tok.pad_token_id
    model.train()
    acc, step, last = 0.0, 0, time.time()
    for step in range(1, MAX_STEPS + 1):
        batch = batch_of(rng)
        ids, att, labels = d23.collate(batch, range(len(batch)), pad)
        rows = [guard[i] for i in rng.choice(len(guard), d23.BATCH, replace=False)]
        d23.lora_on(mods, False)
        with torch.no_grad():
            before = d23.slot_logprobs(model, rows, pad)
        d23.lora_on(mods, True)
        opt.zero_grad()
        loss = model(input_ids=ids, attention_mask=att, labels=labels, use_cache=False).loss
        loss.backward()
        kl = (before.exp() * (before - d23.slot_logprobs(model, rows, pad))).sum(-1).mean()
        (d23.KL_WEIGHT * kl).backward()
        opt.step()
        if step % d23.EVAL_EVERY == 0:
            model.eval()
            acc = d23.first_token_acc(model, probe, list(range(len(probe))), pad)
            model.train()
            mem = torch.mps.driver_allocated_memory() / 2 ** 30 if d23.DEVICE == "mps" else 0.0
            stamp(f"    adım {step}: kayıp {loss.item():.3f}, koruma {kl.item():.3f}, durdurma ölçümü %{100 * acc:.0f} "
                  f"({(time.time() - last) / d23.EVAL_EVERY:.1f} sn/adım, GPU {mem:.1f} GB)")
            last = time.time()
            if acc >= target:
                break
    model.eval()
    del opt
    d10.free_memory()
    return {"steps": step, "first_token": acc, "kl": kl.item()}


# --- Özet, ölçütler, grafik ------------------------------------------------------------------

def mean_of(rs, cond, *path):
    vals = []
    for r in rs:
        x = r[cond]
        for k in path:
            x = x[k]
        vals.append(x)
    return float(np.mean(vals))


def summarize(results):
    rs = list(results.values())
    print("\n  koşul            öğretilen  soru-cevap  renk (taze)  içinden bölge (şehir öne)  bağlamda (yeni kişiler)"
          "  şehir->bölge  başkent  kimlik")
    for c in CONDITIONS:
        print(f"  {c:16s}   %{100 * mean_of(rs, c, 'recall_trained'):3.0f}       %{100 * mean_of(rs, c, 'recall_qa'):3.0f}"
              f"        %{100 * mean_of(rs, c, 'color_fresh'):3.0f}      {100 * mean_of(rs, c, 'latent', 'excess'):+4.0f} "
              f"(%{100 * mean_of(rs, c, 'latent', 'city_wins'):3.0f})"
              f"              {100 * mean_of(rs, c, 'context', 'excess'):+4.0f} ({100 * mean_of(rs, c, 'context_new', 'excess'):+4.0f})"
              f"            %{100 * mean_of(rs, c, 'city_region'):3.0f}"
              f"       %{100 * d23.capital_retention(rs, c):3.0f}    %{100 * mean_of(rs, c, 'identity_city'):3.0f}")
    print(f"  modelsiz gömme benzerliği: {100 * mean_of(rs, BASE, 'embedding'):+.0f}")
    print("  eğitim adımları: " + "; ".join(f"{c} " + "/".join(str(r['_train'][c]['steps']) for r in rs) for c in WRITES))
    for c in WRITES:
        print(f"  {c}, tohumlar, içinden bölge: " + "/".join(f"{100 * r[c]['latent']['excess']:+.0f}" for r in rs))
    print("  örnek soru-cevap (dolaylı yazım):", rs[0][IMPLICIT]["samples_qa"])


def criteria(results):
    rs = list(results.values())
    lines = []
    if d8.TRIAL:
        ref = json.loads(REF_RESULTS.read_text())
        diffs = [max(abs(r[BASE][k]["excess"] - ref["results"][str(s)][BASE][k]["excess"]) for k in ("latent", "context"))
                 for s, r in results.items()]
        lines.append((max(diffs) <= 0.02, f"0. yeniden üretim: yazımdan önce Deney 23'e en büyük fark {100 * max(diffs):.1f} "
                                          f"puan (eşik 2)"))
    else:
        print("  [--] 0. yeniden üretim: tam koşuda kişi kümesi Deney 23'ünkinden farklı; denemede tuttu (fark 0,0 puan)")
    cf, t, q = mean_of(rs, IMPLICIT, "color_fresh"), mean_of(rs, SLOW, "recall_trained"), mean_of(rs, SLOW, "recall_qa")
    lines.append((cf >= 0.95 and t >= 0.95 and q >= 0.80,
                  f"1. yazımlar çalışıyor: dolaylı yazımda taze çekimde %{100 * cf:.0f} (eşik %95); yavaş yazımda öğretilen "
                  f"kalıpta %{100 * t:.0f} (eşik %95), soru-cevap %{100 * q:.0f} (eşik %80)"))
    ctx0, emb = mean_of(rs, BASE, "context", "excess"), mean_of(rs, BASE, "embedding")
    thr = max(0.5 * ctx0, emb + 0.10)
    for tag, c in (("2a", IMPLICIT), ("2b", SLOW)):
        lat = mean_of(rs, c, "latent", "excess")
        lines.append((lat >= thr, f"{tag}. {c}: içinden bölge {100 * lat:+.0f}; eşik {100 * thr:+.0f} (bağlamdakinin yarısı "
                                  f"{50 * ctx0:+.0f}, gömme tabanı + 10 = {100 * emb + 10:+.0f})"))
    cr0 = mean_of(rs, BASE, "city_region")
    ok, parts = True, []
    for c in (IMPLICIT, SLOW):
        cap, cr = d23.capital_retention(rs, c), mean_of(rs, c, "city_region")
        ok &= cap >= 0.90 and cr >= 0.90 * cr0
        parts.append(f"{c}: başkent %{100 * cap:.0f}, şehir->bölge %{100 * cr:.0f}")
    lines.append((ok, "3. eski bilgi: " + "; ".join(parts) + f" (eşik %90 ve %{90 * cr0:.0f})"))
    ids = {c: mean_of(rs, c, "identity_city") for c in (IMPLICIT, SLOW)}
    lines.append((max(ids.values()) <= 0.10, "4. kimlik: " + "; ".join(f"{c} %{100 * v:.0f}" for c, v in ids.items())
                  + " (eşik %10)"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines]


TONES = {BASE: "#b0b0b0", RICH: "#2a78d6", IMPLICIT: "#2e9e6a", SLOW: "#8a5cc7"}


def plot(saved, path):
    rs = list(saved["results"].values())
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    def bars(ax, metrics, title, ylabel, ylim=None, signed=False):
        xs = np.arange(len(metrics))
        w = 0.2
        for j, c in enumerate(CONDITIONS):
            ys = [100 * fn(rs, c) for _, fn in metrics]
            ax.bar(xs + (j - 1.5) * w, ys, w * 0.92, color=TONES[c], label=c)
            for x, y in zip(xs + (j - 1.5) * w, ys):
                ax.text(x, max(y, 0) + 1.5, f"{y:+.0f}" if signed else f"{y:.0f}", ha="center", fontsize=8)
        ax.set_xticks(xs, [m for m, _ in metrics], fontsize=9)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        ax.set_title(title, fontsize=11, loc="left")
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)

    bars(axes[0, 0], [("öğretilen kalıp\n(Note: X lives in)", lambda r, c: mean_of(r, c, "recall_trained")),
                      ("soru-cevap\n(Where does X live?)", lambda r, c: mean_of(r, c, "recall_qa")),
                      ("renk görevi\n(taze çekim)", lambda r, c: mean_of(r, c, "color_fresh"))],
         "A. Hatırlama ve dolaylı görev", "doğru (%)", (0, 112))

    ax = axes[0, 1]
    vals = [100 * mean_of(rs, c, "latent", "excess") for c in CONDITIONS]
    ax.bar(range(4), vals, 0.6, color=[TONES[c] for c in CONDITIONS])
    for x, y in enumerate(vals):
        ax.text(x, max(y, 0) + 1.5, f"{y:+.0f}", ha="center", fontsize=9)
    ctx0, emb = 100 * mean_of(rs, BASE, "context", "excess"), 100 * mean_of(rs, BASE, "embedding")
    ax.axhline(ctx0, color="#555555", lw=1.2, label=f"olgu bağlamda, yazımdan önce ({ctx0:+.0f})")
    ax.axhline(max(ctx0 / 2, emb + 10), color="#555555", lw=1.0, ls=":", label=f"ölçüt 2 eşiği ({max(ctx0 / 2, emb + 10):+.0f})")
    ax.axhline(emb, color="#eb6834", lw=1.2, ls="--", label=f"modelsiz gömme benzerliği ({emb:+.0f})")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(4), CONDITIONS, fontsize=9)
    ax.set_ylabel("içinden bölge seçim fazlası (puan)")
    ax.set_ylim(min(-5, min(vals) - 5), ctx0 + 12)
    ax.set_title("B. Ağırlıktaki olgu birleşiyor mu", fontsize=11, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")

    bars(axes[1, 0], [("şehir -> bölge\n(şehir soruda)", lambda r, c: mean_of(r, c, "city_region")),
                      ("bilinen başkentler\nkorunuyor", lambda r, c: d23.capital_retention(r, c)),
                      ("'kişi mi şehir mi'\nşehir seçimi", lambda r, c: mean_of(r, c, "identity_city")),
                      ("bölge sorusunda\nşehir öne geçiyor", lambda r, c: mean_of(r, c, "latent", "city_wins"))],
         "C. Eski bilgi, kimlik ve cevabın şehre kayması", "%", (0, 112))
    bars(axes[1, 1], [("bölge, olgu bağlamda\n(öğretilen kişiler)", lambda r, c: mean_of(r, c, "context", "excess")),
                      ("bölge, olgu bağlamda\n(öğretilmeyen kişiler)", lambda r, c: mean_of(r, c, "context_new", "excess"))],
         "D. Yazımdan sonra bağlamdaki birleştirme", "bölge seçim fazlası (puan)", signed=True)
    fig.suptitle(f"Deney 24: yazım biçimi (Qwen3-4B-Base; {len(rs)} tohum x {saved['people']} kişi)", fontsize=13)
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
    pool = city_pool(saved)
    cities = sorted(pool)
    tok, model = d22.load()
    mods = d23.add_lora(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stamp(f"{d22.MODEL_NAME}; {len(pool)} şehirlik havuz; tohum başına {N_PEOPLE} kişi")
    capitals = list(d8.CAPITALS.items())
    pad = tok.pad_token_id
    results = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        people = [dict(p) for p in saved["people"][str(seed)]][:N_PEOPLE]
        embed = d14.embedding_choice(model, tok, people)["fc_excess"]
        neighbors, new_people = d23.outsiders(people, seed)
        rng = np.random.default_rng(2400 + seed)
        fresh = implicit_examples(tok, people, pool, np.random.default_rng(2450 + seed), 1)
        pool_probe = implicit_examples(tok, people, pool, np.random.default_rng(2470 + seed), 2)
        implicit_probe = [pool_probe[i] for i in rng.choice(len(pool_probe), min(d23.PROBE, len(pool_probe)), replace=False)]
        res = {"_train": {}}
        d23.lora_on(mods, False)
        res[BASE] = d23.evaluate(model, tok, people, new_people, capitals, embed)
        res[BASE]["color_fresh"] = d23.first_token_acc(model, fresh, list(range(len(fresh))), pad)
        stamp(f"Tohum {seed}, {BASE}: içinden bölge {100 * res[BASE]['latent']['excess']:+.0f}, bağlamda "
              f"{100 * res[BASE]['context']['excess']:+.0f} (yeni kişiler {100 * res[BASE]['context_new']['excess']:+.0f}), "
              f"renk görevi %{100 * res[BASE]['color_fresh']:.0f}")
        for cond in WRITES:
            s = SETTINGS[cond]
            mods = set_lora(model, s["rank"], s["alpha"])
            d23.LR = s["lr"]
            if cond == IMPLICIT:
                def batch_of(r):
                    picks = [(people[int(r.integers(len(people)))], int(r.integers(len(COLOR_T) + 1)))
                             for _ in range(d23.BATCH)]
                    return [encode(tok, *implicit_item(r, p["name"], p["city"], pool, t)) for p, t in picks]

                probe, target = implicit_probe, IMPLICIT_TARGET
                guard = [tok(implicit_item(rng, n, str(rng.choice(cities)), pool, t)[0]).input_ids
                         for n in neighbors for t in range(len(COLOR_T) + 1)]
                described = "her adımda taze çekim"
            else:
                data = d23.examples(tok, people, d23.RICH_T)

                def batch_of(r, data=data):
                    return [data[i] for i in r.choice(len(data), d23.BATCH, replace=False)]

                probe = [data[i] for i in np.random.default_rng(seed).choice(len(data), min(d23.PROBE, len(data)),
                                                                            replace=False)]
                target = d23.TARGET
                guard = [tok(prefix + tpl.format(name=n)).input_ids
                         for n in neighbors for tpl in d23.RICH_T for prefix in d23.PREFIXES]
                described = f"{len(data)} örnek"
            stamp(f"Tohum {seed}, {cond} (rank {s['rank']}, öğrenme hızı {s['lr']:g}): {described}, koruma için "
                  f"{len(guard)} istem, durdurma eşiği %{100 * target:.0f}")
            t1 = time.time()
            res["_train"][cond] = train(model, tok, mods, batch_of, probe, guard, seed, stamp, target)
            res["_train"][cond]["seconds"] = time.time() - t1
            res[cond] = d23.evaluate(model, tok, people, new_people, capitals, embed)
            res[cond]["color_fresh"] = d23.first_token_acc(model, fresh, list(range(len(fresh))), pad)
            kept = np.array(res[cond]["capitals"])[np.array(res[BASE]["capitals"])].mean()
            stamp(f"Tohum {seed}, {cond}: öğretilen %{100 * res[cond]['recall_trained']:.0f}, soru-cevap "
                  f"%{100 * res[cond]['recall_qa']:.0f}, renk görevi %{100 * res[cond]['color_fresh']:.0f}, içinden bölge "
                  f"{100 * res[cond]['latent']['excess']:+.0f} (şehir öne %{100 * res[cond]['latent']['city_wins']:.0f}), "
                  f"bağlamda {100 * res[cond]['context']['excess']:+.0f} (yeni kişiler "
                  f"{100 * res[cond]['context_new']['excess']:+.0f}), şehir->bölge %{100 * res[cond]['city_region']:.0f}, "
                  f"başkent %{100 * kept:.0f}, kimlik 'şehir' %{100 * res[cond]['identity_city']:.0f}")
            d23.lora_on(mods, False)
            d10.free_memory()
        results[seed] = res
    print("\nÖzet: tohumların ortalaması")
    summarize(results)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results)
    RESULTS.write_text(json.dumps({"seeds": SEEDS, "people": N_PEOPLE, "criteria": crit, "settings": SETTINGS,
                                   "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))
    plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
