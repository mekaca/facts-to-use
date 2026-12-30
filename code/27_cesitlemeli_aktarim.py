# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 27: Çeşitlemeli aktarım. Açık yazım çok daha çeşitli cümlelerle yapılınca, A'da öğrenilen renk görevi B'nin açık
yazılan olgularını daha iyi okuyabiliyor mu?

Neden: Deney 26'da renk görevi kişilerin yarısına (A) öğretildi, öbür yarıya (B) çok az geçti. Şehir önceliği
ayıklanınca B'ye özgü aktarım +13, A'da +98. Allen-Zhu ve Li'ye göre bilginin sonradan çıkarılabilmesi için ön eğitimde
çeşitlenmesi gerekiyor (yeniden yazma, cümle sırasını karıştırma, çeviri); çeşitleme olmadan bilgi ezberleniyor ama
çıkarılamıyor. Berglund ve arkadaşlarında açıklamadan davranışa geçiş, açıklama başına yüzlerce farklı yazılış gerektirdi.
Deney 26'nın açık yazımı 24 cümleydi (6 kalıp x 4 giriş): isim hep başta, şehir hep sonda, arada başka bilgi yok.

Kurulum: Deney 26'nın korumalı koşulu (aktarım yazımı) birebir; tek fark açık parçanın verisi (çeşitli aktarım yazımı).
  - Her adımda her örnek şablonlardan yeni bir cümle: 40 cümle kalıbı (Deney 26'nın 6 kalıbı dahil), 31 giriş (Deney
    26'nın 4 girişi dahil; on biri ilgisiz bir cümle), isimle şehir arasına giren meslek ya da hobi bilgisi (isimle başlayan
    20 kalıpta üçte bir olasılıkla meslek, üçte bir hobi). Kişi başına on binlerce farklı cümle var.
  - Şehir hep isimden sonra geliyor ve kayıp yalnızca şehirde (Deney 26'daki gibi " Şehir."). Ülke, bölge ve renk hiç
    geçmiyor; renk görevinin üçüncü kalıbı ("The city that X calls home") ve çoktan seçmeli soru eklenmiyor. Renk
    görevinin ilk iki kalıbıyla başlayan iki açık kalıp Deney 26'da da vardı.
  - Açık parçanın koruma terimi aynı dağılımdan, komşu isimlerle: komşu başına 24 istem, toplam 7200 (Deney 26'daki sayı).
  - Durdurma ölçümü Deney 26'nınkiyle aynı: Deney 26'nın 24 cümlesinden aynı 256 örnek, eşik %99. Yani iki koşul aynı
    hatırlama düzeyinde duruyor; kişi başına görülen cümle sayısı da yaklaşık aynı (adım x 16 / 48). Değişen, bu
    cümlelerin çeşitliliği: Deney 26'da 24 cümle tekrar tekrar, burada her biri büyük olasılıkla yeni.
  - Dolaylı parça (renk görevi yalnızca A'ya, taze çekimler), onun koruma terimi, eşikler, yarılar, ölçüm çekimleri ve
    ölçümler Deney 26'yla aynı. Karşılaştırma Deney 26'nın korumalı koşulu: aynı tohum, kişi, yarı ve çekimler.

Ana ölçü, B'ye özgü aktarım (Deney 26'nın teşhisinden; bu deney için önceden yazılıyor): yeni taze çekimler, doğru şehrin
bir A kişisinin şehri olup olmadığına ve kaç çeldiricinin A şehri olduğuna göre hücrelere ayrılıyor. Hücre içinde B'nin
fazlası eksi yazılmayan kişilerin fazlası, B'nin örnek sayısıyla ağırlıklı ortalama. Aynı hücrede şehir önceliği iki
grup için aynı olduğu için bu ölçü öncelikten etkilenmiyor. Deney 26'da +13.

Koşudan önce yazılan ölçütler (üç tohumun ortalaması):
  0. Yeniden üretim: her tohumda yazımdan önceki içinden bölge, bağlamda bölge, renk görevi ve yarı başına renk görevi
     fazlası Deney 26'dakinden en fazla 2 puan farklı.
  1. Yazım çalışıyor: öğretilen kalıpta en az %95; soru-cevap bütün kişilerde ve B'de en az %80; A'da renk görevi en az %95.
  2. Ana ölçüt, çeşitleme aktarımı artırıyor: B'ye özgü aktarım Deney 26'dakinden en az 10 puan yüksek, ve aynı kişi ve
     çekimlerle eşleştirilmiş farkın %95 aralığı sıfırın üstünde (her tohumda kişiler 10000 kez yeniden örneklenerek;
     tohumlar sabit).
  3. Güçlü aktarım: B'deki renk görevi fazlası, A'dakinin en az yarısı.
  4. Eski bilgi: bilinen başkentlerin en az %90'ı ve şehir -> bölge doğruluğunun en az %90'ı korunuyor.
  5. Yerine koyma değil: kimlik yoklamasında şehir seçimi en fazla %10.
Denetim: yazılmayan kişilerde renk görevi fazlası +10'u geçerse olgudan bağımsız bir kestirme var; sonuçlar yorumlanmaz.
Ölçüt olmadan raporlananlar: B'deki fazla (Deney 26: +12) ve kişi düzeyinde eşleştirilmiş farkı, kalıp başına ve tohum
başına renk görevi, B'nin eğitim boyunca renk görevi, yarı başına içinden bölge, bağlamda bölge, adımlar.

Yorum: 2 tutarsa yazımın çeşitliliği okumayı genelleştiriyor; Deney 26'daki olgu başına okuma, en azından kısmen, açık
yazımın darlığından geliyordu. Sıradaki soru doz (uzun sürüm: kişi başına yüzlerce cümle). 2 tutmaz ama fark pozitifse
etki küçük ve doz sorusu açık. Fark yoksa bu biçimde çeşitleme okuma tarafını değiştirmiyor; uzun sürüm dozu yine
sınayabilir, ama beklenti düşer. Bir sınır: durdurma kuralı yüzünden kişi başına görülen cümle sayısı (yaklaşık 50)
Deney 26'dakiyle aynı. Bu kısa sürüm görülen cümlelerin sayısını değil, çeşitliliğini değiştiriyor.

Koşudan önce yazdığımız beklenti: B'ye özgü aktarım artacak ama 10 puanı bulmayacak (2 tutmayacak); 3 tutmayacak.

Deneme koşusundan sonra (tohum 0, 24 kişi, yarı başına 12; results/27_kayit_deneme.txt; karşılaştırma Deney 26'nın
denemesi):
  - Ölçüt 0 tuttu (en büyük fark 0,0 puan). Eğitim Deney 26'nın denemesi gibi 100. adımda durdu. Açık parçanın durdurma
    ölçümü 40. adımda %87'deydi (Deney 26 %98), 60. adımda %98. Öğretilen kalıp ve soru-cevap %100 (B'de de), A'da renk
    görevi %99. Örnek cümle: 'Coffee was served at nine. Q: Where does Xiomara Varga live? A: Calgary.'
  - B'ye özgü aktarım +9,2, Deney 26'nın denemesinde +7,4; fark +1,8 [%95: -12,8, +17,9]. Denetim tamam (+7).
  - B'de renk görevi %23 (şans %16, fazla +7); Deney 26'nın denemesinde %16 (şans %9, fazla +7). B'nin cevaplarının
    %71'i listedeki bir renk ya da harf (Deney 26'nın denemesinde %43, tam koşusunda %73); yani bu fark denemenin
    küçüklüğünden olabilir. Kalıp başına B'de fazla +11, +7, +9, çoktan seçmelide +3 (Deney 26: +2, +0, +2, +22; kalıp
    başına 48 çekim). İçinden bölge +21 (A +15, B +28); Deney 26'nın denemesinde +29 (A +41, B +19).
  - Tek değişiklik grafikte: F paneli Deney 26'nın tohum başına renk görevi fazlası yerine bu deneyin ana ölçüsünü
    gösteriyor (çubuk birleşik değer, işaretler tohumlar, noktalı çizgi ölçüt 2'nin eşiği). Deney 26'nın F panelindeki
    +20 çizgisi onun ölçütüydü, bu deneyin değil. Bunun için ana ölçünün yazımdan önceki değeri tohum başına da
    kaydediliyor. Eğitim, ölçümler ve ölçütler değişmedi.

Çalıştırma: uv run --python 3.13 code/27_cesitlemeli_aktarim.py [--deneme] [--grafik]
"""
import importlib
import json
import sys
import time

import numpy as np
import torch
from matplotlib.lines import Line2D

d26 = importlib.import_module("26_aktarim_testi")
d26t = importlib.import_module("26_teshis")
d25, d24, d23 = d26.d25, d26.d24, d26.d23
d22, d14, d8, d10 = d26.d22, d26.d14, d26.d8, d26.d10

SEEDS, N_PEOPLE = d26.SEEDS, d26.N_PEOPLE
BASE, RICH, MIXED, TRANSFER = d26.BASE, d26.RICH, d26.MIXED, d26.TRANSFER
DIVERSE = "çeşitli aktarım yazımı"
EXPLICIT_PART, IMPLICIT_PART, WATCH_PART = d26.EXPLICIT_PART, d26.IMPLICIT_PART, d26.WATCH_PART
HALVES, NEW, N_T = d26.HALVES, d26.NEW, d26.N_T
SUFFIX = d23.SUFFIX
RESULTS, FIGURE = d8.OUT / f"27_sonuclar{SUFFIX}.json", d8.OUT / f"27_cesitlemeli_aktarim{SUFFIX}.png"
REF_RESULTS = d8.OUT / f"26_sonuclar{SUFFIX}.json"  # Deney 26'nın korumalı koşulu: ölçüt 0 ve karşılaştırma
GUARD_PER_NAME = len(d23.RICH_T) * len(d23.PREFIXES)  # Deney 26'daki gibi komşu başına 24 koruma istemi
REPS = 10000

# --- Çeşitli açık yazım ----------------------------------------------------------------------
# Her kalıp, şehrin hemen ardından geleceği yerde bitiyor. Ülke, bölge ve renk geçmiyor.
SUBJECT = [  # isimle başlıyor; araya meslek ya da hobi girebiliyor
    "{name} lives in", "{name} resides in", "{name} has a home in", "{name} currently lives in", "{name} now lives in",
    "{name} is a resident of", "{name} rents an apartment in", "{name} owns a small house in", "{name} is based in",
    "{name} settled down in", "{name} lives and works in", "{name} makes a home in", "{name} has an apartment in",
    "{name} is a long-time resident of", "{name} lives with family in", "{name} is registered as living in",
    "{name} can usually be found at home in", "{name} has been living for some time in", "{name} recently moved to",
    "{name} spends most of the year at home in"]
POSSESSIVE = ["{name}'s home city is", "{name}'s current address is in", "{name}'s apartment is in",
              "{name}'s family home is in"]
OTHER = ["The city where {name} lives is", "The city {name} lives in is", "These days, {name} lives in",
         "For years now, {name} has lived in", "A few years ago, {name} moved to",
         "After moving several times, {name} finally settled in", "Everyone knows that {name} lives in",
         "Home for {name} is"]
SENTENCE_ONLY = [  # yalnızca cümle türü girişlerle
    "If you want to visit {name}, go to", "Ask {name} where home is, and the answer is",
    "Q: Where does {name} live? A:", "Q: In which city does {name} live? A:",
    "Question: What city is {name} living in? Answer:", "Name: {name}. City of residence:",
    "Resident: {name}; home city:", "Profile of {name}. Lives in:"]
FRAMES = SUBJECT + POSSESSIVE + OTHER + SENTENCE_ONLY
SENTENCE_PREFIXES = [
    "", "Note: ", "Fact: ", "Here is a fact. ", "As recorded, ", "Some background: ", "A quick note about a friend: ",
    "Update: ", "From a local newspaper: ", "From the club's member list: ", "For the record: ",
    "The weather was mild that week. ", "The meeting started a little late. ", "The train was crowded this morning. ",
    "Coffee was served at nine. ", "Last spring was unusually rainy. ", "The library closes at six. ",
    "The guests arrived early. ", "Prices went up again this year. ", "The concert was sold out. ",
    "A new bakery opened recently. ", "The report was finished on time. "]
CLAUSE_PREFIXES = [  # ardından gelen kalıbın ilk harfi küçülüyor (isim değilse); "As recorded, " Deney 26'daki gibi
    # yukarıda: her kalıpla ve harf değiştirmeden
    "According to the city registry, ", "Our records show that ", "It is well known that ",
    "As mentioned before, ", "Interestingly, ", "In case you were wondering, ", "As the census shows, ",
    "By all accounts, ", "In a short profile, it says that "]
JOBS = ["a teacher", "a nurse", "an engineer", "a chef", "a lawyer", "a photographer", "a bus driver", "an architect",
        "a dentist", "a journalist", "a pharmacist", "a carpenter", "an accountant", "a librarian", "an electrician",
        "a florist", "a translator", "a baker", "a graphic designer", "a mechanic"]
HOBBIES = ["loves hiking", "plays the violin", "collects old maps", "runs marathons", "paints landscapes", "keeps bees",
           "restores old bicycles", "bakes bread on weekends", "plays chess online", "grows tomatoes",
           "sings in a choir", "writes short stories", "repairs vintage radios", "practices yoga", "builds model ships"]
assert len(FRAMES) == 40 and len(SENTENCE_PREFIXES) + len(CLAUSE_PREFIXES) == 31
assert all(t in FRAMES for t in d23.RICH_T) and all(p in SENTENCE_PREFIXES + CLAUSE_PREFIXES for p in d23.PREFIXES)
assert not any(w in x.lower() for x in FRAMES + SENTENCE_PREFIXES + CLAUSE_PREFIXES + JOBS + HOBBIES
               for w in ("country", "region", "color", "calls home", "which city is"))


def diverse_prompt(rng, name):
    """Şablonlardan rastgele bir cümle başı; şehir hemen ardından gelecek."""
    frame = FRAMES[int(rng.integers(len(FRAMES)))]
    prefixes = SENTENCE_PREFIXES + ([] if frame in SENTENCE_ONLY else CLAUSE_PREFIXES)
    prefix = prefixes[int(rng.integers(len(prefixes)))]
    who = name
    if frame in SUBJECT:
        k = int(rng.integers(3))
        if k == 1:
            who = f"{name}, {JOBS[int(rng.integers(len(JOBS)))]},"
        elif k == 2:
            who = f"{name}, who {HOBBIES[int(rng.integers(len(HOBBIES)))]},"
    text = frame.format(name=who)
    if prefix in CLAUSE_PREFIXES and not frame.startswith("{name}"):
        text = text[0].lower() + text[1:]
    return prefix + text


def diverse_example(tok, rng, person):
    """(token'lar, cevabın başladığı konum); d23.examples gibi, kayıp yalnızca " Şehir." kısmında."""
    prompt = tok(diverse_prompt(rng, person["name"])).input_ids
    return prompt + tok(f" {person['city']}.").input_ids, len(prompt)


def variety():
    """Kişi başına farklı cümle başı sayısı (isim sabit)."""
    n = 0
    for f in FRAMES:
        p = len(SENTENCE_PREFIXES) + (0 if f in SENTENCE_ONLY else len(CLAUSE_PREFIXES))
        n += p * (1 + len(JOBS) + len(HOBBIES)) if f in SUBJECT else p
    return n


# --- Deney 26'nın grafiği, iki koşulla ----------------------------------------------------------
d26.TONES[DIVERSE] = "#1a9e8f"
d26.LABELS[TRANSFER], d26.LABELS[DIVERSE] = "aktarım yazımı (Deney 26)", "çeşitli aktarım yazımı"
d26.SHORT_T[TRANSFER], d26.SHORT_T[DIVERSE] = "Deney 26", "çeşitli"
d26.TITLE = "Deney 27: çeşitlemeli aktarım"
d26.OWN = DIVERSE
d26.transfers = lambda rs: [c for c in (TRANSFER, DIVERSE) if c in rs[0]]


# --- B'ye özgü aktarım ------------------------------------------------------------------------

def specific(saved):
    """Deney 26 teşhisinin hücre içi ölçüsü iki koşulda; aynı kişiler ve çekimlerle eşleştirilmiş farkın aralığı."""
    people_all = json.loads((d8.OUT / "14_sonuclar.json").read_text())["people"]
    conds = (TRANSFER, DIVERSE)
    after = {}
    for c in conds:
        cells = d26t.item_cells(saved, people_all, c)
        after[c] = {s: v["sonra"] for s, v in cells.items()}
    before = {s: v["önce"] for s, v in d26t.item_cells(saved, people_all, DIVERSE).items()}
    est = {c: d26t.stratified(after[c])[0] for c in conds}
    per_seed = {c: [d26t.stratified({s: after[c][s]})[0] for s in after[c]] for c in conds}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(REPS):
        pick = {s: {h: rng.integers(0, len(g), len(g)) for h, g in after[DIVERSE][s].items()} for s in after[DIVERSE]}
        draw = {c: {s: {h: [after[c][s][h][j] for j in pick[s][h]] for h in after[c][s]} for s in after[c]}
                for c in conds}
        diffs.append(d26t.stratified(draw[DIVERSE])[0] - d26t.stratified(draw[TRANSFER])[0])
    # B'deki fazla, kişi düzeyinde eşleştirilmiş (aynı çekimler); ölçüt değil
    plain = []
    for s in saved["seeds"]:
        R = saved["results"][str(s)]
        n = len(saved["results"][str(s)][BASE]["persons"]["trained"])
        ex = {c: d26t.per_person(R[c]["color_rows"]["kişiler"], n) for c in conds}
        plain.append([ex[DIVERSE][i] - ex[TRANSFER][i] for i in R["halves"]["B"]])
    pdiffs = [np.mean(np.concatenate([np.asarray(d)[rng.integers(0, len(d), len(d))] for d in plain]))
              for _ in range(REPS)]
    return {"est": est, "per_seed": per_seed, "before": d26t.stratified(before)[0],
            "before_per_seed": [d26t.stratified({s: before[s]})[0] for s in before],
            "diff": est[DIVERSE] - est[TRANSFER], "diff_ci": [float(x) for x in np.percentile(diffs, [2.5, 97.5])],
            "plain_diff": float(np.mean([x for d in plain for x in d])),
            "plain_ci": [float(x) for x in np.percentile(pdiffs, [2.5, 97.5])]}


def panel_f(ax, saved):
    """Grafiğin F paneli: ana ölçü. Çubuk tohumların birleşik değeri, işaretler tohumlar; noktalı çizgi ölçüt 2'nin
    eşiği (Deney 26 + 10). Deney 26'nın F panelindeki +20 çizgisi onun ölçütüydü."""
    sp = saved.get("specific")
    if not sp:  # ara kayıtta ana ölçü henüz yok
        ax.text(0.5, 0.5, "ana ölçü henüz hesaplanmadı", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    marks = ["o", "s", "^"]
    bars = [(BASE, sp["before"], sp.get("before_per_seed") or []),
            (TRANSFER, sp["est"][TRANSFER], sp["per_seed"][TRANSFER]),
            (DIVERSE, sp["est"][DIVERSE], sp["per_seed"][DIVERSE])]
    thr = 100 * (sp["est"][TRANSFER] + 0.10)
    vals = [100 * x for _, v, s in bars for x in [v] + list(s)] + [thr, 0]
    for x, (c, v, seeds) in enumerate(bars):
        ax.bar(x, 100 * v, 0.6, color=d26.TONES[c])
        for k, s in enumerate(seeds):
            ax.plot(x + (k - (len(seeds) - 1) / 2) * 0.14, 100 * s, marker=marks[k % 3], ms=8, ls="none",
                    color="#222222", mfc="white", mew=1.4)
        pts = [100 * v] + [100 * s for s in seeds]
        if v >= 0:
            ax.text(x, max(pts) + 2, f"{100 * v:+.1f}", ha="center", va="bottom", fontsize=10)
        else:  # eksi değer çubuğun altında
            ax.text(x, min(pts) - 2, f"{100 * v:+.1f}", ha="center", va="top", fontsize=10)
    ax.axhline(thr, color="#222222", lw=1, ls=":")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    lo, hi = sp["diff_ci"]
    handles = [Line2D([], [], color="#222222", marker=marks[k % 3], ms=8, ls="none", mfc="white", mew=1.4,
                      label=f"tohum {saved['seeds'][k]}") for k in range(len(sp["per_seed"][DIVERSE]))]
    handles.append(Line2D([], [], color="#222222", lw=1, ls=":", label=f"ölçüt 2 eşiği: Deney 26 + 10 ({thr:+.1f})"))
    handles.append(Line2D([], [], color="none", label=f"fark (çeşitli - Deney 26): {100 * sp['diff']:+.1f} "
                                                      f"[%95: {100 * lo:+.1f}, {100 * hi:+.1f}]"))
    ax.set_xticks(range(len(bars)), ["yazımdan\nönce", "aktarım yazımı\n(Deney 26)", "çeşitli\naktarım yazımı"],
                  fontsize=9)
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(min(-15, min(vals) - 10), max(vals) + 24)
    ax.set_ylabel("hücre içi fazla farkı, B - yazılmayan (puan)")
    ax.set_title("F. Ana ölçü: B'ye özgü aktarım (şehir önceliği ayıklanmış)", loc="left")
    ax.legend(handles=handles, fontsize=8, loc="upper left", frameon=False)


d26.PANEL_F = panel_f


def report_specific(sp):
    print(f"\n  B'ye özgü aktarım (hücre içi B - yazılmayan fazla farkı): yazımdan önce {100 * sp['before']:+.1f} "
          f"(tohumlar " + "/".join(f"{100 * x:+.0f}" for x in sp["before_per_seed"]) + "); "
          + "; ".join(f"{c} {100 * sp['est'][c]:+.1f} (tohumlar " + "/".join(f"{100 * x:+.0f}" for x in sp["per_seed"][c])
                      + ")" for c in (TRANSFER, DIVERSE)))
    print(f"  fark (çeşitli - Deney 26): {100 * sp['diff']:+.1f} [%95: {100 * sp['diff_ci'][0]:+.1f}, "
          f"{100 * sp['diff_ci'][1]:+.1f}]")
    print(f"  B'deki fazla, kişi düzeyinde eşleştirilmiş fark (ölçüt değil): {100 * sp['plain_diff']:+.1f} "
          f"[%95: {100 * sp['plain_ci'][0]:+.1f}, {100 * sp['plain_ci'][1]:+.1f}]")


def criteria(results, ref, sp):
    rs = list(results.values())
    c = DIVERSE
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
    t, q = d26.mean_of(rs, c, "recall_trained"), d26.mean_of(rs, c, "recall_qa")
    qb, ca = d26.mean_of(rs, c, "halves", "B", "recall_qa"), d26.mean_of(rs, c, "color", "A", "acc")
    lines.append((t >= 0.95 and q >= 0.80 and qb >= 0.80 and ca >= 0.95,
                  f"1. yazım çalışıyor: öğretilen kalıpta %{100 * t:.0f} (eşik %95), soru-cevap %{100 * q:.0f}, B'de "
                  f"%{100 * qb:.0f} (eşik %80), A'da renk görevi %{100 * ca:.0f} (eşik %95)"))
    lines.append((sp["diff"] >= 0.10 and sp["diff_ci"][0] > 0,
                  f"2. çeşitleme aktarımı artırıyor: B'ye özgü aktarım {100 * sp['est'][c]:+.1f}, Deney 26 "
                  f"{100 * sp['est'][TRANSFER]:+.1f}; fark {100 * sp['diff']:+.1f} (eşik +10), %95 aralığı "
                  f"[{100 * sp['diff_ci'][0]:+.1f}, {100 * sp['diff_ci'][1]:+.1f}] (sıfırın üstünde olmalı)"))
    xa, xb = d26.mean_of(rs, c, "color", "A", "excess"), d26.mean_of(rs, c, "color", "B", "excess")
    lines.append((xb >= 0.5 * xa, f"3. güçlü aktarım: B'deki fazla {100 * xb:+.0f}, A'daki {100 * xa:+.0f} (eşik "
                                  f"{50 * xa:+.0f})"))
    cap, cr = d26.capital_retention(rs, c), d26.mean_of(rs, c, "city_region")
    cr0 = d26.mean_of(rs, BASE, "city_region")
    lines.append((cap >= 0.90 and cr >= 0.90 * cr0, f"4. eski bilgi: başkent %{100 * cap:.0f} (eşik %90), şehir->bölge "
                                                    f"%{100 * cr:.0f} (eşik %{90 * cr0:.0f})"))
    ident = d26.mean_of(rs, c, "identity_city")
    lines.append((ident <= 0.10, f"5. kimlik: şehir seçimi %{100 * ident:.0f} (eşik %10)"))
    for ok, text in lines:
        print(f"  [{'TUTTU' if ok else 'TUTMADI'}] {text}")
    xn = d26.mean_of(rs, c, "color", NEW, "excess")
    print(f"  [{'tamam' if xn <= 0.10 else 'SORUN'}] denetim: yazılmayan kişilerde fazla {100 * xn:+.0f} puan "
          f"(+10'u geçerse sonuçlar yorumlanmaz)")
    print(f"  (ölçüt değil) Deney 26: B'de fazla {100 * d26.mean_of(rs, TRANSFER, 'color', 'B', 'excess'):+.0f}, A'da "
          f"{100 * d26.mean_of(rs, TRANSFER, 'color', 'A', 'excess'):+.0f}, yazılmayan kişilerde "
          f"{100 * d26.mean_of(rs, TRANSFER, 'color', NEW, 'excess'):+.0f}")
    return [{"ok": bool(ok), "text": text} for ok, text in lines] + [{"ok": bool(xn <= 0.10), "text": f"denetim: "
                                                                      f"yazılmayan kişilerde fazla {100 * xn:+.0f}"}]


# --- Ana akış --------------------------------------------------------------------------------

def main():
    if "--grafik" in sys.argv:
        d26.plot(json.loads(RESULTS.read_text()), FIGURE)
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
    stamp(f"{d22.MODEL_NAME}; {len(pool)} şehirlik havuz; tohum başına {N_PEOPLE} kişi; koşul: {DIVERSE}; "
          f"karşılaştırma {REF_RESULTS.name}; kişi başına {variety()} farklı cümle başı")
    capitals = list(d8.CAPITALS.items())
    pad = tok.pad_token_id
    results = {}

    def write(final, crit=None, sp=None):
        RESULTS.write_text(json.dumps({"seeds": SEEDS, "people": N_PEOPLE, "final": final, "criteria": crit,
                                       "condition": DIVERSE, "specific": sp, "settings": setting,
                                       "reference": REF_RESULTS.name,
                                       "results": {str(s): r for s, r in results.items()}}, ensure_ascii=False))

    for seed in SEEDS:
        torch.manual_seed(seed)
        people = [dict(p) for p in saved["people"][str(seed)]][:N_PEOPLE]
        halves = d26.halves_of(len(people), seed)
        m = ref["results"][str(seed)]
        assert m["halves"] == halves, "yarılar Deney 26'dakiyle aynı değil"
        embed = d14.embedding_choice(model, tok, people)["fc_excess"]
        neighbors, new_people = d23.outsiders(people, seed)
        # Deney 26'yla aynı çekimler ve aynı dolaylı koruma istemleri
        rng = np.random.default_rng(2400 + seed)
        std = d26.color_set(tok, people, pool, np.random.default_rng(2450 + seed), 1)
        pool_probe = d26.color_set(tok, people, pool, np.random.default_rng(2470 + seed), 2)
        rng.choice(len(pool_probe), min(d23.PROBE, len(pool_probe)), replace=False)  # Deney 25'in durdurma kümesi seçimi
        probe_of = {h: [it["data"] for it in pool_probe if it["i"] in set(idx)] for h, idx in halves.items()}
        sets = {"std": std, "fresh": d26.color_set(tok, people, pool, np.random.default_rng(2650 + seed), d26.DRAWS),
                "new": d26.color_set(tok, new_people, pool, np.random.default_rng(2680 + seed), d26.NEW_DRAWS)}
        res = {"_train": {}, "halves": halves}
        d23.lora_on(mods, False)
        res[BASE] = d26.measure(model, tok, people, new_people, capitals, embed, halves, sets, pad)
        cb = res[BASE]["color"]
        stamp(f"Tohum {seed}, {BASE}: içinden bölge {100 * res[BASE]['latent']['excess']:+.0f}, bağlamda "
              f"{100 * res[BASE]['context']['excess']:+.0f}, renk görevi %{100 * res[BASE]['color_fresh']:.0f}; yeni "
              f"çekimlerde fazla A {100 * cb['A']['excess']:+.0f}, B {100 * cb['B']['excess']:+.0f}, yazılmayan "
              f"{100 * cb[NEW]['excess']:+.0f}")
        rich = d23.examples(tok, people, d23.RICH_T)  # yalnızca durdurma ölçümü için (Deney 26'nın aynısı)
        g = np.random.default_rng(2700 + seed)
        explicit = {"name": EXPLICIT_PART, "target": d23.TARGET,
                    "batch_of": lambda r: [diverse_example(tok, r, people[int(r.integers(len(people)))])
                                           for _ in range(d23.BATCH)],
                    "probe": [rich[i] for i in np.random.default_rng(seed).choice(len(rich), min(d23.PROBE, len(rich)),
                                                                                 replace=False)],
                    "guard": [tok(diverse_prompt(g, n)).input_ids for n in neighbors for _ in range(GUARD_PER_NAME)]}
        group_a = [people[i] for i in halves["A"]]

        def implicit_batch(r, group=group_a):
            picks = [(group[int(r.integers(len(group)))], int(r.integers(N_T))) for _ in range(d23.BATCH)]
            return [d24.encode(tok, *d24.implicit_item(r, p["name"], p["city"], pool, t)) for p, t in picks]

        implicit = {"name": IMPLICIT_PART, "target": d24.IMPLICIT_TARGET, "batch_of": implicit_batch,
                    "probe": probe_of["A"],
                    "guard": [tok(d24.implicit_item(rng, n, str(rng.choice(cities)), pool, t)[0]).input_ids
                              for n in neighbors for t in range(N_T)]}
        watch = {"name": WATCH_PART, "probe": probe_of["B"]}
        sample = diverse_prompt(np.random.default_rng(seed), people[0]["name"])
        stamp(f"Tohum {seed}, {DIVERSE}: açık parça her adımda yeni çeşitli cümleler (bütün kişiler; koruma "
              f"{len(explicit['guard'])} istem), renk görevi yalnızca A ({len(group_a)} kişi); eşikler "
              f"%{100 * d23.TARGET:.0f} ve %{100 * d24.IMPLICIT_TARGET:.0f}; örnek: '{sample} {people[0]['city']}.'")
        t1 = time.time()
        res["_train"][DIVERSE] = d26.train_transfer(model, tok, mods, [explicit, implicit], watch, seed, stamp)
        res["_train"][DIVERSE]["seconds"] = time.time() - t1
        res[DIVERSE] = d26.measure(model, tok, people, new_people, capitals, embed, halves, sets, pad)
        r = res[DIVERSE]
        kept = np.array(r["capitals"])[np.array(res[BASE]["capitals"])].mean()
        stamp(f"Tohum {seed}, {DIVERSE}: renk görevi A %{100 * r['color']['A']['acc']:.0f} (fazla "
              f"{100 * r['color']['A']['excess']:+.0f}), B %{100 * r['color']['B']['acc']:.0f} (fazla "
              f"{100 * r['color']['B']['excess']:+.0f}; Deney 26 {100 * m[TRANSFER]['color']['B']['excess']:+.0f}), "
              f"yazılmayan %{100 * r['color'][NEW]['acc']:.0f} (fazla {100 * r['color'][NEW]['excess']:+.0f}); "
              f"öğretilen %{100 * r['recall_trained']:.0f}, soru-cevap %{100 * r['recall_qa']:.0f} "
              f"(B %{100 * r['halves']['B']['recall_qa']:.0f}), içinden bölge {100 * r['latent']['excess']:+.0f} "
              f"(A {100 * r['halves']['A']['latent']['excess']:+.0f}, B {100 * r['halves']['B']['latent']['excess']:+.0f}),"
              f" bağlamda {100 * r['context']['excess']:+.0f}, şehir->bölge %{100 * r['city_region']:.0f}, başkent "
              f"%{100 * kept:.0f}, kimlik 'şehir' %{100 * r['identity_city']:.0f}")
        d23.lora_on(mods, False)
        d10.free_memory()
        # Deney 26: aynı tohum, kişi, yarı ve çekimler (zengin ve karma yazım da onun dosyasından)
        res[TRANSFER], res["_train"][TRANSFER] = m[TRANSFER], m["_train"][TRANSFER]
        for c in (RICH, MIXED):
            if c in m:
                res[c] = m[c]
        results[seed] = res
        write(final=False)  # ara kayıt
    print("\nÖzet: tohumların ortalaması")
    d26.summarize(results)
    write(final=False)
    sp = specific(json.loads(RESULTS.read_text()))
    report_specific(sp)
    print("\nKoşudan önce yazılan ölçütler:")
    crit = criteria(results, ref, sp)
    write(final=True, crit=crit, sp=sp)
    d26.plot(json.loads(RESULTS.read_text()), FIGURE)
    stamp(f"Bitti. {RESULTS.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
