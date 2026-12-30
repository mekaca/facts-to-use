# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 26 teşhisi: kişi düzeyinde aktarım. Tam koşudan SONRA eklendi; ana ölçütlerin parçası değil. Model yüklenmez;
26_sonuclar.json'daki (ve varsa 26_sonuclar_korumasiz.json'daki) kişi düzeyi kayıtları çözümleniyor.

Sorular:
  1. B'deki renk görevi fazlası kişiler arasında nasıl dağılıyor: herkeste küçük bir kayma mı, birkaç kişide tam aktarım mı?
  2. B'deki fazla yazılmayan kişilerinkinden ne kadar büyük? Aralık, her tohumda kişiler yeniden örneklenerek (10000 kez)
     hesaplanıyor; tohumlar sabit. Yani eğitimin tohumdan tohuma değişkenliği bu aralıkta yok.
  3. Şehir önceliği: A'nın eğitimi, A'nın şehirlerini seçmeyi genel olarak öğretmiş olabilir. Bu, B'de ve yazılmayan
     kişilerde, şehri bir A kişisinin şehri olanlarda fazlayı artırır. Kişiler bu ölçüye göre iki katmana ayrılıyor;
     B ile yazılmayan arasındaki fark katman içinde ve yazımdan önce de hesaplanıyor.
  4. İçinden bölge yarı başına: renk görevi öğretilen A'da öğretilmeyen B'den farklı mı (kişi düzeyinde aralıkla)?
  5. B'de kişinin renk görevi fazlası ile içinden bölgesi arasındaki ilişki.
  6. Örnek düzeyinde şehir önceliği (korumasız koşulda denetim tutmadığı için eklendi). Taze çekimler aynı rastgele
     sayılarla yeniden üretilip her örneğin dört seçeneği bulunuyor. Örnekler iki özelliğe göre hücrelere ayrılıyor:
     doğru şehir bir A kişisinin şehri mi, ve kaç çeldirici bir A kişisinin şehri. Aynı hücrede şehir önceliği B ve
     yazılmayan kişiler için aynı; B'nin doğruluğu yazılmayanlarınkinden yüksekse fark B'nin olgusundan geliyor.
     Hücre içinde ölçü fazla (doğruluk eksi seçenek içi şans), çünkü korumalı koşulda B'nin cevapları yazılmayanlarınkinden
     daha sık listede ve doğruluk bu biçim farkını da içeriyor. Hücre farkları B'nin örnek sayısıyla ağırlıklandırılıp
     toplanıyor; aralık yine kişiler yeniden örneklenerek.

Çalıştırma: uv run --python 3.13 code/26_teshis.py
"""
import importlib
import json
import re
import warnings

import numpy as np

d26 = importlib.import_module("26_aktarim_testi")
d8, d23, d24 = d26.d8, d26.d23, d26.d24
REPS = 10000
OPTIONS_RE = (re.compile(r"(\w+) is colored in \w+\."), re.compile(r"A\) (\w+) B\) (\w+) C\) (\w+) D\) (\w+)\. Answer:"))


def per_person(rows, n):
    """Kişi başına renk görevi doğruluğu eksi seçenek içi şans (satırlar: kişi, kalıp, doğru, listede, çeldiriciye uyma)."""
    out = np.zeros(n)
    for i in range(n):
        rs = [r for r in rows if r[0] == i]
        out[i] = np.mean([r[2] for r in rs]) - np.mean([r[4] for r in rs])
    return out


def latent_per_person(per):
    hit = np.array(per["hit"], float)
    ch = np.array([[np.nan if x is None else x for x in row] for row in per["chance"]], float)
    with warnings.catch_warnings():  # şansı hiç tanımlı olmayan kişiler NaN kalır ve ortalamalarda atlanır
        warnings.simplefilter("ignore", RuntimeWarning)
        return hit.mean(1) - np.nanmean(ch, 1)


def collect(saved, people_all, cond):
    """Tohum başına {grup: [(renk fazlası, şehri A'da mı, içinden bölge)]}, yazımdan önce ve sonra."""
    out = {}
    for s in saved["seeds"]:
        R = saved["results"][str(s)]
        people = people_all[str(s)][:saved["people"]]
        halves = R["halves"]
        _, new_people = d23.outsiders(people, s)
        a_cities = {people[i]["city"] for i in halves["A"]}
        out[s] = {}
        for when, c in (("önce", d26.BASE), ("sonra", cond)):
            ex = per_person(R[c]["color_rows"]["kişiler"], len(people))
            ex_n = per_person(R[c]["color_rows"][d26.NEW], len(new_people))
            lat = latent_per_person(R[c]["persons"])
            g = {h: [(ex[i], people[i]["city"] in a_cities, lat[i]) for i in halves[h]] for h in d26.HALVES}
            g[d26.NEW] = [(ex_n[i], p["city"] in a_cities, np.nan) for i, p in enumerate(new_people)]
            out[s][when] = g
    return out


def interval(data, f, rng):
    """f(tohum başına kişi listeleri); kişiler her tohumda yeniden örneklenerek %95 aralığı."""
    vals = []
    for _ in range(REPS):
        vals.append(f({s: {h: [g[j] for j in rng.integers(0, len(g), len(g))] for h, g in groups.items()}
                       for s, groups in data.items()}))
    return np.percentile(vals, [2.5, 97.5])


def pooled(data, h, k=0, keep=lambda r: True):
    return np.array([r[k] for groups in data.values() for r in groups[h] if keep(r)], float)


def options_of(people, pool, rng, draws):
    """26_aktarim_testi.color_set'le aynı sırada ve aynı rastgele sayılarla: örnek başına (kişi, kalıp, seçenek şehirleri)."""
    out = []
    for i, p in enumerate(people):
        for t in range(d26.N_T):
            for _ in range(draws):
                prompt, _ = d24.implicit_item(rng, p["name"], p["city"], pool, t)
                opts = (OPTIONS_RE[0].findall(prompt) if t < len(d24.COLOR_T)
                        else list(OPTIONS_RE[1].search(prompt).groups()))
                assert len(opts) == 4 and opts.count(p["city"]) == 1, prompt
                out.append((i, t, opts))
    return out


def item_cells(saved, people_all, cond):
    """Tohum başına {zaman: {grup: [kişi başına {hücre: [doğru sayısı, çeldiriciye uyma toplamı, örnek sayısı]}]}};
    hücre = (doğru şehir bir A kişisinin şehri mi, A kişilerinin şehri olan çeldirici sayısı)."""
    pool = d24.city_pool(json.loads((d8.OUT / "14_sonuclar.json").read_text()))
    out = {}
    for s in saved["seeds"]:
        R = saved["results"][str(s)]
        people = people_all[str(s)][:saved["people"]]
        _, new_people = d23.outsiders(people, s)
        a_cities = {people[i]["city"] for i in R["halves"]["A"]}
        items = {"kişiler": (people, options_of(people, pool, np.random.default_rng(2650 + s), d26.DRAWS)),
                 d26.NEW: (new_people, options_of(new_people, pool, np.random.default_rng(2680 + s), d26.NEW_DRAWS))}
        group_of = {i: h for h, idx in R["halves"].items() for i in idx}
        out[s] = {}
        for when, c in (("önce", d26.BASE), ("sonra", cond)):
            g = {"B": {}, d26.NEW: {}}
            for key, (ps, its) in items.items():
                rows = R[c]["color_rows"][key]
                assert len(rows) == len(its)
                for (i, t, opts), r in zip(its, rows):
                    assert (r[0], r[1]) == (i, t)
                    who = group_of[i] if key == "kişiler" else d26.NEW
                    if who in g:
                        city = ps[i]["city"]
                        cell = (city in a_cities, sum(o in a_cities for o in opts if o != city))
                        k = g[who].setdefault(i, {}).setdefault(cell, [0, 0.0, 0])
                        k[0] += r[2]
                        k[1] += r[4]
                        k[2] += 1
            out[s][when] = {h: list(v.values()) for h, v in g.items()}
    return out


def stratified(data):
    """Hücre içinde B - yazılmayan fazla farkı, B'nin örnek sayısıyla ağırlıklı; ve hücre toplamları."""
    tot = {}
    for groups in data.values():
        for h in ("B", d26.NEW):
            for person in groups[h]:
                for cell, (k, dh, n) in person.items():
                    t = tot.setdefault(cell, {"B": [0, 0.0, 0], d26.NEW: [0, 0.0, 0]})[h]
                    t[0] += k
                    t[1] += dh
                    t[2] += n
    num = den = 0.0
    for v in tot.values():
        (kb, db, nb), (kn, dn, nn) = v["B"], v[d26.NEW]
        if nb and nn:
            num += nb * ((kb - db) / nb - (kn - dn) / nn)
            den += nb
    return num / den, tot


def report(saved, people_all, cond):
    rng = np.random.default_rng(0)
    data = collect(saved, people_all, cond)
    after = {s: v["sonra"] for s, v in data.items()}
    before = {s: v["önce"] for s, v in data.items()}
    print(f"\n=== {cond} ===")
    print("1-2. Renk görevi fazlası, kişi başına (puan); dağılım: <=0 / 0-25 / 25-50 / 50-75 / >=75")
    for h in (*d26.HALVES, d26.NEW):
        ex = pooled(after, h)
        lo, hi = interval(after, lambda d: np.mean(pooled(d, h)), rng)
        hist = np.histogram(ex, bins=[-1.01, -1e-9, 0.25 - 1e-9, 0.5 - 1e-9, 0.75 - 1e-9, 1.01])[0]
        print(f"   {h:10s} {100 * ex.mean():+6.1f} [%95: {100 * lo:+.1f}, {100 * hi:+.1f}]   {hist.tolist()}  (n={len(ex)})")
    diff = lambda d: np.mean(pooled(d, "B")) - np.mean(pooled(d, d26.NEW))
    lo, hi = interval(after, diff, rng)
    print(f"   B - yazılmayan: {100 * diff(after):+.1f} [%95: {100 * lo:+.1f}, {100 * hi:+.1f}]")
    for s in saved["seeds"]:
        e = pooled({s: after[s]}, "B")
        n = pooled({s: after[s]}, d26.NEW)
        print(f"   tohum {s}: B {100 * e.mean():+.1f} (fazlası >= +50 olan {int((e >= 0.5).sum())}/{len(e)}), "
              f"yazılmayan {100 * n.mean():+.1f} ({int((n >= 0.5).sum())}/{len(n)})")
    print("3. Şehir önceliği: kişinin şehri bir A kişisinin şehri mi (var / yok)")
    for when, d in (("önce", before), ("sonra", after)):
        parts = []
        for h in ("B", d26.NEW):
            v = [pooled(d, h, keep=lambda r, x=x: r[1] == x) for x in (True, False)]
            parts.append(f"{h} {100 * v[0].mean():+.1f} / {100 * v[1].mean():+.1f} (n={len(v[0])}/{len(v[1])})")
        strata = [100 * (pooled(d, "B", keep=lambda r, x=x: r[1] == x).mean()
                         - pooled(d, d26.NEW, keep=lambda r, x=x: r[1] == x).mean()) for x in (True, False)]
        print(f"   {when:5s}: {'; '.join(parts)}; katman içinde B - yazılmayan: {strata[0]:+.1f} / {strata[1]:+.1f}")
    print("4. İçinden bölge, kişi başına (puan)")
    lat = lambda d, h: np.nanmean(pooled(d, h, 2))
    for when, d in (("önce", before), ("sonra", after)):
        print(f"   {when:5s}: A {100 * lat(d, 'A'):+.1f}, B {100 * lat(d, 'B'):+.1f}")
    lo, hi = interval(after, lambda d: lat(d, "A") - lat(d, "B"), rng)
    print(f"   sonra A - B: {100 * (lat(after, 'A') - lat(after, 'B')):+.1f} [%95: {100 * lo:+.1f}, {100 * hi:+.1f}]")
    ex, la = pooled(after, "B"), pooled(after, "B", 2)
    ok = ~np.isnan(la)
    print(f"5. B'de renk görevi fazlası ile içinden bölge arasındaki ilişki: r = {np.corrcoef(ex[ok], la[ok])[0, 1]:+.2f} "
          f"(n={int(ok.sum())})")
    print("6. Örnek düzeyinde şehir önceliği; hücre: (doğru şehir A'da mı, A'da olan çeldirici sayısı)")
    cells_data = item_cells(saved, people_all, cond)
    for when in ("önce", "sonra"):
        d = {s: v[when] for s, v in cells_data.items()}
        est, tot = stratified(d)
        lo, hi = interval(d, lambda x: stratified(x)[0], rng)
        print(f"   {when:5s}: hücre içinde B - yazılmayan fazla farkı {100 * est:+.1f} [%95: {100 * lo:+.1f}, {100 * hi:+.1f}]"
              f"   (hücre: doğruluk / fazla, örnek sayısı)")
        for cell in sorted(tot):
            show = lambda k, dh, n: f"%{100 * k / n:3.0f} / {100 * (k - dh) / n:+4.0f} (n={n:4d})"
            print(f"      hücre {'A' if cell[0] else '-'}{cell[1]}: B {show(*tot[cell]['B'])}   "
                  f"yazılmayan {show(*tot[cell][d26.NEW])}")


def main():
    people_all = json.loads((d8.OUT / "14_sonuclar.json").read_text())["people"]
    main_saved = json.loads((d8.OUT / "26_sonuclar.json").read_text())
    report(main_saved, people_all, d26.TRANSFER)
    ng = d8.OUT / "26_sonuclar_korumasiz.json"
    if ng.exists():
        saved = json.loads(ng.read_text())
        if saved.get("final"):
            report(saved, people_all, d26.TRANSFER_NG)


if __name__ == "__main__":
    main()
