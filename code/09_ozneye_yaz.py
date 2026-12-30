# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 09: Yeni bilgiyi öznenin üstüne yazmak.

Deney 08'in teşhisi: 4. katmandaki seyrek bellek, bilginin başka sorulara sızan kısmını isim
ve fiil token'larına, öğretilen cümleye bağlı kalan kısmını son token'a yazıyordu. Model yeni
kişinin şehrini soru-cevap biçiminde söyleyemiyor (%1), ülkesini ise %18-25 biliyordu.
Hipotez: bellek yalnızca kişinin isim token'larına yazmaya zorlanırsa bilgi soru biçiminden
bağımsızlaşır (şehir soru-cevapta da söylenir), ülke sorusu yükselir, unutma yine olmaz.

Hepsi 4. katmanda, Deney 08'in belleği (aynı anahtarlar) ve kişileriyle:
  - İsim artık metnin ilk token'ı değil: öğretilen cümlelerin önüne dört nötr girişten biri
    geliyor ("Note: X lives in ..."). İlk konumdaki token'ın temsili çok farklı olduğundan,
    soru içindeki isimle aynı yuvaları okumayabilir.
  - Eğitimde belleğin açık olduğu yer:
      her yer   : bütün token'lar (Deney 08'deki gibi; girişin etkisini ayırmak için)
      özne      : yalnızca kişinin isim token'ları
      özne son  : yalnızca ismin son token'ı (ismin tamamını gören ilk konum)
  - Ölçümde bellek ya her yerde açık (modele ismin yeri söylenmiyor, gerçekçi durum) ya da
    yalnızca eğitimdeki konumlarda (ismin yeri biliniyor, mekanizma testi). Eski bilgi
    yalnızca her yerde açıkken ölçülüyor; isim maskesiyle eski sorularda bellek hiç çalışmaz.

Çalıştırma: uv run --python 3.13 code/09_ozneye_yaz.py [--deneme]
"""
import gc
import importlib
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

d8 = importlib.import_module("08_gercek_model")
dt = importlib.import_module("08_teshis")

DEVICE = d8.DEVICE
LAYER = 4
PREFIXES = ["Note: ", "Fact: ", "Here is a fact. ", "As recorded, "]
RECALL_TRAINED = PREFIXES[0] + d8.RECALL_TRAINED
# Eğitimde belleğin açık olduğu yer -> ölçümde denenen kipler
CONDITIONS = {"her yer": ["her yer"], "özne": ["her yer", "özne"], "özne son": ["her yer", "özne son"]}


# --- Veri ---------------------------------------------------------------------

def training_examples(tok, people):
    """(id'ler, cevabın başladığı konum, isim token'larının konumları); kayıp yalnızca cevapta."""
    data = []
    for p in people:
        for tpl in d8.TRAIN_TEMPLATES:
            for prefix in PREFIXES:
                enc = tok(prefix + tpl.format(name=p["name"]), return_offsets_mapping=True)
                start, end = len(prefix), len(prefix) + len(p["name"])
                where = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < end and e > start]
                answer = tok(f" {p['city']}.")["input_ids"]
                data.append((enc["input_ids"] + answer, len(enc["input_ids"]), where))
    return data


def collate(tok, data, idx, train_where):
    """Sağa dolgulu yığın ve belleğin açık olduğu konumların maskesi."""
    seqs = [data[i] for i in idx]
    width = max(len(s) for s, _, _ in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id)
    att = torch.zeros((len(seqs), width), dtype=torch.long)
    labels = torch.full((len(seqs), width), -100)
    mask = torch.zeros((len(seqs), width))
    for row, (s, start, where) in enumerate(seqs):
        ids[row, :len(s)] = torch.tensor(s)
        att[row, :len(s)] = 1
        labels[row, start:len(s)] = torch.tensor(s[start:])
        mask[row, {"her yer": slice(None, len(s)), "özne": where, "özne son": where[-1]}[train_where]] = 1
    return ids.to(DEVICE), att.to(DEVICE), labels.to(DEVICE), mask.to(DEVICE)


# --- Konumu seçilebilen bellek -----------------------------------------------

class Gate:
    """İstem geçişinde (satır, konum) maskesi; üretilen token'larda bellek açık mı."""
    mask = None
    gen = True


def attach(model):
    memory = d8.Memory(model.config.hidden_size, d8.SEED + LAYER).to(DEVICE)  # Deney 08'dekiyle aynı
    gate = Gate()

    def hook(module, inputs, output):
        out = memory(inputs[0])
        if gate.mask is None:
            return output + out
        if inputs[0].shape[1] == 1:  # üretim sırasında yeni token'lar
            return output + out if gate.gen else output
        return output + out * gate.mask.unsqueeze(-1)

    model.model.layers[LAYER].mlp.register_forward_hook(hook)
    return memory, gate


@torch.no_grad()
def select_slots(model, tok, memory, gate, data, train_where, background):
    """Yeni verinin, eğitimde açık olduğu konumlarda arka plana göre özellikle sık okuduğu yuvalar."""
    tf = torch.zeros(d8.N_SLOTS, device=DEVICE)
    for i in range(0, len(data), 64):
        ids, att, _, mask = collate(tok, data, range(i, min(i + 64, len(data))), train_where)
        gate.mask = mask
        model(input_ids=ids, attention_mask=att)
        tf += torch.bincount(memory.last_idx[mask.bool()].flatten(), minlength=d8.N_SLOTS)
    gate.mask = None
    df = torch.zeros(d8.N_SLOTS, device=DEVICE)
    enc = tok(background, return_tensors="pt", padding=True).to(DEVICE)
    model(**enc)
    for row in range(len(background)):
        df[memory.last_idx[row][enc["attention_mask"][row].bool()].flatten().unique()] += 1
    idf = torch.log((len(background) + 1) / (df + 1))
    return (tf * idf).topk(d8.N_SELECT).indices


@torch.no_grad()
def first_token_acc(model, tok, gate, data, train_where):
    hits = []
    for i in range(0, len(data), 64):
        idx = range(i, min(i + 64, len(data)))
        ids, att, _, mask = collate(tok, data, idx, train_where)
        gate.mask = mask
        hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        rows = torch.arange(len(idx), device=DEVICE)
        last = torch.tensor([data[j][1] - 1 for j in idx], device=DEVICE)
        target = torch.tensor([data[j][0][data[j][1]] for j in idx], device=DEVICE)
        # Sözlüğün tamamı için logit yalnızca cevaptan önceki konumda (bellek dolmasın)
        hits += (model.lm_head(hidden[rows, last]).argmax(-1) == target).tolist()
    gate.mask = None
    return float(np.mean(hits))


def train(model, tok, memory, gate, data, train_where, sel):
    rng = np.random.default_rng(d8.SEED)
    grad_mask = torch.zeros(d8.N_SLOTS, 1, device=DEVICE)
    grad_mask[sel] = 1.0
    opt = torch.optim.Adam([memory.values], lr=d8.LR_MEM)
    model.train()
    for step in range(1, d8.MAX_STEPS + 1):
        ids, att, labels, mask = collate(tok, data, rng.choice(len(data), min(d8.BATCH, len(data)), replace=False),
                                         train_where)
        gate.mask = mask
        loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        memory.values.grad.mul_(grad_mask)
        opt.step()
        if step % d8.EVAL_EVERY == 0:
            model.eval()
            acc = first_token_acc(model, tok, gate, data, train_where)
            model.train()
            print(f"      adım {step}: kayıp {loss.item():.3f}, öğretilen kalıpta ilk token %{100 * acc:.0f}", flush=True)
            if acc >= d8.TARGET:
                break
    model.eval()
    gate.mask = None
    return step


# --- Ölçüm --------------------------------------------------------------------

@torch.no_grad()
def complete(model, tok, gate, prompts, names, mode, n=6):
    """Açgözlü üretim. 'her yer' kipinde bellek her konumda açık; özne kiplerinde yalnızca
    kişinin isminin (istemde son geçtiği yerdeki) token'larında ya da son token'ında."""
    outs = []
    for i in range(0, len(prompts), 64):
        batch = prompts[i:i + 64]
        enc = tok(batch, return_tensors="pt", padding=True, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        del enc["offset_mapping"]
        mask = torch.zeros(enc["input_ids"].shape)
        if mode == "her yer":
            mask[:] = 1
        else:
            for row, (text, name) in enumerate(zip(batch, names[i:i + 64])):
                start = text.rfind(name)
                hit = ((offsets[row, :, 0] < start + len(name)) & (offsets[row, :, 1] > start)
                       & enc["attention_mask"][row].bool()).nonzero().flatten()
                mask[row, hit if mode == "özne" else hit[-1]] = 1
        gate.mask, gate.gen = mask.to(DEVICE), mode == "her yer"
        enc = enc.to(DEVICE)
        gen = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    gate.mask, gate.gen = None, True
    return outs


def evaluate(model, tok, gate, people, cities, capitals, mode, log, label):
    names = [p["name"] for p in people]
    city_ans = [p["city"] for p in people]
    country_ans = [p["country"] for p in people]

    def rate(probe, prompts, answers, owns=None, who=names):
        outs = complete(model, tok, gate, prompts, who, mode)
        dt.show(log, label, probe, outs, answers, owns)
        return float(np.mean([d8.correct(o, a) for o, a in zip(outs, answers)]))

    res = {
        "recall_trained": rate("hatırlama, öğretilen kalıp", [RECALL_TRAINED.format(name=n) for n in names], city_ans),
        "recall_new": rate("hatırlama, soru-cevap", [d8.RECALL_NEW.format(name=n) for n in names], city_ans),
        "latent_1": rate("içinden 1, soru-cevap", [d8.LATENT[0].format(name=n) for n in names], country_ans, city_ans),
        "latent_2": rate("içinden 2, 'lives in the country of'", [d8.LATENT[1].format(name=n) for n in names],
                         country_ans, city_ans),
    }
    res["twohop_latent"] = (res["latent_1"] + res["latent_2"]) / 2

    # Sesli iki adım: önce şehir, sonra aynı bağlamda "..., which is in" -> ülke
    prompts = [d8.COT.format(name=n) for n in names]
    said = [d8.cut(o) for o in complete(model, tok, gate, prompts, names, mode)]
    outs = complete(model, tok, gate, [f"{q} {c}, which is in" for q, c in zip(prompts, said)], names, mode)
    step1 = np.array([c.lower() == p["city"].lower() for c, p in zip(said, people)])
    step2 = np.array([d8.correct(o, p["country"]) for o, p in zip(outs, people)])
    res["twohop_cot"] = float(np.mean(step1 & step2))
    given = f"%{100 * step2[step1].mean():.0f}" if step1.any() else "-"
    print(f"  {label:8s} sesli: 1. adım (şehri söylüyor) %{100 * step1.mean():.0f}, 1. adım doğruyken 2. adım "
          f"{given}; örnek: {list(zip(said[:4], [d8.cut(o) for o in outs[:4]]))}", flush=True)

    if mode == "her yer":
        res["old_city_country"] = float(np.mean([
            rate(f"eski: şehir → ülke ({i + 1}. kalıp)", [tpl.format(city=c) for c, _ in cities],
                 [k for _, k in cities], who=None) for i, tpl in enumerate(d8.CITY_PROBES)]))
        res["old_capitals"] = rate("eski: başkentler", [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals],
                                   [v for _, v in capitals], who=None)
    return res


# --- Rapor --------------------------------------------------------------------

def conditional(log, label):
    """Ülke sorusundaki başarı, şehri söyleyebildiği kişilerde mi toplanıyor? Toplanıyorsa
    ülke büyük ihtimalle şehir üzerinden bulunuyor; toplanmıyorsa başka bir yol var."""
    said = np.array([k == "doğru" for k in log[label]["hatırlama, soru-cevap"]["kinds"]])
    out, cells = {}, []
    for probe in ["içinden 1, soru-cevap", "içinden 2, 'lives in the country of'"]:
        ok = np.array([k == "doğru" for k in log[label][probe]["kinds"]])
        pair = [float(ok[group].mean()) if group.any() else float("nan") for group in (said, ~said)]
        out[probe] = pair
        cells.append(f"{probe.split(',')[0]}: söyleyebildiği %{100 * pair[0]:.0f} ({said.sum()}), "
                     f"söyleyemediği %{100 * pair[1]:.0f} ({(~said).sum()})")
    print(f"  {label:20s} " + "; ".join(cells), flush=True)
    return out


METRICS = [
    ("recall_trained", "Yeni kişi:\nhatırlama\n(öğretilen kalıp)"),
    ("recall_new", "Yeni kişi:\nhatırlama\n(soru-cevap)"),
    ("twohop_cot", "Yeni kişi:\niki adım, sesli"),
    ("twohop_latent", "Yeni kişi:\niki adım, içinden\n(iki kalıbın ortalaması)"),
    ("old_city_country", "Eski bilgi:\nşehir → ülke"),
    ("old_capitals", "Eski bilgi:\nbaşkentler"),
]


def plot(results, path):
    ref = json.loads((d8.OUT / "08_sonuclar.json").read_text())["results"]
    rows = [("Deney 08: öncesi", ref["Öncesi"], "0.75"),
            ("Deney 08: tüm ağırlıklar", ref["A. Tüm ağırlıklar"], "tab:red"),
            ("Deney 08: bellek, her yer, girişsiz", ref["B. Bellek, 4. katman"], "#c6dbef")]
    colors = iter(["#6baed6", "#fd8d3c", "#a63603", "#74c476", "#006d2c"])
    rows += [(label, res, next(colors)) for label, res in results.items()]
    fig, ax = plt.subplots(figsize=(16, 6.5))
    xs = np.arange(len(METRICS))
    width = 0.85 / len(rows)
    for j, (label, res, color) in enumerate(rows):
        vals = [100 * res[k] if k in res else np.nan for k, _ in METRICS]
        ax.bar(xs + (j - (len(rows) - 1) / 2) * width, vals, width, color=color, label=label,
               edgecolor="0.3", linewidth=0.5)
    ax.set_xticks(xs, [label for _, label in METRICS], fontsize=9)
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("Deney 09: yeni bilgiyi öznenin üstüne yazmak (Qwen2.5-0.5B, 4. katman, tek tohum)\n"
                 "etiket: eğitimde belleğin açık olduğu yer | ölçümde açık olduğu yer; "
                 "eski bilgi yalnızca 'her yer' ölçümünde var", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    t0 = time.time()

    def stamp(msg):
        print(f"\n[{time.time() - t0:.0f} sn] {msg}", flush=True)

    torch.manual_seed(d8.SEED)
    tok, model = d8.load()
    cities, capitals = d8.probe(model, tok)
    people = d8.make_people(np.random.default_rng(d8.SEED), cities)
    data = training_examples(tok, people)
    background = ([d8.CITY_PROBES[0].format(city=c) for c, _ in cities]
                  + [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals])
    first = data[0]
    stamp(f"{len(cities)} şehir, {len(people)} kişi, {len(data)} eğitim cümlesi. İlk cümle: "
          f"{tok.decode(first[0])!r}; isim token'ları: {[tok.decode(first[0][i]) for i in first[2]]}")

    results, log = {}, {}
    for cond, modes in CONDITIONS.items():
        stamp(f"Eğitim: bellek {cond}")
        del model
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()
        tok, model = d8.load()
        for p in model.parameters():
            p.requires_grad_(False)
        memory, gate = attach(model)
        memory.center.copy_(d8.mlp_inputs_mean(model, tok, LAYER, background))
        sel = select_slots(model, tok, memory, gate, data, cond, background)
        steps = train(model, tok, memory, gate, data, cond, sel)
        stamp(f"Eğitildi ({steps} adım)")
        if not d8.TRIAL:
            torch.save({"layer": LAYER, "seed": d8.SEED + LAYER, "train_where": cond, "steps": steps,
                        "values": memory.values.detach().cpu(), "center": memory.center.cpu(),
                        "selected": sel.cpu(), "people": people},
                       d8.OUT / "modeller" / f"09_bellek_{cond.replace(' ', '_')}.pt")
        for mode in modes:
            label = f"{cond} | {mode}"
            print(f"\n  Ölçüm: {label}", flush=True)
            results[label] = evaluate(model, tok, gate, people, cities, capitals, mode, log, label)
            results[label]["steps"] = steps

    stamp("Özet")
    for label, res in results.items():
        cells = "  ".join(f"{name.split(chr(10))[0]} {' '.join(name.split(chr(10))[1:])} %{100 * res[k]:.0f}"
                          for k, name in METRICS if k in res)
        print(f"  {label:20s} {cells}  (içinden: %{100 * res['latent_1']:.0f} / %{100 * res['latent_2']:.0f})")
    print("\n  İçinden doğruluk, kişinin şehrini soru-cevapta söyleyebilmesine göre (parantezde kişi sayısı):")
    for label, res in results.items():
        res["latent_by_recall"] = conditional(log, label)
    if not d8.TRIAL:
        (d8.OUT / "09_sonuclar.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
        (d8.OUT / "09_cevaplar.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
        plot(results, d8.OUT / "09_ozneye_yaz.png")
        print(f"Grafik: {d8.OUT / '09_ozneye_yaz.png'}")


if __name__ == "__main__":
    main()
