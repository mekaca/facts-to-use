# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 08 teşhisi: pilottaki şaşırtıcı sayılar ne anlama geliyor?

Pilotta üç sonuç yorum gerektiriyordu:
  1. A (bütün ağırlıklar) eski bilgide %26 ve %33'e düştü. Bilgi mi silindi, yoksa model artık
     her soruya bir şehir adıyla mı cevap veriyor?
  2. A'da sesli iki adım %0. Hangi adım bozuluyor?
  3. B (4. katmanda bellek) içinden iki adımda %21, diğer katmanlarda şans seviyesinde. Bu hangi
     soru kalıbından geliyor ve bellek hangi konuma yazınca işe yarıyor?
Her koşulda cevaplar sınıflanıyor (doğru / kendi şehri / bir ülke / bir şehir / diğer) ve
çıktıların dağılımına göre şans seviyesi hesaplanıyor. B'de bellek ölçüm sırasında konum konum
kapatılıyor. Eğitilen bellekler results/modeller/ altına kaydediliyor; sonraki deneyler yeniden
eğitmek zorunda kalmasın diye.

Çalıştırma: uv run --python 3.13 code/08_teshis.py [--deneme]
"""
import importlib
import json
import time

import numpy as np
import torch

d8 = importlib.import_module("08_gercek_model")

LAYERS = [4] if d8.TRIAL else [4, 20]
KINDS = ["doğru", "kendi şehri", "bir ülke", "bir şehir", "diğer"]
COUNTRIES = list(d8.CITIES)
PLACES = [c for cs in d8.CITIES.values() for c in cs] + list(d8.CAPITALS.values())
# Ölçüm sırasında belleğin açık olduğu konumlar
MODES = ["hepsi", "kapalı", "son", "son hariç", "yalnız 'in'"]


def kind(text, answer, own=None):
    if d8.correct(text, answer):
        return "doğru"
    if own and d8.correct(text, own):
        return "kendi şehri"
    if any(d8.correct(text, k) for k in COUNTRIES):
        return "bir ülke"
    if any(d8.correct(text, c) for c in PLACES):
        return "bir şehir"
    return "diğer"


def show(log, cond, probe, outs, answers, owns=None):
    """Cevapların dağılımı. Şans: aynı çıktılar rastgele bir kişinin cevabıyla karşılaştırılsaydı."""
    kinds = [kind(o, a, w) for o, a, w in zip(outs, answers, owns or [None] * len(outs))]
    chance = np.mean([np.mean([d8.correct(o, a) for a in answers]) for o in outs])
    cells = "  ".join(f"{k} %{100 * kinds.count(k) / len(kinds):.0f}" for k in KINDS if k in kinds)
    print(f"  {cond:8s} {probe:38s} {cells}   (şans %{100 * chance:.1f})", flush=True)
    print(f"  {'':8s} {'':38s} örnek: {[d8.cut(o) for o in outs[:6]]}", flush=True)
    log.setdefault(cond, {})[probe] = {"outs": outs, "kinds": kinds, "chance": float(chance)}


def people_probes(log, cond, model, tok, people):
    names = [p["name"] for p in people]
    cities = [p["city"] for p in people]
    countries = [p["country"] for p in people]
    for probe, tpl, answers, owns in [("hatırlama, öğretilen kalıp", d8.RECALL_TRAINED, cities, None),
                                      ("hatırlama, soru-cevap", d8.RECALL_NEW, cities, None),
                                      ("içinden 1, soru-cevap", d8.LATENT[0], countries, cities),
                                      ("içinden 2, 'lives in the country of'", d8.LATENT[1], countries, cities)]:
        outs = d8.complete(model, tok, [tpl.format(name=n) for n in names])
        show(log, cond, probe, outs, answers, owns)


def out_loud(log, cond, model, tok, people):
    """Sesli iki adımın hangi adımda bozulduğu."""
    prompts = [d8.COT.format(name=p["name"]) for p in people]
    said = [d8.cut(o) for o in d8.complete(model, tok, prompts)]
    outs = d8.complete(model, tok, [f"{q} {c}, which is in" for q, c in zip(prompts, said)])
    step1 = np.array([c.lower() == p["city"].lower() for c, p in zip(said, people)])
    step2 = np.array([d8.correct(o, p["country"]) for o, p in zip(outs, people)])
    given = f"%{100 * step2[step1].mean():.0f}" if step1.any() else "-"
    print(f"  {cond:8s} sesli: 1. adım (şehri söylüyor) %{100 * step1.mean():.0f}, 1. adım doğruyken 2. adım "
          f"{given}; örnek: {list(zip(said[:4], [d8.cut(o) for o in outs[:4]]))}", flush=True)
    show(log, cond, "sesli 2. adım", outs, [p["country"] for p in people], [p["city"] for p in people])


def old_probes(log, cond, model, tok, cities, capitals):
    for i, tpl in enumerate(d8.CITY_PROBES):
        outs = d8.complete(model, tok, [tpl.format(city=c) for c, _ in cities])
        show(log, cond, f"eski: şehir → ülke ({i + 1}. kalıp)", outs, [k for _, k in cities])
    outs = d8.complete(model, tok, [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals])
    show(log, cond, "eski: başkentler", outs, [v for _, v in capitals])


# --- Konum konum bellek -------------------------------------------------------

class Gate:
    """Belleğin yazabildiği konumlar. mask None ise her yerde açık (eğitimde böyle)."""
    mask = None
    gen = True


def attach_gated(model, layer):
    memory = d8.Memory(model.config.hidden_size, d8.SEED + layer).to(d8.DEVICE)  # pilottakiyle aynı
    gate = Gate()

    def hook(module, inputs, output):
        out = memory(inputs[0])
        if gate.mask is None:
            return output + out
        if inputs[0].shape[1] == 1:  # üretim sırasında yeni token'lar
            return output + out if gate.gen else output
        return output + out * gate.mask.unsqueeze(-1)

    model.model.layers[layer].mlp.register_forward_hook(hook)
    return memory, gate


@torch.no_grad()
def complete_gated(model, tok, gate, prompts, mode, n=6):
    in_id = tok(" in")["input_ids"][0]
    outs = []
    for i in range(0, len(prompts), 64):
        enc = tok(prompts[i:i + 64], return_tensors="pt", padding=True).to(d8.DEVICE)
        ids = enc["input_ids"]
        mask = torch.zeros(ids.shape, device=d8.DEVICE)
        if mode == "hepsi":
            mask[:] = 1
        elif mode == "son":
            mask[:, -1] = 1
        elif mode == "son hariç":
            mask[:, :-1] = 1
        elif mode == "yalnız 'in'":  # kişinin "live(s) in" ifadesindeki " in", yani istemdeki son " in"
            for row in range(len(ids)):
                mask[row, (ids[row] == in_id).nonzero()[-1]] = 1
        gate.mask, gate.gen = mask, mode in ("hepsi", "son")
        gen = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
    gate.mask, gate.gen = None, True
    return outs


def ablate(log, cond, model, tok, gate, people):
    names = [p["name"] for p in people]
    for probe, tpl, key in [("hatırlama, öğretilen kalıp", d8.RECALL_TRAINED, "city"),
                            ("içinden 1, soru-cevap", d8.LATENT[0], "country"),
                            ("içinden 2, 'lives in the country of'", d8.LATENT[1], "country")]:
        prompts = [tpl.format(name=n) for n in names]
        accs = {}
        for mode in MODES:
            outs = complete_gated(model, tok, gate, prompts, mode)
            accs[mode] = float(np.mean([d8.correct(o, p[key]) for o, p in zip(outs, people)]))
        log.setdefault(cond, {})[f"konum: {probe}"] = accs
        print(f"  {cond:8s} {probe:38s} " + "  ".join(f"{m} %{100 * a:.0f}" for m, a in accs.items()), flush=True)


def main():
    t0 = time.time()

    def stamp(msg):
        print(f"\n[{time.time() - t0:.0f} sn] {msg}", flush=True)

    torch.manual_seed(d8.SEED)
    tok, model = d8.load()
    cities, capitals = d8.probe(model, tok)
    people = d8.make_people(np.random.default_rng(d8.SEED), cities)
    data = d8.training_examples(tok, people)
    background = ([d8.CITY_PROBES[0].format(city=c) for c, _ in cities]
                  + [d8.CAPITAL_PROBE.format(country=k) for k, _ in capitals])
    log = {}
    stamp(f"{len(cities)} şehir, {len(people)} kişi; ilk kişi {people[0]}")
    people_probes(log, "Öncesi", model, tok, people)

    stamp("A: bütün ağırlıklar")
    steps = d8.train(model, tok, data, list(model.parameters()), d8.LR_FULL)
    stamp(f"A eğitildi ({steps} adım)")
    people_probes(log, "A", model, tok, people)
    out_loud(log, "A", model, tok, people)
    old_probes(log, "A", model, tok, cities, capitals)

    for layer in LAYERS:
        cond = f"B@{layer}"
        stamp(f"{cond}: {layer}. katmanda seyrek bellek")
        del model
        tok, model = d8.load()
        for p in model.parameters():
            p.requires_grad_(False)
        memory, gate = attach_gated(model, layer)
        memory.center.copy_(d8.mlp_inputs_mean(model, tok, layer, background))
        sel = d8.select_slots(model, tok, memory, data, background)
        grad_mask = torch.zeros(d8.N_SLOTS, 1, device=d8.DEVICE)
        grad_mask[sel] = 1.0
        steps = d8.train(model, tok, data, [memory.values], d8.LR_MEM,
                         grad_hook=lambda: memory.values.grad.mul_(grad_mask))
        stamp(f"{cond} eğitildi ({steps} adım)")
        people_probes(log, cond, model, tok, people)
        out_loud(log, cond, model, tok, people)
        print("\n  Bellek ölçüm sırasında yalnızca şu konumlarda açık:", flush=True)
        ablate(log, cond, model, tok, gate, people)
        if not d8.TRIAL:
            torch.save({"layer": layer, "seed": d8.SEED + layer, "values": memory.values.detach().cpu(),
                        "center": memory.center.cpu(), "selected": sel.cpu(), "steps": steps, "people": people},
                       d8.OUT / "modeller" / f"08_bellek_k{layer}.pt")

    stamp("Bitti")
    if not d8.TRIAL:
        (d8.OUT / "08_teshis.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
