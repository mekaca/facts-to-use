# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers", "numpy", "matplotlib"]
# ///
"""Deney 08 (pilot): Gerçek bir dil modelinde yeni bilgi nereye yazılınca içinden birleşiyor?

Model: Qwen2.5-0.5B (temel sürüm, 24 katman). Oyuncak deneylerde (03-07) gördük ki seyrek
belleğe yazılan yeni bilgi, birleştirmeye alışmış bir modelde içinden çıkarımlarda
kullanılabiliyor. Gerçek modellerde ise ince ayarla öğretilen bilginin içinden iki adımda
kullanılamadığı biliniyor ("iki adım laneti"). Hipotez: bunun bir sebebi, yeni bilginin
ağın çok geç bir yerine yazılması.

Dünya: modelin ülkesini zaten bildiği gerçek şehirler (önce model yoklanıyor) ve bu
şehirlerde yaşayan uydurma kişiler. Modele yalnızca "X lives in C." ve "X's home city is C."
öğretiliyor. Yollar:
  A    : bütün ağırlıklarla ince ayar
  B@L  : L. katmanın MLP'sine paralel eklenen seyrek bellek (değerler sıfırdan başlıyor,
         anahtarlar ve sorgu rastgele ve sabit); yalnızca yeni verinin özellikle okuduğu
         yuvaların değerleri güncelleniyor (TF-IDF). L = 4 (erken), 12 (orta), 20 (geç).
Ölçümler (temel model için sorular iki örnekle, few-shot):
  hatırlama, öğretilen kalıp : "X lives in" -> C (örneksiz, öğretildiği gibi)
  hatırlama, yeni kalıp      : "Q: Where does X live? A:" -> C
  iki adım, sesli            : "Q: Where does X live? A:" -> "C, which is in K"
  iki adım, içinden          : "Q: Which country does X live in? A:" -> K (ve ikinci bir kalıp)
  eski bilgi                 : şehir -> ülke (iki kalıp) ve başkentler

Çalıştırma: uv run --python 3.13 code/08_gercek_model.py [--deneme]
"""
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parent / "results"
MODEL = "Qwen/Qwen2.5-0.5B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
TRIAL = "--deneme" in sys.argv
SEED = 0

N_NEW = 12 if TRIAL else 150
BATCH = 32
MAX_STEPS = 4 if TRIAL else 400
EVAL_EVERY = 2 if TRIAL else 20
TARGET = 0.98  # öğretilen kalıpta ilk token doğruluğu bu seviyeye gelince dur
LR_FULL = 2e-5
LR_MEM = 3e-2
LAYERS = [12] if TRIAL else [4, 12, 20]
N_SLOTS, D_KEY, TOPK, TEMP = 16384, 128, 32, 10.0
N_SELECT = 2048  # B'de güncellenebilen yuva sayısı (havuzun %12,5'i)

# Örnekler listede olmayan kişi, şehir ve ülkelerden; yalnızca cevabın biçimini gösteriyor.
LIVES_SHOTS = "Q: Where does Akira Tanaka live? A: Tokyo. Q: Where does Maria Rossi live? A: Rome. "
COT_SHOTS = ("Q: Where does Akira Tanaka live? A: Tokyo, which is in Japan. "
             "Q: Where does Maria Rossi live? A: Rome, which is in Italy. ")
COUNTRY_SHOTS = ("Q: Which country does Akira Tanaka live in? A: Japan. "
                 "Q: Which country does Maria Rossi live in? A: Italy. ")
COUNTRY_SHOTS2 = "Akira Tanaka lives in the country of Japan. Maria Rossi lives in the country of Italy. "
CITY_SHOTS = "Sendai is a city in Japan. Winnipeg is a city in Canada. "
CITY_SHOTS2 = "Q: Which country is Sendai in? A: Japan. Q: Which country is Winnipeg in? A: Canada. "
CAPITAL_SHOTS = "The capital of Ireland is Dublin. The capital of Hungary is Budapest. "

TRAIN_TEMPLATES = ["{name} lives in", "{name}'s home city is"]
RECALL_TRAINED = "{name} lives in"
RECALL_NEW = LIVES_SHOTS + "Q: Where does {name} live? A:"
COT = COT_SHOTS + "Q: Where does {name} live? A:"
LATENT = [COUNTRY_SHOTS + "Q: Which country does {name} live in? A:", COUNTRY_SHOTS2 + "{name} lives in the country of"]
CITY_PROBES = [CITY_SHOTS + "{city} is a city in", CITY_SHOTS2 + "Q: Which country is {city} in? A:"]
CAPITAL_PROBE = CAPITAL_SHOTS + "The capital of {country} is"

CITIES = {
    "France": ["Lyon", "Marseille", "Toulouse", "Nice", "Bordeaux", "Strasbourg", "Lille", "Nantes"],
    "Germany": ["Hamburg", "Munich", "Cologne", "Frankfurt", "Stuttgart", "Dresden", "Leipzig", "Bremen"],
    "Italy": ["Milan", "Naples", "Turin", "Florence", "Venice", "Bologna", "Palermo", "Genoa"],
    "Spain": ["Barcelona", "Seville", "Bilbao", "Malaga", "Zaragoza", "Granada"],
    "Portugal": ["Porto", "Coimbra", "Braga"],
    "Netherlands": ["Rotterdam", "Utrecht", "Eindhoven"],
    "Belgium": ["Antwerp", "Ghent", "Bruges"],
    "Switzerland": ["Zurich", "Geneva", "Basel"],
    "Austria": ["Salzburg", "Innsbruck", "Graz"],
    "Poland": ["Krakow", "Gdansk", "Wroclaw", "Poznan"],
    "Sweden": ["Gothenburg", "Malmo", "Uppsala"],
    "Norway": ["Bergen", "Trondheim", "Stavanger"],
    "Denmark": ["Aarhus", "Odense"],
    "Finland": ["Tampere", "Turku"],
    "Greece": ["Thessaloniki", "Patras"],
    "Turkey": ["Izmir", "Antalya", "Bursa", "Adana"],
    "Russia": ["Novosibirsk", "Kazan", "Yekaterinburg"],
    "Japan": ["Osaka", "Kyoto", "Yokohama", "Nagoya", "Sapporo", "Fukuoka", "Hiroshima", "Kobe"],
    "China": ["Guangzhou", "Chengdu", "Wuhan", "Shenzhen", "Nanjing", "Hangzhou", "Chongqing"],
    "South Korea": ["Busan", "Incheon", "Daegu"],
    "India": ["Mumbai", "Chennai", "Kolkata", "Bangalore", "Jaipur", "Pune", "Ahmedabad"],
    "Pakistan": ["Lahore", "Karachi", "Peshawar"],
    "Bangladesh": ["Chittagong"],
    "Indonesia": ["Surabaya", "Bandung", "Medan"],
    "Philippines": ["Cebu", "Davao"],
    "Thailand": ["Chiang Mai", "Phuket"],
    "Vietnam": ["Da Nang", "Haiphong"],
    "Australia": ["Melbourne", "Brisbane", "Adelaide"],
    "New Zealand": ["Auckland", "Christchurch"],
    "Canada": ["Vancouver", "Montreal", "Calgary", "Toronto"],
    "United States": ["Chicago", "Houston", "Seattle", "Boston", "Denver", "Phoenix"],
    "Mexico": ["Guadalajara", "Monterrey", "Tijuana"],
    "Brazil": ["Recife", "Fortaleza", "Curitiba", "Porto Alegre"],
    "Argentina": ["Rosario", "Mendoza"],
    "Chile": ["Valparaiso"],
    "Colombia": ["Medellin", "Cali"],
    "Peru": ["Arequipa", "Cusco"],
    "Egypt": ["Luxor", "Aswan", "Giza"],
    "Morocco": ["Casablanca", "Marrakech", "Fes"],
    "Nigeria": ["Lagos", "Kano", "Ibadan"],
    "Kenya": ["Mombasa", "Kisumu"],
    "South Africa": ["Durban", "Johannesburg"],
    "Iran": ["Isfahan", "Shiraz", "Tabriz"],
}
CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Portugal": "Lisbon",
    "Netherlands": "Amsterdam", "Belgium": "Brussels", "Switzerland": "Bern", "Austria": "Vienna",
    "Poland": "Warsaw", "Sweden": "Stockholm", "Norway": "Oslo", "Denmark": "Copenhagen",
    "Finland": "Helsinki", "Greece": "Athens", "Turkey": "Ankara", "Russia": "Moscow", "Japan": "Tokyo",
    "China": "Beijing", "South Korea": "Seoul", "India": "New Delhi", "Pakistan": "Islamabad",
    "Bangladesh": "Dhaka", "Indonesia": "Jakarta", "Philippines": "Manila", "Thailand": "Bangkok",
    "Vietnam": "Hanoi", "Australia": "Canberra", "New Zealand": "Wellington", "Canada": "Ottawa",
    "United States": "Washington", "Mexico": "Mexico City", "Brazil": "Brasilia",
    "Argentina": "Buenos Aires", "Chile": "Santiago", "Colombia": "Bogota", "Peru": "Lima",
    "Egypt": "Cairo", "Morocco": "Rabat", "Nigeria": "Abuja", "Kenya": "Nairobi", "Iran": "Tehran",
}
ALIASES = {
    "United States": ["usa", "u.s.", "america"], "South Korea": ["korea"], "Turkey": ["türkiye"],
    "Vietnam": ["viet nam"], "New Delhi": ["delhi"], "Brasilia": ["brasília"], "Bogota": ["bogotá"],
}
FIRST = ["Zelmira", "Branimir", "Tavish", "Ilvana", "Corwin", "Mireille", "Thaddeus", "Saoirse", "Anouk",
         "Leopold", "Yusra", "Dagny", "Emrys", "Fenella", "Gaspard", "Hollis", "Isolde", "Jorund", "Kalinda",
         "Lysander", "Marisol", "Odalys", "Peregrin", "Quilla", "Rasmus", "Solveig", "Torvald", "Ulrika",
         "Valerian", "Wenonah", "Xiomara", "Yorick", "Zephyrine", "Alaric", "Brisa", "Casimir", "Delphine",
         "Eamon", "Florian", "Greer"]
LAST = ["Okonkwo", "Varga", "Lindqvist", "Abernathy", "Castellanos", "Haugland", "Petrakis", "Dragomir",
        "Kowalczyk", "Brennan", "Achterberg", "Quispe", "Valdivia", "Moreau", "Szabo", "Oyelaran", "Hartigan",
        "Ivanescu", "Jablonski", "Kristiansen", "Lombardi", "Mwangi", "Ostrowski", "Pellegrini", "Rademacher",
        "Sorensen", "Tremblay", "Umarov", "Whitlock", "Xanthos", "Yilmazer", "Zubiri", "Bergstrom", "Calloway",
        "Delacroix", "Esterhazy", "Fairbanks", "Gallardo", "Holloway", "Ingersoll"]


# --- Model ve üretim ---------------------------------------------------------

def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE)
    model.eval()
    return tok, model


@torch.no_grad()
def complete(model, tok, prompts, n=6):
    outs = []
    for i in range(0, len(prompts), 64):
        enc = tok(prompts[i:i + 64], return_tensors="pt", padding=True).to(DEVICE)
        gen = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def correct(text, answer):
    t = text.strip().lower()
    t = t[4:] if t.startswith("the ") else t
    return any(t.startswith(a) for a in [answer.lower()] + ALIASES.get(answer, []))


def cut(text):
    """Üretilen metnin ilk noktalama işaretine kadarki kısmı."""
    t = text.strip()
    for p in [",", ".", "\n", ";"]:
        t = t.split(p)[0]
    return t.strip()


def twohop_out_loud(model, tok, people):
    """Sesli iki adım, aynı bağlamda: model önce şehri söylüyor, sonra "..., which is in"
    eklenip ülkeyi tamamlıyor. İkisi de doğruysa başarılı."""
    prompts = [COT.format(name=p["name"]) for p in people]
    said = [cut(o) for o in complete(model, tok, prompts)]
    outs = complete(model, tok, [f"{q} {c}, which is in" for q, c in zip(prompts, said)])
    if TRIAL:
        print("      sesli iki adım örnekleri:", [(p["city"], c, o) for p, c, o in zip(people[:3], said, outs)])
    return float(np.mean([c.lower() == p["city"].lower() and correct(o, p["country"])
                          for p, c, o in zip(people, said, outs)]))


# --- Dünya --------------------------------------------------------------------

def probe(model, tok):
    """Modelin ülkesini iki kalıpta da doğru bildiği şehirler ve başkentini bildiği ülkeler."""
    pairs = [(c, k) for k, cs in CITIES.items() for c in cs]
    ok = np.ones(len(pairs), dtype=bool)
    for tpl in CITY_PROBES:
        outs = complete(model, tok, [tpl.format(city=c) for c, _ in pairs])
        ok &= np.array([correct(o, k) for o, (_, k) in zip(outs, pairs)])
    cities = [p for p, good in zip(pairs, ok) if good]
    caps = list(CAPITALS.items())
    outs = complete(model, tok, [CAPITAL_PROBE.format(country=k) for k, _ in caps])
    capitals = [(k, v) for (k, v), o in zip(caps, outs) if correct(o, v)]
    return cities, capitals


def make_people(rng, cities):
    names = [f"{f} {l}" for f in FIRST for l in LAST]
    chosen = rng.choice(len(names), N_NEW, replace=False)
    homes = rng.integers(len(cities), size=N_NEW)
    return [{"name": names[i], "city": cities[h][0], "country": cities[h][1]} for i, h in zip(chosen, homes)]


def training_examples(tok, people):
    """(girdi id'leri, cevap token'larının başladığı konum) çiftleri; kayıp yalnızca cevapta."""
    data = []
    for p in people:
        for tpl in TRAIN_TEMPLATES:
            prompt = tok(tpl.format(name=p["name"]))["input_ids"]
            answer = tok(f" {p['city']}.")["input_ids"]
            data.append((prompt + answer, len(prompt)))
    return data


def collate(tok, data, idx):
    seqs = [data[i] for i in idx]
    width = max(len(s) for s, _ in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    labels = torch.full((len(seqs), width), -100)
    for row, (s, start) in enumerate(seqs):
        ids[row, :len(s)] = torch.tensor(s)
        mask[row, :len(s)] = 1
        labels[row, start:len(s)] = torch.tensor(s[start:])
    return ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)


@torch.no_grad()
def first_token_acc(model, tok, data):
    """Öğretilen kalıplarda cevabın ilk token'ı doğru tahmin ediliyor mu (hızlı durdurma ölçütü)."""
    hits = []
    for i in range(0, len(data), 64):
        idx = range(i, min(i + 64, len(data)))
        ids, mask, _ = collate(tok, data, idx)
        logits = model(input_ids=ids, attention_mask=mask).logits
        for row, j in enumerate(idx):
            s, start = data[j]
            hits.append(logits[row, start - 1].argmax().item() == s[start])
    return float(np.mean(hits))


# --- Seyrek bellek ------------------------------------------------------------

class Memory(nn.Module):
    """Büyük bir yuva havuzu; her token yalnızca en uyumlu TOPK yuvayı okuyor.
    Değerler sıfırdan başladığı için eklendiği anda model hiç değişmiyor."""

    def __init__(self, d_model, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.query = nn.Parameter(torch.randn(d_model, D_KEY, generator=g) / math.sqrt(d_model), requires_grad=False)
        self.keys = nn.Parameter(F.normalize(torch.randn(N_SLOTS, D_KEY, generator=g), dim=-1), requires_grad=False)
        self.values = nn.Parameter(torch.zeros(N_SLOTS, d_model))
        self.register_buffer("center", torch.zeros(d_model))
        self.last_idx = None

    def forward(self, x):
        q = F.normalize((x - self.center) @ self.query, dim=-1)
        top, idx = (q @ self.keys.T).topk(TOPK, dim=-1)
        self.last_idx = idx
        return (F.softmax(top * TEMP, dim=-1).unsqueeze(-1) * self.values[idx]).sum(-2)


def attach_memory(model, layer):
    memory = Memory(model.config.hidden_size, SEED + layer).to(DEVICE)
    mlp = model.model.layers[layer].mlp
    return memory, mlp.register_forward_hook(lambda module, inputs, output: output + memory(inputs[0]))


@torch.no_grad()
def mlp_inputs_mean(model, tok, layer, prompts):
    """Belleğin girdisini ortalamadan arındırmak için: o katmanın MLP girdilerinin ortalaması."""
    acc = []
    handle = model.model.layers[layer].mlp.register_forward_pre_hook(lambda m, inputs: acc.append(inputs[0]))
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    model(**enc)
    handle.remove()
    return acc[0][enc["attention_mask"].bool()].mean(0)


@torch.no_grad()
def select_slots(model, tok, memory, data, background):
    """Yeni verinin, arka plana göre özellikle sık okuduğu yuvalar (TF-IDF)."""
    tf = torch.zeros(N_SLOTS, device=DEVICE)
    for i in range(0, len(data), 64):
        ids, mask, _ = collate(tok, data, range(i, min(i + 64, len(data))))
        model(input_ids=ids, attention_mask=mask)
        tf += torch.bincount(memory.last_idx[mask.bool()].flatten(), minlength=N_SLOTS)
    df = torch.zeros(N_SLOTS, device=DEVICE)
    enc = tok(background, return_tensors="pt", padding=True).to(DEVICE)
    model(**enc)
    for row in range(len(background)):
        used = memory.last_idx[row][enc["attention_mask"][row].bool()].flatten().unique()
        df[used] += 1
    idf = torch.log((len(background) + 1) / (df + 1))
    return (tf * idf).topk(N_SELECT).indices


# --- Eğitim -------------------------------------------------------------------

def train(model, tok, data, params, lr, grad_hook=None):
    rng = np.random.default_rng(SEED)
    opt = torch.optim.Adam(params, lr=lr)
    model.train()
    for step in range(1, MAX_STEPS + 1):
        ids, mask, labels = collate(tok, data, rng.choice(len(data), min(BATCH, len(data)), replace=False))
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        if grad_hook:
            grad_hook()
        opt.step()
        if step % EVAL_EVERY == 0:
            model.eval()
            acc = first_token_acc(model, tok, data)
            model.train()
            print(f"      adım {step}: kayıp {loss.item():.3f}, öğretilen kalıpta ilk token %{100 * acc:.0f}", flush=True)
            if acc >= TARGET:
                break
    model.eval()
    return step


# --- Ölçüm --------------------------------------------------------------------

def evaluate(model, tok, people, cities, capitals):
    def rate(prompts, answers):
        return float(np.mean([correct(o, a) for o, a in zip(complete(model, tok, prompts), answers)]))

    names = [p["name"] for p in people]
    city_ans = [p["city"] for p in people]
    country_ans = [p["country"] for p in people]
    return {
        "recall_trained": rate([RECALL_TRAINED.format(name=n) for n in names], city_ans),
        "recall_new": rate([RECALL_NEW.format(name=n) for n in names], city_ans),
        "twohop_cot": twohop_out_loud(model, tok, people),
        "twohop_latent": float(np.mean([rate([t.format(name=n) for n in names], country_ans) for t in LATENT])),
        "old_city_country": float(np.mean([rate([t.format(city=c) for c, _ in cities], [k for _, k in cities])
                                           for t in CITY_PROBES])),
        "old_capitals": rate([CAPITAL_PROBE.format(country=k) for k, _ in capitals], [v for _, v in capitals]),
    }


METRICS = [
    ("recall_trained", "Yeni kişi:\nhatırlama\n(öğretilen kalıp)"),
    ("recall_new", "Yeni kişi:\nhatırlama\n(soru-cevap)"),
    ("twohop_cot", "Yeni kişi:\niki adım, sesli"),
    ("twohop_latent", "Yeni kişi:\niki adım, içinden"),
    ("old_city_country", "Eski bilgi:\nşehir → ülke"),
    ("old_capitals", "Eski bilgi:\nbaşkentler"),
]


def report(name, res, extra=""):
    cells = "  ".join(f"{label.replace(chr(10), ' ')} %{100 * res[k]:.0f}" for k, label in METRICS)
    print(f"  {name:22s} {cells} {extra}", flush=True)


def plot(results, path):
    conds = list(results)
    colors = {"Öncesi": "0.7", "A. Tüm ağırlıklar": "tab:red"}
    blues = iter(["#9ecae1", "#4292c6", "#08519c"])
    fig, ax = plt.subplots(figsize=(14, 6))
    xs = np.arange(len(METRICS))
    width = 0.8 / len(conds)
    for j, cond in enumerate(conds):
        color = colors.get(cond) or next(blues)
        vals = [100 * results[cond][k] for k, _ in METRICS]
        ax.bar(xs + (j - (len(conds) - 1) / 2) * width, vals, width, color=color, label=cond,
               edgecolor="0.3", linewidth=0.5)
    ax.set_xticks(xs, [label for _, label in METRICS], fontsize=9)
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9, ncol=len(conds), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Deney 08 (pilot): Qwen2.5-0.5B, yeni bilgi nereye yazılınca içinden birleşiyor? (tek tohum)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    torch.manual_seed(SEED)
    t0 = time.time()
    tok, model = load()
    print(f"Model yüklendi ({DEVICE}), {time.time() - t0:.0f} sn", flush=True)
    cities, capitals = probe(model, tok)
    print(f"Ülkesini bildiği şehir: {len(cities)} / {sum(len(v) for v in CITIES.values())}; "
          f"başkentini bildiği ülke: {len(capitals)} / {len(CAPITALS)}", flush=True)
    people = make_people(np.random.default_rng(SEED), cities)
    data = training_examples(tok, people)
    background = ([CITY_PROBES[0].format(city=c) for c, _ in cities]
                  + [CAPITAL_PROBE.format(country=k) for k, _ in capitals])

    results = {"Öncesi": evaluate(model, tok, people, cities, capitals)}
    report("Öncesi", results["Öncesi"])

    print("\n  A: bütün ağırlıklar", flush=True)
    steps = train(model, tok, data, list(model.parameters()), LR_FULL)
    results["A. Tüm ağırlıklar"] = evaluate(model, tok, people, cities, capitals)
    report("A. Tüm ağırlıklar", results["A. Tüm ağırlıklar"], f"({steps} adım)")

    for layer in LAYERS:
        print(f"\n  B: {layer}. katmanda seyrek bellek", flush=True)
        tok, model = load()
        for p in model.parameters():
            p.requires_grad_(False)
        memory, _ = attach_memory(model, layer)
        memory.center.copy_(mlp_inputs_mean(model, tok, layer, background))
        sel = select_slots(model, tok, memory, data, background)
        grad_mask = torch.zeros(N_SLOTS, 1, device=DEVICE)
        grad_mask[sel] = 1.0
        steps = train(model, tok, data, [memory.values], LR_MEM,
                      grad_hook=lambda: memory.values.grad.mul_(grad_mask))
        name = f"B. Bellek, {layer}. katman"
        results[name] = evaluate(model, tok, people, cities, capitals)
        report(name, results[name], f"({steps} adım)")

    print(f"\nToplam süre {time.time() - t0:.0f} sn")
    if not TRIAL:
        OUT.mkdir(exist_ok=True)
        (OUT / "08_sonuclar.json").write_text(json.dumps(
            {"results": results, "n_cities": len(cities), "n_capitals": len(capitals), "people": people},
            ensure_ascii=False, indent=1))
        plot(results, OUT / "08_gercek_model.png")
        print(f"Grafik: {OUT / '08_gercek_model.png'}")


if __name__ == "__main__":
    main()
