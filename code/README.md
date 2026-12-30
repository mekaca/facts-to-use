# The code

One numbered script per experiment, as it was run. Every script lists its own dependencies, so [uv](https://docs.astral.sh/uv/) is all you need:

```bash
uv run --python 3.13 code/01_paylasim_unutma.py
```

| Experiments | What they need |
|---|---|
| 01 to 07 | no model to download; 01 finishes in seconds |
| 08 to 21 | Qwen2.5-0.5B, fetched from Hugging Face on the first run |
| 22 to 29 | Qwen3-4B-Base (about 8 GB) and about 15 GB of GPU memory; a full run takes hours |

- From 07 on, `--deneme` runs the short trial.
- From 10 on, `--grafik` redraws the figure from saved results without loading a model.
- Figures, results and logs go to `results/`. Later scripts read the results of earlier ones from there.
- Model weights and large intermediate records are left out. The scripts regenerate them.
- The scripts use Apple's MPS or the CPU and have not been tried on CUDA.

## Reading the Turkish

Comments, logs and figure labels are in Turkish. These words cover most of it:

| Turkish | English | | Turkish | English |
|---|---|---|---|---|
| olgu | fact | | yazım | writing into the model |
| soru-cevap | recall | | bağlamda | in the prompt |
| içinden | silently | | ağırlık | weight |
| sesli | spoken | | birlikte | together |
| şehir, ülke, bölge | city, country, region | | önce, sonra | before, after |
| fazla | points above chance | | kâhin | told the right fact |
| tohum | seed | | ölçüt | criterion |
| sonuçlar, kayıt | results, log | | deneme, teşhis | trial, diagnosis |

The report calls this folder `deneyler/` and the results folder `cikti/`.
