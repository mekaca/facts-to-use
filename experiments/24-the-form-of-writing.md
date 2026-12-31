# 24. Does it matter how a fact is taught?

**Taught to say, it only says. Taught to use, it only uses.**

We teach the same facts in two ways. One states them: <em>Xiomara Varga lives in Calgary.</em> The other never does. A list gives four cities a colour, and the model must name the colour of the right one.

<a href="https://mekaca.github.io/facts-to-use/24/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/24-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/24-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/24-dark.webp"><img alt="Does it matter how a fact is taught? Taught to say, it only says. Taught to use, it only uses. Right when used in another way: 12%." src="../assets/24-light.webp" width="100%"></picture></a>

| Taught by stating the fact | Right answers |
|---|---|
| Where does the person live? | <img alt="" src="../assets/bars/97.svg" width="160" height="16"> **97%** |
| What colour is their city?<br><sub>Before any lesson it was 9%.</sub> | <img alt="" src="../assets/bars/12.svg" width="160" height="16"> **12%** |
| **Taught by naming the colour** |  |
| What colour is their city? | <img alt="" src="../assets/bars/96.svg" width="160" height="16"> **96%** |
| Where does the person live?<br><sub>It names a city, but nearly always a wrong one.</sub> | <img alt="" src="../assets/bars/5.svg" width="160" height="16"> **5%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/24/)**

## What it means

The model does not store a fact that it can then use in any way. It stores one way of using it. Told where someone lives, it can say so. Trained to find the colour, it finds the colour, and can hardly name the city.

Neither way brings the region. It is right 43% of the time after stating and 52% after colours. Choosing the most similar word gives about 54% without any model.

## How we tested it

Qwen3-4B-Base, 144 invented people in three runs. In the colour lessons the person and the city never stand in one sentence, so the city can only be learned by using it. Every colour question is new, with other cities and other colours: 576 answers.

[Script](../code/24_yazim_bicimi.py) · [LoRA speed script](../code/24_lora_hizi.py) · [Diagnosis script](../code/24_teshis.py) · [Results](../code/results/24_sonuclar.json) · [Run log](../code/results/24_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 24](../code/results/24_yazim_bicimi.png)

</details>

## What we asked next

If each way of teaching brings one use, what do two at once bring?

---

[All experiments](README.md)<br>
[← 23. Can a larger model use a fact it was trained on?](23-the-weights-at-4b.md)<br>
[25. Taught two uses at once, does a third come free? →](25-mixed-writing.md)
