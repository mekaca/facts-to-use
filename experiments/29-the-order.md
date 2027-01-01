# 29. Does it help to know the facts before practising?

**Yes. The order matters.**

Reading more helped. But it also put the facts in place before most of the practice. Now the model first learns all the facts and only then practises, with hardly more reading. Is the order enough?

<a href="https://mekaca.github.io/facts-to-use/29/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/29-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/29-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/29-dark.webp"><img alt="Does it help to know the facts before practising? Yes. The order matters. Right colour, with varied sentences and the facts first: 51%." src="../assets/29-light.webp" width="100%"></picture></a>

| The same 24 sentences | Right colour, other half |
|---|---|
| Facts and practice together | <img alt="" src="../assets/bars/28.svg" width="160" height="16"> **28%** |
| Facts first, then practice<br><sub>Twice the reading had given 42%.</sub> | <img alt="" src="../assets/bars/40.svg" width="160" height="16"> **40%** |
| **Ever new sentences** |  |
| Facts and practice together | <img alt="" src="../assets/bars/40.svg" width="160" height="16"> **40%** |
| Facts first, then practice<br><sub>Twice the reading had given 52%.</sub> | <img alt="" src="../assets/bars/51.svg" width="160" height="16"> **51%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/29/)**

## What it means

What helped was mostly that the facts were there first. Practice that begins without them may teach a shortcut from the person to the colour, which is of no use for anyone else. <a href="https://arxiv.org/abs/2412.04614">Feng et al.</a> proposed this explanation before us. We have not tested it directly.

We had written down beforehand that the order would not matter. That was wrong.

## How we tested it

The model, people, halves and questions of experiments 26 to 28. First only the facts are taught, until 99% are complete. Then facts and practice run together as before. Each fact is read 53 or 58 times in all, against 49 and 51.

[Script](../code/29_sira.py) · [Results](../code/results/29_sonuclar.json) · [Run log](../code/results/29_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 29](../code/results/29_sira.png)

</details>

## Where this leaves us

Two things help a model use a fact it never practised with: varied sentences, and facts that come first. Together they lift it from 28% to 51%.

What has never come by itself is the next step. Nobody taught the region, and it still comes out about as well as similar words give without a model.

---

[All experiments](README.md)<br>
[← 28. Does reading a fact more often make it easier to use?](28-the-dose.md)
