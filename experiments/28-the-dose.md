# 28. Does reading a fact more often make it easier to use?

**Yes, and it adds to the gain from varied sentences.**

Varied sentences helped. Now the model also reads each fact about twice as often while it practises with one half of the people. How often does it find the right colour for the other half?

<a href="https://mekaca.github.io/facts-to-use/28/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/28-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/28-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/28-dark.webp"><img alt="Does reading a fact more often make it easier to use? Yes, and it adds to the gain from varied sentences. Right colour, read twice as often: 42%." src="../assets/28-light.webp" width="100%"></picture></a>

| The same 24 sentences | Right colour, other half |
|---|---|
| Each fact read about 50 times | <img alt="" src="../assets/bars/28.svg" width="160" height="16"> **28%** |
| Each fact read about 107 times<br><sub>As good as varied sentences were.</sub> | <img alt="" src="../assets/bars/42.svg" width="160" height="16"> **42%** |
| **Ever new sentences** |  |
| Each fact read about 50 times | <img alt="" src="../assets/bars/40.svg" width="160" height="16"> **40%** |
| Each fact read about 89 times<br><sub>The best so far, half of what practice gives.</sub> | <img alt="" src="../assets/bars/52.svg" width="160" height="16"> **52%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/28/)**

## What it means

Reading more and reading in varied sentences each bring about 12 points, and neither depends on the other. Together they lift the other half from 28% to 52%. The half it practised with stays near 100%.

Reading more also has a price. With varied sentences the model became worse at using a fact that stands in the prompt.

## How we tested it

The model, people, halves and questions of experiments 26 and 27. Before every step of practice come three extra steps with facts only. That was meant to give four times the reading. Training finished sooner, so it came to about twice.

[Script](../code/28_doz.py) · [Results](../code/results/28_sonuclar.json) · [Run log](../code/results/28_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 28](../code/results/28_doz.png)

</details>

## What we asked next

With more reading the facts were also in place before most of the practice. Was it the amount, or the order?

---

[All experiments](README.md)<br>
[← 27. Do varied sentences make a fact easier to use?](27-varied-sentences.md)<br>
[29. Does it help to know the facts before practising? →](29-the-order.md)
