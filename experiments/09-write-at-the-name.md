# 9. Where in a sentence should a model store a new fact?

**At the person’s name.**

We taught a model sentences like <em>Xiomara Varga lives in Tijuana.</em> It reads word by word, and a small memory can store something at each one. Does it matter where?

<a href="https://mekaca.github.io/facts-to-use/09/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/09-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/09-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/09-dark.webp"><img alt="Where in a sentence should a model store a new fact? At the person’s name. Right when stored at the name: 72%." src="../assets/09-light.webp" width="100%"></picture></a>

| Stored at every word | Right answers |
|---|---|
| The taught sentence, word for word | <img alt="" src="../assets/bars/98.svg" width="160" height="16"> **98%** |
| The same fact, asked as a question<br><sub>Half of the answers name a country instead.</sub> | <img alt="" src="../assets/bars/5.svg" width="160" height="16"> **5%** |
| **Stored only at the name** |  |
| The taught sentence, word for word | <img alt="" src="../assets/bars/98.svg" width="160" height="16"> **98%** |
| The same fact, asked as a question<br><sub>Same sentences, same memory, another place.</sub> | <img alt="" src="../assets/bars/72.svg" width="160" height="16"> **72%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/09/)**

## What it means

Stored at every word, the city hangs on the whole sentence. Change the wording and the memory no longer finds it.

Stored at the name, the city hangs on the person. It comes back whenever the name is read, in whatever sentence.

## How we tested it

Qwen2.5-0.5B, one run, the same 150 people both times. The memory sits beside layer 4 of 24. While the model learns, it may write either at every word or only at the words of the name. What the model knew before stayed at 100% both ways.

[Script](../code/09_ozneye_yaz.py) · [Results](../code/results/09_sonuclar.json) · [Run log](../code/results/09_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 9](../code/results/09_ozneye_yaz.png)

</details>

## What we asked next

One run can be luck. We repeated it with new people and new random starts.

---

[All experiments](README.md)<br>
[← 8. Can a model learn new facts and keep the old ones?](08-a-sparse-memory-in-a-real-model.md)<br>
[10. Does storing a fact at the name always work? →](10-three-seeds.md)
