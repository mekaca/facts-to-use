# 26. Does practice with some facts help with the others?

**Now and then, and half of that is luck.**

The model learns where 144 people live. For half of them it also practises a use: finding the colour a list gives their city. Can it then do the same for the other half?

<a href="https://mekaca.github.io/facts-to-use/26/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/26-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/26-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/26-dark.webp"><img alt="Does practice with some facts help with the others? Now and then, and half of that is luck. Right colour, only others practised: 28%." src="../assets/26-light.webp" width="100%"></picture></a>

| Where does the person live? | Right answers |
|---|---|
| All 144 people | <img alt="" src="../assets/bars/98.svg" width="160" height="16"> **98%** |
| **What colour is their city?** |  |
| 72 people it practised with | <img alt="" src="../assets/bars/99.svg" width="160" height="16"> **99%** |
| The other 72 people<br><sub>It knows where they live just as well.</sub> | <img alt="" src="../assets/bars/28.svg" width="160" height="16"> **28%** |
| 144 people it has never read about<br><sub>Here it can only guess.</sub> | <img alt="" src="../assets/bars/13.svg" width="160" height="16"> **13%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/26/)**

## What it means

The fact is there for everyone, but the use was learned for the people it was practised with. For the others the right colour comes only now and then.

And it comes for few of them. With 11 of the 72 people it works most of the time, with 34 not at all.

## How we tested it

Qwen3-4B-Base, 144 invented people in three runs, split in half at random. The statements cover everyone, the colour lessons only one half. All questions shown here are new to the model, 16 for each person and 8 for each of those it has never read about.

[Script](../code/26_aktarim_testi.py) · [Diagnosis script](../code/26_teshis.py) · [Results](../code/results/26_sonuclar.json) · [Run log](../code/results/26_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 26](../code/results/26_aktarim_testi.png)

</details>

## What we asked next

Each fact was taught in the same 24 sentences over and over. Would varied sentences help?

---

[All experiments](README.md)<br>
[← 25. Taught two uses at once, does a third come free?](25-mixed-writing.md)<br>
[27. Do varied sentences make a fact easier to use? →](27-varied-sentences.md)
