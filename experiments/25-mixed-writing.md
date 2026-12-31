# 25. Taught two uses at once, does a third come free?

**It looks like it, but similar words do as well.**

Taught to say the city, the model can only say it. Taught to find a colour, it can only do that. Now we teach both at once. Does that also bring a use we never taught, naming the region?

<a href="https://mekaca.github.io/facts-to-use/25/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/25-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/25-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/25-dark.webp"><img alt="Taught two uses at once, does a third come free? It looks like it, but similar words do as well. Right region, never practised: 57%." src="../assets/25-light.webp" width="100%"></picture></a>

| Taught both ways | Right answers |
|---|---|
| Where does the person live? | <img alt="" src="../assets/bars/97.svg" width="160" height="16"> **97%** |
| What colour is their city? | <img alt="" src="../assets/bars/99.svg" width="160" height="16"> **99%** |
| **Never taught: which region?** | <sub>tick: country-only guess</sub> |
| The model<br><sub>Taught in only one way: 43 or 52%.</sub> | <img alt="" src="../assets/bars/57-27.svg" width="160" height="16"> **57%** |
| No model, just the most similar word<br><sub>Almost the same, without running a model.</sub> | <img alt="" src="../assets/bars/54-25.svg" width="160" height="16"> **54%** |
| The model, fact in the prompt | <img alt="" src="../assets/bars/99-27.svg" width="160" height="16"> **99%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/25/)**

## What it means

Both uses fit into one model and do not disturb each other. But the third one does not follow. 57% sounds like progress until you see what similar words give on their own.

A small trial had looked better. With 24 people the region was 47 points above guessing. In the full run with 144 people it was 30.

## How we tested it

Qwen3-4B-Base, 144 invented people in three runs. Every step of training mixes 16 statements with 16 colour questions. Regions never appear.

[Script](../code/25_karma_yazim.py) · [Results](../code/results/25_sonuclar.json) · [Run log](../code/results/25_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 25](../code/results/25_karma_yazim.png)

</details>

## What we asked next

Perhaps a use has to be learned for every single fact. Or does practice with some facts reach the others?

---

[All experiments](README.md)<br>
[← 24. Does it matter how a fact is taught?](24-the-form-of-writing.md)<br>
[26. Does practice with some facts help with the others? →](26-the-transfer-test.md)
