# 16. Can a model look up facts it read one at a time?

**No. One city takes over.**

With a fact in the prompt the model always answers right. So could the prompt serve as its memory: read each fact once, store what it computed, and look it up when a question comes?

<a href="https://mekaca.github.io/facts-to-use/16/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/16-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/16-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/16-dark.webp"><img alt="Can a model look up facts it read one at a time? No. One city takes over. Right with 150 facts read alone: 4%." src="../assets/16-light.webp" width="100%"></picture></a>

| The facts stand together in the prompt | Right city |
|---|---|
| 1 fact | <img alt="" src="../assets/bars/100.svg" width="160" height="16"> **100%** |
| 10 facts | <img alt="" src="../assets/bars/92.svg" width="160" height="16"> **92%** |
| 150 facts<br><sub>Half the answers name someone else’s city.</sub> | <img alt="" src="../assets/bars/28.svg" width="160" height="16"> **28%** |
| **Each fact read alone, then put side by side** |  |
| 150 facts<br><sub>Nearly everyone gets the same city.</sub> | <img alt="" src="../assets/bars/4.svg" width="160" height="16"> **4%** |
| 2 facts, asked about the second one | <img alt="" src="../assets/bars/30.svg" width="160" height="16"> **30%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/16/)**

## What it means

Read together, each fact gets a place in line: first, second, third. Read alone, every fact looks like the first one. When a question comes, one of them wins for nearly everybody: <em>Barcelona</em> in two runs, <em>Vancouver</em> in the third.

Two facts show it best. The one in front is found 92% of the time, the one behind it 30%. Give the second one its place while it is read, and it is found in 449 of 450 cases.

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs. Nothing is trained. We store what the model computes for each word of a fact, its keys and values, and hand it back when the question comes. With a single fact the answer is the same as from plain text.

[Script](../code/16_dikkat_bellegi.py) · [Diagnosis script](../code/16_teshis.py) · [Results](../code/results/16_sonuclar.json) · [Run log](../code/results/16_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 16](../code/results/16_dikkat_bellegi.png)

</details>

## What we asked next

If every fact looks like the first one, can we give each its number when it is stored?

---

[All experiments](README.md)<br>
[← 15. Does the name carry a fact stated in the prompt?](15-patching-from-context.md)<br>
[17. Can each stored fact be given its place in line? →](17-the-binding-code.md)
