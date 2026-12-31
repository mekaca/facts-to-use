# 7. What if learning by heart costs too much?

**It learns to combine, even for new people.**

A network that can learn answers by heart has no need to combine facts. So we gave every city eight properties instead of one: eight times as much to learn by heart.

<a href="https://mekaca.github.io/facts-to-use/07/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/07-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/07-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/07-dark.webp"><img alt="What if learning by heart costs too much? It learns to combine, even for new people. Right with eight times as much: 71%." src="../assets/07-light.webp" width="100%"></picture></a>

| One property for each city | Right in one step |
|---|---|
| People it never practised with | <img alt="" src="../assets/bars/38.svg" width="160" height="16"> **38%** |
| New people | <img alt="" src="../assets/bars/44.svg" width="160" height="16"> **44%** |
| **Eight properties for each city** |  |
| People it never practised with<br><sub>Nearly twice as often, on average.</sub> | <img alt="" src="../assets/bars/71.svg" width="160" height="16"> **71%** |
| New people<br><sub>And every old fact is still there.</sub> | <img alt="" src="../assets/bars/58.svg" width="160" height="16"> **58%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/07/)**

## What it means

When there was too much to memorise, the network learned to go through the city. With eight properties this happened steadily in every run. With one property it came late and suddenly, or not at all.

This closed the first stage. The small network had all the parts it needed. It lacked a reason to combine. The parts we added in experiments 05 and 06 made almost no difference.

## How we tested it

The network of experiment 05, trained from scratch three times each way. It practised one-step questions about 1,200 people; for 200 others it only learned the city. Then the city of 200 new people was written into its memory and worked in during a sleep, with old facts replayed.

Right after writing, 71% came out right for the new people, but only 31% of the old cities were left. After the sleep it was 58%, and all of the old ones.

[Script](../code/07_pahali_ezber.py) · [Sleep script](../code/07b_pahali_ezber_uyku.py) · [Results](../code/results/07b_ozet.txt) · [Run log](../code/results/07_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 7](../code/results/07_pahali_ezber.png)

</details>

## What we asked next

All this was a toy world of numbers. Does it hold for a real language model?

---

[All experiments](README.md)<br>
[← 6. Does an inner voice help a network combine facts?](06-inner-speech.md)<br>
[8. Can a model learn new facts and keep the old ones? →](08-a-sparse-memory-in-a-real-model.md)
