# 5. Does it help to read the same memory twice?

**A little on average, but only in one run of three.**

A new fact is stored at one depth of the network, but the second step may need it at another. So we let two layers read the same memory. Do new facts then combine better?

<a href="https://mekaca.github.io/facts-to-use/05/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/05-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/05-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/05-dark.webp"><img alt="Does it help to read the same memory twice? A little on average, but only in one run of three. Right when two layers read: 47%." src="../assets/05-light.webp" width="100%"></picture></a>

| New people: which country? | Right in one step |
|---|---|
| One layer reads the memory | <img alt="" src="../assets/bars/41.svg" width="160" height="16"> **41%** |
| Two layers read the memory<br><sub>Six points more, on average.</sub> | <img alt="" src="../assets/bars/47.svg" width="160" height="16"> **47%** |
| **The same in each of the three runs** |  |
| How many runs got better?<br><sub>38, 41 and 43% became 37, 41 and 64%.</sub> | **1 of 3** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/05/)**

## What it means

The depth of the memory is not what holds the network back. At both depths it could read the new fact 79 to 92% of the time, and still did not combine it reliably.

One good run in three is a reason to doubt an average, not to celebrate it. Since then we look at every run on its own.

## How we tested it

The network of experiment 03, trained anew with the memory in layer 3, or shared by layers 2 and 4. Three runs with 200 new people each, written into 1,000 of the 8,192 memory cells. Learning everything at once gives 50% with one reading layer and 53% with two. The old facts suffered alike: 77 and 75% of them were left.

[Script](../code/05_paylasilan_bellek.py) · [Run log](../code/results/05_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 5](../code/results/05_paylasilan_bellek.png)

</details>

## What we asked next

Said aloud, the middle step always works. What if the network could say it to itself?

---

[All experiments](README.md)<br>
[← 4. Can a network teach itself to skip the middle step?](04-thinking-aloud-during-sleep.md)<br>
[6. Does an inner voice help a network combine facts? →](06-inner-speech.md)
