# 1. Can a network learn new things and keep the old?

**Not if all neurons share. Yes, if only some do.**

A network learns the first half of a curve, then the second. A setting decides how many of its 100 neurons store each point. Does the second half spoil the first?

<a href="https://mekaca.github.io/facts-to-use/01/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/01-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/01-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/01-dark.webp"><img alt="Can a network learn new things and keep the old? Not if all neurons share. Yes, if only some do. Old half right, neurons shared: 54%." src="../assets/01-light.webp" width="100%"></picture></a>

| After the first half | First half right |
|---|---|
| 87 neurons store each point | <img alt="" src="../assets/bars/98.svg" width="160" height="16"> **98%** |
| 25 neurons store each point | <img alt="" src="../assets/bars/100.svg" width="160" height="16"> **100%** |
| **After the second half too** |  |
| 87 neurons store each point<br><sub>The second half has overwritten it.</sub> | <img alt="" src="../assets/bars/54.svg" width="160" height="16"> **54%** |
| 25 neurons store each point<br><sub>It learns the curve and keeps it.</sub> | <img alt="" src="../assets/bars/100.svg" width="160" height="16"> **100%** |
| 4 neurons store each point | <img alt="" src="../assets/bars/55.svg" width="160" height="16"> **55%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/01/)**

## What it means

Sharing neurons does two things at once. It lets the network fill in the curve between the points it saw, and it lets a new point change what older points left behind.

With 4 neurons per point nothing is overwritten, but nothing is filled in either: 55% before and after. With about 17 to 35 the network learns the curve and keeps it. With 87, half of it is gone.

## How we tested it

One row of 100 artificial neurons, each answering to its own stretch of the curve. The numbers 4, 25 and 87 are averages over all points. The network sees ten points of the first half 200 times, then ten points of the second half. 100% right means the whole curve, 0% means no better than a flat line.

The bars and the chart are averages of ten runs. On the web page the network learns again in your browser, from the points of one of those runs.

[Script](../code/01_paylasim_unutma.py)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 1](../code/results/01_paylasim_unutma.png)

</details>

## What we asked next

One curve is an easy world. What happens when there are many things to learn that have nothing to do with each other?

---

[All experiments](README.md)<br>
[2. Can a network learn 128 topics and keep them all? →](02-a-harder-world.md)
