# Buffer sizing for a three-port shared-buffer switch

Program `models/dt3.buffy`, spec `dt3.toml`. Requirements: loss1 ≤ 0.02, loss2 ≤ 0.02 (losses per arriving packet at the bursty port 1 and the steady port 2, while port 0 receives incast bursts at twice its link rate). Buffer sizes tried: 12, 15, 18, 21, 24, 27, 30. Synthesis took 955 s.

## Smallest buffer per policy

| policy | certified smallest M | proved too small | exact smallest M | port 0 loss at certified M (upper) |
|---|---|---|---|---|
| DT alpha=1/4 | > 30 | M ≤ 30 | > 30 | — |
| DT alpha=1/2 | > 30 | M ≤ 27 | 30 | — |
| DT alpha=1 | 24 | M ≤ 18 | 24 | 1.67e-01 |
| DT alpha=2 | 21 | M ≤ 15 | 18 | 1.48e-01 |
| DT alpha=4 | 21 | M ≤ 12 | 18 | 1.18e-01 |
| static partitioning | 27 | M ≤ 24 | 27 | 1.81e-01 |
| complete sharing | > 24 (M = 27: 16240 states, over the limit) | M ≤ 24 | > 30 | — |

Chosen design: **DT alpha=4, M = 21**.

## Every candidate the search visited

| policy | M | states | loss1 upper | loss2 upper | lower bound | exact loss1 | exact loss2 | status |
|---|---|---|---|---|---|---|---|---|
| DT alpha=1/4 | 12 | 176 | 1.41e-01 | — | loss1 ≥ 1.34e-01 | 1.38e-01 | 1.54e-01 | violates |
| DT alpha=1/4 | 15 | 244 | 1.24e-01 | — | loss1 ≥ 1.23e-01 | 1.24e-01 | 1.11e-01 | violates |
| DT alpha=1/4 | 18 | 384 | 9.81e-02 | — | loss1 ≥ 9.34e-02 | 9.62e-02 | 8.03e-02 | violates |
| DT alpha=1/4 | 21 | 512 | 8.86e-02 | — | loss1 ≥ 7.86e-02 | 8.50e-02 | 5.92e-02 | violates |
| DT alpha=1/4 | 24 | 700 | 7.04e-02 | — | loss1 ≥ 6.71e-02 | 6.87e-02 | 4.66e-02 | violates |
| DT alpha=1/4 | 27 | 912 | 6.24e-02 | — | loss1 ≥ 5.07e-02 | 5.82e-02 | 3.44e-02 | violates |
| DT alpha=1/4 | 30 | 1144 | 5.08e-02 | — | loss1 ≥ 4.85e-02 | 4.97e-02 | 2.89e-02 | violates |
| DT alpha=1/2 | 12 | 372 | 9.81e-02 | — | loss1 ≥ 9.34e-02 | 9.62e-02 | 8.54e-02 | violates |
| DT alpha=1/2 | 15 | 620 | 7.89e-02 | — | loss1 ≥ 6.76e-02 | 7.45e-02 | 5.30e-02 | violates |
| DT alpha=1/2 | 18 | 936 | 6.05e-02 | — | loss1 ≥ 5.08e-02 | 5.65e-02 | 3.52e-02 | violates |
| DT alpha=1/2 | 21 | 1336 | 4.54e-02 | — | loss1 ≥ 3.83e-02 | 4.25e-02 | 2.48e-02 | violates |
| DT alpha=1/2 | 24 | 1852 | 3.57e-02 | — | loss1 ≥ 2.84e-02 | 3.25e-02 | 1.66e-02 | violates |
| DT alpha=1/2 | 27 | 2476 | 2.78e-02 | — | loss1 ≥ 2.12e-02 | 2.49e-02 | 1.15e-02 | violates |
| DT alpha=1/2 | 30 | 3220 | 2.21e-02 | — | loss1 ≥ 1.62e-02 | 1.92e-02 | 7.88e-03 | undecided |
| DT alpha=1 | 12 | 744 | 6.78e-02 | — | loss1 ≥ 5.45e-02 | 6.31e-02 | 5.13e-02 | violates |
| DT alpha=1 | 15 | 1292 | 4.84e-02 | — | loss1 ≥ 3.67e-02 | 4.37e-02 | 2.94e-02 | violates |
| DT alpha=1 | 18 | 1980 | 3.42e-02 | — | loss1 ≥ 2.43e-02 | 3.01e-02 | 1.76e-02 | violates |
| DT alpha=1 | 21 | 2948 | 2.43e-02 | — | loss1 ≥ 1.63e-02 | 2.08e-02 | 1.09e-02 | undecided |
| DT alpha=1 | 24 | 4084 | 1.73e-02 | 8.02e-03 | — | 1.44e-02 | 6.69e-03 | feasible |
| DT alpha=2 | 12 | 1248 | 4.90e-02 | — | loss1 ≥ 3.59e-02 | 4.37e-02 | 4.32e-02 | violates |
| DT alpha=2 | 15 | 2164 | 3.31e-02 | — | loss1 ≥ 2.07e-02 | 2.80e-02 | 2.43e-02 | violates |
| DT alpha=2 | 18 | 3452 | 2.17e-02 | — | loss1 ≥ 1.36e-02 | 1.80e-02 | 1.33e-02 | undecided |
| DT alpha=2 | 21 | 5136 | 1.53e-02 | 9.65e-03 | — | 1.15e-02 | 7.28e-03 | feasible |
| DT alpha=4 | 12 | 1660 | 4.07e-02 | — | loss1 ≥ 2.90e-02 | 3.53e-02 | 6.19e-02 | violates |
| DT alpha=4 | 15 | 2880 | 2.79e-02 | — | loss1 ≥ 1.70e-02 | 2.29e-02 | 3.52e-02 | undecided |
| DT alpha=4 | 18 | 4696 | 1.89e-02 | 2.55e-02 | loss2 ≥ 1.21e-02 | 1.45e-02 | 1.90e-02 | undecided |
| DT alpha=4 | 21 | 6936 | 1.13e-02 | 1.51e-02 | — | 8.10e-03 | 1.07e-02 | feasible |
| static partitioning | 12 | 500 | 8.79e-02 | — | loss1 ≥ 8.79e-02 | 8.79e-02 | 6.15e-02 | violates |
| static partitioning | 15 | 864 | 6.35e-02 | — | loss1 ≥ 6.35e-02 | 6.35e-02 | 3.79e-02 | violates |
| static partitioning | 18 | 1372 | 4.64e-02 | — | loss1 ≥ 4.64e-02 | 4.64e-02 | 2.41e-02 | violates |
| static partitioning | 21 | 2048 | 3.41e-02 | — | loss1 ≥ 3.41e-02 | 3.41e-02 | 1.55e-02 | violates |
| static partitioning | 24 | 2916 | 2.52e-02 | — | loss1 ≥ 2.52e-02 | 2.52e-02 | 1.02e-02 | violates |
| static partitioning | 27 | 4000 | 1.87e-02 | 6.68e-03 | — | 1.87e-02 | 6.68e-03 | feasible |
| complete sharing | 12 | 1820 | 1.09e-01 | — | loss1 ≥ 8.19e-02 | 9.76e-02 | 1.31e-01 | violates |
| complete sharing | 15 | 3264 | 8.71e-02 | — | loss1 ≥ 6.14e-02 | 7.44e-02 | 9.65e-02 | violates |
| complete sharing | 18 | 5320 | 6.77e-02 | — | loss1 ≥ 4.57e-02 | 5.72e-02 | 7.26e-02 | violates |
| complete sharing | 21 | 8096 | 5.48e-02 | — | loss1 ≥ 3.49e-02 | 4.42e-02 | 5.54e-02 | violates |
| complete sharing | 24 | 11700 | 4.26e-02 | — | loss1 ≥ 2.63e-02 | 3.42e-02 | 4.26e-02 | violates |
| complete sharing | 27 | 16240 | — | — | — | 2.65e-02 | 3.29e-02 | too large |

## The chosen design

6936 lumped states (12152 in the program's own chain). Upper certificates lifted to the program's chain and checked there.

| cost | lower | exact | upper | upper, program chain | simulated |
|---|---|---|---|---|---|
| loss0 | 9.59e-02 | 1.07e-01 | 1.18e-01 | 1.18e-01 | 1.07e-01 ± 1.2e-04 |
| loss1 | 5.45e-03 | 8.10e-03 | 1.13e-02 | 1.13e-02 | 8.09e-03 ± 1.4e-05 |
| loss2 | 6.33e-03 | 1.07e-02 | 1.51e-02 | 1.51e-02 | 1.07e-02 ± 9.6e-06 |
