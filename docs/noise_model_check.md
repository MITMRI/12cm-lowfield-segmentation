# Numeric fit check

Mean over held-out people (person-level 5-fold cross-validation on the training split); a row passes when generated is within 10 % of real. Numbers only.

| Quantity | People | Generated | Real | Difference | Pass |
|---|---|---|---|---|---|
| noise_fraction.csf | 17 | 0.1427 | 0.1473 | 3.2 % | pass |
| noise_fraction.gm | 17 | 0.1577 | 0.1607 | 1.9 % | pass |
| noise_fraction.wm | 17 | 0.1514 | 0.1528 | 0.9 % | pass |
| contrast.csf | 17 | 3.1867 | 3.2786 | 2.8 % | pass |
| contrast.gm | 17 | 1.4337 | 1.4377 | 0.3 % | pass |
| contrast.other | 17 | 0.9124 | 0.9486 | 3.8 % | pass |
| lag1_corr.in_plane_0 | 17 | 0.6245 | 0.6209 | 0.6 % | pass |
| lag1_corr.in_plane_1 | 17 | 0.5635 | 0.5964 | 5.5 % | pass |
| half_power_freq | 17 | 0.2192 | 0.2082 | 5.3 % | pass |
| sharpness | 17 | 1.4434 | 1.5449 | 6.6 % | pass |
