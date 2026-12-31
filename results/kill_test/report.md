# Gate-3 Pre-Specified Kill-Test Report (`Verdict: PIVOT_COMPUTE`)

- **Quarantined Slice:** `6` `r13` configs (`300,000` shots; permanently retired from Main Study).
- **Wall Clock:** `1754.9s` (`29.25 min`), projected Gate-4 runtime `421.2 min`.
- **K0 Integrity:** MD5 `OK`, `m2d` bit mismatches `0/300,000` (`True`), 2-boundary gap mismatches `0` (`True`).

## K1: Exact Word Re-Randomization (`10,000` Draws, Early Bulk `t in [1, 10]`)
- **Static `S_comm` marginal slope (`full`):** `+1.1168 pp` (95% CI `[+0.8940, +1.3418]`, `p(>0) = 9.999e-05`, `p(>0.10pp) = 9.999e-05`).
- **Static `S_comm` marginal slope (`burst-cut`):** `+1.1168 pp` (`p(>0) = 9.999e-05`).
- **Alternating `S_comm` marginal control (predicted `0`):** `+0.0556 pp` (90% CI `[-0.0300, +0.1407]`, TOST `p = 0.5468`).
- **Time-like edges (`S = DeltaR+DeltaT` static vs `A = DeltaR-DeltaT` alt):** `S = +0.5494 pp` (`p(>0)=9.999e-05`), `A = +0.3825 pp` (`p(>0)=9.999e-05`).
- **Round-0 (`t = 0`) commuting readout contrast:** `+0.7849 pp` (`p(>0)=9.999e-05`).

## K2: Competitive Baseline Check & Split Audit (`S5 LOPO-25k` vs `S1 Even/Odd`)
| Config | MWPM-1p | MWPM-2p | A2-Pair (S5) | B-Guided (S1 / S5) | C2-MLP (S1 / S5) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `d3_at_q4_5/X/r13` | `0.11134` | `0.09652` | `0.10140` | `0.09777 / 0.09767` | `0.09630 / 0.09724` |
| `d3_at_q4_5/Z/r13` | `0.09210` | `0.08204` | `0.08760` | `0.07922 / 0.07969` | `0.08036 / 0.07960` |
| `d5_at_q6_5/X/r13` | `0.07314` | `0.05152` | `0.06834` | `0.05358 / 0.05374` | `0.05446 / 0.05470` |
| `d5_at_q6_5/Z/r13` | `0.06066` | `0.04156` | `0.05664` | `0.04182 / 0.04191` | `0.04280 / 0.04300` |
| `d7_at_q6_7/X/r13` | `0.04636` | `0.02780` | `0.04502` | `0.02909 / 0.02876` | `0.03136 / 0.03142` |
| `d7_at_q6_7/Z/r13` | `0.04006` | `0.02322` | `0.03818` | `0.02405 / 0.02404` | `0.02636 / 0.02634` |

## K2 Projected Main-Study Half-Widths (`log(LER_S5/LER_S1)`)

- **`A1_pair_mix`:** d=3: rel=+0.20%, proj_HW95=0.05% (bar 0.75%); d=5: rel=-0.14%, proj_HW95=0.19% (bar 0.75%); d=7: rel=+0.21%, proj_HW95=0.29% (bar 1.25%)
- **`A2_pair_avg`:** d=3: rel=-0.07%, proj_HW95=0.03% (bar 0.75%); d=5: rel=+0.14%, proj_HW95=0.11% (bar 0.75%); d=7: rel=+0.65%, proj_HW95=0.23% (bar 1.25%)
- **`A1_hyp`:** d=3: rel=+0.01%, proj_HW95=0.05% (bar 0.75%); d=5: rel=+0.00%, proj_HW95=0.19% (bar 0.75%); d=7: rel=+0.40%, proj_HW95=0.36% (bar 1.25%)
- **`B_guided`:** d=3: rel=+0.20%, proj_HW95=0.09% (bar 0.75%); d=5: rel=+0.26%, proj_HW95=0.17% (bar 0.75%); d=7: rel=-0.64%, proj_HW95=0.37% (bar 1.25%)
- **`C1_logistic`:** d=3: rel=+0.30%, proj_HW95=0.13% (bar 0.75%); d=5: rel=-0.17%, proj_HW95=0.34% (bar 0.75%); d=7: rel=+0.40%, proj_HW95=0.90% (bar 1.25%)
- **`C2_mlp`:** d=3: rel=+0.10%, proj_HW95=0.26% (bar 0.75%); d=5: rel=+0.45%, proj_HW95=0.24% (bar 0.75%); d=7: rel=+0.07%, proj_HW95=0.84% (bar 1.25%)
