# P2-00 stock-plan refusal ledger

The frozen 31-plan sweep used the release Skyline executable at `4f4b3a6bc873609d4961e7394b082d5a8792c884`, with Intel libm and computed initial conditions. The input was the same set of retained completed plan HDFs and sidecars used in the previous sweep. Native results are from RAS Commander runs on worker04 with HEC-RAS 7.0.2 October 2026 at one core. Native solver SHA-256 is `5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f`.

All 31 plans reached whole-file L1 with computed initial conditions. The [integration 3 handoff](../handoffs/2026-11-30-integration-3.md) records the navigation, lateral, storage and pump qualifications.

| Stock plan | Native compute (ms) | Result | Bitwise datasets and Summary attributes or refusal |
|---|---:|---|---|
| JunctionHydraulics p04 | 656 | L1 | 48/48 · 24/24 |
| 3ReachUnsteady p02 | 1094 | L1 | 48/48 · 24/24 |
| JunctionHydraulics p03 | 547 | L1 | 48/48 · 24/24 |
| 3ReachUnsteady p01 | 750 | L1 | 57/57 · 24/24 |
| CulvertFlap p01 | 843 | L1 | 88/88 · 24/24 |
| Beav_Culvert p01 | 1062 | L1 | 51/51 · 24/24 |
| IBStageFlowTest p01 | 1250 | L1 | 60/60 · 24/24 |
| Inline_3Gates p01 | 719 | L1 | 60/60 · 24/24 |
| JunctionHydraulics p01 | 703 | L1 | 57/57 · 24/24 |
| JunctionHydraulics p02 | 454 | L1 | 57/57 · 24/24 |
| LatWeirCulverts p01 | 734 | L1 | 88/88 · 24/24 |
| Overflow p01 | 953 | L1 | 54/54 · 24/24 |
| Overflow p02 | 766 | L1 | 54/54 · 24/24 |
| Overflow p06 | 2157 | L1 | 54/54 · 24/24 |
| Overflow p07 | 891 | L1 | 54/54 · 24/24 |
| Beaver_LS_SAConn p01 | 797 | L1 | 100/100 · 24/24 |
| TwoGateGrps p01 | 703 | L1 | 91/91 · 24/24 |
| UnsteadyEncroachment p02 | 1282 | L1 | 51/51 · 24/24 |
| beaver p03 | 860 | L1 | 51/51 · 24/24 |
| HagerLatWeir p06 | 516 | L1 | 69/69 · 24/24 |
| HagerLatWeir p07 | 469 | L1 | 69/69 · 24/24 |
| HagerLatWeir p08 | 797 | L1 | 69/69 · 24/24 |
| Ungaged_area p03 | 985 | L1 | 48/48 · 24/24 |
| LatMultXS p01 | 610 | L1 | 85/85 · 24/24 |
| Diamond p01 | 750 | L1 | 145/145 · 24/24 |
| ElevControledGates p01 | 625 | L1 | 54/54 · 24/24 |
| MixedFlow p02 | 11187 | L1 | 48/48 · 24/24 |
| ModPulsRoutingTes p06 | 4344 | L1 | 48/48 · 24/24 |
| Overflow p03 | 1218 | L1 | 54/54 · 24/24 |
| Overflow p04 | 750 | L1 | 54/54 · 24/24 |
| Pumps p01 | 1140 | L1 | 91/91 · 24/24 |

The worker04 receipt is `C:\RAS_Agent_Scratch\fast-unsteady\integration-3\stock-diamond\index.json`. The preceding sweeps include `stock-rule-pool/index.json`, `stock-p2b-radial/index.json` and `stock-p2b-flap/index.json`. Dedicated comparisons in `p2b-radial-check` retain L1 for SCflapForward and SCflapReverse with both initial states.

RuleAndTimeSeries p01 and RuleTSArea qualify outside the frozen set. Both match 84/84 result datasets and 24/24 nonvolatile Summary attributes with computed and native starts. Their receipts are in `rule-ts-effective-floor`.

RulePoolAndLat p01 also qualifies outside the frozen set. It matches 82/82 result datasets and 24/24 nonvolatile Summary attributes with computed and native starts in `rule-pool-fd`.

## Integration 3 time-of-day rule checkpoint

Release solver `a243ea90e9714536b34ef2c7acec81476c10115f` produced 17 whole-file L1 results, one completed plan with differences, and 13 refusals in the computed-start sweep. The worker04 receipt is `C:\RAS_Agent_Scratch\fast-unsteady\integration-3\stock-rule-qualified\index.json`. RuleTimeofDay p01 is a dedicated fixture outside the frozen set. It reached whole-file L1 with 56/56 result datasets and 24/24 nonvolatile Summary attributes in both initial-condition modes against native 7.0.2 at one core. See the [integration 3 qualification](../handoffs/2026-11-30-integration-3.md#time-of-day-rule-qualification).
