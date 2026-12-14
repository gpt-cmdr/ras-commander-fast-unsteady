# Argmin-threshold rule (L2)

The 2D `Computations/Min Water Surface` and `Max Water Surface` datasets report, at each saved
time, the minimum (maximum) water surface over the cells whose solver stage is strictly above the
cell minimum elevation, with the selected cell in the matching `… Cell` dataset. A cell sitting
at its minimum elevation enters or leaves that set on a stage difference smaller than one f32
output ULP. When it leaves, the row value jumps to the next wet cell. The jump can exceed the
0.01 ft L2 tolerance even when every output water surface agrees to within one ULP.

`harness/compare.py` therefore grades such rows by membership instead of by value. The rule
applies at L2 only, to every engine the harness grades. L1 stays bitwise.

## The rule

A 2D `Computations/Min Water Surface` or `Max Water Surface` row is graded under the rule when its
|candidate − baseline| exceeds `--wse-tol` and its selected cell differs between the files. It
passes only when all three conditions hold. For `Max`, read "minimum" as "maximum" and
"lower" as "higher".

1. Both selected cells have output water surface equal across the two files within `--wse-tol`.
2. The threshold cell is the cell selected by the lower value: it is in that file's set and not
   in the other's. Its output depth (water surface − cell minimum elevation) is within one f32
   ULP of 0 in both files, |WSE − z| ≤ ulp(z) with z the f32 cell minimum elevation.
3. The candidate's value equals the minimum of its own output water surface over the cells with
   output depth > 0.

Rows whose selected cells agree keep the 0.01 ft value test, and so do rows with a different
cell but a value within tolerance. If more than 1% of a dataset's rows need the rule, every one
of those rows fails. The `… Cell` datasets stay ungraded at L2.

## Report

- The L2 water-surface maximum excludes the rows that passed under the rule. The per-dataset
  table still shows the raw maximum difference.
- The "Argmin-threshold rule" section of `report.md` lists every graded row: dataset, row, both
  selected cells and values, the threshold cell, and the result. `report.json` carries the same
  records under `l2.metrics.argmin_threshold`.
- When the verdict is L2 and N > 0 rows passed under the rule, the summary line and
  `verdict_detail` read `L2 (argmin-threshold rule: N rows)`. The `verdict` field stays `L2`.

## Evidence: BE18 (BaldEagle p18, two areas, diffusion wave)

An accelerated-solver candidate (AQ repeat 84495) failed L2 against native HEC-RAS 7.0.2 only on
`BaldEagleCr/Computations/Min Water Surface`. It matched native's selected cell on 864 of 865 Base
Output rows, within 6.10e-05 ft. The CPU faer reference matched native bitwise on every row.

| Input | SHA-256 |
|---|---|
| Native HEC-RAS 7.0.2 | `960e620a3f11f7d90fd289a9733555fd4d9bcc98db887e979fc02f8f619b1886` |
| Candidate 84495 | `367b246dfb2631e8daeb9c097b025ce0fa1bf4711edc39e452d59fde9d7bcb42` |
| CPU faer reference | `2a7181da81d441cd6e3e6f90966765daf20510696ca37a4930521b723a220436` |

The one material instant is Base Output row 71 (01JAN1999 17:55):

| | Native | Candidate | faer |
|---|---|---|---|
| `Min Water Surface` | 549.1875 | 549.2209 | 549.1875 |
| `Min Water Surface Cell` | 1612 | 1611 | 1612 |

| Cell | Minimum elevation (ft) | Output WSE, both files (ft) | f32 depth (ft) |
|---|---|---|---|
| 1612 | 549.1875 | 549.1875 | 0 |
| 1611 | 549.21875 | 549.2209 | 0.00214 |

- Output water surface differs by at most 6.10e-05 ft over the whole run. At row 71 both files
  have the same 234 cells with output depth > 0 and the same 3,125 physical cells at depth 0.
- Native reports cell 1612 at exactly its minimum elevation. Under the strict test, its solver
  stage was above that elevation by less than half an f32 ULP (about 3.05e-05 ft). The candidate's
  stage was not, so it excluded 1612 and took the next wet cell, 1611.
- On 225 of the 865 rows, native's selected cell has f32 depth exactly 0, so the row value depends
  on a depth below output precision.
- Under the rule, row 71 passes: (1) cells 1611 and 1612 agree within 6.1e-05 ft; (2) cell 1612
  has depth 0 in both files; (3) 549.2209 is the minimum over the candidate's 234 wet cells. The
  comparison reads `L2 (argmin-threshold rule: 1 rows)`. Before the rule it failed with
  max |dWSE| 0.0334 ft.

## Tests

`harness/test_compare_argmin_threshold.py` uses the row-71 arrays as exact f32 bit patterns
(`harness/fixtures/be18_row71_min_water_surface.json`). The fixture keeps the cells with output
depth > 0 in either file and both selected cells. The real row passes, and each mutation fails only
its own condition:

| Mutation | Fails |
|---|---|
| Baseline WSE at a selected cell +0.02 ft | (1) |
| Threshold cell wet by 5 mm in the baseline | (2) |
| Candidate value 0.001 ft above its wet-set minimum | (3) |

A three-cell `Max` case checks the symmetric form, with its own (2) and (3) mutations.
End-to-end tests through `compare()` cover the report listing, the verdict text, the 1% bound
(2 of 100 rows fail) and a failing row that counts against the WSE tolerance.
