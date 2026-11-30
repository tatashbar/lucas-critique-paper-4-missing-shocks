# Programs

Python 3.11; packages: numpy, scipy (scipy only in `check_ceg.py`, `md_noise.py`, `extra_checks.py`).
`check_exact.py` uses the standard library only. Run in this folder. Seeds are fixed in the programs. Statement
numbers are those of the paper. Saved outputs are in `outputs/` (file name = program name; `_run_log.txt` gives
exit codes and times of the run that produced them).

| Command | What it checks or computes | Expected |
|---|---|---|
| `python -X utf8 check_exact.py 60` | Theorem 1 with both extremal responses, Theorem 3 (v), the exact example of Section 9.1; exact rational arithmetic | three lines ending `PASS`, last line `ALL PASS` |
| `python -X utf8 check_bounds.py 200` | Lemma 1, Theorem 1, Theorem 3 (i)-(iv), Proposition 2, Theorem 6, Proposition 8; count of least-squares values outside the interval | eight lines ending `PASS`, `13 of 2000`, last line `ALL PASS` |
| `python -X utf8 check_margin.py 200` | Propositions 4 and 5, Theorem 3 (v), Theorem 7, the Frobenius ball, the reference-centred set | lines `C1` to `C7` ending `PASS`, last line `ALL PASS` |
| `python -X utf8 check_ceg.py 300` | Theorem 3 against formulas (2.39)-(2.47) of Calafiore and El Ghaoui (2004) | one line ending `PASS`, then `ALL PASS` |
| `python -X utf8 check_structured.py 300` | Theorem 9, Proposition 10; ratio of structured to unstructured half-width | `S1`, `S2`, `S3`, `S5` ending `PASS`; `S4` median 0.139; `ALL PASS` |
| `python -X utf8 check_finite_order.py 200` | Theorem 11, Proposition 12; three economies of Section 9.2 | `F1`-`F3` and `E` ending `PASS`; `ALL PASS` |
| `python -X utf8 check_states.py 200` | Theorem 13; the indexation model of Section 9.2 | `T1`-`T3` ending `PASS`; `ALL PASS` |
| `python -X utf8 check_design.py` | Proposition 15 and the statements it rests on | five parts ending `ok`; `ALL OK` |
| `python -X utf8 example.py` | Section 9.1, synthetic example (two tables) | tables; the program asserts that the true value is in every interval |
| `python -X utf8 example_nk.py` | Section 9.2, intervals of Theorem 9 (iv) in the New Keynesian model | dates 5-11 identified, intervals for dates 0-4, `||M|| = 13.608` |
| `python -X utf8 check_noise.py 500` | Section 9.4: sensitivity, back-substitution estimator, wrong order; Proposition 14 | `V1` ending `PASS`; Monte Carlo lines are information |
| `python -X utf8 estimators.py 3000` | Section 9.4: the table (free, roots, shrinkage, two shocks, least squares): median, share of draws with error above 10, 90th percentile, range of the median over blocks of 300 draws; the narrower grid | the table of Section 9.4; about three minutes |
| `python -X utf8 extra_checks.py 500` | Section 9.3 (least squares by shock path); discounted Euler equation; order test | three parts `P1`, `P2`, `P3`; about two minutes |
| `python -X utf8 md_noise.py 200` | Section 9.4: minimum distance with local refinement (not used in the table; a cross-check) | two blocks; about fifteen minutes |

The checks verify formulas on random instances and support the statements; the proofs are in the paper. The
Monte Carlo experiments use synthetic economies and illustrative noise levels and prove nothing.
**How the minimum-distance estimators are computed** (`estimators.py`). For every point of a grid of denominator
coefficients (and of the autoregressive root in the hybrid economy) the numerator is fitted by least squares and
the residual sum of squares is recorded; the grid point with the smallest value is the estimate. There are no
starting values and no local refinement. No fit is discarded: every draw enters the median, the share above 10
and the percentile; a singular system would count as an infinite error (none occurred). The grids, the root
restriction and the shrinkage penalty with its reference point are written out at the head of the program and in
Section 9.4 of the paper. The errors of these estimators are very dispersed: medians of cells in which close to
half of the draws are bad, and 90th percentiles that lie where the bad draws begin, change with the seed, the
number of draws and the range of the grid. The program prints the range of the median over blocks of 300 draws
and the results on a narrower grid so that this can be seen. The order test in `extra_checks.py` uses a grid
followed by a local refinement (`scipy.optimize.least_squares`); a coarse grid alone inflates its statistic.

`check_design.py` checks Proposition 15 (its part 5) and four auxiliary statements on design that the paper does not use (parts 1 to 4).
