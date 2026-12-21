# Policy-Rule Counterfactuals after the Lucas Critique, Paper 4: Missing policy shocks, and what structure can and cannot buy

Tohid Atashbar. Version v1.0, 30 November 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24684401 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24684402 .

## What this is

A short paper (`paper/paper_missing_shocks.pdf`, 13 pages, with its LaTeX source) and the programs that produce
every number in it (`scripts/`), except the figures that Section 9.4 of the paper reports from a second,
independently written program, which is not in the package.

A researcher knows the effects of a few policy shocks and wants the outcome under a new feedback rule that
requires an instrument path outside their span. The paper says what the evidence does and does not determine,
under three levels of structure, and whether the answer can be used with noisy data.

## What is claimed

- **The main finding on estimation is negative.** The exact results are statements about identification in
  population.
- No structure beyond a norm bound: the identified set of a rule counterfactual is an ellipsoid with a closed-form
  interval (a theorem of Calafiore and El Ghaoui 2004, applied). The least-squares approximation of McKay and Wolf
  (2023) can lie outside it; its exact error is the rule residual passed through the unknown response and the
  feedback inverse; in the examples a ball around zero gives no bound for an ordinary rule.
- Time invariance in the anticipation horizon: a shock identifies the horizons it reaches and nothing beyond
  them. With predetermined states (time invariance plus a correction of low rank, the form of Auclert, Bardoczy,
  Rognlie and Straub 2021) it also identifies the backward-looking part, but counterfactual outcomes are in
  general not identified without a further restriction.
- Finite order (a linear recurrence across horizons): by the partial-realisation theorem, one shock reaching twice
  the order identifies every rule counterfactual in population.
- With noise of 2 per cent that reconstruction is unusable with one shock, whatever restriction on the roots or
  shrinkage is used; a test of the order restriction has no power in these experiments; with two shocks, at noise of 2 and 5 per cent, it beats least squares in one of two
  simulated economies. Least squares is biased, by an amount that depends on the shock path, but stable.
- Design: several short shocks never replace one long one.

## What is not claimed

- No new mathematics in the interval result (Calafiore and El Ghaoui 2004), in the determinacy radius (the static
  stability radius), or in the finite-order result (partial realisation). The paper's Section 2 names what is
  known.
- No method of estimation. No inference theory. No real data: all economies are synthetic and all noise levels
  are illustrative.
- The results say what the standard model implies one shock is worth, not that one shock suffices in the data.
- We did not find an earlier statement of the results that Section 2 of the paper lists as added; that section
  names the known results on which they rest.

## How to check

    cd scripts
    python -X utf8 check_exact.py 60
    python -X utf8 check_bounds.py 200
    python -X utf8 check_margin.py 200
    python -X utf8 check_ceg.py 300
    python -X utf8 check_structured.py 300
    python -X utf8 check_finite_order.py 200
    python -X utf8 check_states.py 200
    python -X utf8 check_design.py
    python -X utf8 example.py
    python -X utf8 example_nk.py
    python -X utf8 check_noise.py 500
    python -X utf8 estimators.py 3000
    python -X utf8 extra_checks.py 500
    python -X utf8 md_noise.py 200

`scripts/README.md` says what each program checks and what it prints; saved outputs are in `scripts/outputs/`.
To rebuild the paper: `pdflatex paper_missing_shocks.tex`, twice, in `paper/`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of the AI system Claude (Anthropic) and his own tool,
Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's
direction and step-by-step guidance; see the last section of the paper. The author is responsible for the content
and for any errors.

## Licence

Paper and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Policy-Rule Counterfactuals after the Lucas Critique, Paper 4: Missing policy shocks, and what structure can and cannot buy.* Version 1.0, 30 November 2026. https://doi.org/10.5281/zenodo.24684401 (all versions); https://github.com/tatashbar/lucas-critique-paper-4-missing-shocks.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
