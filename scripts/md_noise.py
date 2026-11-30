"""minimum-distance version of the finite-order reconstruction under noise (Section 9 of the paper).
numpy and scipy, fixed seed.  Noise levels are ILLUSTRATIVE.     Usage:  python -X utf8 md_noise.py [draws]   (default 200)

Estimator: the response is a(theta) = (I - rho N')^-1 P(N) Q(N)^-1 b with deg P, deg Q <= d.  For given (q, rho) the
model is linear in the coefficients of P, so they are concentrated out by least squares; (q, rho) are found by a grid
search followed by a local refinement of the residual sum of squares over ALL H observed dates.
"""
import sys
import numpy as np
from scipy.optimize import least_squares

from check_noise import economies, mw_ls, H, M
from check_structured import shift_poly, pinv_series, pmul
from check_finite_order import ps_matrix


def basis(q, rho, b, d):
    Qf = np.zeros(H)
    Qf[0] = 1.0
    Qf[1: d + 1] = q
    inv = pinv_series(Qf, H)
    cols, gams = [], []
    for i in range(d + 1):
        p = np.zeros(H)
        p[i] = 1.0
        g = pmul(p, inv, H)
        gams.append(g)
        cols.append(ps_matrix(rho, 0.0, g, H) @ b)
    return np.array(cols).T, np.array(gams)


def fit(a, b, d, cls, grid):
    def resid(par):
        q, rho = par[:d], (par[d] if cls == "PS" else 0.0)
        X, _ = basis(q, rho, b, d)
        p, *_ = np.linalg.lstsq(X, a, rcond=None)
        return X @ p - a
    best = None
    for par in grid:
        r = resid(np.array(par))
        v = r @ r
        if best is None or v < best[0]:
            best = (v, np.array(par, float))
    sol = least_squares(resid, best[1], method="lm", max_nfev=200)
    par = sol.x if sol.cost * 2 <= best[0] else best[1]
    q, rho = par[:d], (par[d] if cls == "PS" else 0.0)
    X, gams = basis(q, rho, b, d)
    p, *_ = np.linalg.lstsq(X, a, rcond=None)
    return ps_matrix(rho, 0.0, gams.T @ p, H), q, rho


def main():
    n_draw = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(20261207)
    for name, (G, K, y0, cls, d, b) in economies().items():
        if cls == "FT":
            grid = [(q1, q2) for q1 in np.linspace(-2.6, -0.4, 23) for q2 in np.linspace(0.0, 1.4, 15)]
        else:
            grid = [(q1, rho) for q1 in np.linspace(-1.2, -0.1, 23) for rho in np.linspace(0.0, 0.9, 19)]
        true = np.linalg.solve(np.eye(H) - G @ K, y0)
        a = G @ b
        Grec, q, rho = fit(a, b, d, cls, grid)
        rec = np.linalg.solve(np.eye(H) - Grec @ K, y0)
        print(f"== {name}: without noise the minimum-distance fit gives q = {np.round(q, 4)}, rho = {rho:.4f}, "
              f"largest error of the counterfactual {np.max(np.abs(rec - true)):.1e} (largest |true| "
              f"{np.max(np.abs(true)):.3f})")
        for sd in (0.02, 0.05, 0.20):
            ef, el = [], []
            for _ in range(n_draw):
                an = a + sd * np.max(np.abs(a)) * rng.standard_normal(H)
                Gr, _, _ = fit(an, b, d, cls, grid)
                try:
                    ef.append(np.max(np.abs(np.linalg.solve(np.eye(H) - Gr @ K, y0) - true)))
                except np.linalg.LinAlgError:
                    ef.append(np.inf)
                el.append(np.max(np.abs(mw_ls(an, b, K, y0) - true)))
            ef, el = np.array(ef), np.array(el)
            print(f"   noise {int(sd * 100):2d}%: minimum distance: median error {np.median(ef):.3f}, 90th percentile "
                  f"{np.quantile(ef, 0.9):.3f}; McKay-Wolf least squares: median {np.median(el):.3f}, 90th percentile "
                  f"{np.quantile(el, 0.9):.3f}; minimum distance closer in {np.mean(ef < el) * 100:.0f}% of {n_draw} draws")


if __name__ == "__main__":
    main()
