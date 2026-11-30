"""ONE bounded attempt at a stable estimator of the finite-order reconstruction (Section 9 of the paper).
numpy, fixed seed.  Noise levels ILLUSTRATIVE.       Usage:  python -X utf8 estimators.py [draws]     (default 300)

Design as in Section 9: New Keynesian economy (class FT, order 2, rule i = 1.5 pi) and hybrid economy (class PS,
order 1, rule z = 1.5 y), H = 12, shock 0.6^t reaching date 8, independent normal errors with standard deviation
2, 5 and 20 per cent of the largest response, error = largest over dates of |reconstructed - true counterfactual|.
All estimators are minimum distance on a grid of (q) or (q, rho), the numerator being concentrated out by least squares.
  U   unconstrained grid (as in Section 9, without local refinement)
  A   roots restricted by theory: NK: Q(x) = (1 - alpha x)(1 - beta x) - s x with alpha in [0.8, 1], beta in
      {0.97, 0.99, 1}, s = sigma*kappa in [0.02, 0.30];  hybrid: rho in [0, 0.9], cross-horizon ratio in [0.5, 0.95]
  B   shrinkage towards a (wrong) reference model: penalty |q - q_ref|^2 / tau^2 added to RSS / sigma^2, tau = 0.1;
      reference NK with s = 0.15 instead of 0.10; hybrid with ratio 0.70 instead of 0.785 and rho 0.30 instead of 0.392
  C   two shocks, 0.6^t and 0.9^t, both reaching date 8, independent errors; unconstrained grid; the least-squares
      comparator then also uses both shocks
How the minimiser is computed: for every grid point the numerator is fitted by least squares and the residual sum
of squares recorded; the grid point with the smallest value is the estimate.  No starting values, no local
refinement.  No fit is discarded: every draw enters the median, the share and the percentile; a singular I - G K
would count as an infinite error (none occurred).
Printed for each estimator: the median error, the share of draws with error above 10, the 90th percentile, and the
smallest and largest median over consecutive blocks of 300 draws (how much a median over 300 draws moves).
At the end, for the New Keynesian economy at 5 per cent: the unconstrained estimators on a narrower grid
(q1 in 31 points of [-2.6, -1.4], q2 in 26 points of [0.5, 1.5]), which is itself a restriction.
"""
import sys
import numpy as np

from check_noise import economies, mw_ls, H
from check_structured import pinv_series, pmul
from check_finite_order import ps_matrix


def design(q, rho, b, d):
    Qf = np.zeros(H)
    Qf[0] = 1.0
    Qf[1: d + 1] = q
    inv = pinv_series(Qf, H)
    gams = np.array([pmul(np.eye(H)[i], inv, H) for i in range(d + 1)])
    X = np.array([ps_matrix(rho, 0.0, g, H) @ b for g in gams]).T
    return X, gams


class Grid:
    def __init__(self, pts, bs, d, cls):
        self.pts, self.d, self.cls = [np.array(p_, float) for p_ in pts], d, cls
        self.X, self.Proj, self.gams = [], [], []
        for p_ in self.pts:
            q, rho = p_[:d], (p_[d] if cls == "PS" else 0.0)
            Xs, gm = [], None
            for b in bs:
                X, gm = design(q, rho, b, d)
                Xs.append(X)
            X = np.vstack(Xs)
            self.X.append(X)
            self.Proj.append(np.eye(X.shape[0]) - X @ np.linalg.pinv(X))
            self.gams.append(gm)
        self.Proj = np.array(self.Proj)

    def fit(self, a, penalty=None):
        r = self.Proj @ a
        rss = np.einsum("ij,ij->i", r, r)
        if penalty is not None:
            rss = rss + penalty
        i = int(np.argmin(rss))
        p, *_ = np.linalg.lstsq(self.X[i], a, rcond=None)
        q, rho = self.pts[i][: self.d], (self.pts[i][self.d] if self.cls == "PS" else 0.0)
        return ps_matrix(rho, 0.0, self.gams[i].T @ p, H)


def main():
    n_draw = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rng = np.random.default_rng(20261209)
    b2 = np.zeros(H)
    b2[:9] = 0.9 ** np.arange(9)
    for name, (G, K, y0, cls, d, b) in economies().items():
        true = np.linalg.solve(np.eye(H) - G @ K, y0)
        if cls == "FT":
            ptsU = [(q1, q2) for q1 in np.linspace(-2.6, -0.4, 45) for q2 in np.linspace(0.0, 1.4, 29)]
            ptsA = [(-(al + be + s), al * be) for al in np.linspace(0.8, 1.0, 11) for be in (0.97, 0.99, 1.0)
                    for s in np.linspace(0.02, 0.30, 15)]
            qref = np.array([-(1.0 + 0.99 + 0.15), 0.99])
        else:
            ptsU = [(q1, rho) for q1 in np.linspace(-1.2, -0.1, 45) for rho in np.linspace(0.0, 0.9, 37)]
            ptsA = [(-r, rho) for r in np.linspace(0.5, 0.95, 19) for rho in np.linspace(0.0, 0.9, 37)]
            qref = np.array([-0.70, 0.30])
        gU, gA = Grid(ptsU, [b], d, cls), Grid(ptsA, [b], d, cls)
        gC = Grid(ptsU, [b, b2], d, cls)
        dist = np.array([np.sum((p_ - qref) ** 2) for p_ in gU.pts])
        a1, a2 = G @ b, G @ b2
        for gname, g in (("U", gU), ("A", gA)):
            rec = np.linalg.solve(np.eye(H) - g.fit(a1) @ K, y0)
            print(f"== {name}, grid {gname}: error without noise {np.max(np.abs(rec - true)):.3f} "
                  f"(the grid does not contain the truth exactly)")
        for sd in (0.02, 0.05, 0.20):
            sig1, sig2 = sd * np.max(np.abs(a1)), sd * np.max(np.abs(a2))
            E = {k_: [] for k_ in ("U", "A", "B", "C", "LS", "LS2")}
            for _ in range(n_draw):
                an1 = a1 + sig1 * rng.standard_normal(H)
                an2 = a2 + sig2 * rng.standard_normal(H)
                for key, Gr in (("U", gU.fit(an1)), ("A", gA.fit(an1)),
                                ("B", gU.fit(an1, penalty=dist / 0.1 ** 2 * sig1 ** 2)),
                                ("C", gC.fit(np.concatenate([an1, an2])))):
                    try:
                        E[key].append(np.max(np.abs(np.linalg.solve(np.eye(H) - Gr @ K, y0) - true)))
                    except np.linalg.LinAlgError:
                        E[key].append(np.inf)
                E["LS"].append(np.max(np.abs(mw_ls(an1, b, K, y0) - true)))
                C2 = np.column_stack([b - K @ an1, b2 - K @ an2])
                s2, *_ = np.linalg.lstsq(C2, K @ y0, rcond=None)
                E["LS2"].append(np.max(np.abs(y0 + np.column_stack([an1, an2]) @ s2 - true)))
            print(f"   noise {int(sd * 100):2d}%   median | share of draws with error above 10, per cent | 90th percentile | "
                  f"smallest and largest median over blocks of 300 draws")
            for k_, v in E.items():
                v = np.array(v)
                bl = [np.median(v[i_: i_ + 300]) for i_ in range(0, len(v) - 299, 300)] or [np.median(v)]
                print(f"      {k_:3s}  {np.median(v):6.2f} | {100 * np.mean(v > 10):5.1f} | {np.quantile(v, 0.9):9.3g} | "
                      f"{min(bl):.2f} to {max(bl):.2f}")
        print("   legend: U unconstrained, A roots restricted, B shrinkage to a reference, C two shocks (compare with "
              "LS2), LS least squares with one shock, LS2 with two shocks")
        if name == "NK":
            # the unconstrained estimator on a narrower grid (itself a restriction), one and two shocks, 5 per cent
            ptsN = [(q1, q2) for q1 in np.linspace(-2.6, -1.4, 31) for q2 in np.linspace(0.5, 1.5, 26)]
            gN, gN2 = Grid(ptsN, [b], d, cls), Grid(ptsN, [b, b2], d, cls)
            r2 = np.random.default_rng(77)
            s1, s2 = 0.05 * np.max(np.abs(a1)), 0.05 * np.max(np.abs(a2))
            V = {"U": [], "U narrow grid": [], "C": [], "C narrow grid": []}
            for _ in range(n_draw):
                an1 = a1 + s1 * r2.standard_normal(H)
                an2 = a2 + s2 * r2.standard_normal(H)
                for key, Gr in (("U", gU.fit(an1)), ("U narrow grid", gN.fit(an1)),
                                ("C", gC.fit(np.concatenate([an1, an2]))),
                                ("C narrow grid", gN2.fit(np.concatenate([an1, an2])))):
                    V[key].append(np.max(np.abs(np.linalg.solve(np.eye(H) - Gr @ K, y0) - true)))
            print("   grid range, noise 5% (other seed):  median | share above 10, per cent | 90th percentile")
            for key, v in V.items():
                v = np.array(v)
                print(f"      {key:14s} {np.median(v):6.2f} | {100 * np.mean(v > 10):5.1f} | {np.quantile(v, 0.9):9.3g}")


if __name__ == "__main__":
    main()
