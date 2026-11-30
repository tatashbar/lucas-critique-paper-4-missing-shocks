"""Three additional computations for the paper (least squares by shock path, discounting, order test).  numpy, scipy.
Noise levels ILLUSTRATIVE.     Usage:  python -X utf8 extra_checks.py [draws]     (default 500)

 P1  Least-squares approximation of McKay and Wolf for a SET of shock paths (all reaching date 6, H = 12) in the three
     economies of Section 9: constant, geometric with rates 0.3, 0.6, 0.8, 0.95, and a hump.  Largest error over
     dates and error at date 0.  (The finite-order reconstruction is exact for every path; checked.)
 P2  Discounted Euler equation y_t = alpha y_(t+1) - sigma (i_t - pi_(t+1)) with the same Phillips curve: the response
     of inflation to the rate path is still of order 2, with Q(x) = (1 - alpha x)(1 - beta x) - sigma kappa x; its
     recurrence, the growth factor of the responses across horizons, and exact recovery from one shock.
 P3  Test of the order: H0 "order at most d0" by the minimum-distance residual sum of squares over sigma^2 against a
     chi-square with H - (2 d0 + 1) degrees of freedom (sigma known), New Keynesian economy, shock 0.6^t reaching
     date 8: rejection frequency of d0 = 1 (false: power) and of d0 = 2 (true: size) at the 5 per cent level.
     Minimum distance: grid (85 points for d0 = 1; 45 x 29 for d0 = 2) followed by a local refinement.
"""
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from check_finite_order import back_substitute, extend_by_recurrence, ps_matrix, nk_response, identify_ps
from check_structured import shift_poly, pinv_series, pmul

H = 12


def paths(m):
    t = np.arange(m + 1)
    out = {"constant": np.ones(m + 1), "hump": np.sin(np.pi * (t + 1) / (m + 2))}
    for r in (0.3, 0.6, 0.8, 0.95):
        out[f"geometric {r}"] = r ** t
    return out


def main():
    n_draw = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    rng = np.random.default_rng(20261208)
    m = 6
    u = 0.7 ** np.arange(H)
    Gnk, Unk = nk_response(H)
    a_, b_, s_ = 0.3, 0.6, 1.0
    l1, l2 = sorted(np.roots([b_, -1, a_]).real)
    gh = -(s_ / (b_ * l2)) * l2 ** (-np.arange(H))
    Gh = ps_matrix(l1, 0.0, gh, H)
    y0h = ps_matrix(l1, 0.0, -gh / s_, H) @ u
    econ = [("NK, i = 1.5 pi", Gnk, 1.5 * np.eye(H), Unk @ u, "FT", 2),
            ("NK, i = 1.5 pi(+1)", Gnk, 1.5 * np.diag(np.ones(H - 1), 1), Unk @ u, "FT", 2),
            ("hybrid, z = 1.5 y", Gh, 1.5 * np.eye(H), y0h, "PS", 1)]
    print("P1  least-squares approximation: error at date 0 / largest error over dates, by shock path")
    for name, G, K, y0, cls, d in econ:
        true = np.linalg.solve(np.eye(H) - G @ K, y0)
        line = []
        for pn, pv in paths(m).items():
            b = np.zeros(H)
            b[: m + 1] = pv
            a = G @ b
            C = (b - K @ a).reshape(-1, 1)
            s, *_ = np.linalg.lstsq(C, K @ y0, rcond=None)
            ls = y0 + a * s[0]
            if cls == "FT":
                g_all, _ = extend_by_recurrence(back_substitute(a, b, m), d, H)
                Gr = shift_poly(g_all, H)
            else:
                r_id, c_id, g_id = identify_ps(a, b, m, H)
                g_all, _ = extend_by_recurrence(g_id, d, H)
                Gr = ps_matrix(r_id, c_id, g_all, H)
            rec = np.linalg.solve(np.eye(H) - Gr @ K, y0)
            assert np.max(np.abs(rec - true)) < 1e-6 * (1 + np.max(np.abs(true))), (name, pn)
            line.append(f"{pn}: {abs(ls[0] - true[0]):.2f} / {np.max(np.abs(ls - true)):.2f}")
        print(f"   {name} (true y_0 = {true[0]:.3f}):  " + ";  ".join(line))

    print("P2  discounted Euler equation (sigma = 1, kappa = 0.1, beta = 0.99)")
    N = np.diag(np.ones(H - 1), 1)
    I = np.eye(H)
    for alpha in (1.0, 0.97, 0.9, 0.8):
        Sol = np.linalg.inv(np.block([[I - alpha * N, -N], [-0.1 * I, I - 0.99 * N]]))
        G = Sol[H:, :H] @ (-I)
        gam = G[0].copy()
        assert np.max(np.abs(G - shift_poly(gam, H))) < 1e-12
        b = np.zeros(H)
        b[:5] = 0.6 ** np.arange(5)                                   # a shock reaching date 4 = 2d
        g_all, q = extend_by_recurrence(back_substitute(G @ b, b, 4), 2, H)
        Qth = np.array([-(alpha + 0.99 + 0.1), alpha * 0.99])
        roots = np.roots([Qth[1], Qth[0], 1.0])
        print(f"   alpha = {alpha}: recurrence from one shock {np.round(q, 4)} (model: {np.round(Qth, 4)}); "
              f"largest error of the extended responses {np.max(np.abs(g_all - gam)):.1e}; growth factor across "
              f"horizons 1/min root = {1 / np.min(np.abs(roots)):.3f}")

    print("P3  test of the order (New Keynesian economy, true order 2)")
    m = 8
    b = np.zeros(H)
    b[: m + 1] = 0.6 ** np.arange(m + 1)
    a = Gnk @ b

    from estimators import Grid
    grids = {1: Grid([(q1,) for q1 in np.linspace(-2.2, -0.1, 85)], [b], 1, "FT"),
             2: Grid([(q1, q2) for q1 in np.linspace(-2.6, -0.4, 45) for q2 in np.linspace(0.0, 1.4, 29)], [b], 2, "FT")}

    def rss(an, d):
        def resid(q):
            Qf = np.zeros(H)
            Qf[0] = 1.0
            Qf[1: d + 1] = q
            inv = pinv_series(Qf, H)
            X = np.array([shift_poly(pmul(np.eye(H)[i], inv, H), H) @ b for i in range(d + 1)]).T
            p, *_ = np.linalg.lstsq(X, an, rcond=None)
            return X @ p - an
        g = grids[d]
        r = g.Proj @ an
        v = np.einsum("ij,ij->i", r, r)
        i0 = int(np.argmin(v))
        sol = least_squares(resid, g.pts[i0], method="lm", max_nfev=100)
        return min(2 * sol.cost, float(v[i0]))

    for sd in (0.01, 0.02, 0.05):
        sig = sd * np.max(np.abs(a))
        rej = {1: 0, 2: 0}
        for _ in range(n_draw):
            an = a + sig * rng.standard_normal(H)
            for d0 in (1, 2):
                if rss(an, d0) / sig ** 2 > chi2.ppf(0.95, H - (2 * d0 + 1)):
                    rej[d0] += 1
        print(f"   noise {int(sd * 100)}%: 'order at most 1' rejected in {rej[1] * 100 / n_draw:.1f}% of {n_draw} draws "
              f"(power); 'order at most 2' rejected in {rej[2] * 100 / n_draw:.1f}% (size, nominal 5%)")


if __name__ == "__main__":
    main()
