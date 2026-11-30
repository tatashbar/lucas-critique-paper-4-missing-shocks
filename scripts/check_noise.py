"""noise, over-identification, order selection and several outcomes for Proposition 12 (Section 9 and
Proposition 14 of the paper).  numpy, fixed seed.  All noise levels are ILLUSTRATIVE, not calibrated to a study.

Usage:  python -X utf8 check_noise.py [number_of_draws]      (default 500)

Economies (H = 12, one shock b_t = 0.6^t for t <= m, m = 8):  NK = three-equation New Keynesian model, outcome
inflation, new rule i = 1.5 pi (class FT, order 2);  HY = hybrid model with one lag, new rule z = 1.5 y (class PS,
order 1).
 N1  Order test without noise: singular values of the matrix of recurrence equations for d' = 1, 2, 3.
 N2  First-order sensitivity: norm of the derivative of the reconstructed counterfactual path with respect to the
     observed response (finite differences), and the same for the least-squares approximation; condition number of
     the recurrence system.
 N3  Monte Carlo: independent normal errors on the observed response with standard deviation 2%, 5% and 20% of its
     largest absolute value.  Estimator: back-substitution, recurrence coefficients by least squares over all
     available horizons, order assumed known.  Reported: median and 90th percentile of the largest error over dates
     of the reconstructed counterfactual, the same for McKay-Wolf least squares, and the share of draws in which the
     finite-order reconstruction is closer to the truth.
 N4  Wrong order under noise (5%): d' = d - 1 (where possible) and d' = d + 1.
 V1  Several outcomes (inflation and output), one instrument: both response sequences obey the same recurrence;
     stacking them, a shock of duration m >= d + d/2 identifies it (here m = 3 for d = 2); the counterfactual for a
     rule responding to both outcomes is reproduced.
"""
import sys
import numpy as np

from check_finite_order import back_substitute, ps_matrix, nk_response
from check_structured import shift_poly

H, M = 12, 8


def recurrence_ls(g, d):
    """Least squares for q in g_j + q_1 g_(j-1) + ... + q_d g_(j-d) = 0, j = d+1..len(g)-1."""
    rows = np.array([[g[j - k] for k in range(1, d + 1)] for j in range(d + 1, len(g))])
    rhs = -np.array([g[j] for j in range(d + 1, len(g))])
    q, *_ = np.linalg.lstsq(rows, rhs, rcond=None)
    return q, rows


def extend(g, q, Hn):
    out = np.zeros(Hn)
    out[: len(g)] = g
    d = len(q)
    for j in range(len(g), Hn):
        out[j] = -sum(q[k - 1] * out[j - k] for k in range(1, d + 1))
    return out


def economies():
    u = 0.7 ** np.arange(H)
    b = np.zeros(H)
    b[: M + 1] = 0.6 ** np.arange(M + 1)
    Gnk, Unk = nk_response(H)
    a_, b_, s_ = 0.3, 0.6, 1.0
    l1, l2 = sorted(np.roots([b_, -1, a_]).real)
    gh = -(s_ / (b_ * l2)) * l2 ** (-np.arange(H))
    Gh = ps_matrix(l1, 0.0, gh, H)
    y0h = ps_matrix(l1, 0.0, -gh / s_, H) @ u
    return {"NK": (Gnk, 1.5 * np.eye(H), Unk @ u, "FT", 2, b), "HY": (Gh, 1.5 * np.eye(H), y0h, "PS", 1, b)}


def reconstruct(a, b, K, y0, cls, d):
    if cls == "FT":
        g = back_substitute(a, b, M)
        rho = 0.0
    else:
        tail = np.arange(M + 2, H)
        rho = float(a[tail] @ a[tail - 1] / (a[tail - 1] @ a[tail - 1]))     # least squares on a_t = rho a_(t-1)
        w = a.copy()
        w[1:] -= rho * a[:-1]
        g = back_substitute(w, b, M)
    q, rows = recurrence_ls(g, d)
    Grec = ps_matrix(rho, 0.0, extend(g, q, H), H)
    return np.linalg.solve(np.eye(H) - Grec @ K, y0), g, rows


def mw_ls(a, b, K, y0):
    C = (b - K @ a).reshape(-1, 1)
    s, *_ = np.linalg.lstsq(C, K @ y0, rcond=None)
    return y0 + a * s[0]


def main():
    n_draw = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    rng = np.random.default_rng(20261206)
    ok = True
    for name, (G, K, y0, cls, d, b) in economies().items():
        true = np.linalg.solve(np.eye(H) - G @ K, y0)
        a = G @ b
        rec, g, rows = reconstruct(a, b, K, y0, cls, d)
        ok &= np.max(np.abs(rec - true)) < 1e-8
        print(f"== {name} (class {cls}, order {d}); largest |true counterfactual| {np.max(np.abs(true)):.3f}")
        for dd in (1, 2, 3):
            R = np.array([[g[j - k] for k in range(0, dd + 1)] for j in range(dd + 1, len(g))])
            sv = np.linalg.svd(R, compute_uv=False)
            print(f"   N1 order test d' = {dd}: smallest / largest singular value of the recurrence equations "
                  f"{sv[-1] / sv[0]:.1e}")
        eps = 1e-6 * np.max(np.abs(a))
        J = np.zeros((H, H))
        Jl = np.zeros((H, H))
        ls0 = mw_ls(a, b, K, y0)
        for i in range(H):
            ap = a.copy()
            ap[i] += eps
            J[:, i] = (reconstruct(ap, b, K, y0, cls, d)[0] - rec) / eps
            Jl[:, i] = (mw_ls(ap, b, K, y0) - ls0) / eps
        print(f"   N2 sensitivity of the counterfactual path to the observed response (spectral norm of the "
              f"derivative): finite order {np.linalg.norm(J, 2):.1f}, least squares {np.linalg.norm(Jl, 2):.1f}; "
              f"condition number of the recurrence system {np.linalg.cond(rows):.1f}")
        for sd in (0.02, 0.05, 0.20):
            ef, el = [], []
            for _ in range(n_draw):
                an = a + sd * np.max(np.abs(a)) * rng.standard_normal(H)
                try:
                    rf = reconstruct(an, b, K, y0, cls, d)[0]
                    ef.append(np.max(np.abs(rf - true)))
                except np.linalg.LinAlgError:
                    ef.append(np.inf)
                el.append(np.max(np.abs(mw_ls(an, b, K, y0) - true)))
            ef, el = np.array(ef), np.array(el)
            print(f"   N3 noise {int(sd * 100):2d}%: finite order: median error {np.median(ef):.3f}, 90th percentile "
                  f"{np.quantile(ef, 0.9):.3f}; least squares: median {np.median(el):.3f}, 90th percentile "
                  f"{np.quantile(el, 0.9):.3f}; finite order closer in {np.mean(ef < el) * 100:.0f}% of {n_draw} draws")
        for dd in (d - 1, d + 1):
            if dd < 1:
                continue
            ef = []
            for _ in range(n_draw):
                an = a + 0.05 * np.max(np.abs(a)) * rng.standard_normal(H)
                ef.append(np.max(np.abs(reconstruct(an, b, K, y0, cls, dd)[0] - true)))
            ef = np.array(ef)
            print(f"   N4 noise 5%, order {dd} imposed instead of {d}: median error {np.median(ef):.3f}, "
                  f"90th percentile {np.quantile(ef, 0.9):.3f}")

    # ---------------- V1: two outcomes, one instrument
    N = np.diag(np.ones(H - 1), 1)
    I = np.eye(H)
    Sol = np.linalg.inv(np.block([[I - N, -1.0 * N], [-0.1 * I, I - 0.99 * N]]))
    Gy, Gp = Sol[:H, :H] @ (-I), Sol[H:, :H] @ (-I)
    u = 0.7 ** np.arange(H)
    y0y, y0p = Sol[:H, H:] @ u, Sol[H:, H:] @ u
    m2 = 3
    b = np.zeros(H)
    b[: m2 + 1] = 0.6 ** np.arange(m2 + 1)
    gy, gp = back_substitute(Gy @ b, b, m2), back_substitute(Gp @ b, b, m2)
    d = 2
    rows = np.array([[g[j - k] for k in range(1, d + 1)] for g in (gy, gp) for j in range(d + 1, m2 + 1)])
    rhs = -np.array([g[j] for g in (gy, gp) for j in range(d + 1, m2 + 1)])
    q = np.linalg.solve(rows, rhs)
    Gy_r, Gp_r = shift_poly(extend(gy, q, H), H), shift_poly(extend(gp, q, H), H)
    Gs, Gs_r = np.vstack([Gy, Gp]), np.vstack([Gy_r, Gp_r])
    Kv = np.hstack([0.5 * I, 1.5 * I])                              # i = 0.5 y + 1.5 pi
    y0v = np.concatenate([y0y, y0p])
    true = np.linalg.solve(np.eye(2 * H) - Gs @ Kv, y0v)
    rec = np.linalg.solve(np.eye(2 * H) - Gs_r @ Kv, y0v)
    v_ok = np.max(np.abs(rec - true)) < 1e-8 and np.max(np.abs(q - np.array([-2.09, 0.99]))) < 1e-8
    print(f"V1 (two outcomes, one instrument, shock of duration m = {m2}): common recurrence {np.round(q, 4)}; "
          f"largest error of the reconstructed counterfactual for the rule i = 0.5 y + 1.5 pi "
          f"{np.max(np.abs(rec - true)):.1e}:", "PASS" if v_ok else "FAIL")
    ok &= v_ok
    print("ALL PASS (exact statements; the Monte Carlo lines are information)" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
