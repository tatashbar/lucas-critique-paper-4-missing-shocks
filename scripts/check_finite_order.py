"""checks of Theorem 11 and Proposition 12 of the paper and the three simulated economies of Section 9.
numpy, fixed seed.     Usage:  python -X utf8 check_finite_order.py [number_of_instances]    (default 200)

Classes (N = forward shift, N' = backward shift, H dates, outcomes and instrument of length H):
  FT   G = gam(N)                                   forward-looking, time-invariant (Theorem 9)
  PS   G = (I - rho N')^-1 (gam(N) + c N')          the same with one predetermined state (Theorem 11)
  finite order d:  gam(x) = P(x)/Q(x), deg P <= d, deg Q <= d, Q(0) = 1 (Proposition 12): then
                   gam_j = -(q_1 gam_(j-1) + ... + q_d gam_(j-d)) for j > d.

 F1  Proposition 12: from one shock of duration m >= 2d in class FT with gam of order d, all horizons are recovered
     (back-substitution for gam_0..gam_m, then the recurrence from the Hankel system), hence G and every counterfactual.
 F2  Theorem 11 (i): in class PS one shock of duration m <= H-3 identifies rho (from a_t = rho a_(t-1), t >= m+2),
     c (from date m+1) and gam_0..gam_m.  With finite order d and m >= 2d, G is recovered completely.
 F3  Theorem 11 (ii): in class PS with rho != 0 the last outcome y_(H-1) and det(I - G K) change when an unidentified
     horizon gam_(m+1) changes (in class FT they do not).
 E   Three simulated economies: truth, McKay-Wolf least squares, finite-order structured value, unstructured ball.
"""
import sys
import numpy as np

from check_structured import shift_poly, pinv_series, pmul


def back_substitute(a, b, m):
    g = np.zeros(m + 1)
    for i in range(m + 1):
        g[i] = (a[m - i] - sum(g[j] * b[m - i + j] for j in range(i))) / b[m]
    return g


def extend_by_recurrence(g, d, H):
    """g: identified gam_0..gam_m with m >= 2d.  Solve the Hankel system for q and extend to H coefficients."""
    Hk = np.array([[g[d + 1 + i - k] for k in range(1, d + 1)] for i in range(d)])       # rows j = d+1..2d
    rhs = -np.array([g[d + 1 + i] for i in range(d)])
    q = np.linalg.solve(Hk, rhs)
    out = np.zeros(H)
    out[: len(g)] = g
    for j in range(len(g), H):
        out[j] = -sum(q[k - 1] * out[j - k] for k in range(1, d + 1))
    return out, q


def ps_matrix(rho, c, gam, H):
    Nb = np.diag(np.ones(H - 1), -1)
    return np.linalg.solve(np.eye(H) - rho * Nb, shift_poly(gam, H) + c * Nb)


def identify_ps(a, b, m, H):
    rho = a[m + 2] / a[m + 1]
    w = a.copy()
    w[1:] -= rho * a[:-1]                                   # (I - rho N') a = gam(N) b + c N' b
    c = w[m + 1] / b[m]
    r = w.copy()
    r[1:] -= c * b[:-1]
    return rho, c, back_substitute(r, b, m)


def nk_response(H, sigma=1.0, kappa=0.1, beta=0.99):
    N = np.diag(np.ones(H - 1), 1)
    I = np.eye(H)
    Sol = np.linalg.inv(np.block([[I - N, -sigma * N], [-kappa * I, I - beta * N]]))
    return Sol[H:, :H] @ (-sigma * I), Sol[H:, H:]


def unstructured(Gref, rho, b, K, y0, e, l):
    H = len(b)
    U, _, _ = np.linalg.svd(b.reshape(-1, 1), full_matrices=True)
    Q = U[:, 1:]
    T0 = np.linalg.inv(np.eye(H) - Gref @ K)
    M = rho * Q.T @ K @ T0
    nM = np.linalg.norm(M, 2)
    if nM >= 1:
        return nM, None
    ystar = T0 @ (y0 + Gref @ e)
    av = rho * T0.T @ l
    bv = Q.T @ (K @ ystar + e)
    Nn = np.eye(H) - M.T @ M
    cu = l @ ystar + av @ np.linalg.solve(Nn, M.T @ bv)
    wu = np.sqrt(av @ np.linalg.solve(Nn, av)) * np.sqrt(bv @ np.linalg.solve(np.eye(H - 1) - M @ M.T, bv))
    return nM, (cu - wu, cu + wu)


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(20261204)
    bad1 = bad2 = bad3 = 0
    done = 0
    while done < n_inst:
        d = int(rng.integers(1, 4))
        H = int(rng.integers(2 * d + 6, 2 * d + 10))
        m = int(rng.integers(2 * d, H - 3))
        roots = rng.uniform(1.2, 3.0, d) * rng.choice([-1, 1], d)            # roots of Q outside the unit disc
        Qp = np.array([1.0])
        for r_ in roots:
            Qp = np.convolve(Qp, [1.0, -1.0 / r_])
        Qfull = np.zeros(H)
        Qfull[: d + 1] = Qp
        Pfull = np.zeros(H)
        Pfull[: d + 1] = rng.standard_normal(d + 1)
        gam = pmul(Pfull, pinv_series(Qfull, H), H)
        b = np.zeros(H)
        b[: m + 1] = rng.standard_normal(m + 1)
        b[m] = rng.uniform(0.5, 1.5)
        K = rng.standard_normal((H, H)) * 0.2
        y0, e = rng.standard_normal(H), rng.standard_normal(H)
        # F1
        G = shift_poly(gam, H)
        g_id = back_substitute(G @ b, b, m)
        try:
            g_all, q = extend_by_recurrence(g_id, d, H)
        except np.linalg.LinAlgError:
            continue
        if np.linalg.cond(np.array([[g_id[d + 1 + i - k] for k in range(1, d + 1)] for i in range(d)])) > 1e8:
            continue
        done += 1
        scale = 1 + np.max(np.abs(gam))
        if np.max(np.abs(g_all - gam)) > 1e-5 * scale:
            bad1 += 1
        # F2
        rho, c = rng.uniform(-0.8, 0.8), rng.standard_normal() * 0.5
        Gp = ps_matrix(rho, c, gam, H)
        a = Gp @ b
        if abs(a[m + 1]) < 1e-6:
            continue
        r_id, c_id, g_id2 = identify_ps(a, b, m, H)
        if abs(r_id - rho) > 1e-6 or abs(c_id - c) > 1e-6 or np.max(np.abs(g_id2 - gam[: m + 1])) > 1e-6 * scale:
            bad2 += 1
        g_all2, _ = extend_by_recurrence(g_id2, d, H)
        Grec = ps_matrix(r_id, c_id, g_all2, H)
        if abs(np.linalg.det(np.eye(H) - Gp @ K)) > 1e-3:
            ytrue = np.linalg.solve(np.eye(H) - Gp @ K, y0 + Gp @ e)
            yrec = np.linalg.solve(np.eye(H) - Grec @ K, y0 + Grec @ e)
            if np.max(np.abs(ytrue - yrec)) > 1e-4 * (1 + np.max(np.abs(ytrue))) * scale:
                bad2 += 1
        # F3: change one unidentified horizon, keep the rule in the forward-looking class
        kap = np.zeros(H)
        kap[0], kap[1] = 0.4, 0.3
        Kf = shift_poly(kap, H)
        gam2 = gam.copy()
        gam2[m + 1] += 1.0
        for rr, expect_change in ((0.0, False), (0.6, True)):
            Ga, Gb = ps_matrix(rr, 0.0, gam, H), ps_matrix(rr, 0.0, gam2, H)
            if np.max(np.abs(Ga @ b - Gb @ b)) > 1e-9:
                bad3 += 1                                          # the evidence must not change
            ya = np.linalg.solve(np.eye(H) - Ga @ Kf, y0 + Ga @ e)
            yb = np.linalg.solve(np.eye(H) - Gb @ Kf, y0 + Gb @ e)
            changed = abs(ya[-1] - yb[-1]) > 1e-9 * (1 + abs(ya[-1]))
            dchanged = abs(np.linalg.det(np.eye(H) - Ga @ Kf) - np.linalg.det(np.eye(H) - Gb @ Kf)) > 1e-10
            if changed != expect_change or (not expect_change and dchanged):
                bad3 += 1
    print(f"F1 (Proposition 12: one shock of duration >= 2d recovers all horizons of an order-d response): "
          f"{n_inst} instances, violations {bad1}:", "PASS" if bad1 == 0 else "FAIL")
    print(f"F2 (Theorem 11 (i): rho, c and gam_0..gam_m identified in the class with one predetermined state; "
          f"with finite order the counterfactual is recovered): violations {bad2}:", "PASS" if bad2 == 0 else "FAIL")
    print(f"F3 (Theorem 11 (ii): with rho != 0 the last outcome depends on an unidentified horizon; with rho = 0 "
          f"neither it nor the determinant does): violations {bad3}:", "PASS" if bad3 == 0 else "FAIL")

    # ---------------- three simulated economies
    print()
    print("Economies (H = 12, one shock lasting 7 periods; ball radius = 10% of ||G|| around the reconstructed G)")
    print(" economy                              true y_0   least sq. y_0 (max err)   finite-order y_0 (max err)   "
          "ball: ||M||, interval for y_0")
    H, m = 12, 6
    b = np.zeros(H)
    b[: m + 1] = 0.6 ** np.arange(m + 1)
    l = np.zeros(H)
    l[0] = 1.0
    ok_e = True
    Gnk, Unk = nk_response(H)
    u = 0.7 ** np.arange(H)
    cases = []
    cases.append(("NK, rule i_t = 1.5 pi_t", Gnk, 1.5 * np.eye(H), Unk @ u, "FT", 2))
    cases.append(("NK, rule i_t = 1.5 pi_(t+1)", Gnk, 1.5 * np.diag(np.ones(H - 1), 1), Unk @ u, "FT", 2))
    a_, b_, s_ = 0.3, 0.6, 1.0                                   # y_t = a y_(t-1) + b y_(t+1) - s z_t + shock
    l1, l2 = sorted(np.roots([b_, -1, a_]).real)
    gam_h = -(s_ / (b_ * l2)) * l2 ** (-np.arange(H))
    Gh = ps_matrix(l1, 0.0, gam_h, H)
    y0h = ps_matrix(l1, 0.0, -gam_h / s_, H) @ u                 # the same model driven by the disturbance u
    cases.append(("hybrid (one lag), rule z_t = 1.5 y_t", Gh, 1.5 * np.eye(H), y0h, "PS", 1))
    for name, G, K, y0, cls, d in cases:
        e = np.zeros(H)
        true = np.linalg.solve(np.eye(H) - G @ K, y0)
        a = G @ b
        C = (b - K @ a).reshape(-1, 1)
        s, *_ = np.linalg.lstsq(C, K @ y0, rcond=None)
        ls = y0 + a * s[0]
        if cls == "FT":
            g_all, q = extend_by_recurrence(back_substitute(a, b, m), d, H)
            Grec = shift_poly(g_all, H)
            extra = f"recurrence q = {np.round(q, 3)}"
        else:
            r_id, c_id, g_id = identify_ps(a, b, m, H)
            g_all, q = extend_by_recurrence(g_id, d, H)
            Grec = ps_matrix(r_id, c_id, g_all, H)
            extra = f"rho = {r_id:.4f}, c = {c_id:.1e}, recurrence q = {np.round(q, 3)}"
        rec = np.linalg.solve(np.eye(H) - Grec @ K, y0)
        nM, iv = unstructured(Grec, 0.1 * np.linalg.norm(G, 2), b, K, y0, e, l)
        ivs = "none" if iv is None else f"[{iv[0]:.3f}, {iv[1]:.3f}]"
        if iv is not None and not (iv[0] - 1e-9 <= true[0] <= iv[1] + 1e-9):
            ok_e = False
        if np.max(np.abs(rec - true)) > 1e-6 * (1 + np.max(np.abs(true))):
            ok_e = False
        print(f" {name:36s} {true[0]:8.4f}   {ls[0]:8.4f} ({np.max(np.abs(ls - true)):.3f})        "
              f"{rec[0]:8.4f} ({np.max(np.abs(rec - true)):.1e})          {nM:.2f}, {ivs}     [{extra}]")
    print("E (finite-order reconstruction reproduces the truth in all three economies; truth inside every ball "
          "interval printed):", "PASS" if ok_e else "FAIL")
    ok = bad1 == bad2 == bad3 == 0 and ok_e
    print("ALL PASS" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
