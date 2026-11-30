"""checks of Theorem 13 of the paper (finite-state class, the form of Auclert et al.'s fake-news matrix)
and Section 9 (New Keynesian model with inflation indexation).   numpy, fixed seed.

Usage:  python -X utf8 check_states.py [number_of_instances]      (default 200)

Class ST_d (d predetermined states k, scalar outcome y, instrument path z supported on dates 0..H-1):
    k_t = Lam k_(t-1) + sum_{j>=0} Gam_j z_(t+j),      y_t = The k_(t-1) + sum_{j>=0} h_j z_(t+j),      k_(-1) = 0.
 T1  The response matrix G of y satisfies G[t,s] = G[t-1,s-1] + F[t,s] with F[t,s] = The Lam^(t-1) Gam_s for t >= 1
     and F[0,s] = h_s: the fake-news form, F of rank at most d below its first row.
 T2  One shock of duration m, observing the responses of k and of y: Lam from k_t = Lam k_(t-1) (t > m), Gam_0..Gam_m by
     back-substitution, The from y_t = The k_(t-1) (t > m), h_0..h_m by back-substitution.  Horizons j > m of Gam and h
     do not affect the evidence.
 T3  Section 9: indexation model, baseline rule i = phi pi + nu.  rank-one geometric F; from one shock nu of
     duration m: rho, the responses of pi and y at horizons 0..m, theta; with the order-d recurrence all horizons;
     counterfactual under the rule i = phi_new pi against the directly solved model, and against least squares.
"""
import sys
import numpy as np

from check_finite_order import back_substitute, extend_by_recurrence
from check_structured import shift_poly


def simulate(Lam, Gam, The, h, z):
    """Gam: d x H (columns Gam_j), h: length H."""
    d, H = Gam.shape
    k_prev = np.zeros(d)
    ks, ys = [], []
    for t in range(H):
        fut = z[t:]
        k = Lam @ k_prev + Gam[:, : H - t] @ fut
        y = The @ k_prev + h[: H - t] @ fut
        ks.append(k)
        ys.append(y)
        k_prev = k
    return np.array(ks), np.array(ys)


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(20261205)
    bad1 = bad2 = 0
    for _ in range(n_inst):
        d = int(rng.integers(1, 3))
        H = int(rng.integers(10, 15))
        m = int(rng.integers(1, H - 2 * d - 3))
        Lam = np.diag(rng.uniform(-0.8, 0.8, d)) + 0.1 * rng.standard_normal((d, d))
        Gam = rng.standard_normal((d, H))
        The = rng.standard_normal(d)
        h = rng.standard_normal(H)
        G = np.array([simulate(Lam, Gam, The, h, np.eye(H)[s])[1] for s in range(H)]).T
        F = G.copy()
        F[1:, 1:] -= G[:-1, :-1]
        pred = np.zeros((H, H))
        pred[0] = h
        P = np.eye(d)
        for t in range(1, H):
            pred[t] = The @ P @ Gam
            P = Lam @ P
        if np.max(np.abs(F - pred)) > 1e-9 or np.linalg.matrix_rank(F[1:], tol=1e-9) > d:
            bad1 += 1
        b = np.zeros(H)
        b[: m + 1] = rng.standard_normal(m + 1)
        b[m] = rng.uniform(0.5, 1.5)
        ks, ys = simulate(Lam, Gam, The, h, b)
        K0, K1 = ks[m: H - 1].T, ks[m + 1: H].T                    # k_t = Lam k_(t-1) for t >= m+1
        if np.linalg.cond(K0 @ K0.T) > 1e10:
            continue
        Lam_id = K1 @ K0.T @ np.linalg.inv(K0 @ K0.T)
        The_id = ys[m + 1: H] @ K0.T @ np.linalg.inv(K0 @ K0.T)
        resid_k = ks.copy()
        resid_k[1:] -= ks[:-1] @ Lam_id.T
        Gam_id = np.array([back_substitute(resid_k[:, i], b, m) for i in range(d)])
        resid_y = ys.copy()
        resid_y[1:] -= ks[:-1] @ The_id
        h_id = back_substitute(resid_y, b, m)
        sc = 1 + np.max(np.abs(Gam)) + np.max(np.abs(h))
        if np.max(np.abs(Lam_id - Lam)) > 1e-6 or np.max(np.abs(The_id - The)) > 1e-6 * sc \
                or np.max(np.abs(Gam_id - Gam[:, : m + 1])) > 1e-6 * sc or np.max(np.abs(h_id - h[: m + 1])) > 1e-6 * sc:
            bad2 += 1
        Gam2, h2 = Gam.copy(), h.copy()
        Gam2[:, m + 1:] += rng.standard_normal((d, H - m - 1))
        h2[m + 1:] += rng.standard_normal(H - m - 1)
        ks2, ys2 = simulate(Lam, Gam2, The, h2, b)
        if np.max(np.abs(ks2 - ks)) > 1e-10 or np.max(np.abs(ys2 - ys)) > 1e-10:
            bad2 += 1
    print(f"T1 (fake-news form of the finite-state class): {n_inst} random systems, violations {bad1}:",
          "PASS" if bad1 == 0 else "FAIL")
    print(f"T2 (one shock identifies Lam, The and horizons 0..m of Gam and h; longer horizons leave the evidence "
          f"unchanged): violations {bad2}:", "PASS" if bad2 == 0 else "FAIL")

    # ---------------- Section 9
    T, H, m = 400, 40, 8
    sigma, kappa, beta, iota, phi, phin = 1.0, 0.1, 0.99, 0.5, 1.5, 2.5
    I = np.eye(T)
    Fw = np.diag(np.ones(T - 1), 1)
    L = np.diag(np.ones(T - 1), -1)

    def solve(ph, nu, u):
        A = np.block([[I - Fw, sigma * ph * I - sigma * Fw], [-kappa * I, (1 + beta * iota) * I - iota * L - beta * Fw]])
        x = np.linalg.solve(A, np.concatenate([-sigma * nu, u]))
        return x[:T], x[T:]                                        # y, pi

    u = np.zeros(T)
    u[:H] = 0.7 ** np.arange(H)
    _, pi0 = solve(phi, np.zeros(T), u)                            # baseline after the cost-push disturbance
    _, pi_true = solve(phin, np.zeros(T), u)                       # the economy under the new rule
    b = np.zeros(T)
    b[: m + 1] = 0.6 ** np.arange(m + 1)
    ya, pa = solve(phi, b, np.zeros(T))                            # evidence: one policy shock
    bH, a_pi = b[:H], pa[:H]
    rho = a_pi[m + 2] / a_pi[m + 1]
    w = a_pi.copy()
    w[1:] -= rho * a_pi[:-1]
    g_id = back_substitute(w, bH, m)
    best = None
    for d in (1, 2, 3):
        try:
            g_all, q = extend_by_recurrence(g_id, d, H)
        except np.linalg.LinAlgError:
            continue
        Nb = np.diag(np.ones(H - 1), -1)
        Grec = np.linalg.solve(np.eye(H) - rho * Nb, shift_poly(g_all, H))
        K = (phin - phi) * np.eye(H)
        rec = np.linalg.solve(np.eye(H) - Grec @ K, pi0[:H])
        err = np.max(np.abs(rec - pi_true[:H]))
        print(f"   order d = {d}: recurrence q = {np.round(q, 4)}, largest error of the reconstructed counterfactual "
              f"over {H} dates {err:.2e}")
        if best is None or err < best[0]:
            best = (err, d, rec)
    Gtrue = np.array([solve(phi, np.eye(T)[s], np.zeros(T))[1][:H] for s in range(H)]).T
    Fk = Gtrue.copy()
    Fk[1:, 1:] -= Gtrue[:-1, :-1]
    sv = np.linalg.svd(Fk[1:], compute_uv=False)
    K = (phin - phi) * np.eye(H)
    C = (bH - K @ a_pi).reshape(-1, 1)
    s, *_ = np.linalg.lstsq(C, K @ pi0[:H], rcond=None)
    ls = pi0[:H] + a_pi * s[0]
    theta = ya[m + 2] / pa[m + 1]
    ok3 = sv[1] / sv[0] < 1e-9 and best[0] < 1e-6 and abs(rho - 0.386418) < 1e-5
    print(f"T3 (indexation model): second singular value of F / first {sv[1] / sv[0]:.1e}; rho = {rho:.6f}; theta = "
          f"{theta:.4f}; pi_0 under the new rule: true {pi_true[0]:.4f}, finite order (d = {best[1]}) {best[2][0]:.4f}, "
          f"least squares {ls[0]:.4f} (largest error {np.max(np.abs(ls - pi_true[:H])):.3f}):",
          "PASS" if ok3 else "FAIL")
    ok = bad1 == 0 and bad2 == 0 and ok3
    print("ALL PASS" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
