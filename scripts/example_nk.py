"""Section 9.2 of the paper: a simulated structural economy (synthetic; no data).  numpy.

Usage:  python -X utf8 example_nk.py

Economy (unknown to the researcher): textbook three-equation New Keynesian model, perfect foresight, horizon H,
terminal values zero:   y_t = y_{t+1} - sigma (i_t - pi_{t+1}),   pi_t = beta pi_{t+1} + kappa y_t + u_t.
Outcome: the inflation path pi.  Instrument: the nominal rate path i.  The response G of pi to i is a polynomial
in the forward shift N, i.e. it lies in the class FT of Theorem 9 (the program checks this).
Baseline: rate peg i = 0 after a cost-push disturbance u_t = 0.7^t.  Counterfactual rule: i_t = phi pi_t.
Evidence: the inflation response a = G b to ONE monetary shock b lasting m + 1 periods.

Reported per date: the true counterfactual; the least-squares approximation of McKay and Wolf; Theorem 9 (exact
value if the date is within m periods of the end, otherwise the exact interval when the unidentified horizons
gam_j, j > m, lie within 25 per cent of a geometric extrapolation of the identified ones); and the unstructured
interval of Theorem 3 for the smallest spectral ball around the same reference that contains that box.
"""
import numpy as np

from check_structured import shift_poly, pmul, pinv_series, to_poly


def main():
    H, m, phi = 12, 6, 1.5
    sigma, kappa, beta = 1.0, 0.1, 0.99
    N = np.diag(np.ones(H - 1), 1)
    I = np.eye(H)
    # [ (I - N)  -sigma N ] [y ]   [ -sigma i ]
    # [ -kappa I  I-beta N] [pi] = [    u     ]
    Big = np.block([[I - N, -sigma * N], [-kappa * I, I - beta * N]])
    Sol = np.linalg.inv(Big)
    G = Sol[H:, :H] @ (-sigma * I)                     # d pi / d i
    gam = G[0, :].copy()                               # first row: gam_0 .. gam_{H-1}
    assert np.max(np.abs(G - shift_poly(gam, H))) < 1e-12, "G is not in the class FT"
    u = 0.7 ** np.arange(H)
    pi0 = Sol[H:, H:] @ u                              # baseline inflation path under the peg
    K = phi * I
    e = np.zeros(H)
    true = np.linalg.solve(I - G @ K, pi0)

    b = np.zeros(H)
    b[: m + 1] = 0.6 ** np.arange(m + 1)
    a = G @ b
    # least squares of McKay and Wolf with the one shock
    C = (b - K @ a).reshape(-1, 1)
    s, *_ = np.linalg.lstsq(C, K @ pi0 + e, rcond=None)
    ls = pi0 + a * s[0]

    # Theorem 9: identified horizons by back-substitution
    gid = np.zeros(H)
    for i in range(m + 1):
        gid[i] = (a[m - i] - sum(gid[j] * b[m - i + j] for j in range(i))) / b[m]
    assert np.max(np.abs(gid[: m + 1] - gam[: m + 1])) < 1e-9
    ref = gid.copy()
    lin = gid.copy()
    for j in range(m + 1, H):
        ref[j] = gid[m] * (gid[m] / gid[m - 1]) ** (j - m)         # geometric extrapolation of the identified responses
        lin[j] = gid[m] + (gid[m] - gid[m - 1]) * (j - m)          # linear extrapolation, for comparison only
    lin_ok = bool(np.all(np.abs(gam[m + 1:] - lin[m + 1:]) <= 0.25 * np.abs(lin[m + 1:])))
    cj = np.zeros(H)
    cj[m + 1:] = 0.25 * np.abs(ref[m + 1:])
    inside_box = bool(np.all(np.abs(gam - ref) <= cj + 1e-12))
    kap = np.zeros(H)
    kap[0] = phi
    den = -pmul(gid, kap, H)
    den[0] += 1.0
    inv = pinv_series(den, H)
    f0 = pmul(inv, to_poly(pi0) + pmul(gid, to_poly(e), H), H)
    D = pmul(pmul(inv, inv, H), to_poly(e) + pmul(kap, to_poly(pi0), H), H)

    # unstructured ball around the reference response, radius sum of c_j
    Gref = shift_poly(ref, H)
    rho = cj.sum()
    U, _, _ = np.linalg.svd(b.reshape(-1, 1), full_matrices=True)
    Q = U[:, 1:]
    T0 = np.linalg.inv(I - Gref @ K)
    M = rho * Q.T @ K @ T0
    nM = np.linalg.norm(M, 2)
    ystar = T0 @ pi0
    bv = Q.T @ (K @ ystar + e)

    print(f"H = {H}, shock lasts m + 1 = {m + 1} periods, rule i = {phi} pi; det(I - G K) = (1 - gam_0 phi)^H with "
          f"gam_0 = {gam[0]:.3f}")
    print(f"identified responses gam_0..gam_{m}: {np.round(gid[: m + 1], 4)}")
    print(f"true unidentified responses gam_{m + 1}..: {np.round(gam[m + 1:], 4)}; reference {np.round(ref[m + 1:], 4)}; "
          f"truth inside the assumed box: {inside_box} (with a linear extrapolation instead: {lin_ok})")
    print(f"unstructured ball: rho = {rho:.4f}, ||M|| = {nM:.3f}")
    print(" t   true     least sq.   Theorem 9 (structured)        Theorem 3 (unstructured)")
    for t in range(H):
        n = H - 1 - t
        if n <= m:
            val = f0[n]
            assert abs(val - true[t]) < 1e-9
            st = f"{val:8.4f} (identified)      "
        else:
            centre = f0[n] + sum(D[n - j] * ref[j] for j in range(m + 1, n + 1))
            half = sum(abs(D[n - j]) * cj[j] for j in range(m + 1, n + 1))
            if inside_box:
                assert centre - half - 1e-9 <= true[t] <= centre + half + 1e-9
            st = f"[{centre - half:8.4f}, {centre + half:8.4f}]"
        if nM < 1:
            l = np.zeros(H)
            l[t] = 1.0
            av = rho * T0.T @ l
            Nn = np.eye(H) - M.T @ M
            cu = l @ ystar + av @ np.linalg.solve(Nn, M.T @ bv)
            wu = np.sqrt(av @ np.linalg.solve(Nn, av)) * np.sqrt(bv @ np.linalg.solve(np.eye(H - 1) - M @ M.T, bv))
            un = f"[{cu - wu:8.4f}, {cu + wu:8.4f}]"
        else:
            un = "none (not robustly determinate)"
        print(f"{t:2d}  {true[t]:7.4f}  {ls[t]:9.4f}   {st}     {un}")
    err_ls = np.max(np.abs(ls - true))
    print(f"largest error of the least-squares approximation over dates: {err_ls:.4f}")


if __name__ == "__main__":
    main()
