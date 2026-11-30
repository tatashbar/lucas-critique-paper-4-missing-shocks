"""Worked numerical example for the paper (Section 4 of the paper).  Synthetic numbers, no data.  numpy.

Usage:  python -X utf8 example.py

Setting.  H = 6 dates of a policy rate, q = 6 dates of an output gap.  A "true" response matrix G (unknown to the
researcher) with anticipation effects; baseline path y0 after a demand disturbance, baseline rate path z0 = 0.
The researcher observes the responses A = G B to k rate-path shocks with persistence 0, 0.5, 0.8, 0.95
(k = 1, ..., 4).  Counterfactual rule: z_t = phi * y_t (K = phi I, d = 0).  Target: cumulated output gap (l = ones).
Norm bound: L = 1.25 ||G||_2.
The table reports, for each k and phi: ||M||, the sharp interval of Theorem 3 (or "not robustly determinate"),
its information term |a||b| and amplification, the true value, the value at G0, and the least-squares
approximation of McKay and Wolf.
A second table does the same for the set centred at a (wrong) reference model, {G B = A, ||G - Gref|| <= rho}.
"""
import numpy as np

from check_bounds import sqrtm_psd


def main():
    H = q = 6
    G = np.zeros((q, H))
    for t in range(q):
        for s in range(H):
            G[t, s] = -0.5 * 0.6 ** abs(t - s) * (1.0 if s >= t else 0.3)   # anticipated (s >= t) and lagged effects
    y0 = np.array([-1.0 * 0.8 ** t for t in range(q)])
    z0 = np.zeros(H)
    l = np.ones(q)
    L = 1.25 * np.linalg.norm(G, 2)
    shocks = [np.array([rho ** t for t in range(H)]) for rho in (0.0, 0.5, 0.8, 0.95)]
    print(f"||G|| = {np.linalg.norm(G, 2):.4f}, L = {L:.4f}")
    print(" k    phi   ||M||   lower    upper   |a||b|  amplif.    true   at G0   least-sq.  inside?")
    for k in (1, 2, 3, 4):
        B = np.column_stack(shocks[:k])
        A = G @ B
        G0 = A @ np.linalg.pinv(B)
        U, _, _ = np.linalg.svd(B, full_matrices=True)
        Q = U[:, k:]
        R = sqrtm_psd(L ** 2 * np.eye(q) - G0 @ G0.T)
        for phi in (0.5, 1.5, -0.5, -1.0):
            K = phi * np.eye(H, q)
            e = -z0
            T0 = np.linalg.inv(np.eye(q) - G0 @ K)
            ystar = T0 @ (y0 + G0 @ e)
            M = Q.T @ K @ T0 @ R
            a = R @ T0.T @ l
            b = Q.T @ (K @ ystar + e)
            nM = np.linalg.norm(M, 2)
            true = l @ np.linalg.solve(np.eye(q) - G @ K, y0 + G @ e)
            C = B - K @ A
            rhs = K @ y0 + e
            s, *_ = np.linalg.lstsq(C, rhs, rcond=None)
            ls = l @ (y0 + A @ s)
            if nM < 1:
                N = np.eye(q) - M.T @ M
                centre = l @ ystar + a @ np.linalg.solve(N, M.T @ b)
                half = np.sqrt(a @ np.linalg.solve(N, a)) * np.sqrt(b @ np.linalg.solve(np.eye(H - k) - M @ M.T, b))
                info = np.linalg.norm(a) * np.linalg.norm(b)
                inside = "yes" if centre - half - 1e-9 <= ls <= centre + half + 1e-9 else "NO"
                assert centre - half - 1e-9 <= true <= centre + half + 1e-9
                print(f" {k}  {phi:5.1f}  {nM:6.3f}  {centre - half:7.3f}  {centre + half:7.3f}  {info:7.3f}  "
                      f"{half / info if info > 0 else 1:7.3f}  {true:7.3f}  {l @ ystar:6.3f}  {ls:9.3f}   {inside}")
            else:
                print(f" {k}  {phi:5.1f}  {nM:6.3f}  not robustly determinate: no bound without a margin        "
                      f"{true:7.3f}  {l @ ystar:6.3f}  {ls:9.3f}")

    # ---- second table: the set centred at a reference model, {G B = A, ||G - Gref|| <= rho}
    Gref = np.zeros((q, H))
    for t in range(q):
        for s_ in range(H):
            Gref[t, s_] = -0.4 * 0.5 ** abs(t - s_) * (1.0 if s_ >= t else 0.2)     # a different, wrong model
    dist = np.linalg.norm(G - Gref, 2)
    print()
    print(f"Reference model Gref with ||G - Gref|| = {dist:.4f}; radius rho = 1.25 * that = {1.25 * dist:.4f}")
    print(" k    phi   ||M||   lower    upper     true   at anchor  rho* (determinacy radius, exact model fit)")
    rho = 1.25 * dist
    for k in (1, 2, 3, 4):
        B = np.column_stack(shocks[:k])
        A = G @ B
        Bp = np.linalg.pinv(B)
        P = np.eye(H) - B @ Bp
        U, _, _ = np.linalg.svd(B, full_matrices=True)
        Q = U[:, k:]
        D0 = (A - Gref @ B) @ Bp
        G0 = A @ Bp + Gref @ P
        R = sqrtm_psd(rho ** 2 * np.eye(q) - D0 @ D0.T)
        for phi in (0.5, 1.5, -0.5, -1.0):
            K = phi * np.eye(H, q)
            e = -z0
            T0 = np.linalg.inv(np.eye(q) - G0 @ K)
            ystar = T0 @ (y0 + G0 @ e)
            M = Q.T @ K @ T0 @ R
            a = R @ T0.T @ l
            b = Q.T @ (K @ ystar + e)
            nM = np.linalg.norm(M, 2)
            true = l @ np.linalg.solve(np.eye(q) - G @ K, y0 + G @ e)
            rstar = 1 / np.linalg.norm(P @ K @ T0, 2)
            if nM < 1:
                N = np.eye(q) - M.T @ M
                centre = l @ ystar + a @ np.linalg.solve(N, M.T @ b)
                half = np.sqrt(a @ np.linalg.solve(N, a)) * np.sqrt(b @ np.linalg.solve(np.eye(H - k) - M @ M.T, b))
                assert centre - half - 1e-9 <= true <= centre + half + 1e-9
                print(f" {k}  {phi:5.1f}  {nM:6.3f}  {centre - half:7.3f}  {centre + half:7.3f}  {true:7.3f}  "
                      f"{l @ ystar:8.3f}   {rstar:6.3f}")
            else:
                print(f" {k}  {phi:5.1f}  {nM:6.3f}  not robustly determinate            {true:7.3f}  "
                      f"{l @ ystar:8.3f}   {rstar:6.3f}")


if __name__ == "__main__":
    main()
