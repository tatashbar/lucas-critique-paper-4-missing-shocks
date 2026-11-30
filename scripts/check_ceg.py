"""check that Corollary 2.3 of Calafiore and El Ghaoui (Automatica 40, 2004), formulas (2.39) to (2.47),
reproduces the centre c and half-width w of Theorem 3 of the paper.   numpy, fixed seed.

Usage:  python -X utf8 check_ceg.py [number_of_instances]      (default 300)

Dictionary (their symbol = ours):  A = I - G0 K,  y = y0 + G0 e,  L = R,  Delta = W,  R_A = -Q'K,  R_y = Q'e,  H = 0.
Their objects:  Psi_perp1 = a basis of the null space of [A L];  psi_perp2 with [A L] psi_perp2 = y;
  Qbar11 = Psi1' (E'E - F'F) Psi1,  qbar12 = Psi1' F' R_y + Psi1' (E'E - F'F) psi2,
  qbar22 = R_y'R_y - 2 psi2' F' R_y - psi2' (E'E - F'F) psi2,      E = [0 I],  F = [R_A H],
  B = [I 0] Psi1,  centre  xhat = [I 0] psi2 - B Qbar11^+ qbar12,  shape  P = (qbar22 + qbar12' Qbar11^+ qbar12) B Qbar11^+ B'.
The solution set is the ellipsoid { x : (x - xhat)' P^+ (x - xhat) <= 1 }, so l'x ranges over l'xhat +- sqrt(l'P l).
"""
import sys
import numpy as np
from scipy.linalg import null_space

from check_bounds import instance, closed_form


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(20261202)
    worst, done, cond_bad = 0.0, 0, 0
    while done < n_inst:
        q, k = rng.integers(1, 5), rng.integers(1, 4)
        H = k + rng.integers(1, 5)
        I = instance(rng, q, H, k, rng.uniform(0.1, 1.2), rng.uniform(1.05, 1.8))
        try:
            centre, half, ext, nM = closed_form(I)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.95:
            continue
        done += 1
        A = np.eye(q) - I["G0"] @ I["K"]
        y = I["y0"] + I["G0"] @ I["e"]
        L = I["R"]
        RA = -I["Q"].T @ I["K"]
        Ry = I["Q"].T @ I["e"]
        nq = RA.shape[0]
        Psi1 = null_space(np.hstack([A, L]))                      # (2q) x q
        psi2 = np.concatenate([np.linalg.solve(A, y), np.zeros(q)])
        E = np.hstack([np.zeros((q, q)), np.eye(q)])
        F = np.hstack([RA, np.zeros((nq, q))])
        Mid = E.T @ E - F.T @ F
        Q11 = Psi1.T @ Mid @ Psi1
        q12 = Psi1.T @ F.T @ Ry + Psi1.T @ Mid @ psi2
        q22 = Ry @ Ry - 2 * psi2 @ F.T @ Ry - psi2 @ Mid @ psi2
        if np.linalg.eigvalsh(Q11)[0] <= 0:                       # their condition (2.42), strict form
            cond_bad += 1
            continue
        B = Psi1[:q, :]
        Q11p = np.linalg.pinv(Q11)
        xhat = psi2[:q] - B @ Q11p @ q12
        P = max(q22 + q12 @ Q11p @ q12, 0.0) * B @ Q11p @ B.T
        c2 = I["l"] @ xhat
        w2 = np.sqrt(max(I["l"] @ P @ I["l"], 0.0))
        worst = max(worst, abs(c2 - centre) / (1 + abs(centre)), abs(w2 - half) / (1 + half))
    ok = worst < 1e-7 and cond_bad == 0
    print(f"Calafiore-El Ghaoui (2.46), (2.47) against Theorem 3: {n_inst} random instances with ||M|| < 0.95; "
          f"their condition Qbar11 > 0 failed in {cond_bad}; largest relative difference of centre or half-width "
          f"{worst:.2e}:", "PASS" if ok else "FAIL")
    print("ALL PASS" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
