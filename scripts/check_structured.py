"""checks of Theorem 9 and Proposition 10 of the paper (time-invariant responses).  numpy, fixed seed.

Usage:  python -X utf8 check_structured.py [number_of_instances]      (default 300)

Class FT (forward-looking, time-invariant): q = H and G = sum_{j=0}^{H-1} gam_j N^j, N the upper shift
(N[t, t+1] = 1), so y_t responds to z_s only for s >= t and only through the horizon s - t.
Rule in the same class: K = sum_j kap_j N^j.  A vector v corresponds to the polynomial sum_t v_t x^(H-1-t);
then G v corresponds to gam(x) v(x) mod x^H.

 S1  One shock b whose last nonzero entry is at date m identifies gam_0..gam_m (recovered from a = G b) and nothing
     else (changing gam_j, j > m, leaves a unchanged).
 S2  det(I - G K) = (1 - gam_0 kap_0)^H: determinacy depends only on gam_0 kap_0.
 S3  With n = H-1-t: y_t does not depend on gam_j for j > n; for n <= 2m+1 it is affine in the unidentified
     gam_{m+1..n}, with coefficients D_{n-j}, D = (e + kap y0) / (1 - gam kap)^2 computed from gam_0..gam_m;
     under |gam_j - ref_j| <= c_j the exact interval is centre +- sum_j |D_{n-j}| c_j, attained at a vertex.
 S4  Comparison with the unstructured interval of Theorem 3 for the smallest spectral ball containing the box
     (reference fitting the evidence, rho = sum_j c_j): ratio of half-widths, structured / unstructured.
 S5  Two-sided time-invariant class G[t, s] = g_{s-t}: the map g -> (G b1, G b2) has rank 2H-1 for random pairs
     (two shocks identify G); for one shock the rank is H.
"""
import sys
import numpy as np

from check_bounds import sqrtm_psd


def shift_poly(coef, H):
    N = np.diag(np.ones(H - 1), 1)
    G = np.zeros((H, H))
    P = np.eye(H)
    for c in coef:
        G += c * P
        P = P @ N
    return G


def pmul(a, b, H):
    return np.convolve(a, b)[:H]


def pinv_series(a, H):
    """Inverse of a power series with a[0] != 0, mod x^H."""
    inv = np.zeros(H)
    inv[0] = 1 / a[0]
    for n in range(1, H):
        inv[n] = -sum(a[k] * inv[n - k] for k in range(1, n + 1)) / a[0]
    return inv


def to_poly(v):
    return v[::-1].copy()                      # coefficient of x^(H-1-t) is v_t


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(20261203)
    bad1 = bad2 = bad3 = 0
    ratios = []
    for _ in range(n_inst):
        H = int(rng.integers(4, 9))
        m = int(rng.integers(0, H - 1))
        gam = rng.standard_normal(H) * 0.6 ** np.arange(H)
        kap = rng.standard_normal(H) * 0.5
        if abs(1 - gam[0] * kap[0]) < 0.2:
            continue
        G, K = shift_poly(gam, H), shift_poly(kap, H)
        b = np.zeros(H)
        b[: m + 1] = rng.standard_normal(m + 1)
        b[m] = rng.uniform(0.5, 1.5)
        a = G @ b
        # S1: back-substitution a_{m-i} = sum_{j<=i} gam_j b_{m-i+j}
        rec = np.zeros(m + 1)
        for i in range(m + 1):
            rec[i] = (a[m - i] - sum(rec[j] * b[m - i + j] for j in range(i))) / b[m]
        if np.max(np.abs(rec - gam[: m + 1])) > 1e-8:
            bad1 += 1
        gam2 = gam.copy()
        gam2[m + 1:] += rng.standard_normal(H - m - 1)
        if np.max(np.abs(shift_poly(gam2, H) @ b - a)) > 1e-10:
            bad1 += 1
        # S2
        if abs(np.linalg.det(np.eye(H) - G @ K) - (1 - gam[0] * kap[0]) ** H) > 1e-8 * (1 + abs(1 - gam[0] * kap[0]) ** H):
            bad2 += 1
        # S3
        y0, e = rng.standard_normal(H), rng.standard_normal(H)
        y = np.linalg.solve(np.eye(H) - G @ K, y0 + G @ e)
        y2 = np.linalg.solve(np.eye(H) - shift_poly(gam2, H) @ K, y0 + shift_poly(gam2, H) @ e)
        gid = np.zeros(H)
        gid[: m + 1] = gam[: m + 1]                                  # identified part, unknown horizons set to 0
        den = np.zeros(H)
        den[0] = 1.0
        den = den - pmul(gid, kap, H)
        inv = pinv_series(den, H)
        f0 = pmul(inv, to_poly(y0) + pmul(gid, to_poly(e), H), H)
        D = pmul(pmul(inv, inv, H), to_poly(e) + pmul(kap, to_poly(y0), H), H)
        for t in range(H):
            n = H - 1 - t
            if n <= m and abs(y[t] - y2[t]) > 1e-8 * (1 + abs(y[t])):
                bad3 += 1
            if n <= 2 * m + 1:
                for g_ in (gam, gam2):
                    pred = f0[n] + sum(D[n - j] * g_[j] for j in range(m + 1, n + 1))
                    truth = np.linalg.solve(np.eye(H) - shift_poly(g_, H) @ K, y0 + shift_poly(g_, H) @ e)[t]
                    if abs(pred - truth) > 1e-7 * (1 + abs(truth)):
                        bad3 += 1
        # sharp interval under a box, and comparison with the unstructured ball (S4)
        ref = gid.copy()
        cj = np.zeros(H)
        cj[m + 1:] = 0.3 * 0.6 ** np.arange(1, H - m)
        for t in range(H):
            n = H - 1 - t
            if not (m < n <= 2 * m + 1):
                continue
            centre = f0[n] + sum(D[n - j] * ref[j] for j in range(m + 1, n + 1))
            half = sum(abs(D[n - j]) * cj[j] for j in range(m + 1, n + 1))
            gv = ref.copy()
            for j in range(m + 1, n + 1):
                gv[j] = ref[j] + np.sign(D[n - j]) * cj[j]
            top = np.linalg.solve(np.eye(H) - shift_poly(gv, H) @ K, y0 + shift_poly(gv, H) @ e)[t]
            if abs(top - (centre + half)) > 1e-7 * (1 + abs(top)):
                bad3 += 1
            for _ in range(5):
                gr = ref + cj * rng.uniform(-1, 1, H)
                val = np.linalg.solve(np.eye(H) - shift_poly(gr, H) @ K, y0 + shift_poly(gr, H) @ e)[t]
                if abs(val - centre) > half * (1 + 1e-7) + 1e-9:
                    bad3 += 1
            # unstructured: {G b = a, ||G - Gref||_2 <= rho}, Gref = structured reference (fits the evidence)
            rho = cj.sum()
            Gref = shift_poly(ref, H)
            Bm = b.reshape(-1, 1)
            U, _, _ = np.linalg.svd(Bm, full_matrices=True)
            Q = U[:, 1:]
            T0 = np.linalg.inv(np.eye(H) - Gref @ K)
            Mm = Q.T @ K @ T0 * rho
            if np.linalg.norm(Mm, 2) < 0.95 and half > 1e-9:
                ystar = T0 @ (y0 + Gref @ e)
                l = np.zeros(H)
                l[t] = 1.0
                av = rho * T0.T @ l
                bv = Q.T @ (K @ ystar + e)
                Nn = np.eye(H) - Mm.T @ Mm
                wu = np.sqrt(av @ np.linalg.solve(Nn, av)) * np.sqrt(bv @ np.linalg.solve(np.eye(H - 1) - Mm @ Mm.T, bv))
                cu = l @ ystar + av @ np.linalg.solve(Nn, Mm.T @ bv)
                if centre + half > cu + wu + 1e-7 or centre - half < cu - wu - 1e-7:
                    bad3 += 1                                        # the structured interval must lie inside
                ratios.append(half / wu)
    print(f"S1 (one shock of duration m identifies gam_0..gam_m and nothing else): violations {bad1}:",
          "PASS" if bad1 == 0 else "FAIL")
    print(f"S2 (det(I - G K) = (1 - gam_0 kap_0)^H): violations {bad2}:", "PASS" if bad2 == 0 else "FAIL")
    print(f"S3 (dates with n <= m identified; for n <= 2m+1 affine with coefficients D; box interval exact and "
          f"attained; inside the unstructured interval): violations {bad3}:", "PASS" if bad3 == 0 else "FAIL")
    r = np.array(ratios)
    print(f"S4 (information): structured half-width / unstructured half-width over {len(r)} cases: "
          f"median {np.median(r):.3f}, largest {r.max():.3f}")
    bad5 = 0
    for _ in range(100):
        H = int(rng.integers(3, 8))
        b1, b2 = rng.standard_normal(H), rng.standard_normal(H)
        cols1, cols2 = [], []
        for j in range(-(H - 1), H):
            Gj = np.diag(np.ones(H - abs(j)), j)
            cols1.append(Gj @ b1)
            cols2.append(Gj @ b2)
        C1 = np.array(cols1).T
        C12 = np.vstack([C1, np.array(cols2).T])
        if np.linalg.matrix_rank(C12) != 2 * H - 1 or np.linalg.matrix_rank(C1) != H:
            bad5 += 1
    print(f"S5 (two-sided time-invariant class: rank 2H-1 with two shocks, H with one): violations {bad5}:",
          "PASS" if bad5 == 0 else "FAIL")
    ok = bad1 == bad2 == bad3 == bad5 == 0
    print("ALL PASS" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
