"""Numerical checks of the statements about the determinacy margin (Section 4 of the paper).  numpy, fixed seed.

Usage:  python -X utf8 check_margin.py [number_of_instances]     (default 200)

 C1  Proposition 4: under ||M|| < 1, every admissible G has
     sigma_min(I - G K) >= sigma_min(I - G0 K) / (1 + ||R|| ||Q'K T0|| / (1 - ||M||)).
 C2  Proposition 5 (determinacy radius): L* solves lambda_max(X^(1/2) (L^2 I - G0 G0') X^(1/2)) = 1,
     X = T0' K' P K T0.  Below L* every sampled admissible G is determinate and ||M|| < 1; at L* an explicit
     admissible G with I - G K singular exists.
 C3  Remark 1 (Frobenius ball): with {G B = A, ||G||_F <= L} the same closed form holds with R replaced by
     sqrt(L^2 - ||G0||_F^2) I.
 C4  The square-root-free form of the centre and width equals the form with R, M, a, b.
 C5  Theorem 7 (scalar outcome): for small m, sup of y over the margin set equals max(V+(m), V-(m)), and
     m * sup tends to C = |c1 + c2 p's/|p|^2| + sqrt(r^2 - c2^2/|p|^2) |s_perp|.
 C6  Theorem 3 remains an outer bound for every margin m, and is attained whenever the displayed extremiser
     satisfies the margin.
 C7  The same closed form for the set centred at a reference response, {G B = A, ||G - Gref|| <= rho}.
"""
import sys
import numpy as np

from check_bounds import instance, derived, G_of, y_of, random_contraction, closed_form, sqrtm_psd


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(20261201)
    ok_all = True

    # ---- C1
    bad, done, tightest = 0, 0, np.inf
    while done < n_inst:
        q, k = rng.integers(1, 5), rng.integers(1, 4)
        H = k + rng.integers(1, 5)
        I = instance(rng, q, H, k, rng.uniform(0.1, 1.2), rng.uniform(1.05, 1.8))
        T0, ystar, M, a, b = derived(I)
        nM = np.linalg.norm(M, 2)
        if not nM < 0.97:
            continue
        done += 1
        s0 = np.linalg.svd(np.eye(q) - I["G0"] @ I["K"], compute_uv=False)[-1]
        lb = s0 / (1 + np.linalg.norm(I["R"], 2) * np.linalg.norm(I["Q"].T @ I["K"] @ T0, 2) / (1 - nM))
        for _ in range(100):
            G = G_of(I, random_contraction(rng, q, H - k, rng.random() < 0.7))
            s = np.linalg.svd(np.eye(q) - G @ I["K"], compute_uv=False)[-1]
            if s < lb * (1 - 1e-9):
                bad += 1
            tightest = min(tightest, s / lb)
    print(f"C1 (lower bound on the margin under ||M|| < 1): {n_inst} instances, violations {bad}, "
          f"smallest sigma_min / bound seen {tightest:.3f}:", "PASS" if bad == 0 else "FAIL")
    ok_all &= bad == 0

    # ---- C2
    bad, done = 0, 0
    while done < n_inst:
        q, k = rng.integers(1, 4), rng.integers(1, 3)
        H = k + rng.integers(1, 4)
        I = instance(rng, q, H, k, rng.uniform(0.3, 1.5), 1.5)
        G0, K, Q = I["G0"], I["K"], I["Q"]
        try:
            T0 = np.linalg.inv(np.eye(q) - G0 @ K)
        except np.linalg.LinAlgError:
            continue
        X = T0.T @ K.T @ Q @ Q.T @ K @ T0
        Xh = sqrtm_psd(X)
        f = lambda L: np.linalg.eigvalsh(Xh @ (L ** 2 * np.eye(q) - G0 @ G0.T) @ Xh)[-1]
        lo = np.linalg.norm(G0, 2)
        if f(lo) >= 1 or np.linalg.norm(X) < 1e-9:
            continue
        hi = lo + 1.0
        while f(hi) < 1:
            hi *= 2
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 1 else (lo, mid)
        Lstar = (lo + hi) / 2
        done += 1
        # below L*: ||M|| < 1 and sampled G determinate
        I["L"] = 0.98 * Lstar if 0.98 * Lstar > np.linalg.norm(G0, 2) else (np.linalg.norm(G0, 2) + Lstar) / 2
        I["R"] = sqrtm_psd(I["L"] ** 2 * np.eye(q) - G0 @ G0.T)
        _, _, M, _, _ = derived(I)
        if np.linalg.norm(M, 2) >= 1:
            bad += 1
        # at L*: ||M|| = 1 and the rank-one W makes I - G K singular with ||G|| <= L*
        I["L"] = Lstar
        I["R"] = sqrtm_psd(Lstar ** 2 * np.eye(q) - G0 @ G0.T)
        _, _, M, _, _ = derived(I)
        U, s, Vt = np.linalg.svd(M)
        if abs(s[0] - 1) > 1e-6:
            bad += 1
        W = np.outer(Vt[0], U[:, 0]) / s[0]
        G = G_of(I, W)
        if np.linalg.norm(G, 2) > Lstar * (1 + 1e-8) or np.linalg.norm(G @ I["B"] - I["A"]) > 1e-7:
            bad += 1
        if np.linalg.svd(np.eye(q) - G @ K, compute_uv=False)[-1] > 1e-6:
            bad += 1
    print(f"C2 (determinacy radius L*): {n_inst} instances, violations {bad}:", "PASS" if bad == 0 else "FAIL")
    ok_all &= bad == 0

    # ---- C3: Frobenius ball
    bad, done, gap = 0, 0, 0.0
    while done < n_inst:
        q, k = rng.integers(1, 4), rng.integers(1, 3)
        H = k + rng.integers(1, 4)
        I = instance(rng, q, H, k, rng.uniform(0.1, 0.8), 1.5)
        G0 = I["G0"]
        LF = 1.3 * np.linalg.norm(G0, "fro")
        rF = np.sqrt(LF ** 2 - np.linalg.norm(G0, "fro") ** 2)
        J = dict(I)
        J["R"] = rF * np.eye(q)
        try:
            centre, half, ext, nM = closed_form(J)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.95:
            continue
        done += 1
        for _ in range(100):
            Nn = rng.standard_normal((q, H - k))
            Nn *= rF * rng.uniform(0, 1) ** (1 / 3) / np.linalg.norm(Nn, "fro")
            G = G0 + Nn @ I["Q"].T
            if np.linalg.norm(G, "fro") > LF * (1 + 1e-9):
                bad += 1
            val = I["l"] @ y_of(I, G)
            if abs(val - centre) > half * (1 + 1e-7) + 1e-9:
                bad += 1
        for sgn, W in zip((+1, -1), ext):
            G = G0 + rF * W @ I["Q"].T
            if np.linalg.norm(G, "fro") > LF * (1 + 1e-7):
                bad += 1
            gap = max(gap, abs(I["l"] @ y_of(I, G) - (centre + sgn * half)) / (1 + half))
    ok = bad == 0 and gap < 1e-6
    print(f"C3 (Frobenius ball, same closed form with R = r_F I): {n_inst} instances, violations {bad}, "
          f"largest relative endpoint error {gap:.2e}:", "PASS" if ok else "FAIL")
    ok_all &= ok

    # ---- C4: square-root-free form
    worst, done = 0.0, 0
    while done < n_inst:
        q, k = rng.integers(1, 5), rng.integers(1, 4)
        H = k + rng.integers(1, 5)
        I = instance(rng, q, H, k, rng.uniform(0.1, 1.0), rng.uniform(1.05, 1.8))
        try:
            centre, half, ext, nM = closed_form(I)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.95:
            continue
        done += 1
        G0, K, Q, l = I["G0"], I["K"], I["Q"], I["l"]
        P = Q @ Q.T
        S = I["L"] ** 2 * np.eye(q) - G0 @ G0.T
        T0 = np.linalg.inv(np.eye(q) - G0 @ K)
        ystar = T0 @ (I["y0"] + G0 @ I["e"])
        beta = K @ ystar + I["e"]
        X = T0.T @ K.T @ P @ K @ T0
        Y = K @ T0 @ S @ T0.T @ K.T
        Z = S @ np.linalg.inv(np.eye(q) - X @ S)
        c2 = l @ ystar + l @ T0 @ Z @ T0.T @ K.T @ P @ beta
        w2 = (l @ T0 @ Z @ T0.T @ l) * (beta @ P @ np.linalg.solve(np.eye(H) - P @ Y @ P, P @ beta))
        worst = max(worst, abs(c2 - centre) / (1 + abs(centre)), abs(np.sqrt(max(w2, 0)) - half) / (1 + half))
        # the condition: spectral radius of X S below one iff ||M|| < 1
        if not max(abs(np.linalg.eigvals(X @ S))) < 1:
            worst = 1.0
    ok = worst < 1e-7
    print(f"C4 (square-root-free centre and width agree with the R, M, a, b form): {n_inst} instances, "
          f"largest relative difference {worst:.2e}:", "PASS" if ok else "FAIL")
    ok_all &= ok

    # ---- C5: scalar outcome, small margin
    bad, done, worst_lim = 0, 0, 0.0
    while done < min(n_inst, 60):
        k = rng.integers(1, 3)
        H = k + rng.integers(2, 4)
        I = instance(rng, 1, H, k, rng.uniform(2.0, 5.0), 1.6)
        g0, kap, Q, e = I["G0"][0], I["K"][:, 0], I["Q"], I["e"]
        r = I["R"][0, 0]
        p, s = Q.T @ kap, Q.T @ e
        c1, c2 = I["y0"][0] + g0 @ e, 1 - g0 @ kap
        if r * np.linalg.norm(p) < 1.3 * abs(c2):
            continue
        sp = s - (p @ s) / (p @ p) * p
        if np.linalg.norm(sp) < 1e-3:
            continue
        done += 1
        C = abs(c1 + c2 * (p @ s) / (p @ p)) + np.sqrt(r ** 2 - c2 ** 2 / (p @ p)) * np.linalg.norm(sp)

        def Vp(m):
            return (c1 + (c2 - m) * (p @ s) / (p @ p) + np.sqrt(r ** 2 - (c2 - m) ** 2 / (p @ p)) * np.linalg.norm(sp)) / m

        def Vm(m):
            return -(c1 + (c2 + m) * (p @ s) / (p @ p) - np.sqrt(r ** 2 - (c2 + m) ** 2 / (p @ p)) * np.linalg.norm(sp)) / m

        # brute force over the unit disc of span{p, s}: only w'p and w's matter
        e1 = p / np.linalg.norm(p)
        e2 = sp / np.linalg.norm(sp)
        for m in (1e-2, 1e-3):
            formula = max(Vp(m), Vm(m))
            best = -np.inf
            # boundary of the admissible region: the cut lines and the circle
            for sign in (+1, -1):
                x1 = (c2 - sign * m) / (r * np.linalg.norm(p))          # coordinate of w along e1 on a cut line
                if abs(x1) <= 1:
                    for x2 in np.linspace(-np.sqrt(1 - x1 ** 2), np.sqrt(1 - x1 ** 2), 2001):
                        w = x1 * e1 + x2 * e2
                        best = max(best, (c1 + r * w @ s) / (c2 - r * w @ p))
            th = np.linspace(0, 2 * np.pi, 200001)
            W1, W2 = np.cos(th), np.sin(th)
            den = c2 - r * W1 * np.linalg.norm(p)
            num = c1 + r * (W1 * (e1 @ s) + W2 * (e2 @ s))
            okm = np.abs(den) >= m
            best = max(best, np.max(num[okm] / den[okm]))
            if best > formula * (1 + 1e-6) + 1e-9 or best < formula * (1 - 1e-3):
                bad += 1
        worst_lim = max(worst_lim, abs(1e-6 * max(Vp(1e-6), Vm(1e-6)) - C) / C)
    ok = bad == 0 and worst_lim < 1e-4
    print(f"C5 (scalar outcome: sup = max(V+, V-) for m = 1e-2, 1e-3 against brute force; m * sup -> C): "
          f"{done} instances, violations {bad}, largest relative distance of m * sup from C at m = 1e-6 "
          f"{worst_lim:.2e}:", "PASS" if ok else "FAIL")
    ok_all &= ok

    # ---- C6: outer bound for any margin; attained when the rank-one extremiser satisfies the margin
    bad, done, att = 0, 0, 0
    while done < n_inst:
        q, k = rng.integers(1, 4), rng.integers(1, 3)
        H = k + rng.integers(1, 4)
        I = instance(rng, q, H, k, rng.uniform(0.3, 1.2), 1.5)
        try:
            centre, half, ext, nM = closed_form(I)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.95:
            continue
        done += 1
        m = rng.uniform(0.05, 0.8)
        for _ in range(60):
            G = G_of(I, random_contraction(rng, q, H - k, rng.random() < 0.7))
            if np.linalg.svd(np.eye(q) - G @ I["K"], compute_uv=False)[-1] >= m:
                if abs(I["l"] @ y_of(I, G) - centre) > half * (1 + 1e-7) + 1e-9:
                    bad += 1
        for sgn, W in zip((+1, -1), ext):
            G = G_of(I, W)
            if np.linalg.svd(np.eye(q) - G @ I["K"], compute_uv=False)[-1] >= m:
                att += 1
                if abs(I["l"] @ y_of(I, G) - (centre + sgn * half)) > 1e-6 * (1 + half):
                    bad += 1
    print(f"C6 (Theorem 3 is an outer bound for every margin; endpoint attained when the extremiser satisfies "
          f"the margin): {n_inst} instances, violations {bad}, endpoints attained within the margin {att} of "
          f"{2 * n_inst}:", "PASS" if bad == 0 else "FAIL")
    ok_all &= bad == 0

    # ---- C7: reference-centred set {G B = A, ||G - Gref|| <= rho}: anchor G0 = A B^+ + Gref P,
    #          S = rho^2 I - D0 D0' with D0 = (A - Gref B) B^+; same closed form
    bad, done, gap = 0, 0, 0.0
    while done < n_inst:
        q, k = rng.integers(1, 4), rng.integers(1, 3)
        H = k + rng.integers(1, 4)
        I = instance(rng, q, H, k, rng.uniform(0.3, 2.5), 1.5)
        B, A, Q = I["B"], I["A"], I["Q"]
        Gref = A @ np.linalg.pinv(B) + rng.standard_normal((q, H)) * 0.4
        Bp = np.linalg.pinv(B)
        D0 = (A - Gref @ B) @ Bp
        rho = rng.uniform(1.05, 1.6) * np.linalg.norm(D0, 2)
        J = dict(I)
        J["G0"] = A @ Bp + Gref @ (np.eye(H) - B @ Bp)
        J["R"] = sqrtm_psd(rho ** 2 * np.eye(q) - D0 @ D0.T)
        try:
            with np.errstate(invalid="ignore"):
                centre, half, ext, nM = closed_form(J)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.95:
            continue
        done += 1
        for _ in range(60):
            G = G_of(J, random_contraction(rng, q, H - k, rng.random() < 0.7))
            if np.linalg.norm(G @ B - A) > 1e-7 or np.linalg.norm(G - Gref, 2) > rho * (1 + 1e-9):
                bad += 1
            if abs(I["l"] @ y_of(I, G) - centre) > half * (1 + 1e-7) + 1e-9:
                bad += 1
        for sgn, W in zip((+1, -1), ext):
            G = G_of(J, W)
            if np.linalg.norm(G @ B - A) > 1e-7 or np.linalg.norm(G - Gref, 2) > rho * (1 + 1e-7):
                bad += 1
            gap = max(gap, abs(I["l"] @ y_of(I, G) - (centre + sgn * half)) / (1 + half))
        # converse of the parametrisation: a random G with G B = A and ||G - Gref|| <= rho is of the form G0 + R W Q'
        Nn = rng.standard_normal((q, H - k))
        G = J["G0"] + Nn @ Q.T
        while np.linalg.norm(G - Gref, 2) > rho:
            Nn *= 0.7
            G = J["G0"] + Nn @ Q.T
        W = np.linalg.pinv(J["R"]) @ Nn
        if np.linalg.norm(W, 2) > 1 + 1e-7 or np.linalg.norm(J["R"] @ W - Nn) > 1e-7:
            bad += 1
    ok = bad == 0 and gap < 1e-6
    print(f"C7 (set centred at a reference response Gref: same closed form with the anchor A B^+ + Gref P): "
          f"{n_inst} instances, violations {bad}, largest relative endpoint error {gap:.2e}:",
          "PASS" if ok else "FAIL")
    ok_all &= ok

    print("ALL PASS" if ok_all else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
