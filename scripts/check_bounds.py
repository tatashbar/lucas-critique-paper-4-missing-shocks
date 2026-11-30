"""Numerical checks of Section 4 of the paper (no structure).

Floating point (numpy), fixed seeds.  Every check prints one line ending in PASS or FAIL.
Usage:  python -X utf8 check_bounds.py [number_of_instances]      (default 200)

Notation.  y = y0 + G (z - z0),  G B = A,  ||G||_2 <= L,  rule z = K y + d,  e = d - z0.
  G0 = A B^+,  Q = orthonormal basis of range(B)^perp,  R = (L^2 I - G0 G0')^(1/2).
  Every admissible G is G0 + R W Q' with ||W||_2 <= 1 (Lemma 1).
  T0 = (I - G0 K)^-1,  y* = T0 (y0 + G0 e),  M = Q' K T0 R,  a = R T0' l,  b = Q' (K y* + e).
"""
import sys
import numpy as np

TOL = 1e-7


def sqrtm_psd(S):
    w, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def instance(rng, q, H, k, gain, slack):
    """Random instance.  gain scales K (so that ||M|| is below or above 1), slack > 1 sets L = slack * ||G0||."""
    B = rng.standard_normal((H, k))
    Gtrue = rng.standard_normal((q, H)) / np.sqrt(H)
    A = Gtrue @ B
    G0 = A @ np.linalg.pinv(B)
    U, _, _ = np.linalg.svd(B, full_matrices=True)
    Q = U[:, k:]
    L = slack * np.linalg.norm(G0, 2)
    R = sqrtm_psd(L ** 2 * np.eye(q) - G0 @ G0.T)
    K = gain * rng.standard_normal((H, q)) / np.sqrt(H)
    y0 = rng.standard_normal(q)
    e = rng.standard_normal(H)
    l = rng.standard_normal(q)
    return dict(B=B, A=A, G0=G0, Q=Q, L=L, R=R, K=K, y0=y0, e=e, l=l, q=q, H=H, k=k)


def derived(I):
    q = I["q"]
    T0 = np.linalg.inv(np.eye(q) - I["G0"] @ I["K"])
    ystar = T0 @ (I["y0"] + I["G0"] @ I["e"])
    M = I["Q"].T @ I["K"] @ T0 @ I["R"]
    a = I["R"] @ T0.T @ I["l"]
    b = I["Q"].T @ (I["K"] @ ystar + I["e"])
    return T0, ystar, M, a, b


def G_of(I, W):
    return I["G0"] + I["R"] @ W @ I["Q"].T


def y_of(I, G):
    return np.linalg.solve(np.eye(I["q"]) - G @ I["K"], I["y0"] + G @ I["e"])


def random_contraction(rng, q, n, boundary):
    W = rng.standard_normal((q, n))
    s = np.linalg.norm(W, 2)
    return W / s * (1.0 if boundary else rng.uniform(0, 1))


def closed_form(I):
    T0, ystar, M, a, b = derived(I)
    q, n = M.shape[1], M.shape[0]
    N = np.eye(q) - M.T @ M
    Ninv = np.linalg.inv(N)
    with np.errstate(invalid="ignore"):
        centre = I["l"] @ ystar + a @ Ninv @ M.T @ b
        half = np.sqrt(a @ Ninv @ a) * np.sqrt(b @ np.linalg.solve(np.eye(n) - M @ M.T, b))
        vc = Ninv @ M.T @ b
        rho = np.sqrt(b @ np.linalg.solve(np.eye(n) - M @ M.T, b))
    ext = []
    if np.linalg.norm(M, 2) >= 1:                 # the closed form needs ||M|| < 1; the caller skips such instances
        return centre, half, ext, np.linalg.norm(M, 2)
    for sgn in (+1, -1):
        v = vc + sgn * rho * (Ninv @ a) / np.sqrt(a @ Ninv @ a)
        xi = b + M @ v
        ext.append(np.outer(v, xi) / (xi @ xi))
    return centre, half, ext, np.linalg.norm(M, 2)


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(20261130)
    ok_all = True

    # ---- Lemma 1: parametrisation of {G B = A, ||G|| <= L}
    bad = 0
    for _ in range(n_inst):
        q, k = rng.integers(1, 5), rng.integers(1, 4)
        H = k + rng.integers(1, 5)
        I = instance(rng, q, H, k, 0.3, rng.uniform(1.05, 2.0))
        for boundary in (False, True):
            W = random_contraction(rng, q, H - k, boundary)
            G = G_of(I, W)
            if np.linalg.norm(G @ I["B"] - I["A"]) > TOL or np.linalg.norm(G, 2) > I["L"] + TOL:
                bad += 1
            # converse: recover W from an admissible G
            N_ = G @ I["Q"]
            W2 = np.linalg.pinv(I["R"]) @ N_
            if np.linalg.norm(W2, 2) > 1 + TOL or np.linalg.norm(I["R"] @ W2 - N_) > TOL:
                bad += 1
    print(f"Lemma 1 (G = G0 + R W Q', ||W|| <= 1): {2 * n_inst} draws, violations {bad}:", "PASS" if bad == 0 else "FAIL")
    ok_all &= bad == 0

    # ---- Theorem 1: K = 0, target l'(y0 + G e): centre l'(y0 + G0 e), half-width sqrt(L^2|l|^2 - |G0'l|^2) |Q'e|
    bad, worst_gap = 0, 0.0
    for _ in range(n_inst):
        q, k = rng.integers(1, 5), rng.integers(1, 4)
        H = k + rng.integers(1, 5)
        I = instance(rng, q, H, k, 0.0, rng.uniform(1.05, 2.0))
        l, e = I["l"], I["e"]
        centre = l @ (I["y0"] + I["G0"] @ e)
        half = np.sqrt(I["L"] ** 2 * (l @ l) - np.sum((I["G0"].T @ l) ** 2)) * np.linalg.norm(I["Q"].T @ e)
        half2 = np.linalg.norm(I["R"] @ l) * np.linalg.norm(I["Q"].T @ e)
        if abs(half - half2) > 1e-6 * (1 + half):
            bad += 1
        for _ in range(50):
            W = random_contraction(rng, q, H - k, rng.random() < 0.5)
            val = l @ (I["y0"] + G_of(I, W) @ e)
            if abs(val - centre) > half + TOL:
                bad += 1
        u, w_ = I["R"] @ l, I["Q"].T @ e
        for sgn in (+1, -1):
            W = sgn * np.outer(u, w_) / (np.linalg.norm(u) * np.linalg.norm(w_))
            G = G_of(I, W)
            val = l @ (I["y0"] + G @ e)
            worst_gap = max(worst_gap, abs(val - (centre + sgn * half)))
            if np.linalg.norm(G @ I["B"] - I["A"]) > TOL or np.linalg.norm(G, 2) > I["L"] + TOL:
                bad += 1
    ok = bad == 0 and worst_gap < 1e-6
    print(f"Theorem 1 (K = 0 interval, both extremisers): {n_inst} instances, violations {bad}, "
          f"largest endpoint error {worst_gap:.2e}:", "PASS" if ok else "FAIL")
    ok_all &= ok

    # ---- Theorem 3: feedback, robust determinacy ||M|| < 1
    bad, worst_gap, done, maxM = 0, 0.0, 0, 0.0
    while done < n_inst:
        q, k = rng.integers(1, 5), rng.integers(1, 4)
        H = k + rng.integers(1, 5)
        I = instance(rng, q, H, k, rng.uniform(0.1, 1.2), rng.uniform(1.05, 1.8))
        try:
            centre, half, ext, nM = closed_form(I)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.97:
            continue
        done += 1
        maxM = max(maxM, nM)
        for _ in range(100):
            W = random_contraction(rng, q, H - k, rng.random() < 0.7)
            val = I["l"] @ y_of(I, G_of(I, W))
            if abs(val - centre) > half + 1e-6 * (1 + half):
                bad += 1
        for sgn, W in zip((+1, -1), ext):
            G = G_of(I, W)
            if np.linalg.norm(W, 2) > 1 + TOL or np.linalg.norm(G @ I["B"] - I["A"]) > TOL \
                    or np.linalg.norm(G, 2) > I["L"] + TOL:
                bad += 1
            val = I["l"] @ y_of(I, G)
            worst_gap = max(worst_gap, abs(val - (centre + sgn * half)) / (1 + half))
    ok = bad == 0 and worst_gap < 1e-6
    print(f"Theorem 3 (closed-form interval under ||M|| < 1): {n_inst} instances (largest ||M|| {maxM:.3f}), "
          f"100 random admissible G each, violations {bad}, largest relative endpoint error {worst_gap:.2e}:",
          "PASS" if ok else "FAIL")
    ok_all &= ok

    # ---- Theorem 3, second check: projected gradient ascent on W cannot beat the upper endpoint
    bad, done, best_ratio = 0, 0, 0.0
    while done < min(n_inst, 40):
        q, k = rng.integers(2, 4), rng.integers(1, 3)
        H = k + rng.integers(2, 4)
        I = instance(rng, q, H, k, rng.uniform(0.3, 1.0), 1.4)
        try:
            centre, half, ext, nM = closed_form(I)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.9 or half < 1e-9:
            continue
        done += 1
        W = random_contraction(rng, q, H - k, False)
        f = lambda W_: I["l"] @ y_of(I, G_of(I, W_))
        step = 0.2
        for _ in range(400):
            g = np.zeros_like(W)
            f0 = f(W)
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    Wp = W.copy()
                    Wp[i, j] += 1e-6
                    g[i, j] = (f(Wp) - f0) / 1e-6
            Wn = W + step * g / (np.linalg.norm(g) + 1e-12)
            U, s, Vt = np.linalg.svd(Wn, full_matrices=False)
            Wn = (U * np.minimum(s, 1.0)) @ Vt
            if f(Wn) > f0:
                W = Wn
            else:
                step *= 0.5
        val = f(W)
        if val > centre + half + 1e-6 * (1 + half):
            bad += 1
        best_ratio = max(best_ratio, (val - centre) / half)
    ok = bad == 0
    print(f"Theorem 3 (local search from random starts never exceeds the upper endpoint): {done} instances, "
          f"violations {bad}, best (value - centre)/half-width reached {best_ratio:.6f}:", "PASS" if ok else "FAIL")
    ok_all &= ok

    # ---- Proposition 2 (point identification when b = 0): all determinate admissible G give y*
    bad, done = 0, 0
    while done < n_inst:
        q, k = rng.integers(1, 4), rng.integers(1, 4)
        H = k + rng.integers(1, 4)
        I = instance(rng, q, H, k, rng.uniform(0.2, 2.0), 1.5)
        T0, ystar, M, a, b = derived(I)
        # move e inside the identified span: e <- e - Q b
        I["e"] = I["e"] - I["Q"] @ b
        T0, ystar, M, a, b = derived(I)
        if np.linalg.norm(b) > 1e-9:
            continue
        done += 1
        for _ in range(20):
            G = G_of(I, random_contraction(rng, q, H - k, rng.random() < 0.5))
            if abs(np.linalg.det(np.eye(q) - G @ I["K"])) < 1e-6:
                continue
            if np.linalg.norm(y_of(I, G) - ystar) > 1e-6 * (1 + np.linalg.norm(ystar)) / \
                    min(1.0, abs(np.linalg.det(np.eye(q) - G @ I["K"]))):
                bad += 1
    print(f"Proposition 2 (b = 0: every determinate admissible G gives y*): {n_inst} instances, violations {bad}:",
          "PASS" if bad == 0 else "FAIL")
    ok_all &= bad == 0

    # ---- Theorem 6: ||M|| > 1: unbounded both ways, and |l'y - l'y*| * sigma_min stays bounded away from 0
    bad, done = 0, 0
    lines = []
    while done < min(n_inst, 50):
        q, k = rng.integers(1, 4), rng.integers(1, 3)
        H = k + rng.integers(1, 4)
        I = instance(rng, q, H, k, rng.uniform(2.0, 4.0), 1.6)
        T0, ystar, M, a, b = derived(I)
        if np.linalg.norm(M, 2) < 1.2 or np.linalg.norm(a) < 1e-6 or np.linalg.norm(M.T @ b) < 1e-6:
            continue
        N = np.eye(q) - M.T @ M
        # a direction v1 with v1'N v1 < 0, a'v1 != 0, b'M v1 != 0
        for _ in range(1000):
            v1 = rng.standard_normal(q)
            if v1 @ N @ v1 < -1e-3 * (v1 @ v1) and abs(a @ v1) > 1e-3 and abs(b @ M @ v1) > 1e-3:
                break
        else:
            continue
        done += 1
        prods = []
        # |t| beyond t0 guarantees ||t v1|| <= ||b + t M v1|| (roots of the quadratic in t)
        qa, qb, qc = v1 @ N @ v1, -2 * (b @ M @ v1), -(b @ b)
        t0 = 1.0 + max(abs(r_) for r_ in np.roots([qa, qb, qc]).real) if qb * qb - 4 * qa * qc >= 0 else 1.0
        for t in (10 * t0, 100 * t0, 1000 * t0, -10 * t0, -100 * t0, -1000 * t0):
            v = t * v1
            xi = b + M @ v
            if np.linalg.norm(v) > np.linalg.norm(xi):
                bad += 1
                continue
            W = np.outer(v, xi) / (xi @ xi)
            G = G_of(I, W)
            smin = np.linalg.svd(np.eye(q) - G @ I["K"], compute_uv=False)[-1]
            val = I["l"] @ y_of(I, G) - I["l"] @ ystar
            if abs(val - a @ v) > 1e-5 * (1 + abs(a @ v)):
                bad += 1
            if np.sign(val) != np.sign(t * (a @ v1)):
                bad += 1
            prods.append(abs(val) * smin)
            # the upper bound of Theorem 6(b)
            ub = np.linalg.norm(I["l"]) * (np.linalg.norm(I["y0"] + I["G0"] @ I["e"]) +
                                           np.linalg.norm(I["R"], 2) * np.linalg.norm(I["Q"].T @ I["e"])) / smin
            if abs(I["l"] @ y_of(I, G)) > ub * (1 + 1e-6):
                bad += 1
        if prods and (min(prods) < 1e-6 or max(prods[2], prods[5]) / min(prods[1], prods[4]) > 3):
            bad += 1
        # Theorem 6(c): for large |t|, |value| * sigma_min >= kap(v1) (1 - small)
        N1 = I["Q"].T @ I["K"] @ T0
        s0 = np.linalg.svd(np.eye(q) - I["G0"] @ I["K"], compute_uv=False)[-1]
        kap = s0 * abs(a @ v1) * abs(b @ M @ v1) / (np.linalg.norm(I["R"] @ v1) * np.linalg.norm(N1.T @ M @ v1))
        if prods and (prods[2] < 0.98 * kap or prods[5] < 0.98 * kap):
            bad += 1
        lines.append(min(prods) if prods else 0.0)
    ok = bad == 0
    print(f"Theorem 6 (||M|| > 1: values of both signs growing like t; |value| * sigma_min >= 0.98 kap(v1); "
          f"|l'y| <= bound of part (b)): {done} instances, violations {bad}, "
          f"smallest |value| * sigma_min seen {min(lines):.3e}:", "PASS" if ok else "FAIL")
    ok_all &= ok

    # ---- Proposition 8 (error of the least-squares approximation): y_G - y_LS = (I - G K)^-1 G r
    bad, done = 0, 0
    while done < n_inst:
        q, k = rng.integers(1, 4), rng.integers(1, 4)
        H = k + rng.integers(1, 4)
        I = instance(rng, q, H, k, rng.uniform(0.1, 0.8), 1.5)
        C = I["B"] - I["K"] @ I["A"]
        rhs = I["K"] @ I["y0"] + I["e"]
        s, *_ = np.linalg.lstsq(C, rhs, rcond=None)
        yls = I["y0"] + I["A"] @ s
        r = rhs - C @ s                      # = (K y_LS + d) - z_LS
        G = G_of(I, random_contraction(rng, q, H - k, rng.random() < 0.5))
        if abs(np.linalg.det(np.eye(q) - G @ I["K"])) < 1e-4:
            continue
        done += 1
        err = y_of(I, G) - yls
        pred = np.linalg.solve(np.eye(q) - G @ I["K"], G @ r)
        if np.linalg.norm(err - pred) > 1e-6 * (1 + np.linalg.norm(err)):
            bad += 1
    print(f"Proposition 8 (least-squares approximation: y_G - y_LS = (I - G K)^-1 G r): {n_inst} instances, "
          f"violations {bad}:", "PASS" if bad == 0 else "FAIL")
    ok_all &= bad == 0

    # ---- information (not a test): how often the least-squares value lies outside the sharp interval
    rng2 = np.random.default_rng(7)
    out = tot = 0
    while tot < 2000:
        q, k = rng2.integers(1, 4), rng2.integers(1, 3)
        H = k + rng2.integers(1, 4)
        I = instance(rng2, q, H, k, rng2.uniform(0.1, 1.0), rng2.uniform(1.05, 1.8))
        try:
            centre, half, ext, nM = closed_form(I)
        except np.linalg.LinAlgError:
            continue
        if not nM < 0.95:
            continue
        tot += 1
        C = I["B"] - I["K"] @ I["A"]
        s, *_ = np.linalg.lstsq(C, I["K"] @ I["y0"] + I["e"], rcond=None)
        if abs(I["l"] @ (I["y0"] + I["A"] @ s) - centre) > half * (1 + 1e-9):
            out += 1
    print(f"Information: least-squares approximation outside the sharp interval in {out} of {tot} random instances")

    print("ALL PASS" if ok_all else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
