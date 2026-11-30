# Checks for Proposition 15 (design of anticipated-shock experiments) and related statements.
#
# Part 1 (exact, rational): the benchmark.  d'(Lam + b b'/s2)^(-1) d = d'Lam^(-1) d - (d'Lam^(-1) b)^2 / (s2 + b'Lam^(-1) b).
# Part 2 (floating point): the criterion as a worst-case error.  For observations a = X g + noise (variance s2)
#   and |g| <= rho, the linear estimator c'a of d'g has worst-case mean squared error rho^2 |X'c - d|^2 + s2 |c|^2;
#   its minimum over c is d'(I/rho^2 + X'X/s2)^(-1) d, and tends to rho^2 |P d|^2 as s2 -> 0 (P the projector on
#   the orthogonal complement of the rows of X).
# Part 3 (floating point): unstructured responses, energy budget.  min over designs with sum |b_j|^2 <= C of
#   d'(Lam0 + sum b_j b_j'/s2)^(-1) d  equals  d'(Lam0 + (C/s2) I)^(-1) d, attained by ONE experiment
#   b* = sqrt(C) x*/|x*|,  x* = (Lam0 + (C/s2) I)^(-1) d.  Random designs with several experiments never do better.
# Part 4 (floating point): a set of targets {Sig^(1/2) u : |u| <= 1}, prior Lam0 = I/rho^2: the minimax value is
#   the water-filling level tau: sum_i (s_i/tau - 1/rho^2)_+ = C/s2 (s_i eigenvalues of Sig); attained by
#   experiments along the leading eigenvectors; random designs never do better.
# Part 5 (floating point): time-invariant forward-looking responses, G = gam_0 I + gam_1 N + ... (N the upper
#   shift).  Experiment b gives a = X_b gam + noise, X_b = [b, N b, N^2 b, ...].  Checked:
#   (a) trace(X_b'X_b) = sum_t (t+1) b_t^2 <= H |b|^2, and the pulse at the last date gives X_b'X_b = |b|^2 I;
#   (b) a shock of duration m carries no information on horizons j > m: V >= rho^2 sum_{j>m} c_j^2;
#   (c) for a target c'gam, every b with |b|^2 <= C satisfies
#         V(b) = c'(I/rho^2 + X_b'X_b/s2)^(-1) c  >=  |c|^2 / (1/rho^2 + kappa(c) C/s2),
#       kappa(c) = smax(c(N))^2/|c|^2 in [1, |c|_1^2/|c|_2^2], while the pulse gives |c|^2/(1/rho^2 + C/s2);
#       checked on random and on numerically optimised b;
#   (d) the matched input (leading right singular vector of c(N)) attains the first-order gain kappa.
# Run:  python -X utf8 check_design.py        Expected last line:  ALL OK
import random
from fractions import Fraction as F
import numpy as np
import sympy as sp
from scipy.optimize import minimize

SEED = 20261208


def part1(rng):
    for _ in range(100):
        n = rng.randint(1, 4)
        A = sp.Matrix(n, n, lambda i, j: sp.Rational(rng.randint(-3, 3), rng.choice((1, 2))))
        Lam = A * A.T + sp.eye(n)
        d = sp.Matrix(n, 1, lambda i, j: sp.Rational(rng.randint(-3, 3), 2))
        b = sp.Matrix(n, 1, lambda i, j: sp.Rational(rng.randint(-3, 3), 2))
        s2 = sp.Rational(rng.randint(1, 9), 4)
        lhs = (d.T * (Lam + b * b.T / s2).inv() * d)[0, 0]
        Li = Lam.inv()
        rhs = (d.T * Li * d)[0, 0] - (d.T * Li * b)[0, 0] ** 2 / (s2 + (b.T * Li * b)[0, 0])
        assert sp.simplify(lhs - rhs) == 0
    print('part 1: Sherman-Morrison benchmark, 100 exact instances: ok')


def part2(g):
    for _ in range(200):
        n, k = int(g.integers(2, 7)), int(g.integers(1, 5))
        X = g.normal(size=(k, n)); d = g.normal(size=n)
        rho, s2 = g.uniform(0.3, 3), g.uniform(0.01, 2)
        val = d @ np.linalg.solve(np.eye(n) / rho ** 2 + X.T @ X / s2, d)
        # minimise rho^2 |X'c - d|^2 + s2 |c|^2 : normal equations
        c = np.linalg.solve(rho ** 2 * X @ X.T + s2 * np.eye(k), rho ** 2 * X @ d)
        risk = rho ** 2 * np.sum((X.T @ c - d) ** 2) + s2 * c @ c
        assert abs(risk - val) < 1e-9 * (1 + abs(val))
        for _ in range(5):                                   # other weights do worse
            c2 = c + g.normal(size=k) * 0.1
            assert rho ** 2 * np.sum((X.T @ c2 - d) ** 2) + s2 * c2 @ c2 >= risk - 1e-12
        if k < n:
            Pm = np.eye(n) - np.linalg.pinv(X) @ X
            lim = d @ np.linalg.solve(np.eye(n) / rho ** 2 + X.T @ X / 1e-7, d)
            assert abs(lim - rho ** 2 * np.sum((Pm @ d) ** 2)) < 1e-4 * (1 + d @ d)
    print('part 2: criterion = worst-case error of the best linear estimator over the ball; noiseless limit: ok')


def part3(g):
    for _ in range(150):
        n = int(g.integers(2, 6))
        A = g.normal(size=(n, n)); Lam0 = A @ A.T + 0.1 * np.eye(n)
        d = g.normal(size=n); C, s2 = g.uniform(0.2, 5), g.uniform(0.05, 2)
        opt = d @ np.linalg.solve(Lam0 + (C / s2) * np.eye(n), d)
        x = np.linalg.solve(Lam0 + (C / s2) * np.eye(n), d)
        b = np.sqrt(C) * x / np.linalg.norm(x)
        assert abs(d @ np.linalg.solve(Lam0 + np.outer(b, b) / s2, d) - opt) < 1e-9 * (1 + opt)
        for _ in range(30):
            k = int(g.integers(1, 5))
            Bm = g.normal(size=(n, k)); Bm *= np.sqrt(C) / np.linalg.norm(Bm)
            assert d @ np.linalg.solve(Lam0 + Bm @ Bm.T / s2, d) >= opt - 1e-10
    print('part 3: energy budget, one target: optimum d\'(Lam0 + (C/s2) I)^(-1) d with one experiment; 150 instances: ok')


def part4(g):
    for _ in range(100):
        n = int(g.integers(2, 6))
        Q, _ = np.linalg.qr(g.normal(size=(n, n)))
        s = np.sort(g.uniform(0.1, 3, n))[::-1]
        Sig = Q @ np.diag(s) @ Q.T
        rho, C, s2 = g.uniform(0.5, 2), g.uniform(0.2, 6), g.uniform(0.1, 1)
        a, budget = 1 / rho ** 2, C / s2
        lo, hi = 1e-12, s.max() * rho ** 2
        for _ in range(200):
            tau = 0.5 * (lo + hi)
            if np.sum(np.maximum(s / tau - a, 0)) > budget:
                lo = tau
            else:
                hi = tau
        mi = np.maximum(s / tau - a, 0)
        Mopt = Q @ np.diag(mi) @ Q.T * s2
        crit = lambda M: np.linalg.eigvalsh(np.linalg.cholesky(Sig).T @ np.linalg.solve(a * np.eye(n) + M / s2, np.linalg.cholesky(Sig)))[-1]
        assert abs(crit(Mopt) - tau) < 1e-6 * tau and abs(np.trace(Mopt) - C) < 1e-6 * C
        for _ in range(30):
            k = int(g.integers(1, n + 2))
            Bm = g.normal(size=(n, k)); Bm *= np.sqrt(C) / np.linalg.norm(Bm)
            assert crit(Bm @ Bm.T) >= tau * (1 - 1e-9)
    print('part 4: set of targets: water-filling value and design; 100 instances: ok')


def Xb(b):
    H = len(b); X = np.zeros((H, H))
    for j in range(H):
        X[:H - j, j] = b[j:]
    return X


def part5(g):
    worst = 1e9
    for _ in range(120):
        H = int(g.integers(3, 10))
        Nm = np.eye(H, k=1)
        c = g.normal(size=H) * (g.random(H) < 0.7)
        if not np.any(c):
            continue
        cN = sum(c[j] * np.linalg.matrix_power(Nm, j) for j in range(H))
        kappa = np.linalg.svd(cN, compute_uv=False)[0] ** 2 / (c @ c)
        assert 1 - 1e-12 <= kappa <= np.sum(np.abs(c)) ** 2 / (c @ c) + 1e-12
        rho, C, s2 = g.uniform(0.5, 3), g.uniform(0.2, 5), g.uniform(0.01, 3)
        a = 1 / rho ** 2
        V = lambda b: c @ np.linalg.solve(a * np.eye(H) + Xb(b).T @ Xb(b) / s2, c)
        pulse = np.zeros(H); pulse[-1] = np.sqrt(C)
        assert np.allclose(Xb(pulse).T @ Xb(pulse), C * np.eye(H))
        assert abs(V(pulse) - (c @ c) / (a + C / s2)) < 1e-10
        floor = (c @ c) / (a + kappa * C / s2)
        cands = []
        for _ in range(20):
            b = g.normal(size=H); b *= np.sqrt(C) / np.linalg.norm(b)
            X = Xb(b)
            assert abs(np.trace(X.T @ X) - np.sum((np.arange(H) + 1) * b ** 2)) < 1e-9
            assert V(b) >= floor * (1 - 1e-10)
            cands.append(b)
        f = lambda b: V(np.sqrt(C) * b / np.linalg.norm(b))
        best = min((minimize(f, b0, method='BFGS') for b0 in cands[:4]), key=lambda r: r.fun)
        assert best.fun >= floor * (1 - 1e-8)
        worst = min(worst, best.fun / V(pulse))
        # (b) duration floor
        m = int(g.integers(0, H - 1))
        bshort = np.zeros(H); bshort[:m + 1] = g.normal(size=m + 1); bshort *= np.sqrt(C) / np.linalg.norm(bshort)
        assert V(bshort) >= rho ** 2 * np.sum(c[m + 1:] ** 2) - 1e-10
        # (d) matched input: first-order gain
        _, sv, Vt = np.linalg.svd(cN)
        bm = np.sqrt(C) * Vt[0]
        assert abs(c @ (Xb(bm).T @ Xb(bm)) @ c - C * sv[0] ** 2) < 1e-8 * (1 + C * sv[0] ** 2)
    print('part 5: time-invariant class: trace identity, pulse, duration floor, energy-factor bound; smallest optimised V / V(pulse) found: %.3f: ok' % worst)


def main():
    rng = random.Random(SEED)
    g = np.random.default_rng(SEED)
    part1(rng); part2(g); part3(g); part4(g); part5(g)
    print('seed', SEED)
    print('ALL OK')


if __name__ == '__main__':
    main()
