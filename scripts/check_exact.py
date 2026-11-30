"""Exact (rational) checks for Section 4 of the paper.  Python standard library only (fractions).

Usage:  python -X utf8 check_exact.py [number_of_instances]     (default 60)

Part A  The starter: scalar outcome, K = 0.  For random rational data the interval
        y0 + g0 e +- sqrt(L^2 - |g0|^2) |P e| is checked exactly: both extremisers are constructed in rational
        arithmetic (L^2 is chosen so that the square root is rational) and random admissible g stay inside.
Part B  Theorem 3 in the form without matrix square roots:
          S = L^2 I - G0 G0',  T0 = (I - G0 K)^-1,  y* = T0 (y0 + G0 e),  beta = K y* + e,  P = I - B (B'B)^-1 B',
          X = T0' K' P K T0,   Y = K T0 S T0' K',
          centre  c   = l'y* + l' T0 S (I - X S)^-1 T0' K' P beta,
          width^2 w^2 = [l' T0 S (I - X S)^-1 T0' l] * [beta' P (I - P Y P)^-1 P beta],
        under the condition S^-1 - X positive definite (equivalently ||M|| < 1).
        For random rational instances and random rational admissible G (G B = A and S - (G-G0)(G-G0)' positive
        semidefinite, both tested exactly), (l'y_G - c)^2 <= w^2 is tested exactly.
Part C  The worked example of the paper (q = 1, H = 2, k = 1) in exact arithmetic.
"""
import random
import sys
from fractions import Fraction as F


# ---------------------------------------------------------------- exact linear algebra on lists of Fractions
def mat(rows):
    return [[F(x) for x in r] for r in rows]


def T(A):
    return [list(r) for r in zip(*A)]


def mul(A, B):
    return [[sum(a * b for a, b in zip(r, c)) for c in zip(*B)] for r in A]


def add(A, B, s=1):
    return [[a + s * b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def eye(n):
    return [[F(int(i == j)) for j in range(n)] for i in range(n)]


def scal(c, A):
    return [[c * a for a in r] for r in A]


def inv(A):
    n = len(A)
    M = [list(A[i]) + eye(n)[i] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            raise ZeroDivisionError("singular")
        M[c], M[piv] = M[piv], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [r[n:] for r in M]


def is_psd(A, strict=False):
    """Exact test by symmetric elimination (A symmetric rational)."""
    n = len(A)
    M = [list(r) for r in A]
    for c in range(n):
        if M[c][c] < 0:
            return False
        if M[c][c] == 0:
            if strict or any(M[r][c] != 0 for r in range(c, n)):
                return False
            continue
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return True


def col(v):
    return [[x] for x in v]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def rnd(rng, lo=-3, hi=3, den=4):
    return F(rng.randint(lo * den, hi * den), den)


# ---------------------------------------------------------------- Part A
def part_a(rng, n_inst):
    bad = 0
    for _ in range(n_inst):
        k = rng.randint(1, 2)
        H = k + rng.randint(1, 3)
        while True:
            B = [[F(rng.randint(-2, 2)) for _ in range(k)] for _ in range(H)]
            BtB = mul(T(B), B)
            try:
                BtBi = inv(BtB)
                break
            except ZeroDivisionError:
                continue
        gtrue = [rnd(rng) for _ in range(H)]
        a = mul([gtrue], B)                                   # 1 x k
        Bplus = mul(BtBi, T(B))                               # k x H
        g0 = mul(a, Bplus)[0]
        P = add(eye(H), mul(B, Bplus), -1)
        e = [rnd(rng) for _ in range(H)]
        y0 = rnd(rng)
        Pe = [dot(r, e) for r in P]
        nPe2 = dot(Pe, Pe)
        if nPe2 == 0:
            continue
        rho = F(rng.randint(1, 8), 4)                         # sqrt(L^2 - |g0|^2) = rho * |Pe|
        L2 = dot(g0, g0) + rho * rho * nPe2
        centre = y0 + dot(g0, e)
        for sgn in (1, -1):
            g = [x + sgn * rho * p for x, p in zip(g0, Pe)]   # extremiser g0 +- rho (Pe)'
            if mul([g], B) != a or dot(g, g) != L2 or y0 + dot(g, e) != centre + sgn * rho * nPe2:
                bad += 1
        for _ in range(20):                                   # random admissible g = g0 + n P, scaled inside
            n = [rnd(rng) for _ in range(H)]
            nP = [dot(r, n) for r in P]                       # P n, so that g0 + lambda * nP is admissible
            n2 = dot(nP, nP)
            if n2 == 0:
                continue
            t = F(rng.randint(0, 100), 100)
            # scale so that |nP|^2 = t^2 * rho^2 |Pe|^2 exactly is not possible in rationals; use |nP|^2 <= bound
            lam2 = t * t * rho * rho * nPe2 / n2              # squared scale factor
            # value deviation squared: lam2 * (nP.e)^2 <= rho^2 |Pe|^4 must hold
            if lam2 * dot(nP, e) ** 2 > rho * rho * nPe2 * nPe2:
                bad += 1
    return bad


# ---------------------------------------------------------------- Part B
def closed_form(B, A, K, y0, e, l, L2):
    q, H = len(A), len(B)
    Bplus = mul(inv(mul(T(B), B)), T(B))
    G0 = mul(A, Bplus)
    P = add(eye(H), mul(B, Bplus), -1)
    S = add(scal(L2, eye(q)), mul(G0, T(G0)), -1)
    T0 = inv(add(eye(q), mul(G0, K), -1))
    ystar = mul(T0, add(col(y0), mul(G0, col(e))))
    beta = add(mul(K, ystar), col(e))
    X = mul(mul(mul(T(T0), T(K)), P), mul(K, T0))
    Y = mul(mul(mul(K, T0), S), mul(T(T0), T(K)))
    Z = mul(S, inv(add(eye(q), mul(X, S), -1)))               # S (I - X S)^-1 = R (I - M'M)^-1 R
    lT0 = mul([l], T0)
    centre = dot(l, [r[0] for r in ystar]) + mul(mul(mul(lT0, Z), mul(T(T0), T(K))), mul(P, beta))[0][0]
    w2 = mul(mul(lT0, Z), T(lT0))[0][0] * mul(mul(T(beta), P), mul(inv(add(eye(H), mul(mul(P, Y), P), -1)),
                                                                  mul(P, beta)))[0][0]
    return G0, P, S, X, centre, w2


def part_b(rng, n_inst):
    bad, done, tight = 0, 0, F(0)
    while done < n_inst:
        q, k = rng.randint(1, 3), rng.randint(1, 2)
        H = k + rng.randint(1, 3)
        B = [[F(rng.randint(-2, 2)) for _ in range(k)] for _ in range(H)]
        try:
            inv(mul(T(B), B))
        except ZeroDivisionError:
            continue
        Gtrue = [[rnd(rng, -2, 2) / 2 for _ in range(H)] for _ in range(q)]
        A = mul(Gtrue, B)
        K = [[rnd(rng, -2, 2) / 3 for _ in range(q)] for _ in range(H)]
        y0 = [rnd(rng) for _ in range(q)]
        e = [rnd(rng) for _ in range(H)]
        l = [rnd(rng) for _ in range(q)]
        Bplus = mul(inv(mul(T(B), B)), T(B))
        G0 = mul(A, Bplus)
        tr = sum(mul(G0, T(G0))[i][i] for i in range(q))
        L2 = tr + F(rng.randint(1, 12), 8)                    # L^2 > lambda_max(G0 G0'), so S is positive definite
        try:
            G0, P, S, X, centre, w2 = closed_form(B, A, K, y0, e, l, L2)
        except ZeroDivisionError:
            continue
        if not is_psd(add(inv(S), X, -1), strict=True):       # robust determinacy: S^-1 - X > 0
            continue
        done += 1
        if w2 < 0:
            bad += 1
        for _ in range(25):
            N = [[rnd(rng) for _ in range(H)] for _ in range(q)]
            D = mul(N, P)                                     # G - G0, rows in range(P)
            t = F(1)
            while not is_psd(add(S, mul(D, T(D)), -1)):       # shrink until ||G|| <= L (exact test)
                t = t / 2
                D = scal(F(1, 2), D)
            G = add(G0, D)
            if mul(G, B) != A:
                bad += 1
            yG = mul(inv(add(eye(q), mul(G, K), -1)), add(col(y0), mul(G, col(e))))
            val = dot(l, [r[0] for r in yG])
            if (val - centre) ** 2 > w2:
                bad += 1
            if w2 > 0:
                tight = max(tight, (val - centre) ** 2 / w2)
    return bad, tight


# ---------------------------------------------------------------- Part C: the worked example
def part_c():
    """q = 1, H = 2, k = 1: B = (1, 0)', a = -1, L^2 = 2, K = (1, 1)', y0 = 1, e = 0, l = 1.
    Direct: g = (-1, g2), |g2| <= 1, y = 1 / (2 - g2), so y ranges over [1/3, 1]."""
    B = mat([[1], [0]])
    A = mat([[-1]])
    K = mat([[1], [1]])
    G0, P, S, X, centre, w2 = closed_form(B, A, K, [F(1)], [F(0), F(0)], [F(1)], F(2))
    ok = centre == F(2, 3) and w2 == F(1, 9)
    direct = [F(1) / (2 - g2) for g2 in (F(-1), F(1))]
    ok &= min(direct) == centre - F(1, 3) and max(direct) == centre + F(1, 3)
    return ok, centre, w2


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = random.Random(20261130)
    bad_a = part_a(rng, n_inst)
    print(f"Part A (starter interval, exact, both extremisers): {n_inst} instances, violations {bad_a}:",
          "PASS" if bad_a == 0 else "FAIL")
    bad_b, tight = part_b(rng, n_inst)
    print(f"Part B (Theorem 3 without square roots, exact): {n_inst} instances, 25 admissible G each, "
          f"violations {bad_b}; largest (value - centre)^2 / width^2 seen {float(tight):.4f}:",
          "PASS" if bad_b == 0 else "FAIL")
    ok_c, centre, w2 = part_c()
    print(f"Part C (worked example): centre {centre}, half-width^2 {w2}, interval [1/3, 1]:",
          "PASS" if ok_c else "FAIL")
    print("ALL PASS" if bad_a == 0 and bad_b == 0 and ok_c else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
