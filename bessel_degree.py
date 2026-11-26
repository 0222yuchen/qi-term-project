"""
Jacobi–Anger 展開的截斷次數與截斷誤差。

目標函數（x 為 H/α 的本徵值，τ = αt）：
    cos(τx) = J_0(τ) + 2 Σ_{k≥1} (-1)^k J_{2k}(τ)   T_{2k}(x)     （偶函數）
    sin(τx) =          2 Σ_{k≥0} (-1)^k J_{2k+1}(τ) T_{2k+1}(x)   （奇函數）

次數準則：d 為滿足 2 Σ_{k>d} |J_k(τ)| ≤ ε 的最小非負整數。
因為 |T_k(x)| ≤ 1，這保證 cos 與 sin 的截斷誤差在 [-1,1] 上都 ≤ ε。
"""

import numpy as np
from numpy.polynomial.chebyshev import Chebyshev
from scipy.special import jv


def bessel_tail(tau, d_max):
    """回傳陣列 tail，其中 tail[d] = 2 Σ_{k>d} |J_k(τ)|，d = 0, ..., d_max。"""
    # 尾部和不可能算無窮多項，所以先找一個截斷點 K

    K = d_max + 1
    while K <= abs(tau) or abs(jv(K, tau)) > 1e-17:
        K += 1
    terms = 2 * np.abs(jv(np.arange(K + 1), tau))      # 建立 2|J_k|, k = 0..K 的陣列
    tail = np.cumsum(terms[1:][::-1])[::-1]   # 建立尾部和陣列 tail[d] = Σ_{k≥d+1} terms[k]
    return tail[:d_max + 1]


def degree_from_bessel(tau, eps):
    """滿足 2 Σ_{k>d} |J_k(τ)| ≤ ε 的最小整數 d ≥ 0。"""
    d_max = int(abs(tau)) + 50
    while True:
        tail = bessel_tail(tau, d_max)
        ok = np.nonzero(tail <= eps)[0]
        if len(ok) > 0:
            return int(ok[0])
        d_max *= 2                                     # 搜尋範圍不夠就加倍


def cos_degree(d):
    """cos 截斷多項式的實際次數：≤ d 的最大偶數。"""
    return d - (d % 2)


def sin_degree(d):
    """sin 截斷多項式的實際次數：≤ d 的最大奇數（d = 0 時沒有任何項，回傳 -1）。"""
    return d if d % 2 == 1 else d - 1


def truncated_cos(tau, d):
    """cos(τx) 的截斷 Chebyshev 級數：只保留 index ≤ d 的偶數項。"""
    coef = np.zeros(cos_degree(d) + 1)
    for n in range(0, d + 1, 2):                       # n = 2k
        coef[n] = 2 * (-1) ** (n // 2) * jv(n, tau)
    coef[0] = jv(0, tau)                               # 常數項沒有因子 2
    return Chebyshev(coef)


def truncated_sin(tau, d):
    """sin(τx) 的截斷 Chebyshev 級數：只保留 index ≤ d 的奇數項。"""
    coef = np.zeros(max(sin_degree(d), 0) + 1)         # d = 0 時為零多項式
    for n in range(1, d + 1, 2):                       # n = 2k+1
        coef[n] = 2 * (-1) ** ((n - 1) // 2) * jv(n, tau)
    return Chebyshev(coef)


def max_grid_error(target, poly, n_grid=20001):
    """在 x ∈ [-1,1] 的等距格點上計算 max |target(x) - poly(x)|。"""
    x = np.linspace(-1.0, 1.0, n_grid)
    return np.max(np.abs(target(x) - poly(x)))


if __name__ == "__main__":
    # 參數取自計劃書（暫定）：J = 1；主要實驗 h = 1、n ∈ {2, 4, 6}、t ∈ {1, 2, 4}；
    # h 掃描固定 n = 4、t = 2，h ∈ {0.5, 1, 2}（h = 1 已含在主要實驗中）。
    # LCU 正規化常數 α = (n-1)J + nh，τ = αt。
    J = 1
    cases = [(n, 1, t) for n in (2, 4, 6) for t in (1, 2, 4)] + [(4, 0.5, 2), (4, 2, 2)]
    print("d: 2*sum_{k>d}|J_k(tau)| <= eps 的最小整數；"
          "d_cos / d_sin: 依 parity 調整後的實際次數")
    print(f"{'n':>2} {'h':>4} {'t':>2} {'tau':>5} {'eps':>7} {'d':>4} {'d_cos':>6} {'d_sin':>6} "
          f"{'err_cos':>10} {'err_sin':>10} {'e*tau/2+ln(1/eps)':>18}")
    for n, h, t in cases:
        tau = ((n - 1) * J + n * h) * t
        for eps in [1e-1, 1e-2, 1e-3]:
            d = degree_from_bessel(tau, eps)
            err_cos = max_grid_error(lambda x: np.cos(tau * x), truncated_cos(tau, d))
            err_sin = max_grid_error(lambda x: np.sin(tau * x), truncated_sin(tau, d))
            estimate = np.e * tau / 2 + np.log(1 / eps)
            print(f"{n:>2} {h:>4g} {t:>2} {tau:>5g} {eps:>7.0e} {d:>4} {cos_degree(d):>6} {sin_degree(d):>6} "
                  f"{err_cos:>10.3e} {err_sin:>10.3e} {estimate:>18.2f}")
            assert err_cos <= eps and err_sin <= eps
    print("所有情況的格點誤差皆 <= eps。")
