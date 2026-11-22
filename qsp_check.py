"""
用 pyqsp 求 (1/2)cos(τx) 與 (1/2)sin(τx) 的 QSP phases，並用 2x2 矩陣直接驗證 convention。

Wx convention：
    W(x) = [[x, i√(1-x²)], [i√(1-x²), x]],   S(φ) = diag(e^{iφ}, e^{-iφ}),
    U_Φ(x) = S(φ_0) Π_{j=1}^{d} [ W(x) S(φ_j) ]        （共 d+1 個 phase）

餵給 pyqsp 的多項式是 bessel_degree.py 的截斷 Chebyshev 級數乘上 1/2（不是 pyqsp 內建的
PolyCosineTX / PolySineTX）。

結論（pyqsp 0.2.0，由本程式輸出判定）：
  * method="laurent"（預設，signal_operator="Wx"）：
        <+|U|+> = Re<0|U|0> = (1/2)P(x)，誤差約等於 pyqsp 的參數 eps；
        <0|U|0> 本身是複數，「不」等於目標，只有它的實部才是。
  * method="sym_qsp"：Im<0|U|0> = (1/2)P(x)，精確到 machine precision；
        此時上面四個量都不等於目標。
"""

import contextlib
import importlib.metadata
import io
import time

import numpy as np
from pyqsp.angle_sequence import QuantumSignalProcessingPhases

from bessel_degree import degree_from_bessel, truncated_cos, truncated_sin

PLUS = np.array([1.0, 1.0]) / np.sqrt(2)


def qsp_unitary(phases, x):
    """U_Φ(x) = S(φ_0) Π_j [W(x) S(φ_j)]，回傳 2x2 複數矩陣。"""
    s = 1j * np.sqrt(1 - x * x)
    W = np.array([[x, s], [s, x]])
    U = np.diag([np.exp(1j * phases[0]), np.exp(-1j * phases[0])])
    for phi in phases[1:]:
        U = U @ W @ np.diag([np.exp(1j * phi), np.exp(-1j * phi)])
    return U


def find_phases(half_poly, method):
    """呼叫 pyqsp 求 phases；half_poly 是 (1/2)P 的 Chebyshev 物件。回傳長度 d+1 的陣列。"""
    with contextlib.redirect_stdout(io.StringIO()):    # 只是把 pyqsp 的迭代訊息藏起來
        if method == "laurent":
            # pyqsp 實際實作的是 suc * (half_poly + (eps/2) T_d)，所以把 eps、1-suc 取小。
            return QuantumSignalProcessingPhases(
                half_poly, signal_operator="Wx", method="laurent",
                eps=1e-6, suc=1 - 1e-6)
        full_phases, _reduced_phases, _parity = QuantumSignalProcessingPhases(
            half_poly, signal_operator="Wx", method="sym_qsp", chebyshev_basis=True)
        return full_phases


def check(name, target, half_poly, method, x):
    """求 phases，並印出各個矩陣元與目標 (1/2)target(x) 在格點上的最大誤差。"""
    t0 = time.time()
    phases = np.asarray(find_phases(half_poly, method))
    seconds = time.time() - t0
    assert len(phases) == half_poly.degree() + 1

    U = np.array([qsp_unitary(phases, xi) for xi in x])
    u00 = U[:, 0, 0]                                   # <0|U|0>
    upp = np.einsum("i,nij,j->n", PLUS, U, PLUS)       # <+|U|+>
    goal = 0.5 * target(x)
    err = [np.max(np.abs(q - goal)) for q in (u00, u00.real, upp, upp.real, u00.imag)]
    print(f"{name:>4} {method:>8} {half_poly.degree():>4} {seconds:>6.2f} "
          + " ".join(f"{e:>10.2e}" for e in err))
    return err


if __name__ == "__main__":
    eps = 1e-3
    x = np.linspace(-1.0, 1.0, 2001)
    print("pyqsp version:", importlib.metadata.version("pyqsp"))
    print("各欄為 max_x | (某個量) - (1/2)target(x) |；eps =", eps,
          "（多項式本身的截斷誤差 <= eps/2）")

    for tau in [2, 11, 22, 44]:
        d = degree_from_bessel(tau, eps)
        print(f"\ntau = {tau},  d = {d}")
        print(f"{'':>4} {'method':>8} {'deg':>4} {'time/s':>6} "
              f"{'<0|U|0>':>10} {'Re<0|U|0>':>10} {'<+|U|+>':>10} {'Re<+|U|+>':>10} "
              f"{'Im<0|U|0>':>10}")
        cases = [("cos", lambda x: np.cos(tau * x), 0.5 * truncated_cos(tau, d)),
                 ("sin", lambda x: np.sin(tau * x), 0.5 * truncated_sin(tau, d))]
        for name, target, half_poly in cases:
            e = check(name, target, half_poly, "laurent", x)
            # laurent：Re<0|U|0>、<+|U|+>、Re<+|U|+> 符合目標；<0|U|0> 不符合。
            assert max(e[1], e[2], e[3]) <= eps and e[0] > 0.1
            e = check(name, target, half_poly, "sym_qsp", x)
            # sym_qsp：只有 Im<0|U|0> 符合目標。
            assert e[4] <= eps and min(e[:4]) > 0.1

    print("\n結論：laurent -> <+|U|+> = Re<0|U|0> = (1/2)P(x)；"
          "sym_qsp -> Im<0|U|0> = (1/2)P(x)。全部通過。")
