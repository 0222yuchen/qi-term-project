"""
QSVT 的相位換算（只用 numpy，不含任何 Qiskit 電路）。

流程：pyqsp 給出 Wx convention 的 phases（qsp_check.find_phases）
      -> to_real_part_wx：調成 Re<0|U_Wx|0> = (1/2)P(x)
      -> wx_to_reflection：換成 QSVT 電路用的 reflection convention
qsvt_phases 把後兩步合在一起。

這些 phases 假設 QSVT 電路照以下約定實作（換約定就要重新推導）：
  - 區塊 = 所有 block-encoding ancilla 皆為 |0> 的部分；U_H 為 Hermitian 且 U_H² = I，
    左上區塊為 H/alpha。
  - Π_φ = e^{iφ(2Π - I)}，Π 為上述區塊的投影；實作為
        MCX（控制 = block ancillas 全為 0，目標 = phase qubit）→ RZ(+2φ) 作用在 phase qubit → 同一個 MCX。
    （Qiskit 的 RZ(θ) = diag(e^{-iθ/2}, e^{iθ/2})。）
  - 算符順序 U_Φ = Π_{φ_0} U_H Π_{φ_1} U_H ... U_H Π_{φ_d}，所以電路上最先作用的是 Π_{φ_d}。
  - phase qubit 在整串前後各加一個 Hadamard，取出 (U_Φ + U_{-Φ})/2，也就是實部；
    此時區塊（含 phase qubit = |0>）= (1/2)P(H/alpha)。

Convention 換算：
    W(x) = [[x, i√(1-x²)], [i√(1-x²), x]]，R(x) = [[x, √(1-x²)], [√(1-x²), -x]]，S(φ) = diag(e^{iφ}, e^{-iφ})，
    W(x) = i S(-π/4) R(x) S(-π/4)。
"""

import numpy as np

from qsp_check import qsp_unitary


def _S(phi):
    return np.diag([np.exp(1j * phi), np.exp(-1j * phi)])


def reflection_unitary(phases, x):
    """Reflection convention 的 2x2 QSP：S(φ_0) Π_{j=1}^{d} [R(x) S(φ_j)]。"""
    s = np.sqrt(1 - x * x)
    R = np.array([[x, s], [s, -x]])
    U = _S(phases[0])
    for phi in phases[1:]:
        U = U @ R @ _S(phi)
    return U


def wx_to_reflection(phases):
    """Wx convention 的 phases -> reflection convention 的 phases（長度同為 d+1）。

    推導：W(x) = i S(-π/4) R(x) S(-π/4)（逐元素直接驗算）。代入
    U_Wx = S(φ_0) Π_j [W S(φ_j)]，相鄰的 S 合併，得
        U_Wx = i^d S(φ_0-π/4) R S(φ_1-π/2) R ... R S(φ_{d-1}-π/2) R S(φ_d-π/4)。
    因為 <0|S(a) M|0> = e^{ia} <0|M|0>，把 i^d = e^{i d π/2} 併進 φ_0，於是
        φ'_0 = φ_0 - π/4 + dπ/2,  φ'_j = φ_j - π/2 (0<j<d),  φ'_d = φ_d - π/4
    （d = 0 時 φ'_0 = φ_0），並且
        <0|U_R(Φ')|0> = <0|U_Wx(Φ)|0>          （|0><0| block 完全相等，沒有多餘的 phase）
        U_Wx(Φ) = i^d S(-dπ/2) U_R(Φ')         （整個 2x2 矩陣）
    """
    out = np.array(phases, dtype=float) - np.pi / 2
    d = len(out) - 1
    out[0] += np.pi / 4
    out[-1] += np.pi / 4
    out[0] += d * np.pi / 2
    return out


def to_real_part_wx(phases, method):
    """把 pyqsp 的 phases 調成「Re<0|U_Wx|0> = (1/2)P(x)」的 Wx phases。

    laurent：本來就是 Re。
    sym_qsp：Im<0|U|0> = (1/2)P。<0|S(a) M S(b)|0> = e^{i(a+b)} <0|M|0>，
        頭尾各減 π/4 相當於乘上 e^{-iπ/2} = -i，而 Re(-i u) = Im(u)。
    """
    out = np.array(phases, dtype=float)
    if method == "sym_qsp":
        out[0] -= np.pi / 4
        out[-1] -= np.pi / 4
    else:
        assert method == "laurent"
    return out


def qsvt_phases(phases, method):
    """pyqsp phases（任一 method）-> 可直接用在 QSVT 電路的 reflection phases。"""
    return wx_to_reflection(to_real_part_wx(phases, method))


def verify_conversion_2x2(n_grid=201, seed=0):
    """在 x 的格點上用 2x2 矩陣驗證上面三個式子；回傳最大偏差。"""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-1, 1, n_grid)
    dev = 0.0
    for x in xs:                                               # W = i S(-π/4) R S(-π/4)
        s = np.sqrt(1 - x * x)
        W = np.array([[x, 1j * s], [1j * s, x]])
        R = np.array([[x, s], [s, -x]])
        dev = max(dev, np.abs(W - 1j * _S(-np.pi / 4) @ R @ _S(-np.pi / 4)).max())
    for d in range(0, 9):                                      # 隨機 phases，d = 0..8
        ph = rng.uniform(-np.pi, np.pi, d + 1)
        ref = wx_to_reflection(ph)
        shifted = to_real_part_wx(ph, "sym_qsp")
        for x in xs:
            Uw, Ur = qsp_unitary(ph, x), reflection_unitary(ref, x)
            dev = max(dev, abs(Ur[0, 0] - Uw[0, 0]),
                      np.abs(Uw - 1j**d * _S(-d * np.pi / 2) @ Ur).max(),
                      abs(qsp_unitary(shifted, x)[0, 0].real - Uw[0, 0].imag))
    return dev


if __name__ == "__main__":
    print(f"2x2 驗證最大偏差 = {verify_conversion_2x2():.1e}")
