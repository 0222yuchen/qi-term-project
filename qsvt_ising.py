import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Operator, SparsePauliOp

from bessel_degree import degree_from_bessel, truncated_cos, truncated_sin
from qsp_check import find_phases
from phases import qsvt_phases, reflection_unitary


# 模擬參數
N = 2
J = 1.0
h = 0.5
eps = 1e-3
times = np.linspace(0, 1.2, 25)
METHOD = "sym_qsp"


# 建立橫場 Ising Hamiltonian，qubit 0 對應字串最右側

def ising_hamiltonian(n, J, h):
    terms = []
    for i in range(n - 1):
        label = ["I"] * n
        label[n - 1 - i] = "Z"
        label[n - 2 - i] = "Z"
        if J != 0:
            terms.append(("".join(label), -J))
    for i in range(n):
        label = ["I"] * n
        label[n - 1 - i] = "X"
        if h != 0:
            terms.append(("".join(label), -h))
    if not terms:
        raise ValueError("Hamiltonian 不可全部為零")
    return SparsePauliOp.from_list(terms)


# 將 Hamiltonian 寫成帶正負號的 Pauli 算符組合

def lcu_parameters(ham):
    terms = [(label, float(c.real)) for label, c in ham.to_list()]
    alpha = sum(abs(c) for _, c in terms)
    m = max(1, (len(terms) - 1).bit_length())
    amplitudes = np.zeros(2**m)
    for j, (_, c) in enumerate(terms):
        amplitudes[j] = np.sqrt(abs(c) / alpha)
    return terms, alpha, m, StatePreparation(amplitudes)


# SELECT：依輔助 qubit 的狀態選擇對應的 Pauli 算符

def append_select(qc, system, ancillas, terms, control=None, control_state=1):
    controls = list(ancillas)
    if control is not None:
        controls.append(control)
        if control_state == 0:
            qc.x(control)

    for j, (label, coeff) in enumerate(terms):
        zeros = [q for k, q in enumerate(ancillas) if not (j >> k) & 1]
        for q in zeros:
            qc.x(q)

        # 負係數對選中的分支加入負號
        if coeff < 0:
            if len(controls) == 1:
                qc.p(np.pi, controls[0])
            else:
                qc.mcp(np.pi, controls[:-1], controls[-1])

        for q, p in zip(system, reversed(label)):
            if p == "X":
                qc.mcx(controls, q)
            elif p == "Z":
                qc.h(q)
                qc.mcx(controls, q)
                qc.h(q)
            elif p != "I":
                raise ValueError("目前只支援 Ising 模型的 X、Z 與 I")

        for q in zeros:
            qc.x(q)

    if control is not None and control_state == 0:
        qc.x(control)


# U_H = PREP† SELECT PREP；可選擇是否受組合 qubit 控制

def append_block_encoding(qc, system, ancillas, terms, prep,
                          control=None, control_state=1):
    qc.append(prep, ancillas)
    append_select(qc, system, ancillas, terms, control, control_state)
    qc.append(prep.inverse(), ancillas)


def block_encoding(n, terms, m, prep):
    qc = QuantumCircuit(n + m, name="U_H")
    append_block_encoding(qc, list(range(n)), list(range(n, n + m)), terms, prep)
    return qc


# 使用組員的程式計算並轉換相位

def get_phases(poly):
    # 常數多項式可直接求相位，避免零時間時的求解問題
    if poly.degree() == 0:
        value = float(poly.coef[0])
        if METHOD == "sym_qsp":
            raw = np.array([np.arcsin(value)])
        else:
            raw = np.array([np.arccos(value)])
    else:
        raw = find_phases(poly, METHOD)
    return qsvt_phases(raw, METHOD)


# 投影控制相位旋轉，依組合 qubit 選擇 cosine 或 sine 的相位

def append_phase(qc, ancillas, phase_qubit, combine_qubit, phi_cos, phi_sin):
    for q in ancillas:
        qc.x(q)
    qc.mcx(ancillas, phase_qubit)
    qc.rz(2 * phi_cos, phase_qubit)
    qc.crz(2 * (phi_sin - phi_cos), combine_qubit, phase_qubit)
    qc.mcx(ancillas, phase_qubit)
    for q in ancillas:
        qc.x(q)


# 建立完整 QSVT 電路，兩條多項式序列共用 U_H

def qsvt_circuit(n, terms, m, prep, phi_cos, phi_sin):
    system = list(range(n))
    ancillas = list(range(n, n + m))
    phase_qubit = n + m
    combine_qubit = n + m + 1
    qc = QuantumCircuit(n + m + 2, name="QSVT")

    # phase qubit 取出多項式實部，組合 qubit 準備 cosine - i sine
    qc.h(phase_qubit)
    qc.h(combine_qubit)
    qc.sdg(combine_qubit)

    dc = len(phi_cos) - 1
    ds = len(phi_sin) - 1

    # 矩陣乘積最右側先作用，因此相位由後往前加入
    for j in range(max(dc, ds), -1, -1):
        pc = phi_cos[j] if j <= dc else 0.0
        ps = phi_sin[j] if j <= ds else 0.0
        append_phase(qc, ancillas, phase_qubit, combine_qubit, pc, ps)

        if j > 0:
            if j <= dc and j <= ds:
                append_block_encoding(qc, system, ancillas, terms, prep)
            else:
                # 次數較高的分支需要額外一次受控制的 U_H
                append_block_encoding(qc, system, ancillas, terms, prep,
                                      combine_qubit, int(j <= ds))

    qc.h(phase_qubit)
    qc.h(combine_qubit)
    return qc


def main():
    ham = ising_hamiltonian(N, J, h)
    H = ham.to_matrix()
    dim = 2**N
    terms, alpha, m, prep = lcu_parameters(ham)
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0
    Z0 = SparsePauliOp.from_list([("I" * (N - 1) + "Z", 1)]).to_matrix()

    # 驗證 Hamiltonian 的 block encoding
    UH = Operator(block_encoding(N, terms, m, prep)).data
    be_error = np.linalg.norm(UH[:dim, :dim] - H / alpha, ord=2)
    reflection_error = np.linalg.norm(UH @ UH - np.eye(len(UH)), ord=2)
    print(f"alpha = {alpha:g}")
    print(f"Block encoding 誤差 = {be_error:.3e}")
    print(f"反射算符誤差 = {reflection_error:.3e}")
    if max(be_error, reflection_error) > 1e-10:
        raise RuntimeError("Block encoding 驗證失敗")

    exact_z, qsvt_z = [], []
    operator_errors, state_errors, success_probs = [], [], []
    max_poly_error, max_phase_error, max_circuit_error = 0.0, 0.0, 0.0
    eigenvalues, V = np.linalg.eigh(H / alpha)
    grid = np.linspace(-1, 1, 2001)

    for t in times:
        tau = alpha * t
        # 留一半誤差預算給相位合成與電路數值誤差
        d = degree_from_bessel(tau, eps / 2)
        cos_poly = truncated_cos(tau, d)
        sin_poly = truncated_sin(tau, d)
        phi_cos = get_phases(0.5 * cos_poly)
        phi_sin = get_phases(0.5 * sin_poly)
        qc = qsvt_circuit(N, terms, m, prep, phi_cos, phi_sin)

        # 所有輔助 qubits 皆為零時，取出左上區塊
        block = Operator(qc).data[:dim, :dim]
        U_approx = 4 * block
        U_exact = expm(-1j * H * t)

        # 分開檢查多項式截斷、相位合成及電路組裝的誤差
        c_grid = np.array([reflection_unitary(phi_cos, x)[0, 0].real for x in grid])
        s_grid = np.array([reflection_unitary(phi_sin, x)[0, 0].real for x in grid])
        phase_error = np.max(np.abs(2 * (c_grid - 1j * s_grid)
                                    - (cos_poly(grid) - 1j * sin_poly(grid))))
        poly_error = np.linalg.norm(U_exact - (V * (cos_poly(eigenvalues)
                                    - 1j * sin_poly(eigenvalues))) @ V.conj().T, ord=2)
        c_eig = np.array([reflection_unitary(phi_cos, x)[0, 0].real for x in eigenvalues.clip(-1, 1)])
        s_eig = np.array([reflection_unitary(phi_sin, x)[0, 0].real for x in eigenvalues.clip(-1, 1)])
        U_phase = (V * (2 * (c_eig - 1j * s_eig))) @ V.conj().T
        circuit_error = np.linalg.norm(U_approx - U_phase, ord=2)
        max_poly_error = max(max_poly_error, poly_error)
        max_phase_error = max(max_phase_error, phase_error)
        max_circuit_error = max(max_circuit_error, circuit_error)

        psi_exact = U_exact @ psi0
        post_state = block @ psi0
        p_success = np.vdot(post_state, post_state).real
        if p_success <= 0:
            raise RuntimeError("後選擇成功機率為零")
        psi_qsvt = post_state / np.sqrt(p_success)

        exact_z.append(np.vdot(psi_exact, Z0 @ psi_exact).real)
        qsvt_z.append(np.vdot(psi_qsvt, Z0 @ psi_qsvt).real)
        operator_errors.append(np.linalg.norm(U_approx - U_exact, ord=2))
        state_errors.append(np.linalg.norm(4 * post_state - psi_exact))
        success_probs.append(p_success)
        print(f"t={t:.3f}, d={d}, d_cos={len(phi_cos)-1}, d_sin={len(phi_sin)-1}, "
              f"error={operator_errors[-1]:.3e}, p={p_success:.5f}")

    print(f"\n總 qubit 數 = {qc.num_qubits}")
    print(f"最大多項式截斷誤差 = {max_poly_error:.3e}")
    print(f"最大相位合成格點誤差 = {max_phase_error:.3e}")
    print(f"最大電路組裝誤差 = {max_circuit_error:.3e}")
    print(f"最大算符誤差 = {max(operator_errors):.3e}")
    print(f"最大狀態誤差 = {max(state_errors):.3e}")
    print(f"最低後選擇成功機率 = {min(success_probs):.5f}")
    print("精度驗證：" + ("通過" if max(operator_errors) <= eps else "未通過"))

    plt.figure(figsize=(8, 5))
    plt.plot(times, exact_z, "k-", label="Exact (SciPy)")
    plt.plot(times, qsvt_z, "ro", markersize=4, label="QSVT (Qiskit)")
    plt.xlabel("Time")
    plt.ylabel("<Z0>")
    plt.title(f"{N}-Qubit Ising: Time Evolution")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure(figsize=(8, 5))
    plt.semilogy(times, np.maximum(operator_errors, 1e-16), label="Operator error")
    plt.semilogy(times, np.maximum(state_errors, 1e-16), label="State-vector error")
    plt.axhline(eps, color="k", linestyle="--", label="Target error")
    plt.xlabel("Time")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
