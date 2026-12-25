"""QSVT resource estimates for the same open-boundary TFIM cases as Trotter."""

from __future__ import annotations

import argparse
from functools import lru_cache
from scipy.linalg import expm
import contextlib
import csv
import io
import sys
from typing import Any

import numpy as np
from numpy.polynomial.chebyshev import Chebyshev
from pyqsp.angle_sequence import QuantumSignalProcessingPhases
import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Operator, SparsePauliOp
from scipy.special import jv


J_COUPLING = 1.0
H_FIELD = 1.0
TROTTER_N_VALUES = (2, 4, 6, 8)
FIELD_VALUES = (0.5, 1.0, 2.0)
FIELD_N, FIELD_TIME = 4, 2.0
N_VALUES = (2, 4, 6)
TIME_VALUES = (1.0, 2.0, 4.0)
EPSILON_VALUES = (0.1, 0.01, 0.001)
BASIS_GATES = ["cx", "rz", "sx", "x"]
OPTIMIZATION_LEVEL = 0
PHASE_METHOD = "sym_qsp"


def build_ising_hamiltonian(
    n: int, coupling: float = J_COUPLING, field: float = H_FIELD
) -> SparsePauliOp:
    """Build H=-J sum(ZZ)-h sum(X), with qubit 0 at the right of each label."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if (
        not np.isreal(coupling)
        or not np.isreal(field)
        or not np.isfinite(coupling)
        or not np.isfinite(field)
    ):
        raise ValueError("coupling and field must be finite real numbers")
    n = int(n)
    terms: list[tuple[str, float]] = []
    for site in range(n - 1):
        label = ["I"] * n
        label[n - 1 - site] = "Z"
        label[n - 2 - site] = "Z"
        terms.append(("".join(label), -coupling))
    for site in range(n):
        label = ["I"] * n
        label[n - 1 - site] = "X"
        terms.append(("".join(label), -field))
    return SparsePauliOp.from_list(terms)


def degree_from_bessel(tau: float, epsilon: float) -> int:
    """Smallest d whose Jacobi-Anger tail bounds both polynomial errors."""
    if not np.isfinite(tau):
        raise ValueError("tau must be finite")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and greater than zero")
    d_max = int(abs(tau)) + 50
    while True:
        cutoff = d_max + 1
        while cutoff <= abs(tau) or abs(jv(cutoff, tau)) > 1e-17:
            cutoff += 1
        terms = 2 * np.abs(jv(np.arange(cutoff + 1), tau))
        tails = np.cumsum(terms[1:][::-1])[::-1]
        valid = np.flatnonzero(tails[: d_max + 1] <= epsilon)
        if valid.size:
            return int(valid[0])
        d_max *= 2


def truncated_cos(tau: float, degree: int) -> Chebyshev:
    if (
        isinstance(degree, bool)
        or not isinstance(degree, (int, np.integer))
        or degree < 0
    ):
        raise ValueError("degree must be a non-negative integer")
    even_degree = degree - degree % 2
    coefficients = np.zeros(even_degree + 1)
    for order in range(0, degree + 1, 2):
        coefficients[order] = 2 * (-1) ** (order // 2) * jv(order, tau)
    coefficients[0] = jv(0, tau)
    return Chebyshev(coefficients)


def truncated_sin(tau: float, degree: int) -> Chebyshev:
    if (
        isinstance(degree, bool)
        or not isinstance(degree, (int, np.integer))
        or degree < 0
    ):
        raise ValueError("degree must be a non-negative integer")
    odd_degree = degree if degree % 2 else degree - 1
    coefficients = np.zeros(max(odd_degree, 0) + 1)
    for order in range(1, degree + 1, 2):
        coefficients[order] = 2 * (-1) ** ((order - 1) // 2) * jv(order, tau)
    return Chebyshev(coefficients)


def qsp_phases(half_polynomial: Chebyshev) -> np.ndarray:
    if half_polynomial.degree() == 0:
        raw = np.array([np.arcsin(float(half_polynomial.coef[0]))])
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            raw, _reduced, _parity = QuantumSignalProcessingPhases(
                half_polynomial,
                signal_operator="Wx",
                method=PHASE_METHOD,
                chebyshev_basis=True,
            )
        raw = np.asarray(raw, dtype=float)

    # Convert pyqsp's Wx phases to the reflection convention used by the circuit.
    raw[0] -= np.pi / 4
    raw[-1] -= np.pi / 4
    phases = raw - np.pi / 2
    degree = len(phases) - 1
    phases[0] += np.pi / 4 + degree * np.pi / 2
    phases[-1] += np.pi / 4
    return phases


def reflection_response(phases: np.ndarray, value: float) -> float:
    root = np.sqrt(max(0.0, 1.0 - value * value))
    reflection = np.array([[value, root], [root, -value]], dtype=complex)
    sequence = np.diag([np.exp(1j * phases[0]), np.exp(-1j * phases[0])])
    for phase in phases[1:]:
        diagonal = np.diag([np.exp(1j * phase), np.exp(-1j * phase)])
        sequence = sequence @ reflection @ diagonal
    return float(sequence[0, 0].real)


def lcu_parameters(
    hamiltonian: SparsePauliOp,
) -> tuple[list[tuple[str, float]], float, int, StatePreparation]:
    terms = []
    for label, coefficient in hamiltonian.to_list():
        if (
            not np.isfinite(coefficient.real)
            or not np.isfinite(coefficient.imag)
            or not np.isclose(coefficient.imag, 0.0, atol=1e-12, rtol=0.0)
        ):
            raise ValueError("LCU requires finite real Pauli coefficients")
        if set(label) - {"I", "X", "Z"}:
            raise ValueError("LCU SELECT supports only I, X, and Z Pauli terms")
        real_coefficient = float(coefficient.real)
        if real_coefficient != 0.0:
            terms.append((label, real_coefficient))
    alpha = sum(abs(coefficient) for _, coefficient in terms)
    if not terms or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("LCU requires a nonzero Hamiltonian with finite coefficients")
    ancilla_count = max(1, (len(terms) - 1).bit_length())
    amplitudes = np.zeros(2**ancilla_count)
    for index, (_, coefficient) in enumerate(terms):
        amplitudes[index] = np.sqrt(abs(coefficient) / alpha)
    return terms, alpha, ancilla_count, StatePreparation(amplitudes)


def append_select(
    circuit: QuantumCircuit,
    system: list[int],
    ancillas: list[int],
    terms: list[tuple[str, float]],
    control: int | None = None,
    control_state: int = 1,
) -> None:
    controls = list(ancillas)
    if control is not None:
        controls.append(control)
        if control_state == 0:
            circuit.x(control)

    for index, (label, coefficient) in enumerate(terms):
        zeros = [q for bit, q in enumerate(ancillas) if not (index >> bit) & 1]
        for qubit in zeros:
            circuit.x(qubit)

        if coefficient < 0:
            if len(controls) == 1:
                circuit.p(np.pi, controls[0])
            else:
                circuit.mcp(np.pi, controls[:-1], controls[-1])

        for qubit, pauli in zip(system, reversed(label)):
            if pauli == "X":
                circuit.mcx(controls, qubit)
            elif pauli == "Z":
                circuit.h(qubit)
                circuit.mcx(controls, qubit)
                circuit.h(qubit)
            elif pauli != "I":
                raise ValueError(f"Unsupported Pauli operator: {pauli}")

        for qubit in zeros:
            circuit.x(qubit)

    if control is not None and control_state == 0:
        circuit.x(control)


def append_block_encoding(
    circuit: QuantumCircuit,
    system: list[int],
    ancillas: list[int],
    terms: list[tuple[str, float]],
    preparation: StatePreparation,
    control: int | None = None,
    control_state: int = 1,
) -> None:
    circuit.append(preparation, ancillas)
    append_select(circuit, system, ancillas, terms, control, control_state)
    circuit.append(preparation.inverse(), ancillas)


def append_phase(
    circuit: QuantumCircuit,
    ancillas: list[int],
    phase_qubit: int,
    combine_qubit: int,
    phase_cos: float,
    phase_sin: float,
) -> None:
    for qubit in ancillas:
        circuit.x(qubit)
    circuit.mcx(ancillas, phase_qubit)
    circuit.rz(2 * phase_cos, phase_qubit)
    circuit.crz(2 * (phase_sin - phase_cos), combine_qubit, phase_qubit)
    circuit.mcx(ancillas, phase_qubit)
    for qubit in ancillas:
        circuit.x(qubit)


def build_qsvt_circuit(
    n: int,
    terms: list[tuple[str, float]],
    ancilla_count: int,
    preparation: StatePreparation,
    phases_cos: np.ndarray,
    phases_sin: np.ndarray,
) -> QuantumCircuit:
    system = list(range(n))
    ancillas = list(range(n, n + ancilla_count))
    phase_qubit = n + ancilla_count
    combine_qubit = phase_qubit + 1
    circuit = QuantumCircuit(n + ancilla_count + 2, name="QSVT")
    circuit.h(phase_qubit)
    circuit.h(combine_qubit)
    circuit.sdg(combine_qubit)

    degree_cos = len(phases_cos) - 1
    degree_sin = len(phases_sin) - 1
    for order in range(max(degree_cos, degree_sin), -1, -1):
        phase_cos = phases_cos[order] if order <= degree_cos else 0.0
        phase_sin = phases_sin[order] if order <= degree_sin else 0.0
        append_phase(circuit, ancillas, phase_qubit, combine_qubit, phase_cos, phase_sin)

        if order > 0:
            if order <= degree_cos and order <= degree_sin:
                append_block_encoding(circuit, system, ancillas, terms, preparation)
            else:
                append_block_encoding(
                    circuit,
                    system,
                    ancillas,
                    terms,
                    preparation,
                    combine_qubit,
                    int(order <= degree_sin),
                )

    circuit.h(phase_qubit)
    circuit.h(combine_qubit)
    return circuit


@lru_cache(maxsize=24)
def reference(n, time, field=H_FIELD):
    """Open chain, hbar=J=1. The first column evolves |0...0>."""
    ham = build_ising_hamiltonian(n, J_COUPLING, field)
    return expm(-1j * time * ham.to_matrix())


def magnetization(state):
    """Mean Z per spin, normalized after postselection."""
    n = len(state).bit_length() - 1
    weights = np.array([1 - 2 * i.bit_count() / n for i in range(len(state))])
    probability = np.abs(state) ** 2
    if probability.sum() <= 0:
        raise ValueError("Zero postselection probability")
    return float(weights @ probability / probability.sum())


def errors(approx, exact):
    mz = magnetization(approx[:, 0])
    target = magnetization(exact[:, 0])
    return {"Error": float(np.linalg.norm(approx - exact, ord=2)),
            "Mz": mz, "Exact Mz": target, "Mz error": abs(mz - target)}


def cases(sizes):
    for n in sizes:
        for t in TIME_VALUES:
            yield n, t, H_FIELD
    # The central scan point (4, 2, 1) is already in the main grid.
    for field in FIELD_VALUES:
        if field != H_FIELD:
            yield FIELD_N, FIELD_TIME, field


@lru_cache(maxsize=8)
def spectral_data(n, field):
    ham = build_ising_hamiltonian(n, J_COUPLING, field)
    e, v = np.linalg.eigh(ham.to_matrix())
    return e, v, *lcu_parameters(ham)


def evaluate_degree(n, time, degree, field=H_FIELD):
    """Evaluate the actual synthesized QSP response in H's eigenbasis."""
    energies, vectors, terms, alpha, ancillas, prep = spectral_data(n, field)
    tau = alpha * time
    x = np.clip(energies / alpha, -1, 1)
    cos_poly, sin_poly = truncated_cos(tau, degree), truncated_sin(tau, degree)
    pc, ps = qsp_phases(0.5 * cos_poly), qsp_phases(0.5 * sin_poly)
    response = 2 * np.array([reflection_response(pc, z) - 1j * reflection_response(ps, z)
                             for z in x])
    approx = (vectors * response) @ vectors.conj().T
    exact = reference(n, time, field)
    prob = np.abs(response) ** 2 / 16
    row = {"n": n, "J": J_COUPLING, "h": field, "t": time, "Method": "QSVT",
           "Minimum r": "", "Degree d": degree, "Alpha": alpha, "Tau": tau,
           **errors(approx, exact),
           "Phase error": float(np.max(np.abs(response - (cos_poly(x) - 1j*sin_poly(x))))),
           "Postselection p": float(np.linalg.norm(approx[:, 0]) ** 2 / 16),
           "Postselection p min": float(prob.min()), "Postselection p max": float(prob.max())}
    return row, (n, terms, ancillas, prep, pc, ps)


def compile_resources(circuit):
    return transpile(circuit, basis_gates=BASIS_GATES, optimization_level=OPTIMIZATION_LEVEL,
                     seed_transpiler=0)


def resources(compiled, n):
    return {"Qubits": compiled.num_qubits, "Ancillas": compiled.num_qubits - n,
            "CNOT": int(compiled.count_ops().get("cx", 0)), "Depth": compiled.depth(),
            "Size": compiled.size(), "Qiskit version": qiskit.__version__,
            "Basis gates": ",".join(BASIS_GATES), "Optimization level": OPTIMIZATION_LEVEL}


def compiled_row(row, args, verify=False):
    compiled = compile_resources(build_qsvt_circuit(*args))
    n = row["n"]
    result = {**row, **resources(compiled, n), "Phase method": PHASE_METHOD,
              "Circuit verification error": ""}
    if verify:
        if n > 2:
            raise ValueError("Dense verification is limited to n <= 2")
        block = Operator(compiled).data[:2**n, :2**n]
        check = errors(4 * block, reference(n, row["t"], row["h"]))
        if not all(np.isclose(check[k], row[k], atol=1e-9, rtol=0)
                   for k in ("Error", "Mz error")) or not np.isclose(
                       np.linalg.norm(block[:, 0])**2, row["Postselection p"], atol=1e-9, rtol=0):
            raise RuntimeError("Compiled block disagrees with synthesized response")
        result["Circuit verification error"] = check["Error"]
    return result


def first_hits(n, time, field=H_FIELD, epsilons=EPSILON_VALUES, verify=False,
               criteria=("operator", "Mz", "both")):
    """Search actual errors in ascending degree. A tail bound is only a guard."""
    pending = {(key, eps) for key in criteria for eps in epsilons}
    if not pending or any(eps <= 0 or not np.isfinite(eps) for _,eps in pending):
        raise ValueError("Positive finite tolerances required")
    if not np.isfinite(time) or time <= 0:
        raise ValueError("Positive finite time required")
    cap = degree_from_bessel(spectral_data(n, field)[3]*time, min(epsilons)/4) + 8
    for d in range(cap + 1):
        row, args = evaluate_degree(n, time, d, field)
        matched = passing(row, pending)
        if matched:
            full = compiled_row(row, args, verify)
            for key, eps in sorted(matched):
                yield {**full, "Criterion": key, "Epsilon": eps}
            pending -= matched
        if not pending:
            return
    raise RuntimeError(f"No QSVT hit by d={cap}: {pending}")


def passing(row, pending):
    metrics = {"operator": row["Error"], "Mz": row["Mz error"],
               "both": max(row["Error"], row["Mz error"])}
    return {(key, eps) for key, eps in pending if metrics[key] <= eps}


def run_case(n, time, epsilon, verify_circuit=False, field=H_FIELD):
    return next(first_hits(n, time, field, (epsilon,), verify_circuit, ("operator",)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare QSVT resource counts at the Trotter experiment parameters."
    )
    parser.add_argument("--n", type=int, nargs="+", default=None)
    parser.add_argument("--time", type=float, nargs="+", default=TIME_VALUES)
    parser.add_argument("--epsilon", type=float, nargs="+", default=EPSILON_VALUES)
    parser.add_argument(
        "--verify-circuit",
        action="store_true",
        help="Build the dense operator to verify the compiled QSVT block; only for n<=2.",
    )
    args = parser.parse_args()
    if args.verify_circuit and any(n > 2 for n in (args.n or N_VALUES)):
        parser.error("--verify-circuit is limited to n<=2 to avoid dense operator growth.")

    grid = ((n, t, H_FIELD) for n in (args.n or N_VALUES) for t in args.time)
    if args.n is None and args.time == TIME_VALUES:
        grid = cases(N_VALUES)
    rows = [row for n, t, field in grid
            for row in first_hits(n, t, field, args.epsilon, args.verify_circuit)]
    fields = list(rows[0]) if rows else []
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
