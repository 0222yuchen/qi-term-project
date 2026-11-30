"""Exact time-evolution benchmark for Part C of the Ising model project."""

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from scipy.linalg import eigh, expm


def ising_hamiltonian(n, coupling=1.0, field=1.0):
    """Build the open-chain Hamiltonian in Qiskit's computational basis."""
    terms = [
        ("ZZ", [site, site + 1], -coupling)
        for site in range(n - 1)
    ]
    terms.extend(("X", [site], -field) for site in range(n))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n).to_matrix()


def reference_evolution(hamiltonian, time):
    """Compute U_ref(t) = exp(-i H t), with hbar = 1."""
    return expm(-1j * hamiltonian * time)


def operator_error(approximation, reference):
    """Return the spectral norm of the difference between two operators."""
    return float(np.linalg.norm(approximation - reference, ord=2))


def main():
    tolerance = 1e-11
    max_error = 0.0
    print("W1: open-boundary transverse-field Ising model (J = h = 1)")
    print("n   t   U dimension   ||U_eigh - U_expm||_2")

    for n in (2, 4, 6):
        hamiltonian = ising_hamiltonian(n)
        energies, eigenvectors = eigh(hamiltonian)

        for time in (1, 2, 4):
            reference = reference_evolution(hamiltonian, time)
            phases = np.diag(np.exp(-1j * energies * time))
            diagonalized = eigenvectors @ phases @ eigenvectors.conj().T
            error = operator_error(diagonalized, reference)
            dimension = reference.shape[0]
            print(f"{n:<3} {time:<3} {dimension:>2} x {dimension:<2}      {error:.3e}")
            if not error < tolerance:
                raise RuntimeError(
                    f"Reference check failed at n={n}, t={time}: {error:.3e}"
                )
            max_error = max(max_error, error)

    print(f"PASS: all 9 cases, maximum error {max_error:.3e} < {tolerance:.0e}")


if __name__ == "__main__":
    main()
