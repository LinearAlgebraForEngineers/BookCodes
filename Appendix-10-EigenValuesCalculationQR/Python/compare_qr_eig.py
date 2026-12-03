"""
compare_qr_eig.py

Python translation of compare_qr_eig.m.

Compares NumPy's built-in eigenvalue solver against a pedagogical
implementation of the shifted QR algorithm.

The custom implementation:
    1) Reduces A to upper Hessenberg form using Householder reflectors.
    2) Selects a single shift from the trailing 2-by-2 block.
    3) Explicitly computes the QR factorization of H - mu*I using
       Givens rotations.
    4) Forms the next iterate as H_new = R*Q + mu*I.
    5) Deflates converged eigenvalues and repeats.

The shift is selected as the eigenvalue of the trailing 2-by-2 block
closest to its bottom-right entry. This is a single-shift strategy; it is
not generally called the Wilkinson shift for nonsymmetric matrices.

This is an explicit shifted QR implementation, not an implicit Francis
QR implementation with bulge chasing.

For a set of random square matrices of increasing size (n >= 4), compares:
    - Frobenius norm of the (nearest-neighbour matched) eigenvalue
      difference between both methods.
    - Execution time of both methods.

Results are summarized in a table and two plots (accuracy and timing).
"""

import time

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
#                      LOCAL FUNCTIONS
# ============================================================

def match_eigenvalues(a, b):
    """
    Greedy nearest-neighbour pairing between two complex eigenvalue
    arrays of the same length.

    Two eigenvalue solvers return their eigenvalues in different (and
    essentially arbitrary) orders. A plain sort by real/imaginary part is
    NOT reliable for comparison: complex-conjugate pairs, or eigenvalues
    whose real parts agree only up to rounding error, can end up ordered
    differently by the two solvers, which would create a spuriously
    large error after sorting even though the eigenvalues themselves
    agree to machine precision. Nearest-neighbour matching avoids this
    problem.

    Returns
    -------
    a_matched, b_matched : ndarray
        Both of length n, with b_matched[i] the closest (remaining)
        value in b to a_matched[i] = a[i].
    """
    n = len(a)
    a_matched = np.array(a, dtype=complex)
    b_matched = np.zeros(n, dtype=complex)
    remaining = list(b)

    for i in range(n):
        idx = int(np.argmin([abs(r - a_matched[i]) for r in remaining]))
        b_matched[i] = remaining.pop(idx)

    return a_matched, b_matched


def hessenberg_householder(A):
    """
    Reduce A to upper Hessenberg form using Householder reflectors
    (unitary similarity transformations), so that

        A = Q @ H @ Q.conj().T

    with H upper Hessenberg and Q unitary.

    Returns
    -------
    H, Q : ndarray (complex)
    """
    n = A.shape[0]
    H = A.astype(complex).copy()
    Q = np.eye(n, dtype=complex)

    for k in range(n - 2):
        x = H[k + 1:n, k].copy()

        if np.linalg.norm(x) == 0:
            continue

        # Choose the reflector sign to avoid cancellation
        if x[0] == 0:
            phase = 1.0
        else:
            phase = np.exp(1j * np.angle(x[0]))
        alpha = -phase * np.linalg.norm(x)

        e1 = np.zeros(len(x), dtype=complex)
        e1[0] = 1.0

        v = x - alpha * e1
        nv = np.linalg.norm(v)
        if nv == 0:
            continue
        v = v / nv

        # Apply similarity transform  H <- P*H*P,  P = I - 2 v v^*
        H[k + 1:n, :] = H[k + 1:n, :] - 2 * np.outer(v, v.conj() @ H[k + 1:n, :])
        H[:, k + 1:n] = H[:, k + 1:n] - 2 * np.outer(H[:, k + 1:n] @ v, v.conj())

        # Accumulate Q so that A = Q*H*Q'
        Q[:, k + 1:n] = Q[:, k + 1:n] - 2 * np.outer(Q[:, k + 1:n] @ v, v.conj())

    return H, Q


def custom_qr_eigenvalues(A):
    """
    Eigenvalues of A via Hessenberg reduction (Householder reflectors)
    followed by explicit shifted QR iteration. Each step computes the QR
    factorization of H - mu*I using Givens rotations and forms
    H_new = R*Q + mu*I.

    Everything is carried out in complex arithmetic, without needing the real double-shift trick.

    Returns
    -------
    lam    : ndarray (complex), length n -- computed eigenvalues
    H0     : the Hessenberg matrix BEFORE the QR iterations, satisfying
             A = Q @ H0 @ Q.conj().T exactly (up to roundoff). Use this
             -- not Hfinal -- for any A = Q*H*Q' sanity check.
    Q      : unitary matrix from the initial Hessenberg reduction
    Hfinal : the matrix AFTER all shifted QR iterations (nearly upper
             triangular, diagonal entries = lam). Q does NOT map A to
             Hfinal, since the QR-iteration rotations are not accumulated
             into Q -- Hfinal is returned only for inspection/diagnostics.
    """
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Input A must be a square matrix.")
    n = A.shape[0]
    Ac = A.astype(complex)

    H0, Q = hessenberg_householder(Ac)   # A = Q * H0 * Q'
    H = H0.copy()

    lam = np.zeros(n, dtype=complex)
    m = n                       # size of the still-active trailing block
    tol = 1e-13
    max_iter = 1000 * n          # safety cap
    it = 0

    while m > 1 and it < max_iter:
        it += 1

        # ---- Deflation test ----
        subdiag = abs(H[m - 1, m - 2])
        scale = abs(H[m - 2, m - 2]) + abs(H[m - 1, m - 1])
        if subdiag == 0 or (scale > 0 and subdiag <= tol * scale):
            lam[m - 1] = H[m - 1, m - 1]
            m -= 1
            continue

        # ---- Single shift selected from trailing 2x2 block ----
        T = H[m - 2:m, m - 2:m]
        shifts = np.linalg.eigvals(T)
        d = H[m - 1, m - 1]
        mu = shifts[np.argmin(np.abs(shifts - d))]

        # ---- One explicit shifted QR step via Givens rotations ----
        Hm = H[:m, :m] - mu * np.eye(m)
        Qacc = np.eye(m, dtype=complex)

        for k in range(m - 1):
            x = Hm[k, k]
            y = Hm[k + 1, k]
            r = np.hypot(abs(x), abs(y))
            if r == 0:
                c_, s_ = 1.0, 0.0
            else:
                c_ = np.conj(x) / r
                s_ = np.conj(y) / r
            G = np.array([[c_, s_], [-np.conj(s_), np.conj(c_)]])  # G@[x;y] = [r;0]

            Hm[k:k + 2, :] = G @ Hm[k:k + 2, :]
            Qacc[:, k:k + 2] = Qacc[:, k:k + 2] @ G.conj().T

        H[:m, :m] = Hm @ Qacc + mu * np.eye(m)

    if m > 1:
        raise RuntimeError("QR iteration did not converge within max_iter.")
    if m == 1:
        lam[0] = H[0, 0]

    Hfinal = H   # H0 (returned above) is untouched by the iteration
    return lam, H0, Q, Hfinal


# ============================================================
#                       MAIN SCRIPT
# ============================================================

def main():
    rng = np.random.default_rng(1)   # reproducible random matrices

    # ------------------------- Configuration -------------------------
    sizes = [4, 6, 8, 10, 15, 20, 30, 40, 60, 80]   # matrix sizes (n >= 4)
    num_trials = 5                                   # random matrices per size

    n_sizes = len(sizes)
    avg_err = np.zeros(n_sizes)          # avg Frobenius-norm error of eigenvalues
    avg_time_builtin = np.zeros(n_sizes)
    avg_time_custom = np.zeros(n_sizes)
    avg_hess_err = np.zeros(n_sizes)     # sanity check: ||A - Q*H0*Q'||_F

    print(f"{'n':<6}{'trials':<10}{'eig err (F)':<16}{'t_builtin (s)':<16}{'t_custom (s)':<16}")
    print('-' * 66)

    for i, n in enumerate(sizes):
        err_trials = np.zeros(num_trials)
        t_builtin_trials = np.zeros(num_trials)
        t_custom_trials = np.zeros(num_trials)
        hess_err_trials = np.zeros(num_trials)

        for t in range(num_trials):
            A = rng.standard_normal((n, n))

            # ----- NumPy built-in (reference) -----
            t0 = time.perf_counter()
            lambda_builtin = np.linalg.eigvals(A)
            t_builtin_trials[t] = time.perf_counter() - t0

            # ----- Custom Hessenberg + shifted QR (Householder/Givens) -----
            t0 = time.perf_counter()
            lambda_custom, H0, Q, _ = custom_qr_eigenvalues(A)
            t_custom_trials[t] = time.perf_counter() - t0

            # Sanity check of the Hessenberg reduction itself: A = Q*H0*Q'
            # (must use H0, the pre-iteration Hessenberg matrix -- NOT the
            # post-iteration Hfinal, since Q only accounts for the
            # Hessenberg-reduction transform, not the later QR-iteration
            # rotations)
            hess_err_trials[t] = np.linalg.norm(A - Q @ H0 @ Q.conj().T)

            # Align both eigenvalue sets via nearest-neighbour matching.
            lb, lc = match_eigenvalues(lambda_builtin, lambda_custom)
            err_trials[t] = np.linalg.norm(lb - lc)   # Frobenius/2-norm

        avg_err[i] = err_trials.mean()
        avg_time_builtin[i] = t_builtin_trials.mean()
        avg_time_custom[i] = t_custom_trials.mean()
        avg_hess_err[i] = hess_err_trials.mean()

        print(f"{n:<6}{num_trials:<10}{avg_err[i]:<16.3e}"
              f"{avg_time_builtin[i]:<16.3e}{avg_time_custom[i]:<16.3e}")

    print(f"\nAverage ||A - Q*H0*Q'||_F over all trials/sizes: "
          f"{avg_hess_err.mean():.3e} (Hessenberg reduction sanity check)")

    # ------------------------------ Plots ------------------------------
    plt.figure()
    plt.semilogy(sizes, avg_err, '-o', linewidth=1.5, markersize=6)
    plt.grid(True)
    plt.xlabel('Matrix size n')
    plt.ylabel('Frobenius norm of eigenvalue difference')
    plt.title('Accuracy: custom Hessenberg+QR solver vs NumPy eig')
    plt.tight_layout()
    plt.savefig('eigenvalue_error.png', dpi=150)

    plt.figure()
    plt.semilogy(sizes, avg_time_builtin, '-o', linewidth=1.5, markersize=6,
                 label='NumPy eig (built-in)')
    plt.semilogy(sizes, avg_time_custom, '-s', linewidth=1.5, markersize=6,
                 label='Custom Hessenberg + shifted QR')
    plt.grid(True)
    plt.xlabel('Matrix size n')
    plt.ylabel('Average execution time (s)')
    plt.legend(loc='upper left')
    plt.title('Execution time comparison')
    plt.tight_layout()
    plt.savefig('execution_time.png', dpi=150)

    plt.show()


if __name__ == '__main__':
    main()