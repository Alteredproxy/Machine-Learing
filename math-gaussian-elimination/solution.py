import numpy as np


def gaussian_eliminate(A, b):
    """
    A: a square (n, n) NumPy array that does not require row swaps
    b: a length-n NumPy array

    Returns:
        (U, c): U is A row-reduced to upper-triangular form, c is b
        transformed by the same row operations, such that Ux = c has
        the same solution as Ax = b.
    """
    # TODO: Implement elimination on copies of A and b in lockstep,
    # from Theory.
    U = np.array(A, dtype=float) 
    c = np.array(b, dtype=float) 
    n = U.shape[0]

    for j in range(n):
        for i in range(j + 1, n):
            multiplier = U[i, j] / U[j, j]
            U[i, j:] -= multiplier * U[j, j:] 
            c[i] -= multiplier * c[j]
    return U, c


def back_substitute(U, c):
    """
    U: an upper-triangular (n, n) NumPy array
    c: a length-n NumPy array

    Returns:
        x, the solution to Ux = c, solved from the last row up.
    """
    # TODO: Implement back substitution from Theory's formula.
    U = np.array(U, dtype=float) 
    c = np.array(c, dtype=float)
    n = len(c)
    x = np.zeros(n, dtype=float)

    for i in reversed(range(n)):
        known_sum = np.sum(U[i, i + 1:] * x[i + 1:])
        x[i] = (c[i] - known_sum) / U[i, i]
    return x
