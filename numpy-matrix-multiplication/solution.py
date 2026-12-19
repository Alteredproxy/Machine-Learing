import numpy as np


def matmul_from_scratch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute the matrix product of 2D arrays `a` (shape (m, n))
    and `b` (shape (n, p)), implementing the definition directly
    with explicit loops over i, j, and k; do NOT use @, matmul,
    or dot here. Return the resulting (m, p) array.
    This exists to build the definition into your understanding
    before using NumPy's built-in version below.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    m, n = a.shape
    n_b, p = b.shape
    result = np.zeros((m, p))
    if n != n_b:
        raise ValueError( f"Cannot multiply shapes {a.shape} and {b.shape}: "                             f"inner dimensions ({n} and {n_b}) must match." )
    for i in range(m):
        for j in range(p):
            for k in range(n):
                row_i = a[i, k]
                col_j = b[k, j]
                result[i, j] += row_i * col_j 
    return result


def matmul_builtin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute the same result as matmul_from_scratch, using the @
    operator.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    m, n = a.shape
    n_b, p = b.shape
    if n != n_b:
        raise ValueError( f"Cannot multiply shapes {a.shape} and {b.shape}: "                             f"inner dimensions ({n} and {n_b}) must match." )
    return a @ b


def compare_matmul_and_elementwise(a: np.ndarray, b: np.ndarray) -> dict:
    """
    Given two square matrices of the same shape, compute both
    a @ b and a * b.

    Return a dictionary:
      {
        "matmul_result": a @ b,
        "elementwise_result": a * b,
        "results_are_different": <True unless the two results
            happen to be identical, checked with array
            comparison, not assumed>
      }
    """
    a = np.asarray(a)
    b = np.asarray(b)
    
    dic = {}
    dic["matmul_result"] = a @ b
    dic["elementwise_result"] = a * b
    dic["results_are_different"] = not np.array_equal( dic["matmul_result"],                                                        dic["elementwise_result"])
    return dic
