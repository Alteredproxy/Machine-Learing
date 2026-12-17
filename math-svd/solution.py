import numpy as np


def svd(a: np.ndarray):
    """
    Mirrors np.linalg.svd(a, full_matrices=False) / torch.linalg.svd:
    factors ANY matrix `a` (m, n), square or not, as:

        a = U @ diag(singular_values) @ Vt

    where U is (m, r), singular_values is length r (sorted descending),
    Vt is (r, n), and r = min(m, n) (the "economy"/"reduced" size,
    full_matrices=False). Returns (u, singular_values, vt).
    """

    # my solution from scracth
    """
    a = np.asarray(a, dtype=float)
    m, n = a.shape

    ATA = a.T @ a
    eigenvalue_V, V = np.linalg.eigh(ATA)
    
    order_V = np.argsort(eigenvalue_V)[::-1]
    eigenvalue_V = eigenvalue_V[order_V]
    V = V[:, order_V]

    AAT = a @ a.T
    eigenvalue_U, U = np.linalg.eigh(AAT)
    order_U = np.argsort(eigenvalue_U)[::-1]
    U = U[:, order_U]

    k = min(m,n)
    singular_values = np.sqrt(np.maximum(eigenvalue_V[:k], 0))

    #sigma = np.zeros((m,n))
    #sigma[:k, :k] = np.diag(singular_values) 

    U = U[:, :k]
    V = V[:, :k]

    # Step 9: Transpose V
    Vt = V.T

    return U, singular_values, Vt"""

    u, singular_values, vt = np.linalg.svd(a, full_matrices=False)
    return u, singular_values, vt


def reconstruct_from_svd(u: np.ndarray, singular_values: np.ndarray, vt: np.ndarray) -> np.ndarray:
    """
    Rebuilds the original matrix from its SVD factors:

        a = u @ diag(singular_values) @ vt
    """
    u = np.asarray(u, dtype=float)
    vt = np.asarray(vt, dtype=float)
    
    return u @ np.diag(singular_values) @ vt


def low_rank_approximation(a: np.ndarray, k: int) -> np.ndarray:
    """
    Keeps only the k largest singular values (and their corresponding
    columns/rows of u and vt), then reconstructs. Because
    np.linalg.svd already returns singular values sorted descending,
    "the k largest" is just "the first k".

    This is the best possible rank-k approximation of `a` (in the
    sense of minimizing squared reconstruction error, the Eckart-Young
    theorem), the same idea PCA (06-unsupervised) uses to compress data
    onto its most informative directions.
    """
    a = np.asarray(a, dtype=float)
    U, singular_values, Vt = np.linalg.svd(a, full_matrices=False)
    
    return U[:, :k] @ np.diag(singular_values[:k]) @ Vt[:k, :]
