import numpy as np


def trace(A):
    """
    A: a square (n, n) NumPy array

    Returns:
        The sum of A's diagonal entries.
    """
    # TODO: Implement tr(A) = Sum_i A[i, i] from Theory.
    A = np.asarray(A)
    m, n = A.shape
    
    if A.ndim != 2 or A.shape != A.shape: 
        raise ValueError(f"Matrix must be 2D and square, got shape {A.shape}")
        
    trc = 0.0   
    for i in range(m):
        trc += np.sum(A[i, i])

    return float(trc)


def trace_of_product(A, B):
    """
    A: shape (m, n)
    B: shape (n, m), so A @ B is a valid square (m, m) matrix

    Returns:
        trace(A @ B), computed WITHOUT forming the full product A @ B --
        use the cyclic-property shortcut from Theory instead.
    """
    # TODO: Implement using the sum(A * B.T) identity from Theory.
    A = np.asarray(A)
    B = np.asarray(B)
    
    if A.ndim != 2 or B.ndim != 2: 
        raise ValueError("Both A and B must be 2-dimensional matrices.")

    m, n_a = A.shape
    n_b, m_b = B.shape
    
    if n_a != n_b or m != m_b: 
        raise ValueError( f"Shapes {A.shape} and {B.shape} cannot produce a                                square product matrix." )
        
    my_trace = np.sum(A * B.T)
    return float(my_trace)
