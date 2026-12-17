import numpy as np


def project(a, b):
    """
    a, b: 1D NumPy arrays of the same length; b is never the zero vector

    Returns:
        The projection of a onto b: the component of a pointing along
        b's direction, as a vector (a scaled copy of b).
    """
    # TODO: Implement proj_b(a) = ((a . b) / (b . b)) * b from Theory.
    a = np.asarray(a)
    b = np.asarray(b)
    dot_p = np.sum(a * b)
    sqr_norm = np.sum(b * b)
    proj_on_b = (dot_p / sqr_norm) * b

    return proj_on_b
    


def orthogonal_component(a, b):
    """
    a, b: same as project(a, b)

    Returns:
        The component of a perpendicular to b -- what's left of a after
        removing its projection onto b.
    """
    # TODO: Implement using project(a, b) from Theory.
    a = np.asarray(a)
    b = np.asarray(b)
    projection = project(a, b)
    orthogonal_vector = a - projection

    return orthogonal_vector
