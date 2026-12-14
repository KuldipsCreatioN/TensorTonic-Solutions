import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    arr=np.asarray(matrix,dtype=float)
    if norm_type == "l1":
        norm_val = np.sum(np.abs(arr), axis=axis, keepdims=True)
    elif norm_type == "l2":
        norm_val = np.sqrt(np.sum(arr ** 2, axis=axis, keepdims=True))
    elif norm_type == "max":
        norm_val = np.max(np.abs(arr), axis=axis, keepdims=True)
    else:
        raise ValueError(f"Unsupported norm '{norm_type}'. Choose from 'l1', 'l2', or             'max'.")
    safe_norm = np.where(norm_val == 0, 1.0, norm_val)
    
    return arr / safe_norm