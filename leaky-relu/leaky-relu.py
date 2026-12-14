import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    x=np.asarray(x,dtype=float)
    '''y=np.zeros_like(x)
    for i in range(len(x)):
        if x[i]>=0:
           y[i]=x[i]
        else: 
            y[i]=alpha*x[i]
    return y'''
    return np.where(x>=0,x,alpha*x)