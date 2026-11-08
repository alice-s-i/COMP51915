from scipy import integrate
import numpy as np


def integral(f_x, a, b, **kwargs):
    return integrate.quad(f_x, a, b, **kwargs)[0]

def quadrature(f_x, a, b, **kwargs):
    if a == b:
        raise ValueError
    return (1 / (b - a)) * integral(f_x, a, b, **kwargs)