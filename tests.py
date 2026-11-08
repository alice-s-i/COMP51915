from integration import integral, quadrature
import scipy
import pytest 
import numpy as np

def test_fx_const(): # test case 1 when f(x) is const
    assert quadrature(lambda x: 5, 1, 2) == 5
    assert quadrature(lambda x: 100, -3, 5) == 100
    with pytest.raises(ValueError):
        assert quadrature(lambda x: 350, 1, 1) == ValueError

@pytest.mark.parametrize("func, a, b, expected", [ # pre-made test cases to pass as a parameter
    (lambda x: x**2, -10, 10, (100 / 3)),
    (lambda x: 8 + 2 * x - x ** 2, -2, 4, 6)
])

def test_polynomial(func, a, b, expected): # test case 2 when f(x) is a polynomial
    assert quadrature(lambda x: 24 * x**2 + 4 * x + 3, 0, 10) == 823
    actual = quadrature(func, a, b)
    assert f"{actual:.2g}" == f"{expected:.2g}" # checking up to 2 significant figures

def test_exp(): # test case 3 for exp()
    result = quadrature(lambda x: np.exp(-x ** 2), 0, 1)
    assert f"{result:.2g}" == f"{0.7468:.2g}"

def test_infinity(): # test case 4 for ranges with infinity
    result = quadrature(lambda x: (1 / x ** 2), 1, np.inf)
    assert result == 0 

def test_scipy_methods(): # test case 4, comparing to scipy.integrate.fixed_quad
    my_result = quadrature(lambda x: 8 + 2 * x - x ** 2, -2, 4)
    scipy_result = (1 / (4 - (-2))) * scipy.integrate.fixed_quad(lambda x: 8 + 2 * x - x ** 2, -2, 4)[0]
    assert my_result == pytest.approx(scipy_result)
# the test failed without approx() because of a floating point issue (5.9999... vs 6.0)

def test_nondefault_tolerances(): # test case 6 for non-default tolerances
    f = lambda x : np.sin(100 * x)
    a, b = 0, np.pi
    precise_result = quadrature(f, a, b)
    loose_result = quadrature(f, a, b, epsabs=1e-1, epsrel=1e-1)

    assert precise_result == loose_result