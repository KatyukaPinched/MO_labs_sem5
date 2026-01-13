import numpy as np

def f(x): return x**2 -  10*np.cos(0.3*np.pi*x) - 20
def df(x): return 2*x + 3*np.pi*np.sin(0.3*np.pi*x)

def ssearch(interval,tol):
# SSEARCH searches for minimum using secant method
# 	answer_ = ssearch(interval,tol)
#   INPUT ARGUMENTS
# 	interval = [a, b] - search interval
# 	tol - set for bot range and function value
#   OUTPUT ARGUMENTS
#   answer_ = [xmin, fmin, neval, coords]
# 	xmin is a function minimizer
# 	fmin = f(xmin)
# 	neval - number of function evaluations
#   coords - array of x values found during optimization

    a, b = interval
    coords = []
    neval = 0

    df_a = df(a)
    df_b = df(b)
    neval += 2

    x = b - df_b * (b - a) / (df_b - df_a)
    df_x = df(x)
    neval += 1
    coords.append([x, a, b])

    while (np.abs(df_x) > tol) and (np.abs(b - a) > tol):

        if df_x > 0: # левая часть
            b = x
            df_b = df_x
        else: # правая часть
            a = x
            df_a = df_x

        x = b - df_b * (b - a) / (df_b - df_a)
        df_x = df(x)
        neval += 1
        coords.append([x, a, b])

    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_