import numpy as np
def f(x): return (x - 3) ** 2 - 3 * x + x ** 2 - 40

def fsearch(interval, tol):
    a, b = interval
    coord = []
    neval = 2
    fib = [1, 1]
    n = 2

    # необходимое количество итераций n
    while (b - a) / tol > fib[-1]:
        fib.append(fib[-1] + fib[-2])
        n += 1

    L = b - a
    lam = a + (fib[n-3] / fib[n-1]) * L # вычисление точки слева от центра
    mu = a + (fib[n-2] / fib[n-1]) * L # вычисление точки справа от центра
    f_lam = f(lam)
    f_mu = f(mu)

    coord.append([lam, mu, a, b])
    k = 1

    while k < n - 2: # алгоритм сойдется за (n - 2) итерации
        if f_lam > f_mu: # если минимум находится в правой части интервала [lam, b]
            a = lam
            f_lam = f_mu
            L = b - a
            lam = mu
            mu = a + (fib[n-k-2] / fib[n-k]) * L
            f_mu = f(mu)
        else: # если минимум находится в левой части интервала [a, mu]
            b = mu
            f_mu = f_lam
            L = b - a
            mu = lam
            lam = a + (fib[n-k-3] / fib[n-k]) * L
            f_lam = f(lam)

        neval += 1
        k += 1
        coord.append([lam, mu, a, b])

    delta = (b - a) * 1e-10
    mu_final = lam + delta
    f_mu_final = f(mu_final)
    neval += 1

    if f_lam > f_mu_final: # минимум слева
        xmin = (lam + b) / 2
        fmin = f_mu_final
    else: # минимум справа
        xmin = (a + mu_final) / 2
        fmin = f_lam

    answer_ = [xmin, fmin, neval, coord]
    return answer_