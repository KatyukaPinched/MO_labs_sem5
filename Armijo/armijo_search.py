import numpy as np
import sys
from numpy.linalg import norm
np.seterr(all='warn')

def fH(X):
    x = X[0]
    y = X[1]
    v = -2 * np.sin(np.sqrt(abs(x / 2 + 10))) - x * np.sin(np.sqrt(abs(x - 10)))
    return v

def dfH(X):
    x = X[0]
    y = X[1]
    v = (-np.cos(np.sqrt(abs(x / 2 + 10))) * (x / 2 + 10)) / (2 * abs(x / 2 + 10) ** (3 / 2)) - (
        np.cos(np.sqrt(abs(x - 10))) * (x - 10) * x) / (2 * abs(x - 10) ** (3 / 2)) - np.sin(np.sqrt(abs(x - 10)))
    return v

def fR(X):
    x = X[0]
    y = X[1]
    v = x**2 - 10 * np.cos(0.5 * np.pi * x) - 110
    return v

def dfR(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * x + 5 * np.pi * np.sin(0.5 * np.pi * x)
    v[1] = 0
    return v


def armijo_search(f, df, x0, tol):  # на примере метода градиентного спуска
    s = 1.0  # начальное значение шага
    c1 = 1e-4  # константа
    beta = 0.5  # коэффициент сокращения шага

    x = x0.flatten() if x0.ndim > 1 else x0.copy()  # преобразуется в одномерный массив

    f_x = f(x)
    neval = 1
    coords = [x.copy()]

    max_iter = 1000

    for iteration in range(max_iter):
        grad_x = -df(x)

        if norm(grad_x) < tol:
            break

        # Метод Армихо для выбора длины шага
        alpha = min(s, 10.0)  # Ограничиваем максимальный шаг 10

        # Поиск подходящего шага
        for k in range(100):
            x_new = x + alpha * grad_x
            f_new = f(x_new)
            grad_dot_d = np.dot(grad_x, grad_x)  # квадрат нормы градиента (норма антиградиента)
            if (f_new <= f_x + c1 * alpha * grad_dot_d):
                break
            alpha = beta * alpha  # Иначе сокращаем шаг

            if alpha < 1e-10:  # Минимальное значение
                break

        # Ограничиваем шаг в интервале [0, 10]
        alpha = max(0.0, min(alpha, 10.0))

        x = x + alpha * grad_x
        f_x = f(x)
        neval += 1
        coords.append(x.copy())

    xmin = x
    fmin = f_x

    answer_ = [xmin, fmin, neval, coords]
    return answer_
