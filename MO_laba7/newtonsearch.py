import numpy as np
import sys
from numpy.linalg import norm
np.seterr(all='warn')

def fH(X):
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v

def dfH(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)

    return v

def fR(X):
    x = X[0]
    y = X[1]
    v = (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
    return v

def dfR(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = -2 * (1 - x) + 200 * (y - x ** 2) * (- 2 * x)
    v[1] = 200 * (y - x ** 2)
    return v


def H(X, tol, df):
    X_flat = np.array(X).flatten() # Преобразуем входную точку в одномерный массив
    n = len(X_flat)  # Определяем размерность пространства
    h = 0.1 * tol  # Вычисляем шаг для численного дифференцирования
    ddf = np.zeros((n, n))  # Инициализируем матрицу Гессе нулями

    # Вычисляем матрицу Гессе с помощью центральных разностей
    for i in range(n):
        e_i = np.zeros(n) # Создаем единичный вектор в направлении i-ой координаты
        e_i[i] = 1

        for j in range(n):
            e_j = np.zeros(n) # Создаем единичный вектор в направлении j-ой координаты
            e_j[j] = 1

            # Вычисляем градиенты
            grad_plus = np.array(df(X_flat + h * e_j)).flatten()
            grad_minus = np.array(df(X_flat - h * e_j)).flatten()

            ddf[i, j] = (grad_plus[i] - grad_minus[i]) / (2 * h) # Формула центральных разностей для смешанных производных

    return ddf


def nsearch(f, df, x0, tol):

    kmax = 1000
    neval = 0
    coords = []

    x = np.array(x0, dtype=float)
    coords.append(x)

    k = 0
    deltaX = np.full_like(x, float('inf'))

    while (norm(deltaX) >= tol) and (k < kmax):
        g0 = df(x)
        neval += 1

        H0 = H(x, tol, df)
        neval += 2 * len(x) # При вычислении матрицы Гессе было 2*n вызовов df (по 2 на каждую координату)

        deltaX = np.linalg.lstsq(H0, -g0)[0] # Решаем систему уравнений H0 * deltaX = -g0 для нахождения направления —
        # разница между новым и текущим значением x (вектор приращения (направления поиска))
        # lstsq (метод наименьших квадратов) — возвращает вектор решения:
        # Если система переопределена (уравнений больше, чем неизвестных) - находит x, минимизирующий ||H0 * deltaX - (-g0))||^2
        # Если система недоопределена (уравнений меньше, чем неизвестных) - находит x с минимальной нормой ||x||

        x += deltaX
        coords.append(x.copy())
        k += 1

    fmin = f(x)
    xmin = x

    answer_ = [xmin, fmin, neval, coords]
    return answer_
