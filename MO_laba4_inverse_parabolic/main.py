from inverse_parabolic_draw import *
from inverse_parabolic_search import isearch

def main():
    print("Find:")
    interval = [-2, 5]
    tol = 1e-6
    [xmin, f, neval, coords] = isearch(interval,tol)
    print([xmin, f, neval])
    inverse_parabolic_searchsecants(coords, interval)


if __name__ == '__main__':
    main()
