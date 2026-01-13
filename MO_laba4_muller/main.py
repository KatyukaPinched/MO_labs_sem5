from mullerdraw import *
from mullersearch import msearch

def main():
    print("Find:")
    interval = [-2, 5]
    tol = 1e-6
    [xmin, f, neval, coords] = msearch(interval,tol)
    print([xmin, f, neval])
    mullersearchsecants(coords, interval)


if __name__ == '__main__':
    main()
