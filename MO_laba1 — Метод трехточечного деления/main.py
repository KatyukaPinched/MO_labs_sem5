from thsectiondraw import thsectionsearch2slides
from thsectionsearch import thsearch

def main():
    print("Find:")
    interval = [-2, 10]
    tol = 1e-10
    [xmin, f, neval, coords] = thsearch(interval,tol)
    print([xmin, f, neval])
    thsectionsearch2slides(interval, coords)

if __name__ == '__main__':
    main()