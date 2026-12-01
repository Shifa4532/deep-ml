import numpy as np

def reshape_matrix(a: list[list[int|float]], new_shape: tuple[int, int]) -> list[list[int|float]]:
    #Write your code here and return a python list after reshaping by using numpy's tolist() method
    if not a or not a[0]:
        return []

    arr = np.array(a)
    rows, cols = new_shape

    if arr.size != rows*cols or rows <= 0 or cols <= 0:
        return []
    return arr.reshape(new_shape).tolist()