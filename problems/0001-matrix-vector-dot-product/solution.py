import numpy as np
def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    for row in a:
        if len(row)!=len(b):
            return -1
        else:
            result=[]
            for row in a:
                row_total = 0
                for x, y in zip(row, b):
                    row_total+=x*y
                result.append(row_total)
            return result    
    # Return a list where each element is the dot product of a row of 'a' with 'b'.
    # If the number of columns in 'a' does not match the length of 'b', return -1.
    pass