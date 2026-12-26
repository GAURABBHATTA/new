import numpy as np


def read_matrix(name):
    print(f"\nEnter {name} as rows separated by semicolons.")
    print("Example: 1 2 3; 4 5 6")
    text = input(f"{name} = ").strip()
    if not text:
        raise ValueError("Matrix cannot be empty.")

    try:
        rows = [[float(value) for value in row.split()]
                for row in text.split(";")]
    except ValueError as error:
        raise ValueError("Use only numeric values separated by spaces.") from error

    column_counts = {len(row) for row in rows}
    if len(column_counts) != 1:
        raise ValueError("Every row must contain the same number of columns.")

    return np.array(rows, dtype=float)


def read_scalar(prompt="Scalar = "):
    try:
        return float(input(prompt))
    except ValueError as error:
        raise ValueError("Enter a valid number.") from error


def rref(matrix):
    """Return the reduced row-echelon form and the rank of a matrix."""
    result = matrix.astype(float, copy=True)
    row_count, column_count = result.shape
    rank = 0
    tolerance = np.finfo(float).eps * max(result.shape) * np.max(np.abs(result))

    for column in range(column_count):
        pivot_row = rank + np.argmax(
            np.abs(result[rank:, column])
        ) if rank < row_count else rank
        if rank >= row_count:
            break
        pivot_value = abs(result[pivot_row, column])
        if pivot_value <= tolerance:
            continue

        result[[rank, pivot_row]] = result[[pivot_row, rank]]
        result[rank] = result[rank] / result[rank, column]

        for other_row in range(row_count):
            if other_row != rank:
                result[other_row] -= result[other_row, column] * result[rank]

        rank += 1

    result[np.abs(result) < tolerance] = 0
    return result, rank


def require_square(matrix, operation):
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{operation} requires a square matrix.")


def require_equal_shape(first, second, operation):
    if first.shape != second.shape:
        raise ValueError(f"{operation} requires matrices with the same shape.")


def calculate():
    print("\n=== NumPy Matrix Calculator ===")
    print("1.  Addition")
    print("2.  Subtraction")
    print("3.  Element-wise multiplication")
    print("4.  Matrix multiplication")
    print("5.  Scalar multiplication")
    print("6.  Matrix power")
    print("7.  Transpose")
    print("8.  Conjugate transpose")
    print("9.  Determinant")
    print("10. Inverse")
    print("11. Pseudoinverse")
    print("12. Rank")
    print("13. Trace")
    print("14. Row-reduced echelon form")
    print("15. Eigenvalues and eigenvectors")
    print("16. Singular value decomposition")
    print("17. Solve linear system A x = b")
    print("18. Least-squares solution")
    print("19. Matrix/vector norm")
    print("20. Matrix reshape")
    print("0.  Exit")

    choice = input("\nChoose an operation: ").strip()
    if choice == "0":
        return False

    try:
        if choice in {"1", "2", "3", "4"}:
            first = read_matrix("A")
            second = read_matrix("B")

            if choice == "1":
                require_equal_shape(first, second, "Addition")
                result = first + second
            elif choice == "2":
                require_equal_shape(first, second, "Subtraction")
                result = first - second
            elif choice == "3":
                require_equal_shape(first, second, "Element-wise multiplication")
                result = first * second
            else:
                if first.shape[1] != second.shape[0]:
                    raise ValueError(
                        "Matrix multiplication requires A columns to equal B rows."
                    )
                result = first @ second
            print("\nResult:\n", result)

        elif choice == "5":
            matrix = read_matrix("A")
            scalar = read_scalar()
            print("\nResult:\n", scalar * matrix)

        elif choice == "6":
            matrix = read_matrix("A")
            require_square(matrix, "Matrix power")
            power = int(read_scalar("Power (integer) = "))
            print("\nResult:\n", np.linalg.matrix_power(matrix, power))

        elif choice in {"7", "8"}:
            matrix = read_matrix("A")
            print("\nResult:\n", matrix.T if choice == "7" else matrix.conj().T)

        elif choice in {"9", "10", "11", "12", "13", "14"}:
            matrix = read_matrix("A")

            if choice == "9":
                require_square(matrix, "Determinant")
                print("\nDeterminant:", np.linalg.det(matrix))
            elif choice == "10":
                require_square(matrix, "Inverse")
                try:
                    print("\nInverse:\n", np.linalg.inv(matrix))
                except np.linalg.LinAlgError as error:
                    raise ValueError("The matrix is singular and has no inverse.") from error
            elif choice == "11":
                print("\nPseudoinverse:\n", np.linalg.pinv(matrix))
            elif choice == "12":
                print("\nRank:", np.linalg.matrix_rank(matrix))
            elif choice == "13":
                require_square(matrix, "Trace")
                print("\nTrace:", np.trace(matrix))
            else:
                reduced, rank = rref(matrix)
                print("\nRREF:\n", reduced)
                print("Rank:", rank)

        elif choice == "15":
            matrix = read_matrix("A")
            require_square(matrix, "Eigenvalue calculation")
            try:
                eigenvalues, eigenvectors = np.linalg.eig(matrix)
                print("\nEigenvalues:\n", eigenvalues)
                print("Eigenvectors (columns):\n", eigenvectors)
            except np.linalg.LinAlgError as error:
                raise ValueError("Eigenvalue calculation failed.") from error

        elif choice == "16":
            matrix = read_matrix("A")
            u, singular_values, vh = np.linalg.svd(matrix)
            print("\nU:\n", u)
            print("Singular values:\n", singular_values)
            print("V^H:\n", vh)
            print("Reconstructed matrix:\n", u @ np.diag(singular_values) @ vh)

        elif choice in {"17", "18"}:
            matrix = read_matrix("A")
            vector = read_matrix("b")
            if vector.shape[1] != 1:
                raise ValueError("b must be a single-column matrix.")

            if choice == "17":
                try:
                    solution = np.linalg.solve(matrix, vector)
                    print("\nSolution:\n", solution)
                except np.linalg.LinAlgError as error:
                    raise ValueError(
                        "A is singular or non-square; solve requires a square, "
                        "invertible matrix."
                    ) from error
            else:
                solution, residuals, rank, singular_values = np.linalg.lstsq(
                    matrix, vector, rcond=None
                )
                print("\nLeast-squares solution:\n", solution)
                print("Residuals:\n", residuals)
                print("Rank:", rank)
                print("Singular values:\n", singular_values)

        elif choice == "19":
            matrix = read_matrix("A")
            norm_type = input(
                "Norm: 1, 2, inf, fro, or 0 for vector (default: fro): "
            ).strip().lower()
            norm_type = norm_type or "fro"
            valid_norms = {"1", "2", "inf", "fro", "0"}
            if norm_type not in valid_norms:
                raise ValueError("Choose 1, 2, inf, fro, or 0.")

            if norm_type == "0":
                norm_type = None
            elif norm_type == "inf":
                norm_type = np.inf
            elif norm_type == "1" or norm_type == "2":
                norm_type = int(norm_type)
            print("\nNorm:", np.linalg.norm(matrix.ravel(), ord=norm_type)
                  if norm_type is None else np.linalg.norm(matrix, ord=norm_type))

        elif choice == "20":
            matrix = read_matrix("A")
            rows = int(read_scalar("New row count = "))
            columns = int(read_scalar("New column count = "))
            if rows * columns != matrix.size:
                raise ValueError(
                    "New row count times new column count must equal the "
                    f"original element count ({matrix.size})."
                )
            print("\nReshaped matrix:\n", matrix.reshape(rows, columns))

        else:
            print("Invalid choice.")

    except ValueError as error:
        print("\nError:", error)
    except Exception as error:
        print("\nCalculation error:", error)

    return True


def main():
    while calculate():
        pass
    print("Goodbye!")


if __name__ == "__main__":
    main()
