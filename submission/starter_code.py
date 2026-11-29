"""Project Starlight: pure-Python judge implementation, v0.2.0.

Development snapshot: B01 and B02 only. Not yet a complete judge submission.
"""

import math

__version__ = "0.2.0"


# B01 - Input parsing

def parse_input(input_text: str) -> tuple:
    """Parse N_train, D, k, N_test, X_train, y_train and X_test."""
    tokens = input_text.split()
    if len(tokens) < 4:
        raise ValueError("Expected four header integers")

    n_train, d, k, n_test = map(int, tokens[:4])
    if n_train < 1 or d < 1 or not 1 <= k <= d or n_test < 0:
        raise ValueError("Invalid input dimensions")

    expected = 4 + n_train * d + n_train + n_test * d
    if len(tokens) != expected:
        raise ValueError("Input token count does not match the header")

    idx = 4
    x_train = []
    for _ in range(n_train):
        x_train.append([float(v) for v in tokens[idx:idx + d]])
        idx += d

    y_train = tokens[idx:idx + n_train]
    idx += n_train

    x_test = []
    for _ in range(n_test):
        x_test.append([float(v) for v in tokens[idx:idx + d]])
        idx += d

    return n_train, d, k, n_test, x_train, y_train, x_test


# B02 - Standardization

def standardize(
    X_train: list[list[float]],
    X_test: list[list[float]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Standardize both matrices using training population statistics.

    A constant training feature maps to zero in both matrices, as stated
    in the assignment method (page 2). Nonzero variances are not floored.
    """
    n_train = len(X_train)
    d = len(X_train[0])
    means = []
    scales = []

    for j in range(d):
        column = [row[j] for row in X_train]
        # Explicit equality also handles constants such as 0.1, whose
        # floating-point average can differ slightly from the input value.
        if all(value == column[0] for value in column):
            means.append(column[0])
            scales.append(0.0)
            continue

        mean = math.fsum(column) / n_train
        variance = math.fsum((value - mean) ** 2 for value in column) / n_train
        means.append(mean)
        scales.append(math.sqrt(variance))

    def transform(matrix: list[list[float]]) -> list[list[float]]:
        return [
            [(row[j] - means[j]) / scales[j] if scales[j] else 0.0
             for j in range(d)]
            for row in matrix
        ]

    return transform(X_train), transform(X_test)
