"""Project Starlight: pure-Python judge implementation, v1.0.0.

All ten blocks. Standalone implementation for standard I/O.
"""

import math
import sys

__version__ = "1.0.0"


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


# B03 - Sample covariance of standardized data

def sample_covariance(X: list[list[float]]) -> list[list[float]]:
    """C = X.T @ X / (N-1); X must already be centered."""
    n, d = len(X), len(X[0])
    cov = [[0.0] * d for _ in range(d)]
    # Sample covariance is undefined at N=1. The standardized singleton
    # is zero; use the zero matrix as an explicit degenerate extension.
    if n == 1:
        return cov
    for j in range(d):
        for m in range(j, d):
            value = math.fsum(row[j] * row[m] for row in X) / (n - 1)
            cov[j][m] = cov[m][j] = value
    return cov


# B04 - Symmetric Jacobi eigendecomposition

def jacobi_eigen(matrix: list[list[float]], tolerance: float = 1e-13,
                 max_sweeps: int = 100) -> tuple:
    """Return unsorted eigenvalues and eigenvectors as columns.

    Cyclic sweeps annihilate off-diagonal entries by plane rotations.
    Tolerance is relative to the largest absolute input entry.
    """
    d = len(matrix)
    a = [row[:] for row in matrix]
    vectors = [[float(i == j) for j in range(d)] for i in range(d)]
    scale = max(abs(value) for row in a for value in row)
    if scale == 0.0:
        return [0.0] * d, vectors
    threshold = tolerance * scale
    for _ in range(max_sweeps):
        if max((abs(a[p][q]) for p in range(d) for q in range(p + 1, d)),
               default=0.0) <= threshold:
            return [a[i][i] for i in range(d)], vectors
        for p in range(d - 1):
            for q in range(p + 1, d):
                apq = a[p][q]
                if abs(apq) <= threshold:
                    continue
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = math.copysign(1.0, tau) / (abs(tau) + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for r in range(d):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                    vrp, vrq = vectors[r][p], vectors[r][q]
                    vectors[r][p] = c * vrp - s * vrq
                    vectors[r][q] = s * vrp + c * vrq
    if max((abs(a[p][q]) for p in range(d) for q in range(p + 1, d)),
           default=0.0) <= threshold:
        return [a[i][i] for i in range(d)], vectors
    raise ArithmeticError("Jacobi eigendecomposition did not converge")


# B05 - Descending eigenpairs and PCA fit

class CustomPCA:
    """PCA for standardized input; projection vectors are D x k."""

    def __init__(self, n_components: int):
        self.n_components = n_components
        self.eigenvalues = []
        self.components = []
        self.all_eigenvalues = []

    def fit(self, X: list[list[float]]):
        d = len(X[0])
        k = self.n_components
        if not 1 <= k <= d:
            raise ValueError("n_components must be between 1 and D")
        values, vectors = jacobi_eigen(sample_covariance(X))
        order = sorted(range(d), key=lambda j: values[j], reverse=True)
        # A covariance matrix is PSD; discard only numerical negative noise.
        self.all_eigenvalues = [max(0.0, values[j]) for j in order]
        self.eigenvalues = self.all_eigenvalues[:k]
        # Deterministic sign: largest absolute loading is nonnegative.
        columns = []
        for j in order[:k]:
            column = [vectors[i][j] for i in range(d)]
            pivot = max(range(d), key=lambda i: abs(column[i]))
            if column[pivot] < 0.0:
                column = [-value for value in column]
            columns.append(column)
        self.components = [[columns[m][j] for m in range(k)] for j in range(d)]
        return self

    # B06 - Projection
    def transform(self, X: list[list[float]]) -> list[list[float]]:
        d, k = len(self.components), self.n_components
        return [[math.fsum(row[j] * self.components[j][m] for j in range(d))
                 for m in range(k)] for row in X]

    # B07 - Reconstruction
    def inverse_transform(self, Z: list[list[float]]) -> list[list[float]]:
        d, k = len(self.components), self.n_components
        return [[math.fsum(row[m] * self.components[j][m] for m in range(k))
                 for j in range(d)] for row in Z]


def reconstruction_error(X: list[list[float]], reconstructed: list[list[float]]) -> float:
    """Mean squared error over all standardized matrix entries."""
    n, d = len(X), len(X[0])
    return math.fsum((X[i][j] - reconstructed[i][j]) ** 2
                     for i in range(n) for j in range(d)) / (n * d)


# B08 - Gaussian Naive Bayes training

class GaussianNaiveBayes:
    def __init__(self, epsilon: float = 1e-9):
        self.epsilon = epsilon
        self.classes = []
        self.priors = {}
        self.means = {}
        self.variances = {}

    def fit(self, X: list[list[float]], y: list[str]):
        n, k = len(X), len(X[0])
        self.classes = sorted(set(y))
        self.priors, self.means, self.variances = {}, {}, {}
        groups = {c: [] for c in self.classes}
        for row, label in zip(X, y):
            groups[label].append(row)
        for c in self.classes:
            rows = groups[c]
            count = len(rows)
            self.priors[c] = count / n
            means = [math.fsum(row[m] for row in rows) / count for m in range(k)]
            self.means[c] = means
            self.variances[c] = [math.fsum((row[m] - means[m]) ** 2 for row in rows)
                                 / count + self.epsilon for m in range(k)]
        return self

    # B09 - Log likelihood and MAP prediction
    def calculate_log_likelihood(self, x: list[float], c: str) -> float:
        return math.fsum(-0.5 * (math.log(2.0 * math.pi * var)
                                + (value - mean) ** 2 / var)
                         for value, mean, var in zip(x, self.means[c], self.variances[c]))

    def predict_one(self, x: list[float]) -> str:
        # max returns the first maximizer; classes are alphabetical.
        return max(self.classes, key=lambda c: math.log(self.priors[c])
                   + self.calculate_log_likelihood(x, c))

    def predict(self, X: list[list[float]]) -> list[str]:
        return [self.predict_one(x) for x in X]


def classify_naive_bayes(Z_train, y_train, Z_test, epsilon=1e-9):
    nb = GaussianNaiveBayes(epsilon=epsilon)
    nb.fit(Z_train, y_train)
    return nb.predict(Z_test)


# B10 - Pipeline and exact judge output

def main():
    input_text = sys.stdin.read()
    if not input_text.strip():
        return
    _, _, k, _, X_train, y_train, X_test = parse_input(input_text)
    X_train_std, X_test_std = standardize(X_train, X_test)
    pca = CustomPCA(n_components=k).fit(X_train_std)
    Z_train = pca.transform(X_train_std)
    msre = reconstruction_error(X_train_std, pca.inverse_transform(Z_train))
    total_var = math.fsum(pca.all_eigenvalues)
    cum_var_pct = 100.0 * math.fsum(pca.eigenvalues) / total_var if total_var > 0 else 0.0
    predictions = classify_naive_bayes(Z_train, y_train, pca.transform(X_test_std))
    print(" ".join(f"{val:.4f}" for val in pca.eigenvalues))
    print(f"{cum_var_pct:.2f}%")
    print(f"{msre:.6f}")
    print(" ".join(predictions))


if __name__ == "__main__":
    main()
