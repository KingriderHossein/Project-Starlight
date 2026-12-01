"""
starter_code.py – Project Starlight: Online Judge Starter Code
=====================================================================================
Pure Python Standard Library Implementation (NO EXTERNAL LIBRARIES).
Only 'sys', 'math', and 'collections' are permitted.

Assignment:
-----------
Implement Principal Component Analysis (PCA) and a Gaussian Naive Bayes
classifier from scratch using only standard Python modules.
Follow the # TODO guidance blocks in each prepared function/class.
"""

import math
import sys


class CustomPCA:
    """Principal Component Analysis implemented from scratch using only the Python standard library.

    Parameters
    ----------
    n_components : int
        Number of principal components to retain (k).
    """

    def __init__(self, n_components: int):
        self.n_components = n_components
        self.eigenvalues = []       # Top k eigenvalues (descending)
        self.components = []        # Projection matrix W of shape (D, k): columns are eigenvectors
        self.all_eigenvalues = []   # All D eigenvalues (descending)

    def fit(self, X: list[list[float]]):
        """Fit PCA on standardized data matrix X of shape (N, D).

        Steps to implement:
        1. Compute the D x D sample covariance matrix C with Bessel's correction (N - 1):
              C[j][m] = (1 / (N - 1)) * sum(X[i][j] * X[i][m] for i in range(N))
        2. Perform eigen-decomposition of real symmetric matrix C using the Jacobi
           eigenvalue algorithm (or power iteration with deflation).
        3. Sort eigenvalues and their corresponding eigenvectors in DESCENDING order:
              lambda_1 >= lambda_2 >= ... >= lambda_D
        4. Store top k eigenvalues in self.eigenvalues.
        5. Form the projection matrix W (shape D x k) from the top k eigenvectors as columns.
        6. Store all D sorted eigenvalues in self.all_eigenvalues.
        """
        N = len(X)
        D = len(X[0])

        # TODO: Step 1 – Compute D x D sample covariance matrix
        cov = [[0.0 for _ in range(D)] for _ in range(D)]
        # <your code here>

        # TODO: Step 2 & 3 – Eigen-decomposition & descending sort
        # Hint: Use the Jacobi eigenvalue algorithm for symmetric matrices
        # <your code here>

        # TODO: Step 4, 5, 6 – Populate self.eigenvalues, self.components, self.all_eigenvalues
        raise NotImplementedError("CustomPCA.fit() is not yet implemented.")

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        """Project data onto the top k principal components:
              Z = X @ W   (shape N x k)
           where Z[i][m] = sum(X[i][j] * W[j][m] for j in range(D))
        """
        # TODO: Implement projection onto top k eigenvectors
        raise NotImplementedError("CustomPCA.transform() is not yet implemented.")

    def inverse_transform(self, Z: list[list[float]]) -> list[list[float]]:
        """Reconstruct standardized data from the k principal components:
              X_recon = Z @ W.T   (shape N x D)
           where X_recon[i][j] = sum(Z[i][m] * W[j][m] for m in range(k))
        """
        # TODO: Implement reconstruction from reduced space
        raise NotImplementedError("CustomPCA.inverse_transform() is not yet implemented.")


def standardize(
    X_train: list[list[float]],
    X_test: list[list[float]]
) -> tuple[list[list[float]], list[list[float]]]:
    """Standardize features to zero mean and unit variance using training statistics.

    Parameters
    ----------
    X_train : list[list[float]] of shape (N_train, D)
    X_test  : list[list[float]] of shape (N_test, D)

    Returns
    -------
    X_train_std, X_test_std : standardized data matrices
    """
    N_train = len(X_train)
    D = len(X_train[0])
    N_test = len(X_test)

    # TODO: Compute training mean (mu_j) and population standard deviation (sigma_j, ddof=0):
    #   mu_j = sum(X_train[i][j] for i in range(N_train)) / N_train
    #   variance_j = sum((X_train[i][j] - mu_j)^2 for i in range(N_train)) / N_train
    #   sigma_j = sqrt(variance_j) if variance_j > 1e-12 else 1.0
    # Apply (val - mu_j) / sigma_j to both X_train and X_test.
    raise NotImplementedError("standardize() is not yet implemented.")


class GaussianNaiveBayes:
    """Gaussian Naive Bayes classifier implemented from scratch using only Python standard library.

    Parameters
    ----------
    epsilon : float
        Variance smoothing coefficient added to prevent division by zero or log(0) (default 1e-9).
    """

    def __init__(self, epsilon: float = 1e-9):
        self.epsilon = epsilon
        self.classes = []           # Sorted unique class labels (e.g. ['GALAXY', 'QSO', 'STAR'])
        self.priors = {}            # Class prior probabilities P(c) = N_c / N_train
        self.means = {}             # Class feature mean vectors mu_c of length k
        self.variances = {}         # Class feature variance vectors sigma_c^2 of length k (with epsilon)

    def fit(self, X: list[list[float]], y: list[str]):
        """Fit Gaussian Naive Bayes on training representations (Z_train, y_train).

        Parameters
        ----------
        X : list[list[float]] of shape (N_train, k)
            Feature representations (e.g. projected PCA components).
        y : list[str] of length N_train
            Ground truth class labels ('STAR', 'GALAXY', 'QSO').

        Steps to implement:
        1. Identify unique classes in sorted order: self.classes = sorted(list(set(y)))
        2. For each class c in self.classes:
           a. Calculate prior probability: P(c) = (number of samples with label c) / N_train
           b. For each feature dimension m (0 <= m < k):
              - Compute sample mean mu_{c, m}
              - Compute sample variance sigma_{c, m}^2 = (1 / N_c) * sum((x[m] - mu_{c, m})^2) + epsilon
        """
        N = len(X)
        k = len(X[0])
        self.classes = sorted(list(set(y)))

        # TODO: Populate self.priors, self.means, self.variances for each class
        # <your code here>
        raise NotImplementedError("GaussianNaiveBayes.fit() is not yet implemented.")

    def calculate_log_likelihood(self, x: list[float], c: str) -> float:
        """Calculate the Gaussian log-likelihood ln P(x | c) for a feature vector x under class c:

              ln P(x | c) = sum_{m=0}^{k-1} [ -0.5 * ln(2 * pi * sigma_{c, m}^2) - ((x[m] - mu_{c, m})^2) / (2 * sigma_{c, m}^2) ]

        Parameters
        ----------
        x : list[float] of length k
            Feature vector to evaluate.
        c : str
            Class name ('STAR', 'GALAXY', or 'QSO').

        Returns
        -------
        log_likelihood : float
            Natural log of the conditional likelihood ln P(x | c).
        """
        # TODO: Compute and return the log-likelihood sum over all k dimensions
        # <your code here>
        raise NotImplementedError("GaussianNaiveBayes.calculate_log_likelihood() is not yet implemented.")

    def predict_one(self, x: list[float]) -> str:
        """Predict the class label for a single query vector x using the MAP (Maximum A Posteriori) rule:

              c* = argmax_{c in classes} [ ln P(c) + ln P(x | c) ]

        Tie-breaking: In case of equal scores, select the class that comes earlier in self.classes.
        """
        # TODO: Evaluate posterior log score for each class and return the best class label
        # <your code here>
        raise NotImplementedError("GaussianNaiveBayes.predict_one() is not yet implemented.")

    def predict(self, X: list[list[float]]) -> list[str]:
        """Predict class labels for a batch of query vectors X of shape (N_test, k)."""
        return [self.predict_one(x) for x in X]


def classify_naive_bayes(
    Z_train: list[list[float]],
    y_train: list[str],
    Z_test: list[list[float]],
    epsilon: float = 1e-9
) -> list[str]:
    """Predefined helper function to train and predict using Gaussian Naive Bayes."""
    nb = GaussianNaiveBayes(epsilon=epsilon)
    nb.fit(Z_train, y_train)
    return nb.predict(Z_test)


def main():
    # Read all tokens from standard input
    input_text = sys.stdin.read().split()
    if not input_text:
        return

    # 1. Parse header
    N_train = int(input_text[0])
    D = int(input_text[1])
    k = int(input_text[2])
    N_test = int(input_text[3])

    idx = 4

    # 2. Parse X_train (N_train x D)
    X_train = []
    for _ in range(N_train):
        row = [float(v) for v in input_text[idx: idx + D]]
        X_train.append(row)
        idx += D

    # 3. Parse y_train (N_train strings)
    y_train = input_text[idx: idx + N_train]
    idx += N_train

    # 4. Parse X_test (N_test x D)
    X_test = []
    for _ in range(N_test):
        row = [float(v) for v in input_text[idx: idx + D]]
        X_test.append(row)
        idx += D

    # 5. Standardize data
    X_train_std, X_test_std = standardize(X_train, X_test)

    # 6. Fit PCA and reconstruct
    pca = CustomPCA(n_components=k)
    pca.fit(X_train_std)

    Z_train = pca.transform(X_train_std)
    X_recon_std = pca.inverse_transform(Z_train)

    # 7. Compute Mean Squared Reconstruction Error (MSRE)
    msre = sum(
        sum((X_train_std[i][j] - X_recon_std[i][j]) ** 2 for j in range(D))
        for i in range(N_train)
    ) / (N_train * D)

    # 8. Compute Cumulative Explained Variance Ratio
    total_var = sum(pca.all_eigenvalues)
    k_var = sum(pca.eigenvalues)
    cum_var_pct = (k_var / total_var) * 100.0 if total_var > 0 else 0.0

    # 9. Classify test set using Gaussian Naive Bayes in PCA space
    Z_test = pca.transform(X_test_std)
    predictions = classify_naive_bayes(Z_train, y_train, Z_test)

    # 10. Output results (Exactly 4 lines)
    # Line 1: Top k eigenvalues (4 decimal places)
    print(" ".join(f"{val:.4f}" for val in pca.eigenvalues))

    # Line 2: Cumulative explained variance ratio (percentage, 2 decimal places)
    print(f"{cum_var_pct:.2f}%")

    # Line 3: Training reconstruction MSRE (6 decimal places)
    print(f"{msre:.6f}")

    # Line 4: Predicted labels for test queries
    print(" ".join(predictions))


if __name__ == "__main__":
    main()