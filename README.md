<div dir="rtl" align="right">

# پروژه Starlight

## بخش اول: برنامه‌نویسی و داوری خودکار I/O

### زیرچالش اول: برنامه‌نویسی و داوری خودکار I/O

در این زیرچالش، شما باید الگوریتم کاهش ابعاد PCA و طبقه‌بند بیز ساده گاوسی (Gaussian Naive Bayes) را کاملاً از پایه و بدون اتکا به کتابخانه‌های خارجی حجیم، تنها با استفاده از ماژول‌های استاندارد پایتون پیاده‌سازی نمایید تا کدهای شما در امن‌ترین، سریع‌ترین و استانداردترین حالت ممکن بر روی سیستم داوری آنلاین اجرا گردند.

داده‌های این مسئله برگرفته از مشاهدات طیف‌سنجی تلسکوپ SDSS17 است:

&#x2067;•&nbsp;[Stellar Classification Dataset - SDSS17 on Kaggle](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17)&#x2069;

فایل قالب با نام `starter_code.py` شامل توابع و کلاس‌های از پیش تعریف‌شده است که ساختار و توضیحات هر بخش در آن به صورت کامل قرار گرفته و شما تنها باید بخش‌های مشخص‌شده با `# TODO` را تکمیل نمایید.

### ۱. فرمت ورودی (Input Format)

سامانه داوری تمامی داده‌ها را از طریق ورودی استاندارد (`sys.stdin`) به برنامه ارسال می‌کند:

&#x2067;•&nbsp;**خط اول:** شامل ۴ عدد صحیح با فاصله:&#x2069;

</div>

$$N_{\mathrm{train}}\quad D\quad k\quad N_{\mathrm{test}}$$

<div dir="rtl" align="right">

&#x2067;&nbsp;&nbsp;&nbsp;&nbsp;•&nbsp;$N_{\mathrm{train}}$: تعداد نمونه‌های آموزشی.&#x2069;

&#x2067;&nbsp;&nbsp;&nbsp;&nbsp;•&nbsp;$D$: تعداد ویژگی‌های طیفی مشاهدات.&#x2069;

&#x2067;&nbsp;&nbsp;&nbsp;&nbsp;•&nbsp;$k$: تعداد مؤلفه‌های اصلی مورد نیاز جهت کاهش ابعاد ($1\le k\le D$).&#x2069;

&#x2067;&nbsp;&nbsp;&nbsp;&nbsp;•&nbsp;$N_{\mathrm{test}}$: تعداد نمونه‌های آزمون (تست) که مدل باید برچسب آن‌ها را پیش‌بینی کند.&#x2069;

&#x2067;•&nbsp;**تعداد $N_{\mathrm{train}}$ خط بعدی:** ویژگی‌های داده‌های آموزشی (هر خط شامل $D$ عدد اعشاری جداشده با فاصله).&#x2069;

&#x2067;•&nbsp;**۱ خط بعدی:** برچسب کلاس‌های داده‌های آموزشی که شامل $N_{\mathrm{train}}$ رشته متنی (`STAR`، `GALAXY`، `QSO`) با فاصله است.&#x2069;

&#x2067;•&nbsp;**تعداد $N_{\mathrm{test}}$ خط بعدی:** ویژگی‌های داده‌های تست (هر خط شامل $D$ عدد اعشاری).&#x2069;

### ۲. متدولوژی و الزامات محاسبات ریاضی

برنامه شما باید خط‌لوله تحلیلی را دقیقاً طبق گام‌های زیر اجرا کند:

#### گام اول: استانداردسازی (Standardization)

برای جلوگیری از تسلط ویژگی‌های با مقیاس فیزیکی بزرگ بر واریانس، داده‌های آموزش استاندارد می‌شوند:

</div>

$$\mu_j=\frac{1}{N_{\mathrm{train}}}\sum_{i=0}^{N_{\mathrm{train}}-1}X_{\mathrm{train}}[i][j]$$

$$\sigma_j=\sqrt{\frac{1}{N_{\mathrm{train}}}\sum_{i=0}^{N_{\mathrm{train}}-1}(X_{\mathrm{train}}[i][j]-\mu_j)^2}$$

$$X_{\mathrm{train}}^{\mathrm{std}}[i][j]=\frac{X_{\mathrm{train}}[i][j]-\mu_j}{\sigma_j}$$

<div dir="rtl" align="right">

(در صورتی که $\sigma_j=0$ باشد، مقدار استانداردشده برابر ۰ قرار می‌گیرد.)

داده‌های تست باید حتماً **با میانگین و انحراف معیار داده‌های آموزش** ($\mu_j$ و $\sigma_j$) استاندارد شوند تا نشت داده (Data Leakage) رخ ندهد:

</div>

$$X_{\mathrm{test}}^{\mathrm{std}}[i][j]=\frac{X_{\mathrm{test}}[i][j]-\mu_j}{\sigma_j}$$

<div dir="rtl" align="right">

#### گام دوم: ماتریس کوواریانس نمونه

ماتریس کوواریانس داده‌های آموزش استانداردشده به ابعاد $D\times D$ با اعمال تصحیح بسل ($N_{\mathrm{train}}-1$) محاسبه می‌شود:

</div>

$$C[j][m]=\frac{1}{N_{\mathrm{train}}-1}\sum_{i=0}^{N_{\mathrm{train}}-1}X_{\mathrm{train}}^{\mathrm{std}}[i][j]\cdot X_{\mathrm{train}}^{\mathrm{std}}[i][m]$$

<div dir="rtl" align="right">

#### گام سوم: تجزیه مقادیر و بردارهای ویژه

با استفاده از الگوریتم مقادیر ویژه ژاکوبی (Jacobi Eigenvalue Algorithm) برای ماتریس‌های متقارن، مقادیر ویژه و بردارهای ویژه استخراج می‌شوند. سپس:

&#x2067;•&nbsp;مقادیر ویژه حتماً به صورت نزولی مرتب می‌شوند: $\lambda_1\ge\lambda_2\ge\cdots\ge\lambda_D$.&#x2069;

&#x2067;•&nbsp;بردارهای ویژه ستونی متناظر نیز همگام با مقادیر ویژه مرتب شده و ماتریس تصویر $W\in\mathbb{R}^{D\times k}$ را با انتخاب $k$ بردار ویژه اول تشکیل می‌دهند.&#x2069;

#### گام چهارم: تصویر و محاسبه خطای بازسازی (MSRE)

&#x2067;•&nbsp;تصویر داده‌های آموزش بر فضای $k$-بعدی:&#x2069;

</div>

$$Z_{\mathrm{train}}=X_{\mathrm{train}}^{\mathrm{std}}\cdot W\in\mathbb{R}^{N_{\mathrm{train}}\times k}$$

<div dir="rtl" align="right">

&#x2067;•&nbsp;بازسازی تقریبی داده‌های استاندارد آموزش:&#x2069;

</div>

$$\widehat{X}_{\mathrm{train}}^{\mathrm{std}}=Z_{\mathrm{train}}\cdot W^T\in\mathbb{R}^{N_{\mathrm{train}}\times D}$$

<div dir="rtl" align="right">

&#x2067;•&nbsp;میانگین مربعات خطای بازسازی (Mean Squared Reconstruction Error):&#x2069;

</div>

$$\mathrm{MSRE}=\frac{1}{N_{\mathrm{train}}\cdot D}\sum_{i=0}^{N_{\mathrm{train}}-1}\sum_{j=0}^{D-1}\left(X_{\mathrm{train}}^{\mathrm{std}}[i][j]-\widehat{X}_{\mathrm{train}}^{\mathrm{std}}[i][j]\right)^2$$

<div dir="rtl" align="right">

#### گام پنجم: تصویر داده‌های تست و طبقه‌بندی بیز ساده گاوسی (Gaussian Naive Bayes)

داده‌های تست استانداردشده بر همان فضای $k$-بعدی تصویر می‌شوند:

</div>

$$Z_{\mathrm{test}}=X_{\mathrm{test}}^{\mathrm{std}}\cdot W\in\mathbb{R}^{N_{\mathrm{test}}\times k}$$

<div dir="rtl" align="right">

سپس مدل بیز ساده گاوسی بر روی جفت داده $(Z_{\mathrm{train}},y_{\mathrm{train}})$ به شکل زیر آموزش داده می‌شود:

**۱. احتمال پیشین هر کلاس (Prior Probability):**

</div>

$$P(c)=\frac{N_c}{N_{\mathrm{train}}}$$

<div dir="rtl" align="right">

**۲. میانگین و واریانس ویژگی‌ها در هر کلاس:**

برای هر بُعد $m$ از فضای $k$-بعدی ($0\le m<k$):

</div>

$$\mu_{c,m}=\frac{1}{N_c}\sum_{i:y_i=c}Z_{\mathrm{train}}[i][m]$$

$$\sigma_{c,m}^2=\frac{1}{N_c}\sum_{i:y_i=c}\left(Z_{\mathrm{train}}[i][m]-\mu_{c,m}\right)^2+\epsilon$$

<div dir="rtl" align="right">

(مقدار $\epsilon=10^{-9}$ به عنوان ضریب نرم‌سازی جهت جلوگیری از تقسیم بر صفر یا لگاریتم صفر اضافه می‌شود).

**۳. لگاریتم درست‌نمایی گاوسی (Log-Likelihood):**

</div>

$$\ln P(z\mid c)=\sum_{m=0}^{k-1}\left[-\frac12\ln(2\pi\sigma_{c,m}^2)-\frac{(z[m]-\mu_{c,m})^2}{2\sigma_{c,m}^2}\right]$$

<div dir="rtl" align="right">

**۴. قاعده تصمیم پسین بیشینه (MAP Rule):**

</div>

$$\widehat{y}=\arg\max_{c\in C}\left[\ln P(c)+\ln P(z\mid c)\right]$$

<div dir="rtl" align="right">

(در صورت تساوی، کلاسی که از نظر الفبایی مقدم است انتخاب می‌شود).

### ۳. فرمت خروجی (Output Format)

برنامه شما باید دقیقاً ۴ خط در خروجی استاندارد (`sys.stdout`) چاپ کند:

&#x2067;•&nbsp;**خط اول:** تعداد $k$ مقدار ویژه برتر به ترتیب نزولی، با ۴ رقم اعشار و جداشده با فاصله (مثال: `2.8826 1.8569`).&#x2069;

&#x2067;•&nbsp;**خط دوم:** درصد واریانس تجمعی توضیح داده شده توسط این $k$ مؤلفه، با ۲ رقم اعشار و علامت `%` (مثال: `98.74%`).&#x2069;

&#x2067;•&nbsp;**خط سوم:** خطای بازسازی (MSRE) بر روی داده‌های آموزش، با ۶ رقم اعشار (مثال: `0.012604`).&#x2069;

&#x2067;•&nbsp;**خط چهارم:** برچسب‌های پیش‌بینی‌شده برای داده‌های تست با طبقه‌بند بیز ساده که با فاصله از هم جدا شده‌اند (مثال: `STAR QSO`).&#x2069;

### ۴. مثال نمونه (Sample Test)

ورودی نمونه (`stdin`):

</div>

```text
6 4 2 2
10.5 2.3 100.1 0.05
12.1 3.1 105.4 0.12
15.4 1.8 98.2 0.89
18.2 4.5 112.0 1.25
11.0 2.9 102.3 0.08
16.8 2.1 95.0 0.95
STAR STAR QSO GALAXY STAR QSO
11.2 2.5 101.0 0.07
17.0 2.0 96.5 1.01
```

<div dir="rtl" align="right">

خروجی نمونه (`stdout`):

</div>

```text
2.8826 1.8569
98.74%
0.012604
STAR QSO
```

<div dir="rtl" align="right">

### ۵. کد قالب (`starter_code.py`)

برای سهولت شما و جلوگیری از پیچیدگی‌های غیرضروری، ساختار کلاس‌ها و توابع در `starter_code.py` آماده شده است:

۱. **کلاس `CustomPCA`:**

&#x2067;•&nbsp;متد `fit(X)`: محاسبه ماتریس کوواریانس، قطری‌سازی ژاکوبی و استخراج بردارهای ویژه برتر.&#x2069;

&#x2067;•&nbsp;متد `transform(X)`: تصویر ماتریس داده بر روی بردارهای ویژه برتر ($Z=X\cdot W$).&#x2069;

&#x2067;•&nbsp;متد `inverse_transform(Z)`: بازسازی ماتریس داده از فضای فشرده ($\widehat{X}=Z\cdot W^T$).&#x2069;

۲. **تابع `standardize(X_train, X_test)`:**

&#x2067;•&nbsp;استانداردسازی دوبه‌دوی ویژگی‌ها بر مبنای پارامترهای مجموعه آموزش.&#x2069;

۳. **کلاس `GaussianNaiveBayes`:**

&#x2067;•&nbsp;متد `fit(X, y)`: محاسبه احتمال‌های پیشین `self.priors`، بردار میانگین‌ها `self.means` و بردار واریانس‌ها `self.variances`.&#x2069;

&#x2067;•&nbsp;متد `calculate_log_likelihood(x, c)`: محاسبه مجموع لگاریتم چگالی‌های نرمال به ازای کلاس $c$.&#x2069;

&#x2067;•&nbsp;متد `predict_one(x)`: محاسبه نمره پسین $\ln P(c)+\ln P(x\mid c)$ و انتخاب برچسب بهینه با قانون آرگومان بیشینه.&#x2069;

&#x2067;•&nbsp;متد `predict(X)`: اعمال پیش‌بینی روی تمامی بردارهای آزمون.&#x2069;

۴. **تابع کمکی `classify_naive_bayes(Z_train, y_train, Z_test, epsilon)`:**

&#x2067;•&nbsp;ساخت نمونه از کلاس بیز ساده، آموزش آن روی فضای فشرده آموزش و استخراج پیش‌بینی‌های نمونه‌های آزمون.&#x2069;

۵. **تابع `main()`:**

&#x2067;•&nbsp;دریافت ورودی‌ها از `sys.stdin`، هماهنگی اجرای مراحل خط‌لوله، محاسبه خطای بازسازی، درصد واریانس و چاپ خروجی‌های چهارگانه.&#x2069;

</div>

```text
"""
starter_code.py – Project Starlight: Online Judge Starter Code
=========================================================================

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
    """Principal Component Analysis implemented from scratch using only t ⟦…⟧

    Parameters
    ----------
    n_components : int
        Number of principal components to retain (k).
    """

    def __init__(self, n_components: int):
        self.n_components = n_components
        self.eigenvalues = []       # Top k eigenvalues (descending)
        self.components = []        # Projection matrix W of shape (D, k) ⟦…⟧
        self.all_eigenvalues = []   # All D eigenvalues (descending)

    def fit(self, X: list[list[float]]):
        """Fit PCA on standardized data matrix X of shape (N, D).

        Steps to implement:
        1. Compute the D x D sample covariance matrix C with Bessel's cor ⟦…⟧
              C[j][m] = (1 / (N - 1)) * sum(X[i][j] * X[i][m] for i in ra ⟦…⟧
        2. Perform eigen-decomposition of real symmetric matrix C using t ⟦…⟧
           eigenvalue algorithm (or power iteration with deflation).
        3. Sort eigenvalues and their corresponding eigenvectors in DESCE ⟦…⟧
              lambda_1 >= lambda_2 >= ... >= lambda_D
        4. Store top k eigenvalues in self.eigenvalues.
        5. Form the projection matrix W (shape D x k) from the top k eige ⟦…⟧
        6. Store all D sorted eigenvalues in self.all_eigenvalues.
        """
        N = len(X)
        D = len(X[0])

        # TODO: Step 1 – Compute D x D sample covariance matrix
        cov = [[0.0 for _ in range(D)] for _ in range(D)]
        # <your code here>

        # TODO: Step 2 & 3 – Eigen-decomposition & descending sort
        # Hint: Use the Jacobi eigenvalue algorithm for symmetric matrice ⟦…⟧
        # <your code here>

        # TODO: Step 4, 5, 6 – Populate self.eigenvalues, self.components ⟦…⟧
        raise NotImplementedError("CustomPCA.fit() is not yet implemented ⟦…⟧

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        """Project data onto the top k principal components:
              Z = X @ W   (shape N x k)
           where Z[i][m] = sum(X[i][j] * W[j][m] for j in range(D))
        """
        # TODO: Implement projection onto top k eigenvectors
        raise NotImplementedError("CustomPCA.transform() is not yet imple ⟦…⟧

    def inverse_transform(self, Z: list[list[float]]) -> list[list[float] ⟦…⟧
        """Reconstruct standardized data from the k principal components: ⟦…⟧
              X_recon = Z @ W.T   (shape N x D)
           where X_recon[i][j] = sum(Z[i][m] * W[j][m] for m in range(k)) ⟦…⟧
        """
        # TODO: Implement reconstruction from reduced space
        raise NotImplementedError("CustomPCA.inverse_transform() is not y ⟦…⟧


def standardize(
    X_train: list[list[float]],
    X_test: list[list[float]]
) -> tuple[list[list[float]], list[list[float]]]:
    """Standardize features to zero mean and unit variance using training ⟦…⟧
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

    # TODO: Compute training mean (mu_j) and population standard deviatio ⟦…⟧
    #   mu_j = sum(X_train[i][j] for i in range(N_train)) / N_train
    #   variance_j = sum((X_train[i][j] - mu_j)^2 for i in range(N_train) ⟦…⟧
    #   sigma_j = sqrt(variance_j) if variance_j > 1e-12 else 1.0
    # Apply (val - mu_j) / sigma_j to both X_train and X_test.
    raise NotImplementedError("standardize() is not yet implemented.")


class GaussianNaiveBayes:
    """Gaussian Naive Bayes classifier implemented from scratch using onl ⟦…⟧

    Parameters
    ----------
    epsilon : float
        Variance smoothing coefficient added to prevent division by zero  ⟦…⟧
    """

    def __init__(self, epsilon: float = 1e-9):
        self.epsilon = epsilon
        self.classes = []           # Sorted unique class labels (e.g. [' ⟦…⟧
        self.priors = {}            # Class prior probabilities P(c) = N_ ⟦…⟧
        self.means = {}             # Class feature mean vectors mu_c of  ⟦…⟧
        self.variances = {}         # Class feature variance vectors sigm ⟦…⟧

    def fit(self, X: list[list[float]], y: list[str]):
        """Fit Gaussian Naive Bayes on training representations (Z_train, ⟦…⟧
        Parameters
        ----------
        X : list[list[float]] of shape (N_train, k)
            Feature representations (e.g. projected PCA components).
        y : list[str] of length N_train
            Ground truth class labels ('STAR', 'GALAXY', 'QSO').

        Steps to implement:
        1. Identify unique classes in sorted order: self.classes = sorted ⟦…⟧
        2. For each class c in self.classes:
           a. Calculate prior probability: P(c) = (number of samples with ⟦…⟧
           b. For each feature dimension m (0 <= m < k):
              - Compute sample mean mu_{c, m}
              - Compute sample variance sigma_{c, m}^2 = (1 / N_c) * sum( ⟦…⟧
        """
        N = len(X)
        k = len(X[0])
        self.classes = sorted(list(set(y)))

        # TODO: Populate self.priors, self.means, self.variances for each ⟦…⟧
        # <your code here>
        raise NotImplementedError("GaussianNaiveBayes.fit() is not yet im ⟦…⟧

    def calculate_log_likelihood(self, x: list[float], c: str) -> float:
        """Calculate the Gaussian log-likelihood ln P(x | c) for a featur ⟦…⟧

              ln P(x | c) = sum_{m=0}^{k-1} [ -0.5 * ln(2 * pi * sigma_{c ⟦…⟧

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
        # TODO: Compute and return the log-likelihood sum over all k dime ⟦…⟧
        # <your code here>
        raise NotImplementedError("GaussianNaiveBayes.calculate_log_likel ⟦…⟧

    def predict_one(self, x: list[float]) -> str:
        """Predict the class label for a single query vector x using the  ⟦…⟧

              c* = argmax_{c in classes} [ ln P(c) + ln P(x | c) ]

        Tie-breaking: In case of equal scores, select the class that come ⟦…⟧
        """
        # TODO: Evaluate posterior log score for each class and return th ⟦…⟧
        # <your code here>
        raise NotImplementedError("GaussianNaiveBayes.predict_one() is no ⟦…⟧

    def predict(self, X: list[list[float]]) -> list[str]:
        """Predict class labels for a batch of query vectors X of shape ( ⟦…⟧
        return [self.predict_one(x) for x in X]


def classify_naive_bayes(
    Z_train: list[list[float]],
    y_train: list[str],
    Z_test: list[list[float]],
    epsilon: float = 1e-9
) -> list[str]:
    """Predefined helper function to train and predict using Gaussian Nai ⟦…⟧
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
        sum((X_train_std[i][j] - X_recon_std[i][j]) ** 2 for j in range(D ⟦…⟧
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

    # Line 2: Cumulative explained variance ratio (percentage, 2 decimal  ⟦…⟧
    print(f"{cum_var_pct:.2f}%")

    # Line 3: Training reconstruction MSRE (6 decimal places)
    print(f"{msre:.6f}")

    # Line 4: Predicted labels for test queries
    print(" ".join(predictions))


if __name__ == "__main__":
    main()
```

<div dir="rtl" align="right">

## بخش دوم: مستندسازی، گزارش فنی و تحلیل نتایج

### زیرچالش دوم: مستندسازی، گزارش فنی و تحلیل نتایج (بررسی دستی)

صرفِ عبور موفق از تست‌های سیستم داوری آنلاین برای یک متخصص علوم داده کافی نیست؛ توانایی استدلال ریاضی، تحلیل رفتاری مؤلفه‌ها، تفسیر فیزیکی نتایج و درک روابط میان روش‌های یادگیری آماری از اهمیت فوق‌العاده‌ای برخوردار است. در این بخش، گزارش‌های تحلیلی به صورت دستی توسط دستیار آموزشی (TA) بررسی و نمره‌دهی خواهند شد.

این تحلیل‌ها باید بر روی داده‌های کامل و پاکسازی‌شده نجومی SDSS17 انجام پذیرند:

&#x2067;•&nbsp;[Stellar Classification Dataset - SDSS17 on Kaggle](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17)&#x2069;

### ۱. ساختار و محتوای گزارش فنی (Technical Report)

شما موظفید یک گزارش جامع، ساختاریافته و با قالب علمی (حداکثر در ۱۰ صفحه) تهیه نمایید. این گزارش باید شامل سرفصل‌های مشخص زیر باشد:

#### ۱. توجیه ریاضی و ارتباط الگوریتمی PCA با بیز ساده (Gaussian Naive Bayes)

&#x2067;•&nbsp;تشریح گام‌به‌گام عملیات جبر خطی پیاده‌سازی‌شده در الگوریتم PCA (کوواریانس، بسل، تجزیه مقادیر ویژه و تصویر متعامد).&#x2069;

&#x2067;•&nbsp;**بررسی فرضیه استقلال شرطی بیز ساده در فضای PCA در مقایسه با فضای خام:** فرض بنیادین الگوریتم بیز ساده این است که ویژگی‌ها به شرط کلاس، از یکدیگر مستقل هستند (&#x2069;

</div>

$$P(z_1,\ldots,z_k\mid c)=\prod_{m=1}^k P(z_m\mid c)$$

<div dir="rtl" align="right">

). در فضای اولیه مشاهدات تلسکوپ (باندهای فوتومتری $u,g,r,i,z$)، همبستگی‌های خطی بسیار شدیدی میان طول موج‌های نوری وجود دارد. تحلیل کنید که عمل قطری‌سازی ماتریس کوواریانس توسط PCA و انتقال به مختصات متعامد چه اثری بر تضعیف همبستگی ویژگی‌ها و بهبود کارایی مدل بیز ساده می‌گذارد.

#### ۲. تحلیل واریانس و نمودار Scree Plot

&#x2067;•&nbsp;با استفاده از داده‌های تمیزشده SDSS17، نمودار واریانس تجمعی توضیح‌داده‌شده (Cumulative Explained Variance) و نمودار Scree Plot را بر حسب تعداد مؤلفه‌های اصلی ($k$) رسم کنید.&#x2069;

&#x2067;•&nbsp;تحلیل کنید که در یک ایستگاه ماهواره‌ای با محدودیت پهنای باند و منابع پردازشی، کدام مقدار $k$ (نقطه زانو یا آرنج - Elbow Point) بهترین نقطه موازنه میان حفظ سیگنال‌های اطلاعاتی و فشرده‌سازی ابعاد به حساب می‌آید.&#x2069;

#### ۳. تحلیل بارگذاری مؤلفه‌ها (Component Loading Analysis)

&#x2067;•&nbsp;ضرایب بردارهای ویژه را تحلیل کنید و نشان دهید هر یک از ویژگی‌های فیزیکی تلسکوپ (نظیر باندهای نوری فوتومتری $u,g,r,i,z$، زاویه‌های مختصات آسمانی و پارامتر انتقال به سرخ `redshift`) چه نقشی در شکل‌گیری مؤلفه اصلی اول (PC1) و دوم (PC2) ایفا می‌کنند.&#x2069;

&#x2067;•&nbsp;نمایش بصری بارگذاری ویژگی‌ها در قالب نمودارهای استاندارد نظیر Heatmap یا Biplot.&#x2069;

#### ۴. تحلیل موازنه دقت و خطای بازسازی در طبقه‌بندی بیز ساده (Trade-off Analysis)

&#x2067;•&nbsp;با تغییر مقدار $k$ از ۱ تا ۸ (بُعد کامل)، رفتار خطای بازسازی (MSRE) و معیارهای ارزیابی طبقه‌بند بیز ساده (Accuracy، Macro-F1 و ماتریس درهم‌ریختگی Confusion Matrix) را مورد مقایسه و رسم نمودار قرار دهید.&#x2069;

&#x2067;•&nbsp;بررسی کنید که اثر احتمالات پیشین (Class Priors) در رده‌بندی اجرام کمیاب‌تر (نظیر کوازارها نسبت به ستارگان) چگونه ظاهر می‌شود و در حالت فشرده‌سازی حداکثری ($k=1$) کدام جرم آسمانی بیشترین افت دقت را تجربه می‌کند.&#x2069;

### ۲. اقلام تحویلی و ضوابط ارزیابی

&#x2067;•&nbsp;**فرمت تحویل:** یک فایل با فرمت PDF و با نام `report.pdf` در سامانه کوئرا.&#x2069;

&#x2067;•&nbsp;**معیارهای نمره‌دهی:** نمره این بخش مستقیماً بر اساس صحت استدلال‌های ریاضی، عمق بینش علمی، شفافیت نگارش و کیفیت نمودارهای ارائه‌شده تعیین می‌گردد. هرگونه کپی‌برداری مشمول نمره صفر در کل پروژه خواهد بود.&#x2069;

</div>

---

<div dir="rtl" align="right">

## راهنمای اجرا و تحویل مخزن (محتوای پیشین README)

این بخش جدا از صورت‌مسئله است و راهنمای قبلی مخزن را حفظ می‌کند.

</div>

# Project Starlight — v1.2.1

پروژه دانشگاهی PCA و Gaussian Naive Bayes روی داده‌های SDSS17.

نسخه 1.2.1 فقط قالب توضیحات فارسی را راست‌چین و راست‌به‌چپ می‌کند. ۲۹ سلول کد، الگوریتم‌ها، نتایج و فایل گزارش بدون تغییر هستند. نسخه محاسباتی 1.2.0 است.

## اجرا

1. فایل [Starlight.ipynb](Starlight.ipynb) و دیتاست اصلی `archive.zip` (بدون استخراج) را در یک پوشه قرار دهید.
2. در Anaconda Prompt محیط `starlight` را فعال کنید و از همان پوشه Jupyter را اجرا کنید:

```cmd
conda activate starlight
jupyter notebook
```

اگر وابستگی‌ها هنوز نصب نشده‌اند، ابتدا `python -m pip install -r requirements.txt` را در محیط Python 3.13 اجرا کنید.
3. فایل Starlight.ipynb را باز کنید و سلول‌ها را با Shift+Enter به‌ترتیب اجرا کنید. تمام کدها، جدول‌ها و شش نمودار در همین Notebook هستند. هیچ اسکریپت یا پوشه دیگری برای محاسبات لازم نیست.

## به‌روزرسانی

اگر پروژه با Git clone دریافت شده است، پیش از به‌روزرسانی Notebook باز را ذخیره کنید و ببندید. برای حفظ ویرایش‌ها و خروجی‌های محلی، از آن یک کپی جداگانه تهیه کنید. از ریشه مخزن ابتدا `git status --short` و در صورت تمیز بودن فایل‌های tracked، `git pull --ff-only` را اجرا کنید. اگر Git تعارض یا تغییر محلی گزارش کرد، فایل‌ها را به زور بازنویسی نکنید. پس از Pull، Notebook را دوباره باز کنید. فایل archive.zip محلی و محیط Conda حفظ می‌شوند.

## تحویل

<div dir="rtl" align="right">

&#x2067;•&nbsp;[report.pdf](report.pdf): گزارش فارسی ۸ صفحه‌ای اجرای مرجع.&#x2069;

&#x2067;•&nbsp;برای بخش داوری، در آخرین سلول Notebook مقدار `EXPORT_QUERA = True` را تنظیم کنید، Notebook را ذخیره کنید و سلول را اجرا کنید. فایل مستقل `starter_code.py` از سلول‌های دارای برچسب quera تولید می‌شود. حالت پیش‌فرض False است و فقط خروجی نمونه را کنترل می‌کند.&#x2069;

&#x2067;•&nbsp;فایل خام داده و فایل داوری تولیدشده در مخزن قرار نمی‌گیرند.&#x2069;

</div>

## نتایج و آزمون

نسخه 1.2.0 با Python 3.13.5، NumPy 2.3.5، pandas 2.2.3، scikit-learn 1.8.0 و matplotlib 3.10.8 اجرا شد. ۲۹ سلول کد و شش خروجی نموداری در کرنل تازه بررسی شدند. ۹۹٬۹۹۹ رکورد معتبر، تقسیم گروهی یکسان، معیارهای هر هشت k، ماتریس‌های درهم‌ریختگی هر دو prior و مدل پایه با اجرای مرجع تطبیق دارند. ۳۱ آزمون اصلی روی فایل داوری استخراج‌شده موفق شدند. نمونه چهارخطی Quera نیز مطابقت دارد؛ داوری رسمی و اجرای Windows هنوز تأیید نشده است.

نسخه پیشین با اسکریپت‌ها، آزمون‌ها، نتایج و منابع گزارش در [تاریخچه Git](https://github.com/KingriderHossein/Project-Starlight/tree/3cf23857d8bd7725fc1daaa639d1db2a8b740e82) حفظ شده است. فایل PDF بدون تغییر منتقل شده است.
