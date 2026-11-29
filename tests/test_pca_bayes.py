"""B03-B10 tests, independent reference invariants and exact I/O."""
import ast
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path
from submission.starter_code import (sample_covariance, jacobi_eigen, CustomPCA,
    reconstruction_error, GaussianNaiveBayes, standardize, classify_naive_bayes)
from test_input_standardization import SAMPLE

SUBMISSION = Path(__file__).resolve().parents[1] / 'submission' / 'starter_code.py'

class TestPCA(unittest.TestCase):
    def test_covariance_bessel(self):
        self.assertEqual(sample_covariance([[-1, -1], [1, 1]]), [[2, 2], [2, 2]])

    def test_covariance_singleton(self):
        self.assertEqual(sample_covariance([[0, 0]]), [[0, 0], [0, 0]])

    def test_known_eigenpairs(self):
        values, v = jacobi_eigen([[2., 1.], [1., 2.]])
        self.assertAlmostEqual(min(values), 1)
        self.assertAlmostEqual(max(values), 3)
        for j, lam in enumerate(values):
            self.assertAlmostEqual(2*v[0][j]+v[1][j], lam*v[0][j])
            self.assertAlmostEqual(v[0][j]+2*v[1][j], lam*v[1][j])

    def test_random_symmetric_residual_and_orthogonality(self):
        rng = random.Random(31)
        for d in (1, 2, 4, 8, 16):
            with self.subTest(d=d):
                a = [[0.0]*d for _ in range(d)]
                for i in range(d):
                    for j in range(i,d):
                        a[i][j] = a[j][i] = rng.uniform(-3,3)
                vals, v = jacobi_eigen(a)
                for i in range(d):
                    for j in range(d):
                        self.assertAlmostEqual(sum(a[i][m]*v[m][j] for m in range(d)), vals[j]*v[i][j], places=9)
                        self.assertAlmostEqual(sum(v[m][i]*v[m][j] for m in range(d)), float(i==j), places=10)

    def test_zero_matrix(self):
        values, v = jacobi_eigen([[0.,0.],[0.,0.]])
        self.assertEqual(values, [0.,0.])
        self.assertEqual(v, [[1.,0.],[0.,1.]])

    def test_pca_order_and_full_reconstruction(self):
        x, _ = standardize([[1,3,5],[4,2,9],[5,7,0],[2,1,3]], [])
        pca = CustomPCA(3).fit(x)
        self.assertEqual(pca.eigenvalues, sorted(pca.eigenvalues, reverse=True))
        self.assertLess(reconstruction_error(x,pca.inverse_transform(pca.transform(x))), 1e-20)
        self.assertAlmostEqual(sum(pca.all_eigenvalues), 4)

    def test_msre_spectral_identity(self):
        x, _ = standardize([[1,3,5],[4,2,9],[5,7,0],[2,1,3]], [])
        for k in (1,2,3):
            p = CustomPCA(k).fit(x)
            self.assertAlmostEqual(reconstruction_error(x,p.inverse_transform(p.transform(x))),
                                   sum(p.all_eigenvalues[k:])*3/12, places=10)
            self.assertEqual(len(p.transform(x)[0]),k)
            self.assertEqual(len(p.inverse_transform(p.transform(x))[0]),3)

    def test_all_constant_and_empty_projection(self):
        p = CustomPCA(1).fit([[0,0],[0,0]])
        self.assertEqual(p.all_eigenvalues,[0.,0.])
        self.assertEqual(p.transform([]),[])

class TestBayes(unittest.TestCase):
    def test_population_prior_mean_variance(self):
        nb = GaussianNaiveBayes().fit([[0],[2],[10]],['STAR','STAR','QSO'])
        self.assertAlmostEqual(nb.priors['STAR'],2/3)
        self.assertEqual(nb.means['STAR'],[1.0])
        self.assertEqual(nb.variances['STAR'],[1+1e-9])
        self.assertEqual(nb.variances['QSO'],[1e-9])

    def test_log_likelihood(self):
        nb = GaussianNaiveBayes().fit([[0],[2]],['STAR','STAR'])
        self.assertAlmostEqual(nb.calculate_log_likelihood([1.], 'STAR'),-.5*math.log(2*math.pi*(1+1e-9)))

    def test_alphabetical_tie(self):
        nb = GaussianNaiveBayes().fit([[1],[1],[1]],['STAR','QSO','GALAXY'])
        self.assertEqual(nb.predict_one([1]),'GALAXY')

    def test_prior_effect(self):
        nb = GaussianNaiveBayes().fit([[1],[1],[1]],['STAR','QSO','STAR'])
        self.assertEqual(nb.predict_one([1]),'STAR')

    def test_classification(self):
        self.assertEqual(classify_naive_bayes([[0],[1],[10],[11]],['STAR','STAR','QSO','QSO'],[[.5],[10.5]]),['STAR','QSO'])

class TestJudge(unittest.TestCase):
    def run_judge(self, data):
        return subprocess.run([sys.executable,str(SUBMISSION)],input=data,text=True,check=True,capture_output=True).stdout

    def test_sample_exact(self):
        self.assertEqual(self.run_judge(SAMPLE), '2.8826 1.8569\n98.74%\n0.012604\nSTAR QSO\n')

    def test_constant_and_tie(self):
        self.assertEqual(self.run_judge('2 1 1 1 3 3 STAR QSO 99'), '0.0000\n0.00%\n0.000000\nQSO\n')

    def test_singleton_extension(self):
        self.assertEqual(self.run_judge('1 1 1 1 2 STAR 5'), '0.0000\n0.00%\n0.000000\nSTAR\n')

    def test_empty_input_and_test_set(self):
        self.assertEqual(self.run_judge(''), '')
        self.assertEqual(self.run_judge('2 1 1 0 1 3 STAR QSO'), '2.0000\n100.00%\n0.000000\n\n')

    def test_allowed_imports(self):
        tree = ast.parse(SUBMISSION.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                self.assertTrue(all(n.name in {'math','sys','collections'} for n in node.names))
            elif isinstance(node,ast.ImportFrom):
                self.assertIn(node.module,{'math','sys','collections'})

if __name__ == '__main__':
    unittest.main()
