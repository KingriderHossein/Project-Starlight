"""Independent tests for B01 and B02 (standard library only)."""

import math
import unittest

from submission.starter_code import parse_input, standardize


SAMPLE = """6 4 2 2
10.5 2.3 100.1 0.05
12.1 3.1 105.4 0.12
15.4 1.8 98.2 0.89
18.2 4.5 112.0 1.25
11.0 2.9 102.3 0.08
16.8 2.1 95.0 0.95
STAR STAR QSO GALAXY STAR QSO
11.2 2.5 101.0 0.07
17.0 2.0 96.5 1.01
"""


class TestInputParsing(unittest.TestCase):
    def test_sample_header(self):
        self.assertEqual(parse_input(SAMPLE)[:4], (6, 4, 2, 2))

    def test_sample_data_and_labels(self):
        _, _, _, _, train, labels, test = parse_input(SAMPLE)
        self.assertEqual(train[0], [10.5, 2.3, 100.1, 0.05])
        self.assertEqual(train[-1], [16.8, 2.1, 95.0, 0.95])
        self.assertEqual(labels, ["STAR", "STAR", "QSO", "GALAXY", "STAR", "QSO"])
        self.assertEqual(test, [[11.2, 2.5, 101.0, 0.07], [17.0, 2.0, 96.5, 1.01]])

    def test_whitespace(self):
        self.assertEqual(parse_input("  2\t1 1 1\n-2\n4\nSTAR QSO\n1e-2  ")[-1], [[0.01]])

    def test_empty_test_set(self):
        self.assertEqual(parse_input("2 1 1 0 1 2 STAR QSO")[-1], [])

    def test_invalid_header(self):
        for text in ("", "2 1 2 0 1 2 STAR QSO", "0 1 1 0", "2 1 1 -1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_input(text)

    def test_incorrect_token_count(self):
        for text in ("2 1 1 1 1 2 STAR QSO", "2 1 1 0 1 2 STAR QSO 3"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_input(text)


class TestStandardization(unittest.TestCase):
    def test_known_population_statistics(self):
        train, test = standardize([[1.0, 10.0], [3.0, 14.0]], [[5.0, 18.0]])
        self.assertEqual(train, [[-1.0, -1.0], [1.0, 1.0]])
        self.assertEqual(test, [[3.0, 3.0]])

    def test_sample_zero_mean_unit_population_variance(self):
        _, _, _, _, train, _, test = parse_input(SAMPLE)
        scaled, _ = standardize(train, test)
        for j in range(4):
            col = [row[j] for row in scaled]
            self.assertAlmostEqual(math.fsum(col) / len(col), 0.0, places=12)
            self.assertAlmostEqual(math.fsum(v * v for v in col) / len(col), 1.0, places=12)

    def test_no_test_leakage(self):
        train = [[1.0], [3.0]]
        a, _ = standardize(train, [[2.0]])
        b, test = standardize(train, [[1000000.0]])
        self.assertEqual(a, b)
        self.assertEqual(test, [[999998.0]])

    def test_constant_training_feature(self):
        train, test = standardize([[0.1, 1.0], [0.1, 3.0], [0.1, 5.0]], [[99.0, 3.0]])
        self.assertEqual([row[0] for row in train], [0.0, 0.0, 0.0])
        self.assertEqual(test, [[0.0, 0.0]])

    def test_small_nonzero_variance(self):
        train, test = standardize([[0.0], [2e-7]], [[3e-7]])
        self.assertAlmostEqual(train[0][0], -1.0)
        self.assertAlmostEqual(train[1][0], 1.0)
        self.assertAlmostEqual(test[0][0], 2.0)

    def test_single_training_sample(self):
        self.assertEqual(standardize([[5.0]], [[7.0]]), ([[0.0]], [[0.0]]))

    def test_empty_test_and_no_mutation(self):
        train = [[1.0], [3.0]]
        self.assertEqual(standardize(train, []), ([[-1.0], [1.0]], []))
        self.assertEqual(train, [[1.0], [3.0]])


if __name__ == "__main__":
    unittest.main()
