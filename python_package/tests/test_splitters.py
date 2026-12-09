"""scikit-learn splitters as the folds of CV-TMLE-A and CV-TMLE-B."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold, KFold, ShuffleSplit, StratifiedKFold

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle import CVTMLEA, CVTMLEB  # noqa: E402
from missing_tmle.cross_fitting import make_folds  # noqa: E402


def simulate(n=600, seed=3):
    rng = np.random.default_rng(seed)
    L_O = rng.normal(size=(n, 2))
    L_M = rng.normal(size=(n, 2))
    A = rng.binomial(1, expit(0.3 * L_O[:, 0])).astype(float)
    Y = rng.binomial(1, expit(-0.2 + 0.5 * A + 0.3 * L_M[:, 0])).astype(float)
    L_M[rng.random(n) < 0.2, 0] = np.nan
    L_M[rng.random(n) < 0.2, 1] = np.nan
    A[rng.random(n) < 0.1] = np.nan
    return Y, A, L_O, L_M


class SplitterTests(unittest.TestCase):
    def test_kfold_gives_its_own_test_folds(self):
        labels = make_folds(10, KFold(5))
        np.testing.assert_array_equal(labels, np.repeat(np.arange(5), 2))

    def test_splitter_matches_the_same_labels_as_an_array(self):
        data = simulate()
        splitter = StratifiedKFold(4, shuffle=True, random_state=0)
        for method in (CVTMLEA, CVTMLEB):
            with self.subTest(method=method.__name__):
                result = method(*data, [0, 1], folds=splitter, return_intermediates=True)
                again = method(*data, [0, 1], folds=result['folds'])
                np.testing.assert_allclose(result['estimates'], again)
                self.assertEqual(result['folds'].max(), 3)

    def test_group_kfold_keeps_clusters_together(self):
        data = simulate()
        groups = np.arange(len(data[0])) // 6
        result = CVTMLEA(*data, [0, 1], folds=GroupKFold(5), groups=groups,
                         return_intermediates=True)
        for group in np.unique(groups):
            self.assertEqual(np.unique(result['folds'][groups == group]).size, 1)

    def test_rejects_splits_that_do_not_partition_the_rows(self):
        with self.assertRaisesRegex(ValueError, 'more than one test fold|left some rows out'):
            make_folds(50, ShuffleSplit(3, test_size=0.2, random_state=0))
        with self.assertRaisesRegex(ValueError, 'groups is used only'):
            make_folds(50, 5, groups=np.zeros(50))


if __name__ == '__main__':
    unittest.main()
