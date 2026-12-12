import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from experiments.build_problems import ROOT, build


@pytest.mark.parametrize('dataset', ['beers', 'cancer', 'flights', 'hospital', 'nasa', 'soil'])
def test_raw_inputs_match_published_problem(dataset):
    with threadpool_limits(limits=1):
        rebuilt = build(dataset)
    with np.load(ROOT / 'data/selection' / (dataset + '.npz')) as expected:
        assert set(rebuilt) == set(expected)
        for key in expected:
            np.testing.assert_array_equal(rebuilt[key], expected[key], err_msg=key)
