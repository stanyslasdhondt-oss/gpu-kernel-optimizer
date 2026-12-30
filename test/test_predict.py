import numpy as np
import pandas as pd
import pytest

from predict import get_budget, optimize, predict_runtime


@pytest.mark.parametrize("size, expected", [
    (1000, 5), (5000, 5), (10000, 10), (20000, 20), (40000, 50)
])
def test_recommended_budget(size, expected):
    assert get_budget(size) == expected


def test_predict_runtime(configs):
    df = pd.DataFrame(configs)
    times = predict_runtime(df)
    assert len(times) == len(df)
    assert np.isfinite(times).all()
    assert (times > 0).all()

    # Changing the column order should not change the predictions.
    np.testing.assert_allclose(predict_runtime(df.iloc[:, ::-1]), times)


@pytest.mark.parametrize("budget, expected", [(None, 5), (1, 1), (3, 3), (8, 8)])
def test_optimize(configs, budget, expected):
    df = pd.DataFrame(configs, index=range(100, 108))
    original = df.copy()
    result = optimize(df, budget=budget)

    # Check the actual configurations selected, including their original IDs.
    ranked = original.assign(predicted_runtime=predict_runtime(original))
    ranked = ranked.sort_values("predicted_runtime", kind="stable")
    pd.testing.assert_frame_equal(result, ranked.head(expected), check_exact=False)
    pd.testing.assert_frame_equal(df, original)
