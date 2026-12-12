"""Test cases for the rule compiler Gamma (thesis section 1.5.5 of the revised proposal).

Gamma turns the 5-class taxonomy K(f) into DiCE arguments for one query:
features_to_vary and permitted_range. The tests check each class, the boundary
values of every range, and finally a property test: counterfactuals drawn
anywhere inside the compiled arguments never violate the taxonomy when
re-checked with the evaluator (violation count must be 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipelines.counterfactual.feature_taxonomy import (
    FEATURE_TAXONOMY,
    Mutability,
    get_features_to_vary_for_query,
    get_permitted_range_for_query,
    set_conditional_disabled,
    set_socioeconomic_proxies_immutable,
)
from src.pipelines.evaluate.per_feature import per_feature_breakdown_one_query

IMMUTABLE = [f for f, s in FEATURE_TAXONOMY.items() if s.mutability == Mutability.IMMUTABLE]
DOWN = [f for f, s in FEATURE_TAXONOMY.items() if s.mutability == Mutability.MONOTONIC_DOWN]
UP = [f for f, s in FEATURE_TAXONOMY.items() if s.mutability == Mutability.MONOTONIC_UP]


@pytest.fixture
def reset_flags():
    yield
    set_conditional_disabled(False)
    set_socioeconomic_proxies_immutable(False)


def _query(**over):
    row = {f: float(np.mean(s.value_range)) for f, s in FEATURE_TAXONOMY.items()}
    for f, s in FEATURE_TAXONOMY.items():
        if s.value_range == (0, 1):
            row[f] = 1.0 if s.mutability == Mutability.MONOTONIC_DOWN else 0.0
    row.update(over)
    return pd.Series(row)


def _random_query(rng):
    row = {}
    for f, s in FEATURE_TAXONOMY.items():
        lo, hi = s.value_range
        row[f] = float(rng.uniform(lo, hi)) if f == "BMI" else float(rng.integers(int(lo), int(hi) + 1))
    return pd.Series(row)


# ---- one test per class -------------------------------------------------------
@pytest.mark.parametrize("f", IMMUTABLE)
def test_immutable_never_varied(f):
    assert f not in get_features_to_vary_for_query(_query())


@pytest.mark.parametrize("f", DOWN)
def test_monotonic_down_may_only_decrease(f):
    q = _query()
    lo, hi = FEATURE_TAXONOMY[f].value_range
    q[f] = hi
    assert f in get_features_to_vary_for_query(q)
    assert get_permitted_range_for_query(q)[f] == [float(lo), float(hi)]


@pytest.mark.parametrize("f", UP)
def test_monotonic_up_may_only_increase(f):
    q = _query()
    lo, hi = FEATURE_TAXONOMY[f].value_range
    q[f] = lo
    assert f in get_features_to_vary_for_query(q)
    assert get_permitted_range_for_query(q)[f] == [float(lo), float(hi)]


def test_bidirectional_bmi_full_range():
    q = _query(BMI=30.0)
    assert "BMI" in get_features_to_vary_for_query(q)
    assert get_permitted_range_for_query(q)["BMI"] == [18.5, 35.0]


def test_conditional_excluded_in_5class():
    assert "DiffWalk" not in get_features_to_vary_for_query(_query(DiffWalk=1.0))


def test_conditional_collapsed_in_4class(reset_flags):
    set_conditional_disabled(True)
    assert "DiffWalk" in get_features_to_vary_for_query(_query(DiffWalk=1.0))
    assert get_permitted_range_for_query(_query(DiffWalk=1.0))["DiffWalk"] == [0.0, 1.0]
    assert "DiffWalk" not in get_features_to_vary_for_query(_query(DiffWalk=0.0))


def test_socioeconomic_proxies_immutable_in_3class(reset_flags):
    set_socioeconomic_proxies_immutable(True)
    ftv = get_features_to_vary_for_query(_query(Income=1.0, Education=1.0, AnyHealthcare=0.0))
    assert not {"Income", "Education", "AnyHealthcare"} & set(ftv)


# ---- boundary cases -----------------------------------------------------------
@pytest.mark.parametrize("f", DOWN)
def test_down_at_lower_bound_is_not_varied(f):
    q = _query()
    q[f] = FEATURE_TAXONOMY[f].value_range[0]
    assert f not in get_features_to_vary_for_query(q)


@pytest.mark.parametrize("f", UP)
def test_up_at_upper_bound_is_not_varied(f):
    q = _query()
    q[f] = FEATURE_TAXONOMY[f].value_range[1]
    assert f not in get_features_to_vary_for_query(q)


@pytest.mark.parametrize("f,val,expected", [
    ("GenHlth", 2.0, [1.0, 2.0]),      # one step above the best value
    ("MentHlth", 1.0, [0.0, 1.0]),
    ("Income", 10.0, [10.0, 11.0]),    # one step below the top category
    ("Education", 5.0, [5.0, 6.0]),
])
def test_one_step_from_bound(f, val, expected):
    q = _query(**{f: val})
    assert f in get_features_to_vary_for_query(q)
    assert get_permitted_range_for_query(q)[f] == expected


def test_every_feature_has_a_range_key():
    q = _query()
    assert set(get_permitted_range_for_query(q)) == set(FEATURE_TAXONOMY)


# ---- property test: re-check counterfactuals drawn inside the compiled arguments ----
def test_compiled_arguments_never_violate_taxonomy():
    rng = np.random.default_rng(20261212)
    n_cf = 0
    for _ in range(500):
        q = _random_query(rng)
        ftv = set(get_features_to_vary_for_query(q))
        rng_map = get_permitted_range_for_query(q)
        rows = []
        for _ in range(5):
            cf = q.copy()
            for f in ftv:
                lo, hi = rng_map[f]
                cf[f] = float(rng.uniform(lo, hi)) if f == "BMI" else float(rng.integers(int(lo), int(hi) + 1))
            rows.append(cf)
        res = per_feature_breakdown_one_query(q, pd.DataFrame(rows))
        for f, st in res.items():
            assert st["n_immutable"] == 0, (f, q[f])
            assert st["n_wrong_dir"] == 0, (f, q[f])
        n_cf += len(rows)
    assert n_cf == 2500
