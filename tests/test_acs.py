import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ottransport.acs import analysis_sample, analysis_sample_all, expansion_group
from ottransport.data import ACS_STATES


def test_expansion_groups_cover_every_state_once():
    groups = pd.Series({s: expansion_group(s) for s in ACS_STATES}).value_counts()
    assert groups.to_dict() == {"treated": 25, "control": 20, "dropped": 6}


def test_analysis_sample_keeps_low_education_citizens_in_kept_states():
    d = pd.DataFrame(dict(year=[2013, 2015, 2015, 2015], state=["ny", "tx", "pa", "tx"], AGEP=[30, 40, 40, 70],
                          CIT=[1, 1, 1, 1], SCHL=[16, 17, 16, 16], PWGTP=1, HICOV=1, HINS1=1, HINS2=2, HINS4=2,
                          ESR=[1, 6, 1, 1], WKHP=[40, None, 40, 40], WAGP=[2e4, 0, 3e4, 3e4]))
    s = analysis_sample(d)
    assert s.state.tolist() == ["ny", "tx"] and s.group.tolist() == ["treated", "control"]
    assert s.worker.tolist() == [1, 0] and s.period.tolist() == [0, 1]



def test_sample_of_everyone_zeroes_the_outcomes_of_non_workers():
    d = pd.DataFrame(dict(year=[2013, 2015, 2015, 2015], state=["ny", "tx", "tx", "tx"], AGEP=[30, 40, 50, 60],
                          CIT=1, SCHL=16, PWGTP=1, HICOV=[1, 2, 1, 1], HINS4=[2, 2, 1, 2], WKHP=[40, None, 20, 30],
                          WKW=[1, None, 3, None], WAGP=[2e4, 0, 5e3, 1e4], SEMP=[0, 0, 1e3, 0]))
    s = analysis_sample_all(d)
    assert s.hours.tolist() == [40, 0, 20] and s.weeks.tolist() == [6, 0, 4]  # the worker missing weeks is dropped
    assert s.earnings.tolist() == [2e4, 0, 6e3] and s.insurance.tolist() == [2, 0, 1]

def test_placebo_cells_use_control_states_only():
    import numpy as np

    from ottransport.acs import group_years

    states = ["ny", "ca", "tx", "fl", "ga", "al"]
    d = pd.DataFrame(dict(state=np.repeat(states, 4), period=np.tile([0, 1], 12),
                          group=np.repeat(["treated", "treated", "control", "control", "control", "control"], 4)))
    c0, c1, t0, t1 = group_years(d, "placebo", np.random.default_rng(0))
    used = set(d.state[np.concatenate([c0, c1, t0, t1])])
    assert used == {"tx", "fl", "ga", "al"} and not set(d.state[c0]) & set(d.state[t0])
    assert (d.period[c1] == 1).all() and (d.period[t0] == 0).all()


def test_flow_prediction_pushes_the_target_rows(monkeypatch):
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import acs_cic

    monkeypatch.setattr(acs_cic, "transport_rows", lambda fit, y, ctx: y)
    Y, q = np.arange(40.0).reshape(20, 2), np.array([17, 3, 11, 5])
    out = acs_cic.predict("flow given x and group", Y, np.ones(20), np.zeros(20, int), np.zeros(20, int), None, q,
                          None, 0, None)
    np.testing.assert_array_equal(out, Y[q])
