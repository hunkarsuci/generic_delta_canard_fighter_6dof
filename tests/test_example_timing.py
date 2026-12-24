"""Unit tests for example time bookkeeping with stubbed dynamics."""

import numpy as np
import pytest
from examples import compare_controllers as example


@pytest.mark.parametrize(
    "duration, expected",
    [
        (0.0, [0.0]),
        (0.2, [0.0, 0.2]),
        (1.0, [0.0, 0.3, 0.6, 0.9, 1.0]),
        (0.6, [0.0, 0.3, 0.6]),
    ],
)
def test_example_time_grid(monkeypatch, duration, expected):
    class Controller:
        def step(self, state):
            return np.zeros(5)

    class Actuators:
        def step(self, command, dt):
            return command

    monkeypatch.setattr(
        example, "aircraft_dynamics", lambda t, x, *args: np.ones_like(x)
    )
    t, x, _, _ = example.run_closed_loop(
        np.zeros(12),
        Controller(),
        Actuators(),
        duration,
        0.3,
        None,
        None,
        lambda t: 0.0,
    )
    np.testing.assert_allclose(t, expected, atol=1e-12)
    np.testing.assert_allclose(x[:, 0], t, atol=1e-12)
