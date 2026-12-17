from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/core"))
sys.path.insert(0, str(ROOT / "code/part3"))
sys.path.insert(0, str(ROOT / "code/part3/code"))
sys.path.insert(0, str(ROOT / "code/part4/code"))

from eas_physics import MOXArray
from eas_pinn_part3 import part3 as part3_entry
from eas_pinn_part4 import FourierPINN, physics_residual_autograd
import eas_pinn


class TestEASPublicAPIs(unittest.TestCase):
    def test_mox_simulate_shape_and_finite(self):
        model = MOXArray(
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            tau_up_init=np.array([2.0, 2.0]),
            tau_down_init=np.array([3.0, 3.0]),
        )
        y = model.simulate(
            torch.zeros(2),
            torch.tensor([0.0, 0.2, 0.4, 0.2]),
            torch.tensor([0.0, 0.1, 0.1, 0.0]),
            dt=1.0,
        )
        self.assertEqual(tuple(y.shape), (4, 2))
        self.assertTrue(torch.isfinite(y).all().item())

    def test_mox_residual_matches_equation_and_keeps_gradient(self):
        model = MOXArray(
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
        )
        p = {
            "g0": torch.tensor([0.1, 0.2]),
            "kX": torch.tensor([0.5, 0.7]),
            "kE": torch.tensor([0.2, 0.3]),
            "beta": torch.tensor([1.0, 1.1]),
            "tau_up": torch.tensor([2.0, 3.0]),
            "tau_down": torch.tensor([4.0, 5.0]),
        }
        cx = torch.tensor([0.2, 0.4], requires_grad=True)
        ce = torch.tensor([0.1, 0.3], requires_grad=True)
        y = torch.tensor([[0.2, 0.3], [0.25, 0.35]])
        ydot = torch.tensor([[0.01, -0.02], [0.03, 0.04]])
        residual = model.residual(cx, ce, y, ydot, parameters=p)
        self.assertEqual(tuple(residual.shape), (2, 2))
        arg = 1 + p["kX"][None, :] * cx[:, None] + p["kE"][None, :] * ce[:, None]
        y_eq = p["g0"][None, :] + p["beta"][None, :] * torch.log(arg.clamp_min(0.05))
        tau = torch.where(y_eq >= y, p["tau_up"][None, :], p["tau_down"][None, :])
        expected = ydot - (y_eq - y) / tau
        self.assertTrue(torch.allclose(residual, expected, atol=1e-7))
        residual.square().mean().backward()
        self.assertIsNotNone(cx.grad)
        self.assertIsNotNone(ce.grad)

    def test_part3_entry_points_are_exposed(self):
        self.assertTrue(callable(part3_entry))
        self.assertTrue(callable(eas_pinn.part3))
        with self.assertRaises(ValueError):
            eas_pinn.part3(ROOT / "code/part3", "unknown_dataset")

    def test_part4_uses_autograd_and_backpropagates(self):
        model = FourierPINN(
            duration_s=300.0,
            frequencies_hz=[0.075],
            y_mean=np.zeros(16, dtype=np.float32),
            k_init=np.ones(16, dtype=np.float32),
            tau_min=0.2,
            width=8,
        )
        t = torch.linspace(0.0, 1.0, 6).reshape(-1, 1)
        residual, yhat, u = physics_residual_autograd(model, t)
        self.assertEqual(tuple(residual.shape), (6, 16))
        self.assertEqual(tuple(yhat.shape), (6, 16))
        self.assertEqual(tuple(u.shape), (6, 1))
        residual.square().mean().backward()
        self.assertIsNotNone(model.net[0].weight.grad)
        self.assertTrue(torch.isfinite(model.net[0].weight.grad).all().item())


if __name__ == "__main__":
    unittest.main(verbosity=2)
