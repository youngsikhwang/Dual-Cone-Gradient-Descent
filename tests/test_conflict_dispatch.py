"""CPU regression for the conflict signal returned by DCGD.step."""

import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcgd import DCGD
from model.Burgers import PINN_Burgers
from model.Helmholtz import PINN_Helmholtz
from model.Klein_Gordon import PINN_Klein_Gordon


class ConflictDispatchTest(unittest.TestCase):
    def run_step(self, variant, opposing, direct):
        p = torch.nn.Parameter(torch.tensor([0.5], dtype=torch.float64))
        optimizer = DCGD(torch.optim.SGD([p], lr=0.1), 1, variant)
        losses = [(2 * p).sum(), ((-3 if opposing else 3) * p).sum()]
        method = getattr(optimizer, f"step_{variant}") if direct else optimizer.step
        flag = method(losses)
        return flag, p.detach().clone(), optimizer.iter

    def test_forwards_antiparallel_conflict_in_all_variants(self):
        for variant in ("center", "avg", "proj"):
            with self.subTest(variant=variant):
                self.assertIs(self.run_step(variant, True, False)[0], True)

    def test_forwards_nonconflict_in_all_variants(self):
        for variant in ("center", "avg", "proj"):
            with self.subTest(variant=variant):
                self.assertIs(self.run_step(variant, False, False)[0], False)

    def test_dispatch_preserves_single_update_and_parameter_results(self):
        for variant in ("center", "avg", "proj"):
            for opposing in (True, False):
                with self.subTest(variant=variant, opposing=opposing):
                    _, actual, count = self.run_step(variant, opposing, False)
                    _, expected, _ = self.run_step(variant, opposing, True)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertEqual(count, 1)

    def test_native_pinn_loops_stop_on_conflict(self):
        for model_class in (PINN_Burgers, PINN_Helmholtz, PINN_Klein_Gordon):
            with self.subTest(entrypoint=model_class.__name__):
                model = model_class.__new__(model_class)
                model.dnn = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
                p = model.dnn.weight
                model.optim = "dcgd"
                model.optimizer = DCGD(torch.optim.SGD([p], lr=0.1), 1, "avg")
                model.scheduler = torch.optim.lr_scheduler.StepLR(model.optimizer, 10)
                model.loss_func = lambda: [(2 * p).sum(), (-3 * p).sum()]
                model.best_loss = float("inf")
                model.evaluation = lambda: None
                # Run the genuine loop with known gradients instead of PDE samples.
                model.train(3)
                self.assertEqual(model.optimizer.iter, 1)


if __name__ == "__main__":
    unittest.main()
