import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from training.train_teacher import (
    ConfusionPenaltyLoss,
    EMA,
    FocalLoss,
    _create_classification_criterion,
    evaluate,
)


class TeacherLossStrategyTests(unittest.TestCase):
    def setUp(self):
        self.class_names = [
            "cloudy",
            "foggy",
            "rainy",
            "snowy",
            "sunny",
            "thundery",
        ]
        self.class_counts = np.full(len(self.class_names), 10_000)
        self.device = torch.device("cpu")

    def test_balanced_default_uses_plain_cross_entropy(self):
        criterion = _create_classification_criterion(
            {
                "use_focal_loss": False,
                "label_smoothing": 0.0,
                "per_class_label_smoothing": {},
                "confusion_penalty_weight": 0.0,
            },
            self.class_counts,
            self.class_names,
            self.device,
            include_confusion_penalty=True,
        )

        self.assertIsInstance(criterion, nn.CrossEntropyLoss)
        self.assertEqual(criterion.label_smoothing, 0.0)

    def test_focal_loss_remains_available_by_config(self):
        criterion = _create_classification_criterion(
            {
                "use_focal_loss": True,
                "focal_gamma": 1.5,
                "label_smoothing": 0.0,
                "per_class_label_smoothing": {},
                "confusion_penalty_weight": 0.0,
            },
            self.class_counts,
            self.class_names,
            self.device,
        )

        self.assertIsInstance(criterion, FocalLoss)
        self.assertEqual(criterion.gamma, 1.5)
        torch.testing.assert_close(
            criterion.alpha,
            torch.ones(len(self.class_names)),
        )

    def test_confusion_penalty_is_phase_and_weight_gated(self):
        cfg = {
            "use_focal_loss": False,
            "label_smoothing": 0.0,
            "per_class_label_smoothing": {},
            "confusion_penalty_weight": 0.3,
        }
        phase1 = _create_classification_criterion(
            cfg,
            self.class_counts,
            self.class_names,
            self.device,
            include_confusion_penalty=False,
        )
        phase2 = _create_classification_criterion(
            cfg,
            self.class_counts,
            self.class_names,
            self.device,
            include_confusion_penalty=True,
        )

        self.assertIsInstance(phase1, nn.CrossEntropyLoss)
        self.assertIsInstance(phase2, ConfusionPenaltyLoss)
        cloudy = self.class_names.index("cloudy")
        for source in ("sunny", "rainy", "foggy"):
            source_idx = self.class_names.index(source)
            self.assertEqual(
                phase2.penalty_matrix[source_idx, cloudy].item(),
                1.0,
            )


class EMATests(unittest.TestCase):
    def test_update_uses_configured_decay(self):
        model = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        ema = EMA(model, decay=0.9)

        with torch.no_grad():
            model.weight.fill_(1.0)
        ema.update(model)

        torch.testing.assert_close(
            ema.shadow["weight"],
            torch.full_like(model.weight, 0.1),
        )

    def test_apply_and_restore_preserve_training_weights(self):
        model = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        ema = EMA(model, decay=0.5)

        with torch.no_grad():
            model.weight.fill_(1.0)
        ema.update(model)
        ema.apply_shadow(model)
        torch.testing.assert_close(
            model.weight,
            torch.full_like(model.weight, 0.5),
        )

        ema.restore(model)
        torch.testing.assert_close(
            model.weight,
            torch.ones_like(model.weight),
        )


class EvaluationTests(unittest.TestCase):
    def test_default_config_path_is_valid(self):
        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
        loader = DataLoader(
            TensorDataset(
                torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
                torch.tensor([0, 1]),
            ),
            batch_size=2,
        )

        metrics = evaluate(
            model,
            loader,
            torch.device("cpu"),
            ["class_0", "class_1"],
            criterion=nn.CrossEntropyLoss(),
            cfg=None,
        )

        self.assertEqual(metrics["raw"]["accuracy"], 100.0)
        self.assertEqual(metrics["raw"]["f1_macro"], 1.0)


if __name__ == "__main__":
    unittest.main()
