import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from models.distill_wrapper import (
    DistillationTrainer,
    decoupled_kd_loss,
)
from training.train_teacher import (
    EMA,
    _create_teacher_optimizer,
    _make_criterion,
    _optimizer_scope_lrs,
    evaluate,
)
from training.distill_student import fine_tune_student_ce


class ModelHeadTests(unittest.TestCase):
    def test_classifier_is_dropout_then_linear(self):
        model = WeatherEfficientNet(
            model_name="efficientnet_b0",
            num_classes=6,
            pretrained=False,
        )

        self.assertEqual(len(model.classifier), 2)
        self.assertIsInstance(model.classifier[0], nn.Dropout)
        self.assertEqual(model.classifier[0].p, 0.2)
        self.assertIsInstance(model.classifier[1], nn.Linear)
        self.assertEqual(model.classifier[1].in_features, model.num_features)
        self.assertEqual(model.classifier[1].out_features, 6)

    def test_selected_teacher_and_student_expose_common_kd_stages(self):
        teacher = WeatherEfficientNet(
            model_name="convnext_small.fb_in22k_ft_in1k_384",
            num_classes=6,
            pretrained=False,
        )
        student = WeatherEfficientNet(
            model_name="mobilenetv4_conv_medium.e500_r256_in1k",
            num_classes=6,
            pretrained=False,
        )

        teacher_reductions = {
            stage["reduction"]
            for stage in teacher.get_stage_info()
        }
        student_reductions = {
            stage["reduction"]
            for stage in student.get_stage_info()
        }
        self.assertTrue({8, 16, 32}.issubset(teacher_reductions))
        self.assertTrue({8, 16, 32}.issubset(student_reductions))

    def test_cross_architecture_distillation_alignment(self):
        teacher = WeatherEfficientNet(
            model_name="convnext_small.fb_in22k_ft_in1k_384",
            num_classes=6,
            pretrained=False,
        )
        student = WeatherEfficientNet(
            model_name="mobilenetv4_conv_medium.e500_r256_in1k",
            num_classes=6,
            pretrained=False,
        )
        cfg = {
            "fp16": False,
            "amp_dtype": None,
            "use_grad_scaler": False,
            "student_img_size": 32,
            "kd_feature_reductions": [8, 16, 32],
        }
        trainer = DistillationTrainer(
            teacher,
            student,
            torch.device("cpu"),
            cfg=cfg,
            class_names=[
                "cloudy",
                "foggy",
                "rainy",
                "snowy",
                "sunny",
                "thundery",
            ],
        )
        teacher.eval()
        student.eval()

        teacher_images = torch.randn(1, 3, 64, 64)
        student_images = trainer._student_images(teacher_images)
        with torch.no_grad():
            _, teacher_features = teacher(
                teacher_images,
                return_features=True,
            )
            _, student_features = student(
                student_images,
                return_features=True,
            )
        teacher_list, student_list = trainer._aligned_features(
            teacher_features,
            student_features,
        )
        feature_loss = trainer.feature_loss(student_list, teacher_list)

        self.assertEqual(student_images.shape[-2:], (32, 32))
        self.assertEqual(len(teacher_list), 3)
        self.assertTrue(torch.isfinite(feature_loss))


class TeacherOptimizerTests(unittest.TestCase):
    def test_differential_lr_and_weight_decay_groups(self):
        model = nn.Module()
        model.backbone = nn.Sequential(
            nn.Linear(4, 4),
            nn.LayerNorm(4),
        )
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(4, 2),
        )
        cfg = {
            "teacher_lr": 5e-5,
            "teacher_head_lr": 5e-4,
            "teacher_weight_decay": 1e-4,
        }

        optimizer = _create_teacher_optimizer(cfg, model, lr_scale=0.5)
        groups = {
            group["group_name"]: group
            for group in optimizer.param_groups
        }

        self.assertEqual(_optimizer_scope_lrs(optimizer), {
            "backbone": 2.5e-5,
            "head": 2.5e-4,
        })
        self.assertEqual(groups["backbone_decay"]["weight_decay"], 1e-4)
        self.assertEqual(groups["head_decay"]["weight_decay"], 1e-4)
        self.assertEqual(groups["backbone_no_decay"]["weight_decay"], 0.0)
        self.assertEqual(groups["head_no_decay"]["weight_decay"], 0.0)

        grouped_param_ids = [
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        trainable_param_ids = [
            id(parameter)
            for parameter in model.parameters()
            if parameter.requires_grad
        ]
        self.assertCountEqual(grouped_param_ids, trainable_param_ids)
        self.assertEqual(len(grouped_param_ids), len(set(grouped_param_ids)))


class DKDLossTests(unittest.TestCase):
    def test_identical_logits_have_zero_dkd_loss(self):
        logits = torch.tensor([
            [2.0, 0.5, -1.0],
            [-0.5, 1.0, 2.5],
        ])
        labels = torch.tensor([0, 2])

        loss = decoupled_kd_loss(
            logits,
            logits,
            labels,
            temperature=4.0,
            alpha=1.0,
            beta=8.0,
        )

        self.assertLess(abs(loss.item()), 1e-5)

    def test_dkd_backpropagates_only_to_student(self):
        student_logits = torch.randn(4, 6, requires_grad=True)
        teacher_logits = torch.randn(4, 6, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 3])

        loss = decoupled_kd_loss(
            student_logits,
            teacher_logits,
            labels,
        )
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(student_logits.grad)
        self.assertTrue(torch.isfinite(student_logits.grad).all())
        self.assertIsNone(teacher_logits.grad)

    def test_zero_dkd_scale_reduces_to_cross_entropy(self):
        trainer = object.__new__(DistillationTrainer)
        trainer.cfg = {
            "label_smoothing": 0.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_warmup_epochs": 4,
        }
        student_logits = torch.randn(4, 6)
        teacher_logits = torch.randn(4, 6)
        labels = torch.tensor([0, 1, 2, 3])

        loss = trainer.distillation_loss(
            student_logits,
            teacher_logits,
            labels,
            dkd_scale=0.0,
        )

        torch.testing.assert_close(
            loss,
            nn.functional.cross_entropy(student_logits, labels),
        )
        self.assertEqual(trainer._dkd_scale(1), 0.25)
        self.assertEqual(trainer._dkd_scale(4), 1.0)
        self.assertEqual(trainer._dkd_scale(10), 1.0)


class TrainingTimelineTests(unittest.TestCase):
    def test_teacher_timeline_is_consistent(self):
        self.assertEqual(CONFIG["teacher_epochs"], 20)
        self.assertEqual(CONFIG["teacher_warmup_epochs"], 2)
        self.assertLess(
            CONFIG["teacher_warmup_epochs"],
            CONFIG["teacher_epochs"],
        )

    def test_student_timeline_is_consistent(self):
        self.assertEqual(CONFIG["kd_epochs"], 20)
        self.assertEqual(CONFIG["kd_lr_warmup_epochs"], 2)
        self.assertEqual(CONFIG["dkd_warmup_epochs"], 4)
        self.assertEqual(CONFIG["student_ce_finetune_epochs"], 5)
        self.assertEqual(CONFIG["student_ce_finetune_lr"], 1e-5)
        self.assertEqual(
            CONFIG["distilled_ckpt"],
            "results/checkpoints/distill/student_distilled_best.pth",
        )
        self.assertEqual(CONFIG["student_ckpt"], "results/student_best.pth")
        self.assertLess(
            CONFIG["kd_lr_warmup_epochs"],
            CONFIG["kd_epochs"],
        )
        self.assertLessEqual(
            CONFIG["dkd_warmup_epochs"],
            CONFIG["kd_epochs"],
        )


class StudentCEFineTuneTests(unittest.TestCase):
    def test_lower_ce_scores_preserve_distilled_baseline(self):
        model = nn.Linear(2, 2)
        baseline_state = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        loader = DataLoader(
            TensorDataset(
                torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                torch.tensor([0, 1]),
            ),
            batch_size=2,
        )
        baseline_metrics = {
            "f1_macro": 0.8,
            "accuracy": 80.0,
            "objective_loss": 0.5,
        }
        lower_metrics = {
            "f1_macro": 0.7,
            "accuracy": 70.0,
            "objective_loss": 0.6,
        }

        with TemporaryDirectory() as temp_dir:
            distilled_path = Path(temp_dir) / "distilled.pth"
            final_path = Path(temp_dir) / "student_best.pth"
            torch.save(baseline_state, distilled_path)
            cfg = {
                "distilled_ckpt": str(distilled_path),
                "student_ckpt": str(final_path),
                "student_ce_finetune_epochs": 2,
                "student_ce_finetune_lr": 1e-3,
                "kd_weight_decay": 0.0,
                "fp16": False,
                "use_grad_scaler": False,
                "use_channels_last": False,
                "grad_clip_max_norm": 1.0,
                "use_tb": False,
                "log_interval": 1,
            }
            with patch(
                "training.distill_student.evaluate",
                side_effect=[
                    baseline_metrics,
                    lower_metrics,
                    lower_metrics,
                ],
            ):
                fine_tune_student_ce(
                    model,
                    loader,
                    loader,
                    torch.device("cpu"),
                    ["a", "b"],
                    cfg,
                )

            final_state = torch.load(
                final_path,
                map_location="cpu",
                weights_only=True,
            )
            for name, expected in baseline_state.items():
                torch.testing.assert_close(model.state_dict()[name], expected)
                torch.testing.assert_close(final_state[name], expected)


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

    def test_criterion_is_cross_entropy(self):
        criterion = _make_criterion(
            {"label_smoothing": 0.0},
            self.device,
        )

        self.assertIsInstance(criterion, nn.CrossEntropyLoss)
        self.assertEqual(criterion.label_smoothing, 0.0)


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

        self.assertEqual(metrics["accuracy"], 100.0)
        self.assertEqual(metrics["f1_macro"], 1.0)


if __name__ == "__main__":
    unittest.main()
