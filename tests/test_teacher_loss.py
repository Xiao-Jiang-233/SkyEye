import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import CONFIG
from models.weather_classifier import WeatherClassifier
from models.distill_wrapper import (
    DistillationTrainer,
    decoupled_kd_loss,
)
from training.train_teacher import (
    EMA,
    _create_teacher_optimizer,
    _create_teacher_scheduler,
    _get_num_layer_for_convnext,
    _make_criterion,
    _normalize_param_name,
    evaluate,
)


class ModelHeadTests(unittest.TestCase):
    def test_head_is_gap_norm_then_fc(self):
        """V2 结构：forward_head = GAP → 预训练 LayerNorm → Linear(init×0.001)"""
        model = WeatherClassifier(
            model_name=CONFIG["student_model"],
            num_classes=4,
            pretrained=False,
        )
        head = model.backbone.head
        # 头结构包含 pool + norm + fc
        self.assertTrue(hasattr(head, "fc") or hasattr(head, "head"))
        fc = getattr(head, "fc", getattr(head, "head", None))
        self.assertIsInstance(fc, nn.Linear)
        self.assertEqual(fc.out_features, 4)
        # head init: truncated normal × 0.001 → weight std ≈ 2e-5
        self.assertLess(fc.weight.std().item(), 5e-5)
        # bias 应为 0
        if fc.bias is not None:
            self.assertEqual(fc.bias.abs().max().item(), 0.0)

    def test_selected_teacher_and_student_expose_common_kd_stages(self):
        teacher = WeatherClassifier(
            model_name=CONFIG["teacher_model"],
            num_classes=6,
            pretrained=False,
        )
        student = WeatherClassifier(
            model_name=CONFIG["student_model"],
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
        teacher = WeatherClassifier(
            model_name=CONFIG["teacher_model"],
            num_classes=6,
            pretrained=False,
        )
        student = WeatherClassifier(
            model_name=CONFIG["student_model"],
            num_classes=6,
            pretrained=False,
        )
        cfg = {
            "fp16": False,
            "amp_dtype": None,
            "use_grad_scaler": False,
            "student_img_size": 384,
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
    def test_llrd_full_convnext_v2_base_head_groups(self):
        """验证 LLRD 正确分离 head_fc_weight / head_fc_bias / head_norm。"""
        model = WeatherClassifier(
            model_name=CONFIG["teacher_model"],
            num_classes=CONFIG["num_classes"],
            pretrained=False,
            drop_path_rate=CONFIG.get("teacher_drop_path_rate", 0.1),
        )
        optimizer = _create_teacher_optimizer(CONFIG, model)
        groups = {g["group_name"]: g for g in optimizer.param_groups}

        # head 组必须独立存在
        self.assertIn("head_fc_weight", groups)
        self.assertIn("head_fc_bias", groups)
        self.assertIn("head_norm", groups)

        hw = groups["head_fc_weight"]
        self.assertEqual(hw["lr"], 1.5e-4)
        self.assertEqual(hw["weight_decay"], 0.05)
        self.assertEqual(len(hw["params"]), 1)

        hb = groups["head_fc_bias"]
        self.assertEqual(hb["lr"], 1.5e-4)
        self.assertEqual(hb["weight_decay"], 0.0)
        self.assertEqual(len(hb["params"]), 1)

        hn = groups["head_norm"]
        self.assertEqual(hn["lr"], 3e-5)
        self.assertEqual(hn["weight_decay"], 0.0)
        self.assertEqual(len(hn["params"]), 2)

    def test_llrd_stem_and_top_layer_lr(self):
        """stem lr = 3e-5 × 0.6^12 ≈ 6.53e-8; layer_0 = 3e-5"""
        model = WeatherClassifier(
            model_name=CONFIG["teacher_model"],
            num_classes=CONFIG["num_classes"],
            pretrained=False,
        )
        optimizer = _create_teacher_optimizer(CONFIG, model)
        groups = {g["group_name"]: g for g in optimizer.param_groups}

        layer_0 = groups["layer_0_decay"]
        self.assertAlmostEqual(layer_0["lr"], 3e-5, delta=1e-10)

        layer_12 = groups["layer_12_decay"]
        expected_stem_lr = 3e-5 * (0.6 ** 12)
        self.assertAlmostEqual(layer_12["lr"], expected_stem_lr, delta=1e-12)
        self.assertEqual(len(layer_12["params"]), 1)

        layer_12_nd = groups["layer_12_no_decay"]
        self.assertEqual(len(layer_12_nd["params"]), 3)

    def test_llrd_lr_monotonic_from_output_to_input(self):
        """backbone LR 从输出端到输入端单调递减。"""
        model = WeatherClassifier(
            model_name=CONFIG["teacher_model"],
            num_classes=CONFIG["num_classes"],
            pretrained=False,
        )
        optimizer = _create_teacher_optimizer(CONFIG, model)
        layer_lrs = []
        for g in optimizer.param_groups:
            name = g["group_name"]
            if name.startswith("layer_") and name.endswith("_decay"):
                layer_lrs.append((int(name.split("_")[1]), g["lr"]))
        layer_lrs.sort()
        lrs = [lr for _, lr in layer_lrs]
        for i in range(1, len(lrs)):
            self.assertGreater(lrs[i - 1], lrs[i],
                               f"LR not monotonic: layer[{i-1}]={lrs[i-1]:.2e} <= layer[{i}]={lrs[i]:.2e}")

    def test_llrd_no_duplicate_no_missing_params(self):
        """每个可训练参数恰好在 optimizer 中出现一次。"""
        model = WeatherClassifier(
            model_name=CONFIG["teacher_model"],
            num_classes=CONFIG["num_classes"],
            pretrained=False,
        )
        optimizer = _create_teacher_optimizer(CONFIG, model)

        grouped_ids = [
            id(p) for g in optimizer.param_groups for p in g["params"]]
        model_ids = [id(p) for p in model.parameters() if p.requires_grad]
        self.assertCountEqual(grouped_ids, model_ids)
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))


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
        self.assertEqual(
            CONFIG["distilled_ckpt"],
            "results/student_best.pth",
        )
        self.assertLess(
            CONFIG["kd_lr_warmup_epochs"],
            CONFIG["kd_epochs"],
        )
        self.assertLessEqual(
            CONFIG["dkd_warmup_epochs"],
            CONFIG["kd_epochs"],
        )




class ParameterNameNormalizationTests(unittest.TestCase):
    def test_strips_backbone_prefix(self):
        self.assertEqual(
            _normalize_param_name("backbone.head.fc.weight"),
            "head.fc.weight")

    def test_strips_module_backbone_prefix(self):
        self.assertEqual(
            _normalize_param_name("module.backbone.head.fc.bias"),
            "head.fc.bias")

    def test_strips_orig_mod_backbone_prefix(self):
        self.assertEqual(
            _normalize_param_name("_orig_mod.backbone.head.norm.weight"),
            "head.norm.weight")

    def test_strips_backbone_from_stem(self):
        self.assertEqual(
            _normalize_param_name("backbone.stem.0.weight"),
            "stem.0.weight")

    def test_strips_backbone_from_stages(self):
        self.assertEqual(
            _normalize_param_name("backbone.stages.3.blocks.0.mlp.fc1.weight"),
            "stages.3.blocks.0.mlp.fc1.weight")

    def test_handles_stacked_prefixes(self):
        self.assertEqual(
            _normalize_param_name("module.backbone.stages.2.blocks.26.mlp.fc1.weight"),
            "stages.2.blocks.26.mlp.fc1.weight")


class LayerIndexAssignmentTests(unittest.TestCase):
    def test_head_fc_is_head(self):
        _, is_head = _get_num_layer_for_convnext("head.fc.weight")
        self.assertTrue(is_head)

    def test_head_norm_is_head(self):
        _, is_head = _get_num_layer_for_convnext("head.norm.weight")
        self.assertTrue(is_head)

    def test_stage4_is_layer0(self):
        layer_idx, is_head = _get_num_layer_for_convnext(
            "stages.3.blocks.0.mlp.fc1.weight")
        self.assertEqual(layer_idx, 0)
        self.assertFalse(is_head)

    def test_stage3_block0_is_layer9(self):
        layer_idx, _ = _get_num_layer_for_convnext(
            "stages.2.blocks.0.mlp.fc1.weight")
        self.assertEqual(layer_idx, 9)

    def test_stage3_block26_is_layer1(self):
        layer_idx, _ = _get_num_layer_for_convnext(
            "stages.2.blocks.26.mlp.fc1.weight")
        self.assertEqual(layer_idx, 1)

    def test_stem_is_layer12(self):
        layer_idx, is_head = _get_num_layer_for_convnext("stem.0.weight")
        self.assertEqual(layer_idx, 12)
        self.assertFalse(is_head)


class TeacherSchedulerTests(unittest.TestCase):
    def test_20_epoch_batch8_has_4250_steps_per_epoch(self):
        """20 epoch × batch 8 → 34000 / 8 = 4250 steps/epoch"""
        steps_per_epoch = 4250
        total_ep = CONFIG["teacher_epochs"]
        warmup_ep = CONFIG["teacher_warmup_epochs"]

        self.assertEqual(total_ep, 20)
        self.assertEqual(warmup_ep, 2)

        total_steps = total_ep * steps_per_epoch
        warmup_steps = warmup_ep * steps_per_epoch
        cosine_steps = total_steps - warmup_steps

        self.assertEqual(total_steps, 85000)
        self.assertEqual(warmup_steps, 8500)
        self.assertEqual(cosine_steps, 76500)

        min_lr = CONFIG["teacher_min_lr"]
        base_lr = CONFIG["teacher_lr"]
        ratio = min_lr / base_lr
        # ratio ≈ 0.0333
        self.assertAlmostEqual(ratio, 0.0333, delta=0.001)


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
