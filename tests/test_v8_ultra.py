"""CPU-only unit tests for M33 v8 Ultra upgrades (EoMT wrapper, per-class Ensemble, v8 configs, semantic hood filter)."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from m33.core.config import load_config
from m33.core.ego_filter import detect_semantic_hood_reflection
from m33.inference.engine import (
    InferenceEngine,
    discover_models,
    render_overlay,
    render_split_comparison,
)
from m33.models.loader import EomtSemanticWrapper
from m33.models.tta import resolve_ms_tta_scales
from m33.training.trainer import apply_backbone_freeze, build_optimizer


class _FakeEomtModel(nn.Module):
    def __init__(self, image_size=64, num_queries=6, num_labels=150):
        super().__init__()
        self.config = SimpleNamespace(image_size=image_size, num_labels=num_labels, no_object_weight=0.1)
        self.embeddings = nn.Linear(8, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])
        self.class_predictor = nn.Linear(8, num_labels + 1)
        self.mask_head = nn.Linear(8, 8)
        self.criterion = SimpleNamespace(empty_weight=torch.ones(num_labels + 1), num_classes=num_labels)
        self.criterion.register_buffer = lambda name, t: setattr(self.criterion, name, t)
        self.num_queries = num_queries

    def forward(self, pixel_values):
        b, _, h, w = pixel_values.shape
        qh, qw = max(4, h // 4), max(4, w // 4)
        # Touch trainable params so backward works
        seed = self.class_predictor(self.layers[-1](torch.zeros(b, self.num_queries, 8, device=pixel_values.device)))
        masks = torch.zeros(b, self.num_queries, qh, qw, device=pixel_values.device) + pixel_values[:, :1, :qh, :qw] * 0.01
        return SimpleNamespace(class_queries_logits=seed, masks_queries_logits=masks)


class TestV8UltraContracts(unittest.TestCase):
    def test_v8_configs_and_catalog_discovery(self):
        cfg_eomt = load_config("configs/v8_eomt_large_1024.json")
        cfg_d3 = load_config("configs/v8_eomt_dinov3_large_512.json")
        self.assertEqual(cfg_eomt["model"]["input_size"], [704, 1280])
        self.assertEqual(cfg_eomt["model"]["train_crop_size"], [1024, 1024])
        self.assertEqual(cfg_d3["model"]["train_crop_size"], [512, 512])

        specs = discover_models(include_unavailable=True)
        keys = [s.key for s in specs]
        self.assertEqual(keys[0], "v8_ultra_5fam")
        for expected in ("v8_ultra_5fam", "v8_eomt_large_1024", "v8_eomt_dinov3_large", "v8_dinov2_large", "v8_segformer_b5", "v8_convnext_large"):
            self.assertIn(expected, keys)
        ult = specs[0]
        self.assertGreater(ult.miou_tta or 0.0, 0.70)
        self.assertGreater(ult.miou_single or 0.0, 0.70)

    def test_eomt_wrapper_adapts_head_2tile_eval_and_freeze(self):
        inner = _FakeEomtModel(image_size=64, num_queries=6, num_labels=150)
        wrapper = EomtSemanticWrapper(inner, eomt_kind="eomt_dinov3")
        self.assertEqual(wrapper.eomt.class_predictor.out_features, 20)
        self.assertEqual(wrapper.eomt.criterion.empty_weight.shape[0], 20)

        frozen = apply_backbone_freeze(wrapper, freeze_eomt_blocks=2)
        self.assertGreater(frozen, 0)
        self.assertFalse(next(wrapper.eomt.embeddings.parameters()).requires_grad)
        self.assertFalse(next(wrapper.eomt.layers[1].parameters()).requires_grad)
        self.assertTrue(next(wrapper.eomt.layers[2].parameters()).requires_grad)

        opt = build_optimizer(wrapper, lr=1e-4, head_mult=5.0, weight_decay=0.01)
        gnames = {g["group_name"]: g for g in opt.param_groups}
        self.assertAlmostEqual(gnames["head_decay"]["lr"], 5e-4, places=9)

        wrapper.eval()
        # 16:9 eval triggers 2-tile aspect-preserving sliding window
        out = wrapper(torch.randn(1, 3, 64, 112))
        self.assertEqual(out.logits.shape[1], 19)
        self.assertGreater(out.logits.shape[3], out.logits.shape[2])

    def test_custom_tta_scales_resolution(self):
        fake_ens = SimpleNamespace(tta_scales=[(576, 1024), (704, 1280)])
        self.assertEqual(resolve_ms_tta_scales(fake_ens, (576, 1024)), [(576, 1024), (704, 1280)])

    def test_semantic_hood_reflection_severs_tall_side_truck(self):
        h, w = 180, 320
        pred = np.zeros((h, w), dtype=np.uint8)  # road everywhere
        # Tall parked truck on left margin x=0..35 extending above 65% height (y=40..170)
        pred[40:170, 0:35] = 14
        # Reflective car hood arch strictly below 65% (y=135..179, x=35..280)
        pred[135:180, 35:280] = 13
        hood = detect_semantic_hood_reflection(pred)
        # Center hood must be detected; upper part of parked truck on left must stay untouched
        self.assertTrue(hood[155, 160])
        self.assertFalse(hood[80, 15])

    def test_spotlight_and_split_curtain_and_lightweight_cache_pinning(self):
        rgb = np.full((80, 120, 3), 180, dtype=np.uint8)
        mask = np.zeros((80, 120), dtype=np.uint8)
        mask[:, 60:] = 13  # car on right half
        ov_spot = np.asarray(render_overlay(rgb, mask, opacity=0.5, spotlight_class=13))
        # Non-selected road pixels on left are dimmed (< 80), spotlighted car pixels stay vivid
        self.assertLess(int(ov_spot[40, 20].mean()), 80)
        self.assertGreater(int(ov_spot[40, 90, 2]), 100)

        left = np.full((80, 120, 3), 30, dtype=np.uint8)
        right = np.full((80, 120, 3), 210, dtype=np.uint8)
        comp = np.asarray(render_split_comparison(left, right, split_ratio=0.5, left_label="A", right_label="B"))
        self.assertEqual(comp.shape, (80, 120, 3))
        self.assertLess(int(comp[60, 15].mean()), 60)
        self.assertGreater(int(comp[60, 105].mean()), 180)

        # Tiny <=20M baseline stays resident even when loading heavy 5-family ensemble
        eng = InferenceEngine(device="cpu", max_cached_models=2)
        eng._cache["baseline_segformer_b0"] = nn.Identity()
        eng._lru.append("baseline_segformer_b0")
        eng._cache["v8_dinov2_large"] = nn.Identity()
        eng._lru.append("v8_dinov2_large")
        eng._evict_if_needed("v8_ultra_5fam")
        self.assertIn("baseline_segformer_b0", eng._cache)
        self.assertNotIn("v8_dinov2_large", eng._cache)


if __name__ == "__main__":
    unittest.main()
