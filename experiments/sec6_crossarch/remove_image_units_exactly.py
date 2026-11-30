#!/usr/bin/env python3
"""Preflight or explicitly execute all four protected image-model L1-TV plans.

The caller supplies four independently produced plan/transport roots.  The
runtime loads D_adj only, freezes global Weight calibration and all fits, then
and only then materializes D_test for simultaneous interventions.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from functional_correspondence.experiments.image_exact_removal import (  # noqa: E402
    D1AAdjustmentRuntime,
    D1AL1TVProtectedExecutionUnavailable,
    D1ATestRuntime,
)


class _TwoStageRuntime:
    """Existing exact image-model helpers exposed through distinct protected stages."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.models: dict[str, object] | None = None
        self.shared: tuple[object, object, object, object] | None = None
        self.adjustment_panels: dict[str, tuple[object, object]] = {}
        self.test_panels: dict[str, tuple[object, object]] = {}

    def _imports(self):
        try:
            import timm
            import torch

            from functional_correspondence.experiments.image_models import (
                D1A_ENDPOINTS,
                _d1a_v2_exact_support,
                _d1a_v2_image_tensor,
                _d1a_v2_manifest,
                _d1a_v2_split_rows,
                _load_d1a_endpoint,
            )
        except ImportError as error:
            raise D1AL1TVProtectedExecutionUnavailable("BLOCKED_D1A_RUNTIME_DEPENDENCY") from error
        return (
            timm,
            torch,
            D1A_ENDPOINTS,
            _d1a_v2_exact_support,
            _d1a_v2_image_tensor,
            _d1a_v2_manifest,
            _d1a_v2_split_rows,
            _load_d1a_endpoint,
        )

    def _ensure_models(self) -> tuple[object, ...]:
        if self.shared is not None:
            return self.shared
        (
            timm,
            torch,
            endpoints,
            exact_support,
            image_tensor,
            manifest_loader,
            split_rows,
            load_endpoint,
        ) = self._imports()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            manifest, image_root, class_to_index = manifest_loader(self.root)
            self.models = {
                side: load_endpoint(timm, endpoints[side])
                .to(dtype=torch.float32, device=device)
                .eval()
                for side in ("base", "derivative")
            }
        except Exception as error:
            raise D1AL1TVProtectedExecutionUnavailable("BLOCKED_D1A_PROTECTED_RUNTIME") from error
        self.shared = (torch, exact_support, image_tensor, (manifest, image_root, class_to_index))
        # split_rows is carried as an attribute only after models were safely
        # opened; it does not materialize either protected panel itself.
        self._split_rows = split_rows
        self._device = device
        return self.shared

    def _panel(self, side: str, split: str) -> tuple[object, object]:
        torch, _exact, image_tensor, manifest_data = self._ensure_models()
        manifest, image_root, class_to_index = manifest_data
        item_ids, class_ids = self._split_rows(manifest, split)
        return (
            image_tensor(image_root, item_ids, side).to(device=self._device),
            torch.as_tensor(
                [class_to_index[class_id] for class_id in class_ids],
                dtype=torch.long,
                device=self._device,
            ),
        )

    def materialize_adjustment_runtime(self) -> D1AAdjustmentRuntime:
        for side in ("base", "derivative"):
            self.adjustment_panels[side] = self._panel(side, "D_adj")

        def observed(side: str, atom_id: str, dose: float):
            _torch, exact_support, _image, _manifest = self._ensure_models()
            inputs, labels = self.adjustment_panels[side]
            import numpy as np

            return exact_support(
                self.models[side],
                side,
                "weight",
                (atom_id,),
                np.asarray((dose,), dtype=np.float64),
                inputs,
                labels,
            )

        return D1AAdjustmentRuntime(weight_observed_effect=observed)

    def materialize_test_runtime(self) -> D1ATestRuntime:
        for side in ("base", "derivative"):
            self.test_panels[side] = self._panel(side, "D_test")

        def exact(side: str, level: str, ids: tuple[str, ...], coefficients):
            _torch, exact_support, _image, _manifest = self._ensure_models()
            inputs, labels = self.test_panels[side]
            return exact_support(self.models[side], side, level, ids, coefficients, inputs, labels)

        return D1ATestRuntime(exact_effect=exact)
