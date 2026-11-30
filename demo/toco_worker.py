"""Isolated worker process for ToCo ViT + SAM ViT-L + Recall Guard inference.

Runs in its own Python process to avoid package-name collisions (`model`, `utils`,
`datasets`, `segment_anything`) with the ResNet-101 / DeepLabV3 branches in `demo/app.py`.
Communicates over stdin/stdout using one JSON line per message.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time
import warnings
from pathlib import Path

from PIL import Image
import numpy as np
import torch.nn.functional as F


def _encode_mask_png_b64(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(mask, dtype=np.uint8), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: toco_worker.py <toco_package_dir>\n")
        return 2

    package_dir = Path(sys.argv[1]).resolve()
    real_stdout = sys.stdout
    # Keep JSON protocol stdout clean and avoid verbose timm/vit warnings.
    sys.stdout = sys.stderr
    warnings.filterwarnings("ignore")

    try:
        sys.path.insert(0, str(package_dir))
        from vit_pipeline import ViTSegmentationPipeline  # noqa: E402

        t0 = time.perf_counter()
        pipe = ViTSegmentationPipeline(device="cuda", package_dir=package_dir)
        last_cam_holder = {"main": None}
        orig_multi_scale_cam2 = pipe.multi_scale_cam2

        def _capturing_multi_scale_cam2(model, inputs, scales):
            main_cam, aux_cam = orig_multi_scale_cam2(model, inputs, scales)
            last_cam_holder["main"] = main_cam.detach().cpu()
            return main_cam, aux_cam

        pipe.multi_scale_cam2 = _capturing_multi_scale_cam2
        load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception as exc:
        real_stdout.write(json.dumps({"status": "error", "error": str(exc)}) + "\n")
        real_stdout.flush()
        return 1

    real_stdout.write(json.dumps({"status": "ready", "load_ms": load_ms}) + "\n")
    real_stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            image_path = req["image_path"]
            t_start = time.perf_counter()
            last_cam_holder["main"] = None
            res = pipe.predict(image_path)
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

            cam_map_b64 = None
            if last_cam_holder["main"] is not None:
                h, w = res["cam"].shape[:2]
                up = F.interpolate(
                    last_cam_holder["main"], size=(h, w), mode="bilinear", align_corners=False
                )[0]
                chosen_idx = [cid - 1 for cid in res["class_ids"]]
                combined_cam = up[chosen_idx].max(dim=0).values.numpy()
                cam_u8 = np.clip(combined_cam * 255.0, 0.0, 255.0).round().astype(np.uint8)
                cam_map_b64 = _encode_mask_png_b64(cam_u8)

            payload = {
                "ok": True,
                "class_ids": res["class_ids"],
                "classes": res["classes"],
                "decisions": res["decisions"],
                "cam_map_b64": cam_map_b64,
                "cam_b64": _encode_mask_png_b64(res["cam"]),
                "sam_score_b64": _encode_mask_png_b64(res["sam_score"]),
                "recall_guard_b64": _encode_mask_png_b64(res["recall_guard"]),
                "elapsed_ms": elapsed_ms,
            }
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}

        real_stdout.write(json.dumps(payload) + "\n")
        real_stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
