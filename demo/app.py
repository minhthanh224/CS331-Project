"""Flask web demo for WSSS (ResNet-101 S2C + DeepLabV3 Stage 2 + ToCo ViT)."""
from __future__ import annotations

import argparse
import atexit
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageOps
from torchvision import models, transforms
from torchvision.models.segmentation import deeplabv3_resnet101

# Resolve project root so `src` and `.venv` site-packages are importable from any working directory.
DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VENV_SITE_PACKAGES = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
if VENV_SITE_PACKAGES.is_dir() and str(VENV_SITE_PACKAGES) not in sys.path:
    sys.path.append(str(VENV_SITE_PACKAGES))

from src.cam import compute_cams, gen_cam_pseudo_mask, select_active_classes
from src.constants import IGNORE_INDEX, VOC_CLASSES
from src.dense_CRF import get_dense_crf_mask
from src.engine import normalize_batch
from src.metrics import SegmentationEvaluator
from src.models import load_classifier
from src.sam_utils import SAM_MODEL_SPECS, build_sam_predictor, gen_sam_pseudo_mask
from src.utils import get_device

MAX_IMAGE_SIDE = 1024
CNN_INPUT_SIZE = 448
DEFAULT_S2C_V4_1_CKPT = (
    PROJECT_ROOT
    / "runs"
    / "S2C_v4_1_ProjHead_TrainAug_32x32"
    / "checkpoints"
    / "resnet101_s2c_v4_1"
    / "last.pt"
)
FALLBACK_BASELINE_CKPT = PROJECT_ROOT / "checkpoints" / "resnet101" / "best.pt"
DEFAULT_DEEPLABV3_CKPT = (
    PROJECT_ROOT
    / "runs"
    / "S2C_v4_1_Stage2_DeepLabV3_R101_SAMViTL"
    / "checkpoints"
    / "deeplabv3_r101_best.pt"
)
FALLBACK_DEEPLABV3_CKPT = (
    PROJECT_ROOT
    / "runs"
    / "S2C_v4_1_Stage2_DeepLabV3_R101_SAMViTL"
    / "checkpoints"
    / "deeplabv3_r101_last.pt"
)
DEFAULT_TOCO_DIR = PROJECT_ROOT / "runs" / "CS331_ViT_Demo_Handoff" / "CS331_ViT_Demo"
TOCO_WORKER_SCRIPT = DEMO_DIR / "toco_worker.py"

# High-contrast 21-class palette: index 0 = background, indices 1..20 = VOC_CLASSES.
CLASS_PALETTE: list[tuple[int, int, int]] = [
    (0, 0, 0),        # 0: background
    (239, 68, 68),    # 1: aeroplane
    (34, 197, 94),    # 2: bicycle
    (234, 179, 8),    # 3: bird
    (59, 130, 246),   # 4: boat
    (168, 85, 247),   # 5: bottle
    (6, 182, 212),    # 6: bus
    (249, 115, 22),   # 7: car
    (236, 72, 153),   # 8: cat
    (132, 204, 22),   # 9: chair
    (20, 184, 166),   # 10: cow
    (245, 158, 11),   # 11: diningtable
    (99, 102, 241),   # 12: dog
    (244, 63, 94),    # 13: horse
    (16, 185, 129),   # 14: motorbike
    (56, 189, 248),   # 15: person
    (163, 230, 53),   # 16: pottedplant
    (251, 146, 60),   # 17: sheep
    (192, 132, 252),  # 18: sofa
    (45, 212, 191),   # 19: train
    (250, 204, 21),   # 20: tvmonitor
]

CLASS_PALETTE_NP = np.array(CLASS_PALETTE, dtype=np.uint8)

app = Flask(
    __name__,
    template_folder=str(DEMO_DIR / "templates"),
    static_folder=str(DEMO_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload cap

_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((CNN_INPUT_SIZE, CNN_INPUT_SIZE)),
    transforms.ToTensor(),
])


def _resolve_default_resnet_ckpt() -> Path:
    env_ckpt = os.environ.get("RESNET101_CKPT")
    if env_ckpt:
        return Path(env_ckpt)
    if DEFAULT_S2C_V4_1_CKPT.is_file():
        return DEFAULT_S2C_V4_1_CKPT
    return FALLBACK_BASELINE_CKPT


def _resolve_default_deeplab_ckpt() -> Path:
    env_ckpt = os.environ.get("DEEPLABV3_CKPT")
    if env_ckpt:
        return Path(env_ckpt)
    if DEFAULT_DEEPLABV3_CKPT.is_file():
        return DEFAULT_DEEPLABV3_CKPT
    return FALLBACK_DEEPLABV3_CKPT


def _resolve_toco_python() -> str:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _format_checkpoint_label(checkpoint_path: Path, payload: dict) -> str:
    cfg = payload.get("config") or {}
    version = cfg.get("s2c_pipeline_version")
    variant = payload.get("variant") or cfg.get("variant_tag")
    if version:
        return f"S2C v{version} ({checkpoint_path.name})"
    if variant:
        return f"{variant} ({checkpoint_path.name})"
    return checkpoint_path.name


def _load_resnet101_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    num_classes: int,
) -> tuple[nn.Module, dict]:
    """Load ResNet-101 checkpoint with full support for S2C v4/v5 `layer4_dilation2=True`."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = payload.get("config") or {}
    layer4_stride1 = bool(cfg.get("layer4_stride1", False))
    layer4_dilation2 = bool(cfg.get("layer4_dilation2", False))
    fc_bias = bool(cfg.get("fc_bias", True))

    if layer4_stride1 and layer4_dilation2:
        model = models.resnet101(weights=None, replace_stride_with_dilation=[False, False, True])
        model.fc = nn.Linear(model.fc.in_features, num_classes, bias=fc_bias)
        model.load_state_dict(payload["model_state_dict"])
        model = model.to(device).eval()
    else:
        model = load_classifier(
            model_name="resnet101",
            checkpoint_path=checkpoint_path,
            device=device,
            num_classes=num_classes,
        )

    meta = {
        "checkpoint_label": _format_checkpoint_label(checkpoint_path, payload),
        "variant": payload.get("variant") or cfg.get("variant_tag") or "resnet101",
        "s2c_version": cfg.get("s2c_pipeline_version"),
        "layer4_stride1": layer4_stride1,
        "layer4_dilation2": layer4_dilation2,
        "epoch": payload.get("epoch_in_run") or payload.get("best_epoch"),
    }
    return model, meta


def _load_deeplabv3_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    num_classes: int,
) -> tuple[nn.Module, dict]:
    """Load S2C Stage 2 torchvision DeepLabV3 (ResNet-101, OS=8) checkpoint."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = payload.get("model_state_dict", payload)
    has_aux = any(k.startswith("aux_classifier.") for k in state_dict)
    model = deeplabv3_resnet101(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
        aux_loss=has_aux,
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    meta = {
        "checkpoint": checkpoint_path.name,
        "epoch": payload.get("epoch") or payload.get("best_epoch"),
        "val_mIoU": payload.get("val_mIoU"),
    }
    return model, meta


@torch.inference_mode()
def _predict_deeplab_mask(
    model: nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
    scales: tuple[float, ...] = (1.0,),
    hflip: bool = False,
) -> np.ndarray:
    """Predict native-resolution (H, W) DeepLabV3 mask with optional MS+HFlip TTA."""
    x_norm = normalize_batch(input_tensor)
    orig_h, orig_w = x_norm.shape[-2:]
    amp_enabled = device.type == "cuda"
    accum_probs = None

    for scale in scales:
        s_val = float(scale)
        if abs(s_val - 1.0) < 1e-6:
            x_s = x_norm
        else:
            sh = max(32, int(round(orig_h * s_val)))
            sw = max(32, int(round(orig_w * s_val)))
            x_s = F.interpolate(x_norm, size=(sh, sw), mode="bilinear", align_corners=False)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits_s = model(x_s)["out"]
        probs_s = torch.softmax(logits_s.float(), dim=1)
        probs_s = F.interpolate(probs_s, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        accum_probs = probs_s if accum_probs is None else (accum_probs + probs_s)

        if hflip:
            x_f = torch.flip(x_s, dims=[-1])
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits_f = model(x_f)["out"]
            probs_f = torch.flip(torch.softmax(logits_f.float(), dim=1), dims=[-1])
            probs_f = F.interpolate(probs_f, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            accum_probs = accum_probs + probs_f

    return accum_probs.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def _decode_mask_png_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as im:
        return np.array(im.convert("L"), dtype=np.uint8)


class TocoWorkerClient:
    """Thread-safe lazy client managing the isolated ToCo ViT subprocess."""

    def __init__(self, package_dir: Path) -> None:
        self.package_dir = package_dir
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        atexit.register(self.close)

    def is_ready(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _ensure_started(self) -> None:
        if self.is_ready():
            return
        self.close()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(
            [_resolve_toco_python(), str(TOCO_WORKER_SCRIPT), str(self.package_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            env=env,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            self.close()
            raise RuntimeError("ToCo worker exited during startup")
        info = json.loads(ready_line)
        if info.get("status") != "ready":
            self.close()
            raise RuntimeError(info.get("error") or f"Unexpected ToCo worker startup response: {info}")

    def predict(self, img_u8: np.ndarray) -> dict:
        with self.lock:
            self._ensure_started()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tmp_path = Path(tf.name)
                Image.fromarray(img_u8, mode="RGB").save(tmp_path, format="PNG")
                self.proc.stdin.write(json.dumps({"cmd": "predict", "image_path": str(tmp_path)}) + "\n")
                self.proc.stdin.flush()
                resp_line = self.proc.stdout.readline()
                if not resp_line:
                    self.close()
                    raise RuntimeError("ToCo worker terminated unexpectedly")
                resp = json.loads(resp_line)
                if not resp.get("ok"):
                    raise RuntimeError(resp.get("error", "ToCo inference failed"))
                return resp
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=3)
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()


class ModelBundle:
    """Thread-safe container holding ResNet-101, DeepLabV3, SAM, and ToCo worker."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.device = get_device()
        self.classifier = None
        self.checkpoint_meta: dict = {}
        self.deeplab_model = None
        self.deeplab_meta: dict = {}
        self.deeplab_error: str | None = None
        self.sam_predictor = None
        self.sam_error: str | None = None
        self.resnet_ckpt: Path = _resolve_default_resnet_ckpt()
        self.deeplab_ckpt: Path = _resolve_default_deeplab_ckpt()
        self.sam_model_type: str = os.environ.get("SAM_MODEL_TYPE", "vit_b").strip().lower()
        default_sam_file = SAM_MODEL_SPECS.get(self.sam_model_type, SAM_MODEL_SPECS["vit_b"])[0]
        self.sam_ckpt: Path = Path(
            os.environ.get("SAM_CKPT", PROJECT_ROOT / "checkpoints" / default_sam_file)
        )
        self.toco_dir: Path = Path(os.environ.get("TOCO_DEMO_DIR", DEFAULT_TOCO_DIR))
        self.toco_worker = TocoWorkerClient(self.toco_dir)
        self.toco_available, self.toco_error = self._check_toco_availability()

    def _check_toco_availability(self) -> tuple[bool, str | None]:
        if self.device.type != "cuda":
            return False, "ToCo ViT yêu cầu GPU CUDA"
        required = (
            self.toco_dir / "vit_pipeline.py",
            self.toco_dir / "weights" / "toco_final.pt",
            self.toco_dir / "weights" / "sam_vit_l_0b3195.pth",
        )
        missing = [p.name for p in required if not p.is_file()]
        if missing:
            return False, f"Thiếu file ToCo: {', '.join(missing)}"
        if not TOCO_WORKER_SCRIPT.is_file():
            return False, "Thiếu demo/toco_worker.py"
        return True, None

    def ensure_loaded(self) -> None:
        with self.lock:
            if self.classifier is None:
                if not self.resnet_ckpt.is_file():
                    raise FileNotFoundError(f"Không tìm thấy checkpoint ResNet-101 tại: {self.resnet_ckpt}")
                self.classifier, self.checkpoint_meta = _load_resnet101_checkpoint(
                    checkpoint_path=self.resnet_ckpt,
                    device=self.device,
                    num_classes=len(VOC_CLASSES),
                )

            if self.deeplab_model is None and self.deeplab_error is None:
                if not self.deeplab_ckpt.is_file():
                    self.deeplab_error = f"Không tìm thấy checkpoint DeepLabV3 tại {self.deeplab_ckpt.name}"
                else:
                    try:
                        self.deeplab_model, self.deeplab_meta = _load_deeplabv3_checkpoint(
                            checkpoint_path=self.deeplab_ckpt,
                            device=self.device,
                            num_classes=len(VOC_CLASSES) + 1,
                        )
                    except Exception as exc:
                        self.deeplab_error = str(exc)

            if self.sam_predictor is None and self.sam_error is None:
                if not self.sam_ckpt.is_file():
                    self.sam_error = f"Không tìm thấy checkpoint SAM tại {self.sam_ckpt.name}"
                else:
                    try:
                        self.sam_predictor = build_sam_predictor(
                            self.sam_model_type, self.sam_ckpt, device=self.device
                        )
                    except Exception as exc:  # pragma: no cover - optional dependency fallback
                        self.sam_error = str(exc)


BUNDLE = ModelBundle()


def _rgb_to_data_url(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb, mode="RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _rgba_to_data_url(img_rgba: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgba, mode="RGBA").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _cam_to_heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    cam_u8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _cam_overlay_rgb(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    heat = _cam_to_heatmap_rgb(cam)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heat.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _mask_to_rgba(mask: np.ndarray) -> np.ndarray:
    """Convert (H, W) class index mask into RGBA PNG where background (0) is transparent."""
    safe_mask = np.where((mask >= 0) & (mask < len(CLASS_PALETTE_NP)), mask, 0)
    rgb = CLASS_PALETTE_NP[safe_mask].copy()
    alpha = np.where(safe_mask > 0, 255, 0).astype(np.uint8)
    ignore_pixels = mask == IGNORE_INDEX
    if np.any(ignore_pixels):
        rgb[ignore_pixels] = (203, 213, 225)
        alpha[ignore_pixels] = 255
    return np.dstack([rgb, alpha])


def _load_voc_gt_mask(image_id: str | None, target_size: tuple[int, int]) -> np.ndarray | None:
    """Load VOC2012 SegmentationClass ground-truth mask if image_id exists in dataset."""
    if not image_id or not image_id.replace("_", "").isalnum():
        return None
    gt_path = PROJECT_ROOT / "data" / "VOC2012" / "SegmentationClass" / f"{image_id}.png"
    if not gt_path.is_file():
        return None
    with Image.open(gt_path) as im:
        if im.size != target_size:
            im = im.resize(target_size, resample=Image.Resampling.NEAREST)
        return np.array(im, dtype=np.uint8)


def _eval_against_gt(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    evaluator = SegmentationEvaluator(num_classes=len(VOC_CLASSES) + 1, ignore_index=IGNORE_INDEX)
    evaluator.update(pred_mask, gt_mask)
    res = evaluator.compute()
    fg = res["foreground_mIoU"]
    return {
        "mIoU": round(float(res["mIoU"]) * 100.0, 2),
        "fg_mIoU": round(float(fg) * 100.0, 2) if not np.isnan(fg) else 0.0,
        "pa": round(float(res["pixel_accuracy"]) * 100.0, 2),
    }


def _mask_stats(mask: np.ndarray) -> list[dict]:
    total_pixels = max(1, int(mask.size))
    unique_ids, counts = np.unique(mask, return_counts=True)
    items = []
    for cls_id, cnt in zip(unique_ids.tolist(), counts.tolist()):
        if cls_id == 0 or cls_id > len(VOC_CLASSES):
            continue
        r, g, b = CLASS_PALETTE[cls_id]
        items.append({
            "class_id": cls_id,
            "name": VOC_CLASSES[cls_id - 1],
            "color": f"#{r:02x}{g:02x}{b:02x}",
            "pixel_percent": round(100.0 * cnt / total_pixels, 2),
        })
    items.sort(key=lambda x: x["pixel_percent"], reverse=True)
    return items


def _prepare_pil_image(raw_bytes: bytes) -> Image.Image:
    pil_img = Image.open(io.BytesIO(raw_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = pil_img.size
    max_side = max(w, h)
    if max_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(max_side)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        pil_img = pil_img.resize(new_size, resample=Image.Resampling.BILINEAR)
    return pil_img


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(val: str | None, default: float, lo: float, hi: float) -> float:
    try:
        parsed = float(val) if val is not None else default
    except ValueError:
        return default
    return max(lo, min(hi, parsed))


def _discover_sample_images(limit: int = 6) -> list[dict]:
    voc_img_dir = PROJECT_ROOT / "data" / "VOC2012" / "JPEGImages"
    val_txt = PROJECT_ROOT / "data" / "VOC2012" / "ImageSets" / "Segmentation" / "val.txt"
    if not voc_img_dir.is_dir():
        return []

    sample_ids: list[str] = []
    if val_txt.is_file():
        lines = [line.strip() for line in val_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Pick evenly spaced IDs across val set for diverse scenes.
        if lines:
            step = max(1, len(lines) // limit)
            for idx in range(0, len(lines), step):
                candidate = lines[idx]
                if (voc_img_dir / f"{candidate}.jpg").is_file():
                    sample_ids.append(candidate)
                if len(sample_ids) >= limit:
                    break

    if not sample_ids:
        for p in sorted(voc_img_dir.glob("*.jpg"))[:limit]:
            sample_ids.append(p.stem)

    return [{"id": img_id, "filename": f"{img_id}.jpg", "url": f"/api/samples/{img_id}"} for img_id in sample_ids]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    BUNDLE.ensure_loaded()
    return jsonify({
        "backbone": "resnet101",
        "device": str(BUNDLE.device),
        "checkpoint": BUNDLE.resnet_ckpt.name,
        "checkpoint_label": BUNDLE.checkpoint_meta.get("checkpoint_label", BUNDLE.resnet_ckpt.name),
        "variant": BUNDLE.checkpoint_meta.get("variant", "resnet101"),
        "layer4_stride1": BUNDLE.checkpoint_meta.get("layer4_stride1", False),
        "layer4_dilation2": BUNDLE.checkpoint_meta.get("layer4_dilation2", False),
        "sam_available": BUNDLE.sam_predictor is not None,
        "sam_model_type": BUNDLE.sam_model_type,
        "sam_error": BUNDLE.sam_error,
        "deeplab_available": BUNDLE.deeplab_model is not None,
        "deeplab_checkpoint": BUNDLE.deeplab_ckpt.name,
        "deeplab_error": BUNDLE.deeplab_error,
        "toco_available": BUNDLE.toco_available,
        "toco_ready": BUNDLE.toco_worker.is_ready(),
        "toco_error": BUNDLE.toco_error,
        "classes": list(VOC_CLASSES),
        "max_image_side": MAX_IMAGE_SIDE,
    })


@app.route("/api/samples", methods=["GET"])
def api_samples():
    return jsonify({"samples": _discover_sample_images()})


@app.route("/api/samples/<image_id>", methods=["GET"])
def api_sample_file(image_id: str):
    if not image_id.replace("_", "").isalnum():
        return jsonify({"error": "Invalid sample ID"}), 400
    img_path = PROJECT_ROOT / "data" / "VOC2012" / "JPEGImages" / f"{image_id}.jpg"
    if not img_path.is_file():
        return jsonify({"error": "Sample not found"}), 404
    return send_file(img_path, mimetype="image/jpeg")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "Vui lòng chọn hoặc kéo thả một ảnh."}), 400

    file = request.files["image"]
    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify({"error": "Tệp ảnh rỗng."}), 400

    try:
        pil_img = _prepare_pil_image(raw_bytes)
    except Exception as exc:
        return jsonify({"error": f"Không thể đọc ảnh: {exc}"}), 400

    cam_method = request.form.get("cam_method", "cam").strip().lower()
    if cam_method not in {"cam", "layercam"}:
        cam_method = "cam"
    use_tta = _parse_bool(request.form.get("use_tta"), default=True)
    use_crf = _parse_bool(request.form.get("use_crf"), default=False)
    use_sam = _parse_bool(request.form.get("use_sam"), default=True)
    use_deeplab = _parse_bool(request.form.get("use_deeplab"), default=True)
    use_toco = _parse_bool(request.form.get("use_toco"), default=True)
    cls_threshold = _parse_float(request.form.get("cls_threshold"), 0.38, 0.05, 0.95)
    cam_threshold = _parse_float(request.form.get("cam_threshold"), 0.50, 0.05, 0.9)
    crf_alpha = _parse_float(request.form.get("crf_alpha"), 2.0, 0.5, 10.0)

    BUNDLE.ensure_loaded()
    img_u8 = np.array(pil_img, dtype=np.uint8)
    orig_h, orig_w = img_u8.shape[:2]

    input_tensor = _EVAL_TRANSFORM(pil_img).unsqueeze(0).to(BUNDLE.device)
    native_tensor = transforms.functional.to_tensor(pil_img).unsqueeze(0).to(BUNDLE.device)
    scales = (0.75, 1.0, 1.25) if use_tta else (1.0,)
    deeplab_scales = (0.5, 0.75, 1.0, 1.25, 1.5) if use_tta else (1.0,)
    layers = ("layer2", "layer3", "layer4") if cam_method == "layercam" else None

    timings: dict[str, float] = {}
    t_total_start = time.perf_counter()

    with BUNDLE.lock:
        # 1. Multi-label classification
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = BUNDLE.classifier(normalize_batch(input_tensor))
            probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
        timings["cls_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        passed_threshold = np.where(probs >= cls_threshold)[0]
        fallback_used = len(passed_threshold) == 0
        active_indices = select_active_classes(probs, threshold=cls_threshold)

        # 2. CAM / LayerCAM generation at native/display resolution
        t0 = time.perf_counter()
        cams = compute_cams(
            BUNDLE.classifier,
            input_tensor,
            active_indices,
            method=cam_method,
            target_size=(orig_h, orig_w),
            scales=scales,
            hflip=use_tta,
            layers=layers,
        )
        timings["cam_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 3. Vanilla CAM pseudo-mask
        vanilla_mask = gen_cam_pseudo_mask(cams, active_indices, cam_threshold=cam_threshold)

        # 4. CAM + DenseCRF mask
        crf_mask = None
        if use_crf:
            t0 = time.perf_counter()
            crf_mask = get_dense_crf_mask(
                image_rgb=img_u8,
                cams=cams,
                class_indices=active_indices,
                alpha=crf_alpha,
            )
            timings["crf_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 5. CAM + SAM mask
        sam_mask = None
        if use_sam and BUNDLE.sam_predictor is not None:
            t0 = time.perf_counter()
            sam_low_thr = round(min(0.30, cam_threshold * 0.6), 2)
            sam_bg_thr = round(min(0.10, cam_threshold * 0.2), 2)
            sam_mask = gen_sam_pseudo_mask(
                predictor=BUNDLE.sam_predictor,
                image_rgb=img_u8,
                cams=cams,
                class_indices=active_indices,
                cam_threshold=cam_threshold,
                low_threshold=sam_low_thr,
                bg_threshold=sam_bg_thr,
                use_neg_points=True,
                box_pad=12,
                encode_image=True,
            )
            timings["sam_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 6. S2C Stage 2 DeepLabV3 (ResNet-101)
        deeplab_mask = None
        if use_deeplab and BUNDLE.deeplab_model is not None:
            t0 = time.perf_counter()
            deeplab_mask = _predict_deeplab_mask(
                BUNDLE.deeplab_model,
                native_tensor,
                device=BUNDLE.device,
                scales=deeplab_scales,
                hflip=use_tta,
            )
            timings["deeplab_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # 7. ToCo ViT (DeiT-Base + SAM ViT-L + Recall Guard) in isolated worker process
    toco_payload = None
    toco_error = None
    toco_cam = toco_sam_score = toco_guard = None
    if use_toco and BUNDLE.toco_available:
        t0 = time.perf_counter()
        try:
            toco_raw = BUNDLE.toco_worker.predict(img_u8)
            toco_cam = _decode_mask_png_b64(toco_raw["cam_b64"])
            toco_sam_score = _decode_mask_png_b64(toco_raw["sam_score_b64"])
            toco_guard = _decode_mask_png_b64(toco_raw["recall_guard_b64"])
            toco_cam_overlay_url = None
            if toco_raw.get("cam_map_b64"):
                toco_cam_map = _decode_mask_png_b64(toco_raw["cam_map_b64"]).astype(np.float32) / 255.0
                toco_cam_overlay_url = _rgb_to_data_url(_cam_overlay_rgb(img_u8, toco_cam_map, alpha=0.52))
            timings["toco_ms"] = toco_raw.get("elapsed_ms") or round((time.perf_counter() - t0) * 1000.0, 1)
            toco_payload = {
                "class_ids": toco_raw["class_ids"],
                "classes": toco_raw["classes"],
                "decisions": toco_raw["decisions"],
                "cam_overlay": toco_cam_overlay_url,
                "cam_mask": _rgba_to_data_url(_mask_to_rgba(toco_cam)),
                "sam_score_mask": _rgba_to_data_url(_mask_to_rgba(toco_sam_score)),
                "recall_guard_mask": _rgba_to_data_url(_mask_to_rgba(toco_guard)),
                "legend": _mask_stats(toco_guard),
                "cam_legend": _mask_stats(toco_cam),
            }
        except Exception as exc:
            toco_error = str(exc)

    # 8. Optional VOC Ground Truth lookup + single-image mIoU comparison
    image_id = (request.form.get("image_id") or Path(file.filename or "").stem).strip()
    gt_mask = _load_voc_gt_mask(image_id, target_size=(orig_w, orig_h))
    gt_metrics: dict[str, dict[str, float]] = {}
    if gt_mask is not None:
        gt_metrics["s2c_cam"] = _eval_against_gt(vanilla_mask, gt_mask)
        if sam_mask is not None:
            gt_metrics["s2c_sam"] = _eval_against_gt(sam_mask, gt_mask)
        if deeplab_mask is not None:
            gt_metrics["s2c_deeplab"] = _eval_against_gt(deeplab_mask, gt_mask)
        if toco_cam is not None:
            gt_metrics["toco_cam"] = _eval_against_gt(toco_cam, gt_mask)
        if toco_sam_score is not None:
            gt_metrics["toco_sam_score"] = _eval_against_gt(toco_sam_score, gt_mask)
        if toco_guard is not None:
            gt_metrics["toco_recall_guard"] = _eval_against_gt(toco_guard, gt_mask)

    timings["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 1)

    # Build classification summary sorted by probability descending
    probs_list = []
    active_set = set(active_indices.tolist())
    for idx, cls_name in enumerate(VOC_CLASSES):
        r, g, b = CLASS_PALETTE[idx + 1]
        probs_list.append({
            "class_idx": idx,
            "class_id": idx + 1,
            "name": cls_name,
            "prob": round(float(probs[idx]), 4),
            "active": idx in active_set,
            "above_threshold": bool(probs[idx] >= cls_threshold),
            "color": f"#{r:02x}{g:02x}{b:02x}",
        })
    probs_list.sort(key=lambda item: item["prob"], reverse=True)

    combined_cam = cams.max(axis=0)
    per_class_cams = {
        VOC_CLASSES[int(cls_idx)]: _rgb_to_data_url(_cam_overlay_rgb(img_u8, cams[k], alpha=0.52))
        for k, cls_idx in enumerate(active_indices)
    }

    primary_mask = (
        deeplab_mask
        if deeplab_mask is not None
        else (sam_mask if sam_mask is not None else (crf_mask if crf_mask is not None else vanilla_mask))
    )

    response = {
        "image_size": {"width": orig_w, "height": orig_h},
        "device": str(BUNDLE.device),
        "cam_method": cam_method,
        "fallback_used": fallback_used,
        "probs": probs_list,
        "active_classes": [VOC_CLASSES[int(i)] for i in active_indices],
        "timings": timings,
        "images": {
            "original": _rgb_to_data_url(img_u8),
            "gt_mask": _rgba_to_data_url(_mask_to_rgba(gt_mask)) if gt_mask is not None else None,
            "cam_overlay": _rgb_to_data_url(_cam_overlay_rgb(img_u8, combined_cam, alpha=0.52)),
            "cam_heatmap": _rgb_to_data_url(_cam_to_heatmap_rgb(combined_cam)),
            "per_class_cams": per_class_cams,
            "vanilla_mask": _rgba_to_data_url(_mask_to_rgba(vanilla_mask)),
            "crf_mask": _rgba_to_data_url(_mask_to_rgba(crf_mask)) if crf_mask is not None else None,
            "sam_mask": _rgba_to_data_url(_mask_to_rgba(sam_mask)) if sam_mask is not None else None,
            "deeplab_mask": _rgba_to_data_url(_mask_to_rgba(deeplab_mask)) if deeplab_mask is not None else None,
        },
        "gt_id": image_id if gt_mask is not None else None,
        "gt_legend": _mask_stats(gt_mask) if gt_mask is not None else [],
        "gt_metrics": gt_metrics,
        "legend": _mask_stats(primary_mask),
        "vanilla_legend": _mask_stats(vanilla_mask),
        "crf_legend": _mask_stats(crf_mask) if crf_mask is not None else [],
        "sam_legend": _mask_stats(sam_mask) if sam_mask is not None else [],
        "deeplab_legend": _mask_stats(deeplab_mask) if deeplab_mask is not None else [],
        "toco": toco_payload,
        "toco_error": toco_error,
    }
    return jsonify(response)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WSSS Web Demo (ResNet-101 S2C + DeepLabV3 + ToCo ViT)")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on (default: 5000)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override path to ResNet-101 checkpoint")
    parser.add_argument("--deeplab-checkpoint", type=Path, default=None, help="Override path to DeepLabV3 checkpoint")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.checkpoint is not None:
        BUNDLE.resnet_ckpt = args.checkpoint.resolve()
    if args.deeplab_checkpoint is not None:
        BUNDLE.deeplab_ckpt = args.deeplab_checkpoint.resolve()
    BUNDLE.ensure_loaded()
    print(
        f"WSSS Web Demo ready on http://{args.host}:{args.port} | "
        f"resnet={BUNDLE.checkpoint_meta.get('checkpoint_label', BUNDLE.resnet_ckpt.name)} | "
        f"deeplab={BUNDLE.deeplab_model is not None} | "
        f"sam={BUNDLE.sam_predictor is not None} | "
        f"toco={BUNDLE.toco_available} | device={BUNDLE.device}"
    )
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)

