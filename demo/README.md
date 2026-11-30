# WSSS Web Demo — S2C (ResNet-101 + DeepLabV3) & ToCo (ViT)

Ứng dụng web demo tối giản (plain HTML) chạy suy luận và so sánh trực quan 2 nhánh Weakly-Supervised Semantic Segmentation trên 20 lớp Pascal VOC 2012:
- **Nhánh S2C**: `ResNet-101 S2C v4.1` (Multi-label Classification, Vanilla CAM / LayerCAM, Multi-scale + Flip TTA mặc định, SAM ViT-B) + `DeepLabV3 (ResNet-101, Stage 2)`.
- **Nhánh ToCo**: `ToCo DeiT-Base` + `SAM ViT-L` + `Recall Guard` (chạy qua tiến trình tách biệt `toco_worker.py`).
- Tự động hiển thị **Ground Truth (VOC)** và tính `mIoU` từng ảnh nếu ảnh thuộc tập `data/VOC2012/SegmentationClass/`.

## Checkpoint mặc định

- ResNet-101 S2C v4.1: `runs/S2C_v4_1_ProjHead_TrainAug_32x32/checkpoints/resnet101_s2c_v4_1/last.pt` (fallback `checkpoints/resnet101/best.pt`).
- DeepLabV3 (S2C Stage 2): `runs/S2C_v4_1_Stage2_DeepLabV3_R101_SAMViTL/checkpoints/deeplabv3_r101_best.pt`.
- SAM (nhánh S2C): `checkpoints/sam_vit_b_01ec64.pth` (có thể đổi qua `SAM_MODEL_TYPE=vit_l`).
- ToCo ViT: `runs/CS331_ViT_Demo_Handoff/CS331_ViT_Demo/` (`weights/toco_final.pt`, `weights/sam_vit_l_0b3195.pth`).

## Cấu trúc thư mục

- `app.py`: Backend Flask phục vụ giao diện web và API suy luận (`/api/status`, `/api/samples`, `/api/predict`).
- `toco_worker.py`: Worker subprocess tách biệt cho nhánh ToCo ViT.
- `templates/index.html`: Giao diện plain HTML tối giản so sánh S2C vs ToCo thẳng hàng.
- `../run_demo.bat`: Script khởi chạy nhanh trên Windows.

## Cách chạy

Nhấp đúp `run_demo.bat` ở thư mục gốc `Do_an/` hoặc chạy từ PowerShell:

```powershell
.\run_demo.bat
```

Hoặc chạy trực tiếp bằng Python:

```powershell
python demo/app.py --host 127.0.0.1 --port 5000
```

Sau đó mở trình duyệt tại `http://127.0.0.1:5000`.
