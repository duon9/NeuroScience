"""
Trực quan hóa kết quả suy luận nnU-Net (.npz bản đồ xác suất + .nii.gz phân đoạn) trong napari.
Nhấn 'v' để chuyển đổi lớp hiển thị (giữa xác suất theo lớp và phân đoạn đầy đủ).

Ví dụ:
  python napari_nnunet_inference_visualizer.py \
    --pred-dir /workspace/logs/nnUNet_results/.../inference_debug \
    --images-dir /workspace/data/nnUNet_inference/imagesTs_debug

Phím tắt:
  - n: sang ca tiếp theo
  - p: về ca trước
  - v: chuyển chế độ xem (xác suất theo lớp -> phân đoạn đầy đủ)
  - c: đặt lại camera
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import argparse
import json
import numpy as np
import nibabel as nib
import napari

try:
    import rootutils

    # Thiết lập thư mục gốc dự án (giống các script kiểm định)
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
    from src.my_utils.rsna_utils import load_nifti_and_convert_to_ras
except Exception:
    # Phương án dự phòng khi không có rootutils: đọc qua nibabel
    rootutils = None

    def load_nifti_and_convert_to_ras(path: Path):  # type: ignore
        img = nib.load(str(path))
        data = img.get_fdata()
        # Trả về nguyên trạng (có thể bổ sung chuyển đổi sang RAS nếu cần)
        affine = img.affine
        header = img.header
        return data, affine, header


class NapariNnunetInferenceVisualizer:
    """Lớp dùng để trực quan hóa đầu ra suy luận của nnU-Net với napari."""

    def __init__(
        self,
        pred_dir: str,
        images_dir: Optional[str] = None,
    ) -> None:
        self.pred_dir = Path(pred_dir)
        if not self.pred_dir.exists():
            raise ValueError(f"Prediction directory not found: {self.pred_dir}")

        self.images_dir = Path(images_dir) if images_dir else None

        # Danh sách ID ca (tên gốc không kèm phần mở rộng)
        self.case_ids = self._collect_case_ids()
        if len(self.case_ids) == 0:
            raise ValueError(f"No cases found under: {self.pred_dir}")

        # Tải tên nhãn từ dataset.json (tuỳ chọn)
        self.label_names = self._load_label_names()

        # Trạng thái napari
        self.viewer: Optional[napari.Viewer] = None
        self.current_index = 0
        self.current_class = 0  # class ID including background
        self.view_index = 0  # 0..(C-1): per-class prob, C: full segmentation

        # Bộ nhớ đệm theo từng ca
        self._cache: Dict[str, Dict[str, object]] = {}

    # ---------- Thiết lập ----------
    def _collect_case_ids(self) -> List[str]:
        ids = set()
        for p in sorted(self.pred_dir.glob("*.npz")):
            ids.add(p.stem)
        for p in sorted(self.pred_dir.glob("*.nii.gz")):
            ids.add(p.name.replace(".nii.gz", ""))
        # Bỏ qua các mục chỉ có .pkl
        return sorted(ids)

    def _load_label_names(self) -> Dict[int, str]:
        dataset_json = self.pred_dir / "dataset.json"
        names: Dict[int, str] = {}
        if dataset_json.exists():
            try:
                with open(dataset_json, "r") as f:
                    d = json.load(f)
                labels = d.get("labels") or d.get("label_names") or {}
                # Định dạng kỳ vọng: {"0":"background","1":"class1",...}
                for k, v in labels.items():
                    try:
                        names[int(k)] = str(v)
                    except Exception:
                        continue
            except Exception:
                pass
        # Nếu rỗng, suy ra từ bất kỳ tệp .npz
        if not names:
            # Mở một tệp npz bất kỳ để suy ra số lượng lớp
            any_npz = next(iter(self.pred_dir.glob("*.npz")), None)
            if any_npz is not None:
                arr = np.load(any_npz)
                c = int(arr["probabilities"].shape[0])
                names = {i: ("nền" if i == 0 else f"lớp_{i}") for i in range(c)}
        return names

    # ---------- Đường dẫn tệp ----------
    def _npz_path(self, case_id: str) -> Optional[Path]:
        p = self.pred_dir / f"{case_id}.npz"
        return p if p.exists() else None

    def _nii_path(self, case_id: str) -> Optional[Path]:
        p = self.pred_dir / f"{case_id}.nii.gz"
        return p if p.exists() else None

    def _image_path(self, case_id: str) -> Optional[Path]:
        if self.images_dir is None:
            return None
        p = self.images_dir / f"{case_id}_0000.nii.gz"
        return p if p.exists() else None

    # ---------- Đọc dữ liệu ----------
    def _load_case(self, case_id: str) -> Dict[str, object]:
        if case_id in self._cache:
            return self._cache[case_id]

        out: Dict[str, object] = {}

        # Bản đồ xác suất
        npz_path = self._npz_path(case_id)
        if npz_path is None:
            raise FileNotFoundError(f".npz not found for case: {case_id}")
        npz = np.load(npz_path)
        probs = npz["probabilities"]  # (C, Z, Y, X)
        out["probs"] = probs

        # Phân đoạn (nhãn cuối)
        nii_path = self._nii_path(case_id)
        if nii_path is None:
            raise FileNotFoundError(f".nii.gz not found for case: {case_id}")
        seg_data, _, _ = load_nifti_and_convert_to_ras(nii_path)
        # napari dùng quy ước (Z, Y, X) nên cần chuyển trục
        seg_zyx = np.transpose(seg_data, (2, 1, 0)).astype(np.uint32)
        out["seg"] = seg_zyx

        # Ảnh gốc (tuỳ chọn)
        img_path = self._image_path(case_id)
        if img_path is not None:
            img_data, _, _ = load_nifti_and_convert_to_ras(img_path)
            img_zyx = np.transpose(img_data, (2, 1, 0))
            # Chuẩn hóa
            img_norm = self._normalize(img_zyx)
            out["img"] = img_norm

            # Tỉ lệ (khoảng cách voxel)
            nii_img = nib.load(str(img_path))
            zooms_xyz = nii_img.header.get_zooms()[:3]
            out["scale"] = (zooms_xyz[2], zooms_xyz[1], zooms_xyz[0])
        else:
            # Nếu không có ảnh, dùng khoảng cách voxel từ phân đoạn (nếu có)
            try:
                nii_seg = nib.load(str(nii_path))
                zooms_xyz = nii_seg.header.get_zooms()[:3]
                out["scale"] = (zooms_xyz[2], zooms_xyz[1], zooms_xyz[0])
            except Exception:
                out["scale"] = (1.0, 1.0, 1.0)

        self._cache[case_id] = out
        return out

    # ---------- Logic hiển thị ----------
    def _normalize(self, vol: np.ndarray) -> np.ndarray:
        vol = vol.astype(np.float32)
        p1, p99 = np.percentile(vol, [1, 99])
        if p99 > p1:
            vol = np.clip(vol, p1, p99)
            vol = (vol - p1) / (p99 - p1)
        else:
            vmin, vmax = vol.min(), vol.max()
            if vmax > vmin:
                vol = (vol - vmin) / (vmax - vmin)
        return vol

    def _update_layers_for_case(self, case_id: str):
        d = self._load_case(case_id)
        probs: np.ndarray = d["probs"]  # (C, Z, Y, X)
        seg: np.ndarray = d["seg"]  # (Z, Y, X)
        scale: Tuple[float, float, float] = d.get("scale", (1.0, 1.0, 1.0))  # type: ignore
        img: Optional[np.ndarray] = d.get("img")  # type: ignore

        # Số lớp
        num_classes = probs.shape[0]
        # Lớp ảnh
        if img is not None:
            self._add_or_update_image("Ảnh", img, scale=scale, colormap="gray", opacity=0.8)
        
        # Trước tiên tạo/cập nhật các layer (sau đó sẽ bật/tắt hiển thị)
        # Lớp xác suất (tạo theo tên lớp hiện tại)
        cur_c = min(self.current_class, num_classes - 1)
        lname_prob = self._class_label_name(cur_c)
        self._add_or_update_image(
            f"Xác suất: {lname_prob}", probs[cur_c], scale=scale, colormap="magma", opacity=0.7
        )
        # Lớp phân đoạn (toàn bộ)
        self._add_or_update_labels("Phân đoạn (toàn bộ)", seg.astype(np.uint32), scale=scale, opacity=0.5)

        # Hiển thị: Ảnh luôn hiển thị. 'v' để chuyển giữa xác suất (theo lớp) và phân đoạn toàn bộ
        prob_layer = self._get_layer("Xác suất:")
        seg_layer = self._get_layer("Phân đoạn (toàn bộ)")
        if self.view_index < num_classes:
            # Chế độ hiển thị xác suất
            self.current_class = self.view_index
            new_name = self._class_label_name(self.current_class)
            if prob_layer is not None:
                prob_layer.name = f"Xác suất: {new_name}"
                prob_layer.data = probs[self.current_class]
                prob_layer.visible = True
            if seg_layer is not None:
                seg_layer.visible = False
            self.viewer.title = (
                f"Trình xem nnUNet - Ca {self.current_index + 1}/{len(self.case_ids)} - "
                f"Xác suất lớp {self.current_class}/{num_classes - 1} ({new_name})"
            )
            if img is not None and (probs[self.current_class].shape != img.shape or seg.shape != img.shape):
                print(
                    f"[Cảnh báo] không khớp kích thước: img{img.shape}, prob{probs[self.current_class].shape}, seg{seg.shape}. "
                    "Có thể có khác biệt về hệ tọa độ hoặc vùng crop."
                )
        else:
            # Chế độ hiển thị phân đoạn
            if prob_layer is not None:
                prob_layer.visible = False
            if seg_layer is not None:
                seg_layer.visible = True
            self.viewer.title = (
                f"Trình xem nnUNet - Ca {self.current_index + 1}/{len(self.case_ids)} - Phân đoạn"
            )
        # Không tạo lớp phân đoạn theo từng lớp (theo yêu cầu)

    # ---------- Trợ giúp layer napari ----------
    def _get_layer(self, name_contains: str):
        for layer in self.viewer.layers:  # type: ignore
            if name_contains in layer.name:
                return layer
        return None

    def _add_or_update_image(self, name: str, data: np.ndarray, **kwargs):
        lyr = self._get_layer(name)
        if lyr is None:
            self.viewer.add_image(data, name=name, **kwargs)  # type: ignore
        else:
            lyr.data = data
            if "scale" in kwargs:
                lyr.scale = kwargs["scale"]
            if "opacity" in kwargs:
                lyr.opacity = kwargs["opacity"]
            if "colormap" in kwargs and hasattr(lyr, "colormap"):
                lyr.colormap = kwargs["colormap"]

    def _add_or_update_labels(self, name: str, data: np.ndarray, **kwargs):
        lyr = self._get_layer(name)
        if lyr is None:
            self.viewer.add_labels(data, name=name, **kwargs)  # type: ignore
        else:
            lyr.data = data
            if "scale" in kwargs:
                lyr.scale = kwargs["scale"]
            if "opacity" in kwargs:
                lyr.opacity = kwargs["opacity"]

    def _class_label_name(self, cid: int) -> str:
        label = self.label_names.get(cid, f"lớp_{cid}")
        return f"{label} ({cid})"

    # ---------- Phím tắt ----------
    def _setup_keybindings(self):
        @self.viewer.bind_key("n")
        def _next_case(v):
            self.current_index = (self.current_index + 1) % len(self.case_ids)
            case_id = self.case_ids[self.current_index]
            print(f"\n=== Ca tiếp theo {self.current_index + 1}/{len(self.case_ids)}: {case_id}")
            self._update_layers_for_case(case_id)

        @self.viewer.bind_key("p")
        def _prev_case(v):
            self.current_index = (self.current_index - 1) % len(self.case_ids)
            case_id = self.case_ids[self.current_index]
            print(f"\n=== Ca trước {self.current_index + 1}/{len(self.case_ids)}: {case_id}")
            self._update_layers_for_case(case_id)

        @self.viewer.bind_key("v")
        def _next_class(v):
            # Chế độ xác suất theo lớp -> ... -> phân đoạn toàn bộ -> quay lại đầu
            case_id = self.case_ids[self.current_index]
            probs = self._load_case(case_id)["probs"]  # type: ignore
            num_classes = probs.shape[0]
            self.view_index = (self.view_index + 1) % (num_classes + 1)
            if self.view_index < num_classes:
                cname = self._class_label_name(self.view_index)
                print(f"Chuyển chế độ xem -> Xác suất: {cname}")
            else:
                print("Chuyển chế độ xem -> Phân đoạn")
            self._update_layers_for_case(case_id)

        @self.viewer.bind_key("c")
        def _reset_camera(v):
            print("Đặt lại camera")
            self.viewer.reset_view()

        print("\nPhím tắt:")
        print("  'n' - Ca tiếp theo")
        print("  'p' - Ca trước")
        print("  'v' - Vòng lặp: Xác suất (lớp 0..N) -> Phân đoạn")
        print("  'c' - Đặt lại camera")

    # ---------- Chạy ----------
    def run(self, start_index: int = 0, start_class: Optional[int] = None) -> Optional[napari.Viewer]:
        start_index = max(0, min(start_index, len(self.case_ids) - 1))
        self.current_index = start_index
        if start_class is not None:
            self.current_class = max(0, start_class)
            self.view_index = max(0, start_class)
        else:
            self.view_index = 0

        first_case = self.case_ids[self.current_index]
        print(f"Tìm thấy {len(self.case_ids)} ca trong: {self.pred_dir}")
        print(f"Bắt đầu với ca[{self.current_index + 1}]: {first_case}")
        self.viewer = napari.Viewer(title=f"Trình xem nnUNet - {first_case}")
        self._setup_keybindings()
        self._update_layers_for_case(first_case)
        return self.viewer


def main():
    parser = argparse.ArgumentParser(description="Trình trực quan hóa suy luận nnUNet")
    parser.add_argument(
        "--pred-dir",
        type=str,
        required=True,
        help="Đường dẫn tới thư mục đầu ra dự đoán (chứa .npz, .nii.gz)",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default="/workspace/data/nnUNet_inference/imagesTs_debug",
        help="Tuỳ chọn: đường dẫn tới ảnh gốc (hiển thị nền)",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--start-class", type=int, default=None)

    args = parser.parse_args()

    viz = NapariNnunetInferenceVisualizer(pred_dir=args.pred_dir, images_dir=args.images_dir)
    viewer = viz.run(start_index=args.start_index, start_class=args.start_class)
    if viewer is not None:
        napari.run()


if __name__ == "__main__":
    main()
