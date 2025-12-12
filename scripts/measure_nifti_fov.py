#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo trường quan sát vật lý (FOV) của các volume NIfTI và xuất CSV/JSON.

Đầu vào mong đợi:
    - Bố cục thư mục: /workspace/data/series_niix/{SeriesInstanceUID}/*.nii.gz
    - Giả định các volume theo hướng RAS (ghi lại mã trục nếu khác)

Đầu ra:
    - CSV: Hình dạng theo tệp, khoảng cách voxel, kích thước vật lý (mm), v.v.
    - JSON: Thống kê tóm tắt cấp tập dữ liệu (min/các phân vị/tối đa)

"""
Đo trường quan sát vật lý (FOV) cho các volume NIfTI và xuất CSV/JSON.
Đầu vào mong đợi:
    - Bố cục thư mục: /workspace/data/series_niix/{SeriesInstanceUID}/*.nii.gz
    - Các volume được giả định là theo hướng RAS (mã trục được ghi lại nếu không)

Đầu ra:
    - CSV: Hình dạng theo tệp, khoảng cách voxel, kích thước vật lý (mm), v.v.
    - JSON: Thống kê tóm tắt cấp tập dữ liệu (min/phần trăm/tối đa)
"""
Ví dụ chạy:
    python scripts/measure_nifti_fov.py \
        --input-dir /workspace/data/series_niix \
        --output-csv /workspace/outputs/orientation_size_summary/fov_sizes.csv \
        --output-json /workspace/outputs/orientation_size_summary/fov_sizes_stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import nibabel as nib
from nibabel.affines import voxel_sizes as affine_voxel_sizes
from nibabel.orientations import aff2axcodes


def list_nifti_files(root: Path) -> List[Path]:
    """Liệt kê đệ quy các tệp NIfTI trong thư mục đầu vào."""
    patterns = ("*.nii.gz", "*.nii")
    files: List[Path] = []
    for pat in patterns:
        files.extend(root.rglob(pat))
    # Process in stable order
    files = sorted(files)
    return files


def analyze_nifti(nifti_path: Path) -> Dict:
        """Trích xuất hình dạng/khoảng cách/kích thước vật lý từ header và affine của NIfTI.

        Ghi chú:
            - Nếu hình dạng là 4D trở lên, chỉ phân tích ba trục đầu.
            - Khoảng cách được tính từ affine (cũng ghi nhận zooms trong header).
        """
    img = nib.load(str(nifti_path))
    shape = img.shape
    if len(shape) < 3:
        raise ValueError(f"NIfTI with fewer than 3 dimensions is not supported: {nifti_path} (shape={shape})")

    # For 4D+, use only first 3 axes
    x, y, z = shape[:3]

    affine = img.affine
    # Get voxel spacing (mm) for each axis from affine
    try:
        sx, sy, sz = affine_voxel_sizes(affine)
    except Exception:
        # Fallback to header zooms
        zooms = img.header.get_zooms()[:3]
        sx, sy, sz = float(zooms[0]), float(zooms[1]), float(zooms[2])

    # Physical size (mm): voxel count × voxel spacing
    size_x_mm = float(sx * x)
    size_y_mm = float(sy * y)
    size_z_mm = float(sz * z)

    # Reference: header zooms (differences can help investigation)
    header_zooms = tuple(float(v) for v in img.header.get_zooms()[:3])

    # Axis codes (e.g., (R, A, S))
    try:
        codes = aff2axcodes(affine)
        axcodes = "".join(codes)
    except Exception:
        axcodes = "UNKNOWN"

    # SeriesInstanceUID equivalent (use parent directory name as UID)
    series_uid = nifti_path.parent.name

    info = {
        "series_uid": series_uid,
        "file": str(nifti_path),
        "axcodes": axcodes,
        # Shape (nibabel arrays are in (X, Y, Z) order)
        "shape_x": int(x),
        "shape_y": int(y),
        "shape_z": int(z),
        # Voxel spacing (mm)
        "spacing_x_mm": float(sx),
        "spacing_y_mm": float(sy),
        "spacing_z_mm": float(sz),
        # Physical size (mm)
        "size_x_mm": size_x_mm,
        "size_y_mm": size_y_mm,
        "size_z_mm": size_z_mm,
        # Reference info
        "header_zooms_x": float(header_zooms[0]),
        "header_zooms_y": float(header_zooms[1]),
        "header_zooms_z": float(header_zooms[2]),
        "ndim": int(len(shape)),
        "extra_dims": list(shape[3:]) if len(shape) > 3 else [],
    }
    return info


def summarize_stats(rows: List[Dict]) -> Dict:
    """Tính thống kê tóm tắt cấp tập dữ liệu."""
    def col(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {}
        arr = np.asarray(vals, dtype=float)
        q = np.percentile(arr, [0, 5, 25, 50, 75, 95, 100]).tolist()
        return {
            "min": float(q[0]),
            "p05": float(q[1]),
            "p25": float(q[2]),
            "p50": float(q[3]),
            "p75": float(q[4]),
            "p95": float(q[5]),
            "max": float(q[6]),
        }

    stats = {
        "count_files": len(rows),
        "size_x_mm": col([r["size_x_mm"] for r in rows]),
        "size_y_mm": col([r["size_y_mm"] for r in rows]),
        "size_z_mm": col([r["size_z_mm"] for r in rows]),
        "spacing_x_mm": col([r["spacing_x_mm"] for r in rows]),
        "spacing_y_mm": col([r["spacing_y_mm"] for r in rows]),
        "spacing_z_mm": col([r["spacing_z_mm"] for r in rows]),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Đo FOV vật lý của các volume NIfTI và lưu CSV/JSON")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/workspace/data/series_niix"),
        help="Thư mục gốc chứa các tệp NIfTI (tìm kiếm đệ quy).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("/workspace/outputs/orientation_size_summary/fov_sizes.csv"),
        help="Tệp CSV lưu các phép đo theo từng tệp.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/workspace/outputs/orientation_size_summary/fov_sizes_stats.json"),
        help="Tệp JSON lưu thống kê cấp tập dữ liệu.",
    )
    args = parser.parse_args()

    input_dir: Path = args.input_dir
    out_csv: Path = args.output_csv
    out_json: Path = args.output_json

    if not input_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục đầu vào: {input_dir}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    files = list_nifti_files(input_dir)
        print(f"Mục quét: {input_dir}  Số lượng NIfTI: {len(files)}")
    if not files:
            print("Không tìm thấy tệp NIfTI. Dừng lại.")
        return

    rows: List[Dict] = []
    errors: List[Tuple[str, str]] = []

    for i, f in enumerate(files, 1):
        try:
            info = analyze_nifti(f)
            rows.append(info)
        except Exception as e:
            errors.append((str(f), str(e)))
            continue
        if i % 50 == 0 or i == len(files):
                print(f"Tiến độ: đã xử lý {i}/{len(files)}")

    # Save CSV
    fieldnames = [
        "series_uid",
        "file",
        "axcodes",
        "shape_x",
        "shape_y",
        "shape_z",
        "spacing_x_mm",
        "spacing_y_mm",
        "spacing_z_mm",
        "size_x_mm",
        "size_y_mm",
        "size_z_mm",
        "header_zooms_x",
        "header_zooms_y",
        "header_zooms_z",
        "ndim",
        "extra_dims",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # Save statistics as JSON
    stats = summarize_stats(rows)
    result = {
        "input_dir": str(input_dir),
        "n_files": len(rows),
        "n_errors": len(errors),
        "stats": stats,
        "errors": errors,
    }
    with out_json.open("w", encoding="utf-8") as fj:
        json.dump(result, fj, ensure_ascii=False, indent=2)

    # Console output (highlights only)
        print("\n=== Tóm tắt (trích đoạn) ===")
    for k in ("size_x_mm", "size_y_mm", "size_z_mm"):
        s = stats.get(k, {})
        if not s:
            continue
        print(
            f"{k}: min={s['min']:.1f}  p05={s['p05']:.1f}  p50={s['p50']:.1f}  p95={s['p95']:.1f}  max={s['max']:.1f}"
        )
    if errors:
            print(f"\nCảnh báo: {len(errors)} tệp lỗi (xem JSON để biết chi tiết)")


if __name__ == "__main__":
    main()
