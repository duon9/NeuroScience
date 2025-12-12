#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DicomLoader với lọc hình học nghiêm ngặt.

Triển khai lọc lát theo đa số:
- Nhóm theo siêu dữ liệu hình học (Rows, Cols, PixelSpacing, ImageOrientation)
- Chỉ giữ nhóm con có số lượng lát hiệu dụng lớn nhất
- Tự động loại bỏ các nhóm con thiểu số
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pydicom
import SimpleITK as sitk


class GeometricDicomLoader:
    """DicomLoader áp dụng lọc hình học."""

    def __init__(self, data_dir: str, exclude_localizer: bool = True, default_mask_label: int = 14):
        """
        Khởi tạo bộ nạp.

        Args:
            data_dir (str): Đường dẫn thư mục gốc của tập dữ liệu
            exclude_localizer (bool): Có loại trừ ảnh LOCALIZER hay không
            default_mask_label (int): Giá trị nhãn mặt nạ mặc định
        """
        self.data_dir = Path(data_dir)
        self.series_dir = self.data_dir / "series"
        self.exclude_localizer = exclude_localizer
        self.default_mask_label = default_mask_label

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            force=True,
        )
        self.logger = logging.getLogger(__name__)

    def _geo_signature(self, ds) -> Tuple[str, str, str, str]:
        """
        Trích xuất chữ ký hình học từ một dataset DICOM.

        Args:
            ds: pydicom.Dataset

        Returns:
            Tuple: (Rows, Cols, PixelSpacing, ImageOrientationPatient)
        """
        rows = str(getattr(ds, "Rows", ""))
        cols = str(getattr(ds, "Columns", ""))

        # Get PixelSpacing as a string
        pixel_spacing = getattr(ds, "PixelSpacing", None)
        if pixel_spacing is not None:
            if hasattr(pixel_spacing, "__iter__") and len(pixel_spacing) >= 2:
                pixel_spacing_str = f"{pixel_spacing[0]}\\{pixel_spacing[1]}"
            else:
                pixel_spacing_str = str(pixel_spacing)
        else:
            pixel_spacing_str = ""

        # Get ImageOrientationPatient as a string
        orientation = getattr(ds, "ImageOrientationPatient", None)
        if orientation is not None and hasattr(orientation, "__iter__"):
            orientation_str = "\\".join(str(x) for x in orientation)
        else:
            orientation_str = str(orientation) if orientation else ""

        return (rows, cols, pixel_spacing_str, orientation_str)

    def _looks_localizer(self, ds) -> bool:
        """
        Xác định theo kinh nghiệm xem lát có phải LOCALIZER hay không.

        Args:
            ds: pydicom.Dataset

        Returns:
            bool: True nếu là LOCALIZER
        """
        image_type = getattr(ds, "ImageType", "")
        if isinstance(image_type, (list, tuple)):
            image_type = "\\".join(str(x) for x in image_type)
        return "LOCALIZER" in str(image_type).upper()

    def _effective_counts(self, datasets: List[pydicom.Dataset]) -> Tuple[int, int, int]:
        """
        Tính số lượng lát hiệu dụng và thông tin tie-break.

        Args:
            datasets: Danh sách các dataset DICOM

        Returns:
            Tuple: (effective_slices, singleframe_count, pixel_count)
        """
        eff = 0
        sf = 0

        for ds in datasets:
            num_frames = getattr(ds, "NumberOfFrames", 1)
            if isinstance(num_frames, str) and num_frames.isdigit():
                num_frames = int(num_frames)
            elif not isinstance(num_frames, int):
                num_frames = 1

            if num_frames > 1:
                eff += num_frames
            else:
                eff += 1
                sf += 1

        # Compute pixel count (Rows*Columns) for tie-breaking
        try:
            if datasets:
                rows = int(getattr(datasets[0], "Rows", 0))
                cols = int(getattr(datasets[0], "Columns", 0))
                pix = rows * cols
            else:
                pix = 0
        except (ValueError, TypeError):
            pix = 0

        return eff, sf, pix

    def _discover_geometric_groups(
        self, series_uid: str
    ) -> Dict[Tuple[str, str, str, str], List[pydicom.Dataset]]:
        """
        Phân nhóm một chuỗi DICOM thành các nhóm con hình học.

        Args:
            series_uid (str): SeriesInstanceUID

        Returns:
            Dict: chữ ký hình học -> danh sách dataset DICOM
        """
        series_path = self.series_dir / series_uid
        if not series_path.exists():
            self.logger.warning(f"Không tìm thấy chuỗi: {series_uid}")
            return {}

        dicom_files = list(series_path.glob("*.dcm"))
        if not dicom_files:
            self.logger.warning(f"Không tìm thấy file DICOM: {series_uid}")
            return {}

        self.logger.info(f"Đang phân tích các file DICOM: {len(dicom_files)}")

        geometric_groups = {}

        for dcm_file in dicom_files:
            try:
                ds = pydicom.dcmread(dcm_file)

                # Keep file path on the dataset for later path resolution
                ds.filename = str(dcm_file)

                # Exclude LOCALIZER if configured
                if self.exclude_localizer and self._looks_localizer(ds):
                    self.logger.info(f"Bỏ qua LOCALIZER: {dcm_file.name}")
                    continue

                # Compute geometric signature
                geo_sig = self._geo_signature(ds)

                if geo_sig not in geometric_groups:
                    geometric_groups[geo_sig] = []

                geometric_groups[geo_sig].append(ds)

            except Exception as e:
                self.logger.warning(f"Không đọc được file DICOM {dcm_file.name}: {e}")
                continue

        self.logger.info(f"Số nhóm con phát hiện: {len(geometric_groups)}")
        for geo_sig, datasets in geometric_groups.items():
            self.logger.info(f"  Nhóm con {geo_sig}: {len(datasets)} file")

        return geometric_groups

    def _select_majority_group(
        self, geometric_groups: Dict[Tuple[str, str, str, str], List[pydicom.Dataset]]
    ) -> Optional[List[pydicom.Dataset]]:
        """
        Chọn nhóm con đa số.

        Args:
            geometric_groups: Dict các nhóm con hình học

        Returns:
            Optional[List[pydicom.Dataset]]: Danh sách dataset được chọn
        """
        if not geometric_groups:
            return None

        majority_geo = None
        majority_stats = (-1, -1, -1)  # (effective_slices, singleframe_count, pixel_count)

        for geo_sig, datasets in geometric_groups.items():
            stats = self._effective_counts(datasets)
            self.logger.info(
                f"Nhóm con {geo_sig}: lát hiệu dụng={stats[0]}, SF={stats[1]}, pixels={stats[2]}"
            )

            if stats > majority_stats:
                majority_geo = geo_sig
                majority_stats = stats

        if majority_geo is None:
            self.logger.warning("Không tìm thấy nhóm con hợp lệ")
            return None

        # Log selection/exclusion
        self.logger.info(f"Nhóm con được chọn: {majority_geo} (lát hiệu dụng={majority_stats[0]})")
        for geo_sig, datasets in geometric_groups.items():
            if geo_sig == majority_geo:
                self.logger.info(f"  -> đã chọn: {geo_sig} ({len(datasets)})")
            else:
                self.logger.info(f"  -> loại trừ: {geo_sig} ({len(datasets)})")

        return geometric_groups[majority_geo]

    def _sort_slices_robust(self, slices: List[pydicom.Dataset]) -> List[pydicom.Dataset]:
        """
        Sắp xếp lát một cách vững chắc theo vị trí Z và InstanceNumber.

        Args:
            slices: Danh sách các lát DICOM

        Returns:
            List[pydicom.Dataset]: Các lát đã sắp xếp
        """

        def get_z_position(ds):
            """Lấy tọa độ Z."""
            image_pos = getattr(ds, "ImagePositionPatient", None)
            if image_pos and len(image_pos) >= 3:
                return float(image_pos[2])
            return 0.0

        def get_instance_number(ds):
            """Lấy InstanceNumber."""
            instance_num = getattr(ds, "InstanceNumber", 0)
            return (
                int(instance_num)
                if isinstance(instance_num, (int, str)) and str(instance_num).isdigit()
                else 0
            )

        # Sort by Z position and InstanceNumber
        try:
            sorted_slices = sorted(slices, key=lambda s: (get_z_position(s), get_instance_number(s)))
            self.logger.info(f"Sắp xếp lát xong: {len(sorted_slices)} lát")
            return sorted_slices
        except Exception as e:
            self.logger.warning(f"Lỗi sắp xếp lát: {e}")
            return slices

    def _create_volume_from_slices(
        self, slices: List[pydicom.Dataset]
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float, float]]]:
        """
        Xây dựng thể tích 3D từ các lát DICOM.

        Args:
            slices: Các lát DICOM đã sắp xếp

        Returns:
            Tuple: (thể tích 3D, voxel_spacing)
        """
        if not slices:
            return None, None

        try:
            # Get basic info from the first slice
            first_slice = slices[0]

            # Collect pixel data from all slices
            pixel_arrays = []
            for slice_ds in slices:
                pixel_data = slice_ds.pixel_array
                if len(pixel_data.shape) == 2:
                    pixel_arrays.append(pixel_data)
                else:
                    self.logger.warning(f"Dạng dữ liệu pixel không mong đợi: {pixel_data.shape}")
                    continue

            if not pixel_arrays:
                self.logger.error("Không tìm thấy dữ liệu pixel hợp lệ")
                return None, None

            # Stack into a 3D volume
            volume = np.stack(pixel_arrays, axis=0)
            self.logger.info(f"Đã tạo thể tích 3D: {volume.shape}")

            # Compute voxel spacing
            pixel_spacing = getattr(first_slice, "PixelSpacing", [1.0, 1.0])
            if len(pixel_spacing) >= 2:
                x_spacing = float(pixel_spacing[1])  # Column spacing
                y_spacing = float(pixel_spacing[0])  # Row spacing
            else:
                x_spacing = y_spacing = 1.0

            # Compute Z spacing
            z_spacing = 1.0
            if len(slices) > 1:
                try:
                    pos1 = getattr(slices[0], "ImagePositionPatient", None)
                    pos2 = getattr(slices[1], "ImagePositionPatient", None)
                    if pos1 and pos2 and len(pos1) >= 3 and len(pos2) >= 3:
                        z_spacing = abs(float(pos2[2]) - float(pos1[2]))
                        if z_spacing < 1e-6:  # Near zero: fallback to SliceThickness
                            slice_thickness = getattr(first_slice, "SliceThickness", None)
                            if slice_thickness:
                                z_spacing = float(slice_thickness)
                            else:
                                z_spacing = 1.0
                except (ValueError, TypeError, IndexError):
                    z_spacing = 1.0

            voxel_spacing = (z_spacing, y_spacing, x_spacing)
            self.logger.info(f"Khoảng cách voxel: {voxel_spacing}")

            return volume, voxel_spacing

        except Exception as e:
            self.logger.error(f"Lỗi tạo thể tích: {e}")
            return None, None

    def load_dicom_series(
        self, series_uid: str, convert_to_lps: bool = True
    ) -> Tuple[Optional[np.ndarray], Optional[Dict], Optional[Tuple], Optional[Dict]]:
        """
        Tải một chuỗi DICOM và chuyển thành dữ liệu thể tích, với lọc đa số (dựa trên SimpleITK).

        Args:
            series_uid (str): SeriesInstanceUID
            convert_to_lps (bool): Có chuyển sang hệ tọa độ LPS hay không

        Returns:
            Tuple: (dữ liệu thể tích 3D, ánh xạ SOPInstanceUID->chỉ số lát,
                   voxel_spacing, thông tin lát DICOM)
        """
        self.logger.info(f"Bắt đầu tải chuỗi: {series_uid}")

        # 1. Obtain file paths after majority filtering
        majority_file_paths = self.get_majority_filtered_file_paths(series_uid)
        if not majority_file_paths:
            return None, None, None, None

        try:
            # 2. Read DICOM series via SimpleITK
            reader = sitk.ImageSeriesReader()
            reader.MetaDataDictionaryArrayUpdateOn()
            reader.LoadPrivateTagsOn()
            reader.SetFileNames(majority_file_paths)

            sitk_img = reader.Execute()

            # Save original size
            original_size = sitk_img.GetSize()
            if len(original_size) == 4:
                if original_size[-1] == 1:
                    original_size = original_size[:-1]
                else:
                    raise ValueError(f"Last axis of 4D data is not 1: {original_size}")

            # Save original direction/origin/spacing
            original_direction = sitk_img.GetDirection()
            original_origin = sitk_img.GetOrigin()
            original_spacing = sitk_img.GetSpacing()

            # Reorient to LPS+ with SimpleITK
            if convert_to_lps:
                sitk_img_lps = sitk.DICOMOrient(sitk_img, "LPS")
                # Save direction/origin after LPS reorientation
                lps_direction = sitk_img_lps.GetDirection()
                lps_origin = sitk_img_lps.GetOrigin()
                sitk_img = sitk_img_lps

            # 3. Convert SimpleITK image to numpy array
            volume = sitk.GetArrayFromImage(sitk_img)  # (Z, Y, X)
            if volume.ndim == 4:
                if volume.shape[0] == 1:
                    volume = volume[0, ...]
                else:
                    raise ValueError(f"First axis of 4D data is not 1: {volume.shape}")
            sitk_spacing = sitk_img.GetSpacing()  # (X, Y, Z)

            # Convert voxel spacing to (Z, Y, X)
            voxel_spacing = (sitk_spacing[2], sitk_spacing[1], sitk_spacing[0])

            self.logger.info(f"Đã tải bằng SimpleITK: shape={volume.shape}, voxel_spacing={voxel_spacing}")

            # 4. Build SOPInstanceUID -> slice index map
            sop_to_slice_map = {}
            slice_info = {}

            for i, file_path in enumerate(majority_file_paths):
                try:
                    # Read metadata only
                    ds = pydicom.dcmread(file_path, stop_before_pixels=True)
                    sop_uid = getattr(ds, "SOPInstanceUID", f"unknown_{i}")
                    sop_to_slice_map[sop_uid] = i

                    # Save per-slice info
                    slice_info[sop_uid] = {
                        "PatientAge": getattr(ds, "PatientAge", None),
                        "PatientSex": getattr(ds, "PatientSex", None),
                        "Modality": getattr(ds, "Modality", None),
                        "StudyDescription": getattr(ds, "StudyDescription", None),
                        "SeriesDescription": getattr(ds, "SeriesDescription", None),
                        "SliceThickness": getattr(ds, "SliceThickness", None),
                        "ImagePositionPatient": getattr(ds, "ImagePositionPatient", None),
                        "ImageOrientationPatient": getattr(ds, "ImageOrientationPatient", None),
                        "PixelSpacing": getattr(ds, "PixelSpacing", None),
                    }
                except Exception as e:
                    self.logger.warning(f"Không đọc được metadata {file_path}: {e}")
                    sop_to_slice_map[f"unknown_{i}"] = i

            self.logger.info(
                f"Tải xong: volume_shape={volume.shape}, số mục trong ánh xạ SOP={len(sop_to_slice_map)}"
            )

            # Attach coordinate transform info
            if convert_to_lps:
                slice_info["_coordinate_transform"] = {
                    "original_direction": original_direction,
                    "original_origin": original_origin,
                    "original_spacing": original_spacing,
                    "lps_direction": lps_direction,
                    "lps_origin": lps_origin,
                    "lps_spacing": sitk_spacing,
                    "original_size": original_size,
                    "lps_size": sitk_img_lps.GetSize(),
                    "converted_to_lps": True,
                }
            else:
                slice_info["_coordinate_transform"] = {
                    "original_direction": original_direction,
                    "original_origin": original_origin,
                    "original_spacing": original_spacing,
                    "original_size": original_size,
                    "converted_to_lps": False,
                }

            return volume, sop_to_slice_map, voxel_spacing, slice_info

        except Exception as e:
            self.logger.error(f"Lỗi đọc SimpleITK: {e}")
            self.logger.info("Thử lại với bộ nạp kiểu cũ")
            return self._load_dicom_series_legacy(series_uid)

    # def _load_dicom_series_legacy(
    #     self, series_uid: str
    # ) -> Tuple[Optional[np.ndarray], Optional[Dict], Optional[Tuple], Optional[Dict]]:
    #     """
    #     Legacy pydicom-based loader (fallback).

    #     Args:
    #         series_uid (str): SeriesInstanceUID

    #     Returns:
    #         Tuple: (3D volume, SOPInstanceUID->slice index map,
    #                voxel_spacing, DICOM slice info)
    #     """
    #     self.logger.info(f"Loading series with legacy path: {series_uid}")

    #     # 1. Discover geometric groups
    #     geometric_groups = self._discover_geometric_groups(series_uid)
    #     if not geometric_groups:
    #         return None, None, None, None

    #     # 2. Select majority subgroup
    #     selected_datasets = self._select_majority_group(geometric_groups)
    #     if not selected_datasets:
    #         return None, None, None, None

    #     # 3. Sort slices
    #     sorted_slices = self._sort_slices_robust(selected_datasets)

    #     # 4. Build 3D volume
    #     volume, voxel_spacing = self._create_volume_from_slices(sorted_slices)
    #     if volume is None:
    #         return None, None, None, None

    #     # 5. Build SOPInstanceUID -> slice index mapping
    #     sop_to_slice_map = {}
    #     for i, slice_ds in enumerate(sorted_slices):
    #         sop_uid = getattr(slice_ds, "SOPInstanceUID", f"unknown_{i}")
    #         sop_to_slice_map[sop_uid] = i

    #     # 6. Build per-slice info dict
    #     slice_info = {}
    #     for slice_ds in sorted_slices:
    #         sop_uid = getattr(slice_ds, "SOPInstanceUID", None)
    #         if sop_uid:
    #             slice_info[sop_uid] = {
    #                 "PatientAge": getattr(slice_ds, "PatientAge", None),
    #                 "PatientSex": getattr(slice_ds, "PatientSex", None),
    #                 "Modality": getattr(slice_ds, "Modality", None),
    #                 "StudyDescription": getattr(slice_ds, "StudyDescription", None),
    #                 "SeriesDescription": getattr(slice_ds, "SeriesDescription", None),
    #                 "SliceThickness": getattr(slice_ds, "SliceThickness", None),
    #                 "ImagePositionPatient": getattr(slice_ds, "ImagePositionPatient", None),
    #                 "ImageOrientationPatient": getattr(slice_ds, "ImageOrientationPatient", None),
    #                 "PixelSpacing": getattr(slice_ds, "PixelSpacing", None),
    #             }

    #     self.logger.info(
    #         f"Loaded via legacy path: volume_shape={volume.shape}, SOP_map_entries={len(sop_to_slice_map)}"
    #     )

    #     return volume, sop_to_slice_map, voxel_spacing, slice_info

    def get_majority_filtered_file_paths(self, series_uid: str) -> Optional[List[str]]:
        """
        Áp dụng lọc đa số và trả về danh sách đường dẫn file DICOM đã sắp xếp.

        Args:
            series_uid (str): SeriesInstanceUID

        Returns:
            Optional[List[str]]: Đường dẫn file DICOM đã sắp xếp (chỉ nhóm đa số)
        """
        self.logger.info(f"Bắt đầu lọc đa số: {series_uid}")

        # 1. Discover geometric groups
        geometric_groups = self._discover_geometric_groups(series_uid)
        if not geometric_groups:
            return None

        # 2. Select majority subgroup
        selected_datasets = self._select_majority_group(geometric_groups)
        if not selected_datasets:
            return None

        # 3. Sort slices
        sorted_slices = self._sort_slices_robust(selected_datasets)

        # 4. Build the list of file paths
        file_paths = []
        for slice_ds in sorted_slices:
            # Get the file path from the DICOM dataset (Dataset.filename)
            if hasattr(slice_ds, "filename") and slice_ds.filename:
                file_paths.append(str(slice_ds.filename))
            else:
                # If filename is missing, try to deduce it from SOPInstanceUID
                sop_uid = getattr(slice_ds, "SOPInstanceUID", None)
                if sop_uid:
                    series_path = self.series_dir / series_uid
                    dcm_file = series_path / f"{sop_uid}.dcm"
                    if dcm_file.exists():
                        file_paths.append(str(dcm_file))
                    else:
                        # As a fallback, find the file that contains the same SOPInstanceUID
                        for dcm_file in series_path.glob("*.dcm"):
                            try:
                                temp_ds = pydicom.dcmread(dcm_file, stop_before_pixels=True)
                                if getattr(temp_ds, "SOPInstanceUID", None) == sop_uid:
                                    file_paths.append(str(dcm_file))
                                    break
                            except Exception:
                                continue

        if not file_paths:
            self.logger.warning(f"Không thể lấy danh sách đường dẫn file: {series_uid}")
            return None

        self.logger.info(f"Lọc đa số xong: {len(file_paths)} file")
        return file_paths
