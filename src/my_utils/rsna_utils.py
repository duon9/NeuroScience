from typing import Tuple, Optional
import numpy as np
from pathlib import Path
import nibabel as nib
from nibabel.orientations import (
    io_orientation,
    axcodes2ornt,
    ornt_transform,
    apply_orientation,
)


def reorient_nifti_to_lps(nii_img, return_zyx=True):
    """
    Reorient a NIfTI image to LPS+ orientation.

    Args:
        nii_img: nibabel.Nifti1Image
        return_zyx (bool): Whether to reorder axes (X,Y,Z)->(Z,Y,X)

    Returns:
        np.ndarray: Image data reoriented to LPS+
        Tuple: Reoriented voxel spacing (LPS+)
    """
    # Hướng hiện tại
    ornt_src = io_orientation(nii_img.affine)
    # Mã hướng LPS+ mong muốn
    desired = axcodes2ornt(("L", "P", "S"))
    # Tính phép biến đổi hướng
    transform = ornt_transform(ornt_src, desired)
    # Áp dụng phép biến đổi lên dữ liệu
    data_aligned = apply_orientation(nii_img.get_fdata(), transform)
    # Thu gọn dữ liệu 4D về 3D nếu cần
    if data_aligned.ndim == 4:
        print(f"Chuyển 4D sang 3D: {data_aligned.shape}")
        if data_aligned.shape[-1] == 1:
            data_aligned = data_aligned.squeeze(-1)
        else:
            raise ValueError(f"Last axis of 4D data is not 1: {data_aligned.shape}")

    if return_zyx:
        # Sắp xếp lại thứ tự trục (X,Y,Z)->(Z,Y,X)
        data_zyx = np.transpose(data_aligned, (2, 1, 0))
    else:
        data_zyx = data_aligned

    # Lấy khoảng cách voxel trực tiếp từ header NIfTI
    original_spacing = nii_img.header.get_zooms()[:3]

    # Sắp xếp lại thứ tự khoảng cách theo phép biến đổi hướng
    # Dùng chỉ số giá trị tuyệt đối lớn nhất trên mỗi hàng của ma trận biến đổi
    spacing_mapping = []
    for i in range(3):
        # Chỉ số cột có giá trị tuyệt đối lớn nhất tại hàng i
        max_idx = np.argmax(np.abs(transform[i, :3]))
        spacing_mapping.append(max_idx)

    # Sắp xếp lại khoảng cách gốc để khớp với thứ tự trục sau biến đổi
    transformed_spacing = tuple(original_spacing[idx] for idx in spacing_mapping)

    if return_zyx:
        # Cuối cùng đổi thứ tự trục (X,Y,Z)->(Z,Y,X)
        final_spacing = (transformed_spacing[2], transformed_spacing[1], transformed_spacing[0])
    else:
        final_spacing = transformed_spacing

    return data_zyx, final_spacing


def load_nifti(nifti_path: Path) -> Tuple[np.ndarray, np.ndarray, nib.Nifti1Image]:
    """
    Load a NIfTI file.

    Returns:
        volume: Volume (X,Y,Z)
        spacing: Voxel spacing (X,Y,Z) in mm
        nifti_obj: NIfTI object
    """
    nii = nib.load(str(nifti_path))

    data = nii.get_fdata(dtype=np.float32)
    spacing = np.array(nii.header.get_zooms())

    return data, spacing, nii


def load_nifti_and_convert_to_ras(nifti_path: Path) -> Tuple[np.ndarray, np.ndarray, nib.Nifti1Image]:
    """
    Tải tệp NIfTI và chuyển về hướng RAS.

    Returns:
        volume: Volume in RAS orientation (X,Y,Z)
        spacing: Voxel spacing (X,Y,Z) in mm
        nifti_obj: NIfTI object after RAS conversion
    """
    nii = nib.load(str(nifti_path))

    ras_nifti = nib.as_closest_canonical(nii)
    data = ras_nifti.get_fdata(dtype=np.float32)
    spacing = np.array(ras_nifti.header.get_zooms())

    return data, spacing, ras_nifti


class SphereMaskGenerator:
    """Generate spherical masks."""

    def __init__(self, default_label: int = 14):
        """
        Initialize the generator.

        Args:
            default_label (int): Default mask label value
        """
        self.default_label = default_label

    def create_sphere_mask(
        self,
        center: Tuple[int, int, int],
        radius_mm: float,
        volume_shape: Tuple[int, int, int],
        voxel_spacing: Tuple[float, float, float],
        label: Optional[int] = None,
    ) -> np.ndarray:
        """
        Create a spherical mask.

        Args:
            center (Tuple[int, int, int]): Center coordinate (z, y, x)
            radius_mm (float): Radius in millimeters
            volume_shape (Tuple[int, int, int]): Volume shape (Z, Y, X)
            voxel_spacing (Tuple[float, float, float]): Voxel spacing (Z, Y, X)
            label (int, optional): Mask label value

        Returns:
            np.ndarray: Spherical mask
        """
        if label is None:
            label = self.default_label

        z_center, y_center, x_center = center
        z_max, y_max, x_max = volume_shape
        z_spacing, y_spacing, x_spacing = voxel_spacing

        # Tránh chia cho 0
        if abs(z_spacing) < 1e-6:
            print(
                f"Cảnh báo: Khoảng cách trục Z gần bằng 0 ({z_spacing}). Sử dụng khoảng cách trục X ({x_spacing})."
            )
            z_spacing = x_spacing

        if abs(x_spacing) < 1e-6:
            print("Lỗi: Khoảng cách trục X cũng gần bằng 0. Không thể tạo mặt nạ hình cầu.")
            return np.zeros(volume_shape, dtype=np.uint8)

        # Tạo lưới tọa độ 3D (meshgrid)
        z_coords, y_coords, x_coords = np.mgrid[0:z_max, 0:y_max, 0:x_max]

        # Tính khoảng cách (mm) từ tâm mỗi voxel tới tâm chỉ định
        distances = np.sqrt(
            ((z_coords - z_center) * z_spacing) ** 2
            + ((y_coords - y_center) * y_spacing) ** 2
            + ((x_coords - x_center) * x_spacing) ** 2
        )

        # Gán nhãn cho các voxel nằm trong bán kính chỉ định
        mask = np.zeros(volume_shape, dtype=np.uint8)
        mask[distances <= radius_mm] = label

        return mask
