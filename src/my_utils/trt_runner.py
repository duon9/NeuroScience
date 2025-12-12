#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trình chạy gọn nhẹ để thực thi engine TensorRT qua Python API.

Tính năng:
- Giả định explicit batch (EXPLICIT_BATCH trong xuất ONNX)
- Một đầu vào và một đầu ra (input, logits)
- Hỗ trợ shape động (N và các chiều không gian) bằng cách đặt binding shape mỗi lần chạy
- Thực thi bất đồng bộ trên cùng stream với tensor CUDA của PyTorch đầu vào
"""

from __future__ import annotations

import os
from typing import Optional

import torch


class TRTRunner:
    """Trình chạy TensorRT cho mô hình một đầu vào, một đầu ra."""

    def __init__(self, engine_path: str, device: torch.device | int | None = None):
        # Args:
        #     engine_path: Path to the TensorRT engine file (.engine)
        if not os.path.isfile(engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

        import tensorrt as trt  # type: ignore

        # Cố định thiết bị CUDA một cách rõ ràng (tránh lệch ngữ cảnh khi đa GPU)
        if isinstance(device, int):
            self.device = torch.device(f"cuda:{device}")
        elif isinstance(device, torch.device):
            self.device = device
        else:
            # Bind to current device when unspecified
            cur = torch.cuda.current_device() if torch.cuda.is_available() else 0
            self.device = torch.device(f"cuda:{cur}")

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)

        # Tạo engine và ngữ cảnh thực thi trên thiết bị mục tiêu
        with torch.cuda.device(self.device):
            with open(engine_path, "rb") as f:
                engine_bytes = f.read()
            self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")
        # Tạo ngữ cảnh thực thi trên cùng thiết bị
        with torch.cuda.device(self.device):
            self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create execution context")

        # Khởi tạo với giả định API tensor I/O của TensorRT 10.7
        self.io_tensor_num = self.engine.num_io_tensors
        self.input_name: Optional[str] = None
        self.output_name: Optional[str] = None

        for i in range(self.io_tensor_num):
            tensor_name = self.engine.get_tensor_name(i)
            tensor_mode = self.engine.get_tensor_mode(tensor_name)
            if tensor_mode == self.trt.TensorIOMode.INPUT and self.input_name is None:
                self.input_name = tensor_name
            elif tensor_mode == self.trt.TensorIOMode.OUTPUT and self.output_name is None:
                self.output_name = tensor_name

        if self.input_name is None:
            raise RuntimeError("Failed to locate input tensor binding")
        if self.output_name is None:
            raise RuntimeError("Failed to locate output tensor binding")

        # Ánh xạ dtype đầu ra sang torch dtype
        trt_dtype_out = self.engine.get_tensor_dtype(self.output_name)
        trt_dtype_in = self.engine.get_tensor_dtype(self.input_name)

        self.torch_dtype_out = self._to_torch_dtype(trt_dtype_out)
        self.torch_dtype_in = self._to_torch_dtype(trt_dtype_in)

    # ===== Tiện ích nội bộ =====
    def _to_torch_dtype(self, trt_dtype) -> torch.dtype:
        # Chuyển tensorrt.DataType sang torch.dtype
        if trt_dtype == self.trt.DataType.FLOAT:
            return torch.float32
        if trt_dtype == self.trt.DataType.HALF:
            return torch.float16
        if trt_dtype == self.trt.DataType.INT8:
            # Not expected for this use case
            return torch.int8
        if trt_dtype == self.trt.DataType.INT32:
            return torch.int32
        # Default to fp32
        return torch.float32

    # ===== Suy luận =====
    def run(self, x: torch.Tensor, *, enforce_half_output: bool = True) -> torch.Tensor:
        """Chạy suy luận với engine.

        Args:
            x: Tensor CUDA đầu vào (N, C, H, W) hoặc (N, C, D, H, W)
            enforce_half_output: Chuyển đầu ra sang float16 (phù hợp dtype gộp của nnUNet)
        Returns:
            Tensor logits đầu ra (N, C_out, ...)
        """
        if x.device.type != "cuda":
            raise RuntimeError("TRTRunner supports CUDA tensors only")
        # Di chuyển đầu vào sang thiết bị thực thi nếu đang ở GPU khác
        if x.device != self.device:
            x = x.to(self.device)
        if x.dtype != self.torch_dtype_in:
            x = x.to(dtype=self.torch_dtype_in)
        if not x.is_contiguous():
            x = x.contiguous()

        # Thực thi trong ngữ cảnh thiết bị mục tiêu
        with torch.cuda.device(self.device):
            # Đặt shape đầu vào (cho shape động)
            in_shape = tuple(int(d) for d in x.shape)
            # Dùng API I/O rõ ràng của TensorRT 10.7
            self.context.set_input_shape(self.input_name, in_shape)

            # Lấy shape đầu ra
            out_shape = tuple(int(d) for d in self.context.get_tensor_shape(self.output_name))
            # Cấp phát tensor đầu ra
            y = torch.empty(out_shape, dtype=self.torch_dtype_out, device=x.device)

            # Dùng stream PyTorch hiện tại cho thực thi bất đồng bộ
            stream = torch.cuda.current_stream(x.device)

            try:
                self.context.set_tensor_address(self.input_name, int(x.data_ptr()))
                self.context.set_tensor_address(self.output_name, int(y.data_ptr()))
            except Exception as e:
                raise RuntimeError(f"Thiết lập set_tensor_address thất bại: {e}")

            ok = self.context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        if not ok:
            raise RuntimeError("Thực thi TensorRT thất bại")

        # Chuyển sang half precision nếu được yêu cầu
        if enforce_half_output and y.dtype != torch.float16:
            return y.to(dtype=torch.float16)
        return y
