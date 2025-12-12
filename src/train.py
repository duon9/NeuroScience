from typing import Any, Dict, List, Optional, Tuple

import os
import hydra
import lightning as L
import rootutils
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# Thiết lập root ở trên tương đương với:
# - Thêm thư mục gốc dự án vào PYTHONPATH
#       (giúp không cần cài dự án như một package)
#       (cần thiết trước khi import các module nội bộ, ví dụ `from src import utils`)
# - Thiết lập biến môi trường PROJECT_ROOT
#       (được dùng làm cơ sở cho các đường dẫn trong "configs/paths/default.yaml")
#       (giữ cho đường dẫn tệp thống nhất dù chạy ở đâu)
# - Tải biến môi trường từ tệp ".env" trong thư mục gốc
#
# Bạn có thể bỏ phần này nếu:
# 1. Cài đặt dự án như một package hoặc chuyển các file entry vào thư mục gốc dự án
# 2. Đặt `root_dir` là "." trong "configs/paths/default.yaml"
#
# Tham khảo thêm: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Huấn luyện mô hình. Có thể đánh giá trên tập test, dùng trọng số tốt nhất
    đạt được trong quá trình huấn luyện.

    Hàm này được bọc bởi decorator tùy chọn @task_wrapper, kiểm soát hành vi khi
    lỗi xảy ra. Hữu ích cho chạy nhiều cấu hình, lưu thông tin về lần lỗi, v.v.

    :param cfg: Cấu hình DictConfig được tạo bởi Hydra.
    :return: Bộ đôi gồm các metric và dict chứa các đối tượng đã khởi tạo.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Khởi tạo datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Khởi tạo mô hình <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Khởi tạo callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Khởi tạo logger...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Khởi tạo trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Ghi log siêu tham số!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Bắt đầu huấn luyện!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Bắt đầu kiểm thử!")
        ckpt_path = None
        checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
        if checkpoint_callback is not None:
            ckpt_path = getattr(checkpoint_callback, "last_model_path", "") or None
        if ckpt_path is None:
            log.warning("Không tìm thấy ckpt cuối! Dùng trọng số hiện tại để kiểm thử...")
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Đường dẫn ckpt cuối: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Điểm vào chính cho việc huấn luyện.

    :param cfg: Cấu hình DictConfig được tạo bởi Hydra.
    :return: Optional[float] giá trị metric được tối ưu.
    """
    # áp dụng các tiện ích bổ sung
    # (ví dụ: hỏi tag nếu cfg không có, in cây cấu hình, v.v.)
    extras(cfg)

    # huấn luyện mô hình
    metric_dict, _ = train(cfg)

    # lấy an toàn giá trị metric phục vụ tối ưu siêu tham số dựa trên Hydra
    metric_value = get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))

    # Lưu metric_value ra tệp
    save_dir = os.path.join(cfg.log_dir, "metric_values")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, f"metric_value_{cfg.data.fold}.txt"), "w") as f:
        f.write(str(metric_value))

    # trả về metric đã tối ưu
    return metric_value


if __name__ == "__main__":
    main()
