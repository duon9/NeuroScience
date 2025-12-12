from typing import Any, Dict, List, Tuple

import hydra
import rootutils
from lightning import LightningDataModule, LightningModule, Trainer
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
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def evaluate(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Đánh giá checkpoint đã cho trên tập test của DataModule.

    Hàm này được bọc bởi decorator tùy chọn @task_wrapper, kiểm soát hành vi khi
    lỗi xảy ra. Hữu ích cho chạy nhiều cấu hình, lưu thông tin về lần lỗi, v.v.

    :param cfg: Cấu hình DictConfig được tạo bởi Hydra.
    :return: Tuple[dict, dict] gồm các metric và dict chứa các đối tượng đã khởi tạo.
    """
    assert cfg.ckpt_path

    log.info(f"Khởi tạo datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Khởi tạo mô hình <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Khởi tạo logger...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Khởi tạo trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Ghi log siêu tham số!")
        log_hyperparameters(object_dict)

    log.info("Bắt đầu kiểm thử!")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)

    # để dự đoán, dùng trainer.predict(...)
    # predictions = trainer.predict(model=model, dataloaders=dataloaders, ckpt_path=cfg.ckpt_path)

    metric_dict = trainer.callback_metrics

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Điểm vào chính cho việc đánh giá.

    :param cfg: Cấu hình DictConfig được tạo bởi Hydra.
    """
    # áp dụng các tiện ích bổ sung
    # (ví dụ: hỏi tag nếu cfg không có, in cây cấu hình, v.v.)
    extras(cfg)

    evaluate(cfg)


if __name__ == "__main__":
    main()
