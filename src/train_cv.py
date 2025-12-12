#!/usr/bin/env python
"""Tập lệnh huấn luyện cho cross-validation."""

import os
import numpy as np
import subprocess
import wandb
from omegaconf import OmegaConf
from hydra import initialize, compose
import rootutils
from pathlib import Path
import time
import json

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.my_utils.kaggle_utils import get_ckpt_name


def run_cross_validation(
    experiment: str,
    n_folds: int = 5,
    except_folds: list = None,
    resume_folds: list = None,
    use_wandb: bool = True,
):
    """
    Chạy cross-validation.

    Tham số:
        experiment: Tên thí nghiệm
        n_folds: Số lượng fold
        except_folds: Danh sách các fold cần bỏ qua
        resume_folds: Danh sách các fold tiếp tục từ checkpoint
        use_wandb: Có ghi log lên Weights & Biases hay không
    """
    if except_folds is None:
        except_folds = []
    if resume_folds is None:
        resume_folds = []

    print(f"=== Bắt đầu cross-validation: {experiment} ===")
    print(f"Số fold: {n_folds}")
    print(f"Loại trừ các fold: {except_folds}")
    print(f"Tiếp tục các fold: {resume_folds}")

    # Lưu kết quả cho từng fold
    fold_results = {}

    # Chạy huấn luyện cho từng fold
    for fold in range(n_folds):
        if fold in except_folds:
            print(f"\nFold {fold}: đã bỏ qua")
            continue

        print(f"\n=== Bắt đầu fold {fold}/{n_folds} ===")

        # Tạo lệnh thực thi
        command = [
            "python",
            "/workspace/src/train.py",
            f"experiment={experiment}",
            f"data.fold={fold}",
            f"data.n_folds={n_folds}",
            f"seed={fold}",  # use fold index as seed
        ]

        # Nếu tiếp tục, thiết lập đường dẫn checkpoint
        if fold in resume_folds:
            ckpt_name = get_ckpt_name("last")
            ckpt_path = os.path.join(
                "/workspace/logs/train/runs", experiment, "checkpoints", f"fold{fold}", ckpt_name
            )
            if os.path.exists(ckpt_path):
                print(f"Tiếp tục từ checkpoint: {ckpt_path}")
                command.append(f"ckpt_path={ckpt_path}")
            else:
                print(f"Cảnh báo: không tìm thấy checkpoint: {ckpt_path}")

        # Thực thi lệnh
        print("Lệnh:", " ".join(command))
        start_time = time.time()

        try:
            result = subprocess.run(command, capture_output=False, text=True)
            if result.returncode != 0:
                print(f"Lỗi: thực thi thất bại cho fold {fold}")
                continue
        except Exception as e:
            print(f"Lỗi: ngoại lệ trong quá trình thực thi fold {fold}: {e}")
            continue

        elapsed_time = time.time() - start_time
        print(f"Fold {fold} hoàn thành (thời gian: {elapsed_time:.2f}s)")

    # Tải cấu hình (cho các đường dẫn log)
    with initialize(version_base=None, config_path="../configs"):
        cfg = compose(
            config_name="train",
            overrides=[f"experiment={experiment}"],
            return_hydra_config=True,
        )
        cfg.paths.output_dir = "${hydra.runtime.output_dir}"
        cfg.paths.work_dir = "${hydra.runtime.cwd}"
        cfg.hydra.run.dir = cfg.log_dir
        cfg.hydra.runtime.output_dir = cfg.hydra.run.dir

    # Thu thập giá trị metric
    save_dir = Path(cfg.log_dir) / "metric_values"
    save_dir.mkdir(exist_ok=True, parents=True)

    # Tải kết quả cho từng fold
    for fold in range(n_folds):
        if fold in except_folds:
            continue

        metric_file = save_dir / f"metric_value_{fold}.txt"
        if metric_file.exists():
            try:
                with open(metric_file, "r") as f:
                    result = float(f.read())
                    fold_results[f"fold_{fold}"] = result
                    print(f"Điểm fold {fold}: {result:.4f}")
            except Exception as e:
                print(f"Cảnh báo: không đọc được metric cho fold {fold}: {e}")

    # Tính trung bình/độ lệch chuẩn cho CV
    if fold_results:
        scores = [fold_results[f"fold_{fold}"] for fold in range(n_folds) if f"fold_{fold}" in fold_results]
        cv_mean = np.mean(scores)
        cv_std = np.std(scores)
        fold_results["cv_mean"] = cv_mean
        fold_results["cv_std"] = cv_std

        print(f"\n=== Kết quả cross-validation ===")
        print(f"Điểm trung bình: {cv_mean:.4f} ± {cv_std:.4f}")

        # Lưu kết quả dạng JSON
        results_file = save_dir / "cv_results.json"
        with open(results_file, "w") as f:
            json.dump(fold_results, f, indent=2)
        print(f"Đã lưu kết quả: {results_file}")
    else:
        print("Cảnh báo: không tìm thấy kết quả hợp lệ")
        cv_mean = 0.0
        cv_std = 0.0

    # Ghi log lên Weights & Biases
    if use_wandb:
        try:
            run = wandb.init(
                project="RSNA_BrainBBox_CV",
                name=f"{cfg.experiment_name}_CV",
                dir="/workspace/logs/wandb_cv",
                config=OmegaConf.to_container(cfg, resolve=False, throw_on_missing=False),
            )

            # Log fold results and CV mean
            run.log(fold_results)

            # Create a summary table
            if fold_results:
                table_data = []
                for fold in range(n_folds):
                    if f"fold_{fold}" in fold_results:
                        table_data.append([fold, fold_results[f"fold_{fold}"]])

                table = wandb.Table(columns=["Fold", "Score"], data=table_data)
                run.log({"cv_results_table": table})

            run.finish()
            print("Đã ghi log lên Weights & Biases")
        except Exception as e:
            print(f"Lỗi ghi log Weights & Biases: {e}")

    return cv_mean, cv_std, fold_results


if __name__ == "__main__":
    # Danh sách thí nghiệm
    experiment_list = [
        "251013-seg_tf-v4-nnunet_truncate1_preV6_1-ex_dav6w3-m32g64-e25-w01_005_1-s128_256_256",
    ]

    # Tham số
    n_folds = 5
    except_folds = []  # các fold cần bỏ qua
    resume_folds = []  # các fold cần tiếp tục

    # Chạy CV cho từng thí nghiệm
    for experiment in experiment_list:
        print(f"\n{'='*60}")
        print(f"Thí nghiệm: {experiment}")
        print(f"{'='*60}")

        cv_mean, cv_std, fold_results = run_cross_validation(
            experiment=experiment,
            n_folds=n_folds,
            except_folds=except_folds,
            resume_folds=resume_folds,
            use_wandb=False,
        )

        print(f"\nKết quả cuối - {experiment}:")
        print(f"  Trung bình CV: {cv_mean:.4f} ± {cv_std:.4f}")
