import modal
import subprocess
import os
from pathlib import Path

DATASET_DIR = Path("/workspace/data/")

dataset_volume = modal.Volume.from_name("dataset-volume-v2", create_if_missing=True)

base_image = (
    modal.Image.debian_slim()
    .apt_install("git", "dcm2niix", "libgdcm-tools")
    .uv_pip_install(
        "torch",
        "transformers",
        "rootutils",
        "numpy",
        "pandas",
        "tqdm",
        "pydicom",
        "nibabel",
        "SimpleITK",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1", 
        "nnUNet_raw": "/workspace/data/nnUNet/nnUNet_raw",
        "nnUNet_preprocessed": "/workspace/data/nnUNet/nnUNet_preprocessed",
        "nnUNet_results": "/workspace/data/nnUNet/nnUNet_results",
    })
    .add_local_dir(
        ".",
        remote_path="/root/rsna/",
        ignore=modal.FilePatternMatcher.from_file(".gitignore"),
    )
)

app = modal.App(
    image=base_image,
    volumes={
        "/workspace/data": dataset_volume,
    },
)

@app.function(
            # gpu = "A100-40GB",
            gpu = None,
            cpu=16,
            memory=64 * 1024,
            timeout=60 * 60 * 12)
def exec_cmd(cmd):
    cmd = cmd.strip()
    env = os.environ.copy()

    print("[exec] Bắt đầu")
    if not cmd:
        print("[exec] Không có lệnh; không có gì để chạy.")
        return
    print("[exec] Lệnh:\n" + cmd)

    bash_cmd = f"set -euxo pipefail; {cmd}"
    proc = subprocess.Popen(
        bash_cmd,
        shell=True,
        executable="/bin/bash",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"{line.rstrip()}")
    finally:
        returncode = proc.wait()

    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)

    print("[exec] Hoàn thành thành công")


@app.local_entrypoint()
def run():
    cmd = {
        "create_nnUnet_data": "python /workspace/src/nnUnet_utils/create_nnunet_dataset.py --dataset-id 3"
    }
    exec_cmd.remote("find /root/rsna -mindepth 1 -maxdepth 1 ! -name 'data' -exec mv -t /workspace/ {} +")
    exec_cmd.remote("pip install -e /workspace/nnUNet")
    exec_cmd.remote("ls -la /workspace/data/")
                                                            