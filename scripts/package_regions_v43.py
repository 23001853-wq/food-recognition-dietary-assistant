"""Write the private Kaggle kernel folder for the region experiment, without uploading."""

import json

from food_assistant.config import PROJECT_ROOT

FOLDER = PROJECT_ROOT / "artifacts/kaggle"
NAME = "v43-food-regions"


def write(name=NAME):
    """Embed the config and mask-cleaning module in one self-contained script."""

    def read(name):
        return (PROJECT_ROOT / name).read_text(encoding="utf-8")

    code = read("scripts/kaggle_regions_v43.py")
    code = code.replace('"__CONFIG__"', repr(read("configs/v43/region_experiment.json")))
    code = code.replace('"__REGIONS__"', repr(read("src/food_assistant/ml/regions.py")))
    compile(code, "train.py", "exec")
    kernel = dict(
        id=f"linhonnh/{name}",
        title=name,
        code_file="train.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=True,
        enable_internet=True,
        machine_shape="NvidiaTeslaT4",
        dataset_sources=[
            "linhonnh/food-v43-training-assets",
            "dansbecker/food-101",
            "linhonnh/pretrained",
        ],
        kernel_sources=[],
        competition_sources=[],
        model_sources=[],
    )
    folder = FOLDER / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train.py").write_text(code, encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps(kernel, indent=2), encoding="utf-8")
    return folder / "train.py"


if __name__ == "__main__":
    print(write())
