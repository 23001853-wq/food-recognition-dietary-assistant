"""Build a checksum-verified source package for the ten V4.1 Kaggle notebooks."""

from pathlib import Path

from package_v41 import package

PATTERNS = ("src/food_assistant/**/*.py", "configs/v41/*.json", "notebooks/kaggle/v4/*.ipynb")
DEPENDENCIES = (
    "torch",
    "torchvision",
    "numpy",
    "Pillow",
    "scikit-learn",
    "psutil",
    "matplotlib",
    "opencv-python-headless",
    "faiss-cpu==1.13.2",
    "transformers==4.57.6",
    "safetensors",
    "PyYAML",
    "setuptools==69.5.1",
    "tqdm",
    "pandas",
    "requests",
)
DESTINATION = Path("artifacts/reports/v41/packages")


def main():
    """Package source and configuration only, preserving all prior archive versions."""
    files = {p.as_posix(): p for pattern in PATTERNS for p in Path(".").glob(pattern)}
    files.update(
        {
            name: Path(name)
            for name in ("scripts/train_v41.py", "scripts/grounded_v41.py", "pyproject.toml")
        }
    )
    target = package(files, DESTINATION, "source", list(DEPENDENCIES))
    print(target)


if __name__ == "__main__":
    main()
