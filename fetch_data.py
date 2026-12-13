import kagglehub

from pathlib import Path

datasets_dir = Path("~/datasets").expanduser()

# Download latest version
path = kagglehub.dataset_download("pdavpoojan/the-rvlcdip-dataset-test", output_dir=str(datasets_dir))

print("Path to dataset files:", path)
