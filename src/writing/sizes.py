"""True page proportions of DocLayNet, which stores every page as a square.

Only the small metadata column is read from the Hugging Face copy, not the images.

Run:  python -m writing.sizes     (about 1 minute; writes data/manifests/doclaynet_sizes.parquet)
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from rfvi.manifests import OUT_DIR as MANIFESTS

COLUMNS = ["page_hash", "original_width", "original_height"]


def main() -> None:
    fs = HfFileSystem()

    def read(path: str) -> list[dict]:
        with fs.open(path, block_size=2**20) as f:
            rows = pq.ParquetFile(f).read(columns=[f"metadata.{c}" for c in COLUMNS]).to_pylist()
        return [r["metadata"] for r in rows]

    with ThreadPoolExecutor(12) as pool:
        rows = [r for part in pool.map(read, fs.glob("datasets/docling-project/DocLayNet-v1.2/data/*.parquet"))
                for r in part]
    d = pd.DataFrame(rows)[COLUMNS].drop_duplicates("page_hash")
    d.columns = ["page", "w", "h"]
    d.to_parquet(MANIFESTS / "doclaynet_sizes.parquet", index=False)
    print(f"{len(d):,} pages")


if __name__ == "__main__":
    main()
