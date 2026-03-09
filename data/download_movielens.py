"""
download_movielens.py - Download and extract the real MovieLens Small dataset.
Run: python data/download_movielens.py
"""
import urllib.request
import zipfile
import shutil
import os

URL = "https://files.grouplens.org/datasets/movielens/ml-latest.zip"
DEST = os.path.dirname(__file__)


def download():
    zip_path = os.path.join(DEST, "ml-latest.zip")

    print("Downloading MovieLens")
    urllib.request.urlretrieve(URL, zip_path, reporthook=_progress)
    print()

    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DEST)

    # Move files to data/ root
    src = os.path.join(DEST, "ml-latest")
    for fname in ["movies.csv", "ratings.csv"]:
        shutil.move(os.path.join(src, fname), os.path.join(DEST, fname))
        print(f"  ✓ {fname}")

    # Cleanup
    shutil.rmtree(src)
    os.remove(zip_path)
    print("\nDone! movies.csv and ratings.csv are ready in data/")


def _progress(count, block_size, total_size):
    pct = int(count * block_size * 100 / total_size)
    bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
    print(f"\r  [{bar}] {pct}%", end="", flush=True)


if __name__ == "__main__":
    download()
