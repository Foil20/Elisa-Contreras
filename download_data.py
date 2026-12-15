"""Download CIFAKE from Kaggle and link it at data/cifake.
Needs a Kaggle account; kagglehub will prompt for credentials if required
(or set KAGGLE_USERNAME / KAGGLE_KEY)."""
import os

import kagglehub

path = kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")
print("Downloaded to:", path)

os.makedirs("data", exist_ok=True)
link = os.path.join("data", "cifake")
if not os.path.exists(link):
    try:
        os.symlink(path, link, target_is_directory=True)
        print("Linked", link, "->", path)
    except OSError:
        print(f"Could not symlink. Use --data-dir {path} instead.")
print("Expected layout: <data-dir>/train/{REAL,FAKE} and <data-dir>/test/{REAL,FAKE}")
