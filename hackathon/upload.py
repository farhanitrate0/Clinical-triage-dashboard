"""Push the exported model folder and the model card to Hugging Face.

Run from the repository root, after `pip install huggingface_hub`:

    set HF_TOKEN=...   (a token with write access; never commit it)
    python hackathon/upload.py <repo_id> <path to exported model folder>

Example: python hackathon/upload.py yourname/triage-extractor C:\\models\\export

The model card is copied in as README.md. It still contains TODO markers until you fill
them, and this script refuses to upload while any remain.
Kaggle has no equivalent script here: upload the same folder in the Kaggle Models UI.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

CARD = Path(__file__).parent / "MODEL_CARD.md"


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    repo_id, folder = sys.argv[1], Path(sys.argv[2])
    if not folder.is_dir():
        raise SystemExit(f"Not a folder: {folder}")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN first")

    card = CARD.read_text(encoding="utf-8")
    left = card.count("TODO")
    if left:
        raise SystemExit(
            f"MODEL_CARD.md still has {left} TODO marker(s); fill them first"
        )

    from huggingface_hub import HfApi

    with tempfile.TemporaryDirectory() as staging:
        shutil.copytree(folder, staging, dirs_exist_ok=True)
        (Path(staging) / "README.md").write_text(card, encoding="utf-8")
        api = HfApi(token=token)
        # Private: review it, then make it public yourself in the repo settings.
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=staging, repo_id=repo_id, repo_type="model")
    print(f"Uploaded to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
