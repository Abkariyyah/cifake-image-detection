"""Package only the code and notebook needed for a Colab run."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a code-only Colab transfer ZIP")
    parser.add_argument("--output", default="dist/cifake-colab-project.zip")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    output = project_root / args.output
    if output.exists():
        raise FileExistsError(f"Bundle already exists; choose a new --output path: {output}")
    files = [project_root / name for name in (
        "README.md", "requirements.txt", "AI_Image_Detection_Project_Proposal (1).pdf",
        "CIFAKE_Image_Detection.ipynb",
    )]
    files += sorted((project_root / "cifake").glob("*.py"))
    files += sorted((project_root / "tests").glob("test_*.py"))
    files += sorted((project_root / "notebooks").glob("*.ipynb"))
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Bundle inputs are missing: {missing}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, arcname=path.relative_to(project_root))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"Created {output} ({output.stat().st_size:,} bytes)")
    print(f"SHA-256: {digest}")
    print(f"Files: {len(files)}; no dataset, credentials, or checkpoints included")


if __name__ == "__main__":
    main()
