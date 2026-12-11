"""Package the deployable project:  python scripts/make_zip.py

An allowlist, so assignment materials, secrets, data and environments can never slip in.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "SkySentinel_FlytBase_Submission.zip"
INCLUDE = ["app.py", "requirements.txt", "requirements-dev.txt", "requirements-optional.txt",
           "pytest.ini", "README.md", ".env.example", ".gitignore", ".streamlit/config.toml",
           "src", "tests", "scripts", "docs"]
SKIP_SUFFIXES = {".pyc", ".db", ".pt"}


def main() -> None:
    count = 0
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in INCLUDE:
            path = ROOT / entry
            if not path.exists():
                raise SystemExit(f"Missing from project: {entry}")
            for file in [path] if path.is_file() else sorted(path.rglob("*")):
                if (file.is_file() and "__pycache__" not in file.parts
                        and file.suffix not in SKIP_SUFFIXES and file.name != ".DS_Store"):
                    archive.write(file, Path("SkySentinel") / file.relative_to(ROOT))
                    count += 1
    print(f"Wrote {OUTPUT} ({count} files, {OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
