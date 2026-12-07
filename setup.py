from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
setup(
    name="trace-context-repair",
    version="0.1.0",
    description="Budget-neutral context repair for multi-hop retrieval-augmented QA",
    long_description=(ROOT / "README.md").read_text(),
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    package_dir={"": "src"},
    packages=find_packages(str(ROOT / "src")),
    install_requires=[line.strip() for line in (ROOT / "requirements.txt").read_text().splitlines()
                      if line.strip() and not line.startswith("#")],
)
