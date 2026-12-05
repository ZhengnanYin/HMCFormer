from pathlib import Path

from setuptools import setup


root = Path(__file__).resolve().parent
requirements = (root / "requirements.txt").read_text().splitlines()

setup(
    name="hmcformer",
    version="0.1.0",
    license="MIT",
    description="HMCFormer for lightweight image super-resolution",
    url="https://github.com/ZhengnanYin/HMCFormer",
    python_requires=">=3.10",
    py_modules=["hmcformer_main_arch"],
    package_dir={"": "basicsr/archs"},
    install_requires=[line for line in requirements if line and not line.startswith("#")],
)
