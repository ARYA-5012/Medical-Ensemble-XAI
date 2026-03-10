"""Minimal setup.py to make `src` importable as a package."""

from setuptools import setup, find_packages

setup(
    name="medical-ensemble-xai",
    version="0.1.0",
    description=(
        "Uncertainty-Aware Ensemble Learning with Cross-Model "
        "Explainability Consensus for Medical Image Diagnosis"
    ),
    author="Research Team",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "pytorch-lightning>=2.1.0",
    ],
)
