"""Compatibility setup for ROS 2 Humble's older Python packaging toolchain."""

from setuptools import find_packages, setup


setup(
    name="omni-safety-uav",
    version="0.1.0",
    description="Latency-aware safety-state integration for omnidirectional UAV perception",
    packages=find_packages("src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
)

