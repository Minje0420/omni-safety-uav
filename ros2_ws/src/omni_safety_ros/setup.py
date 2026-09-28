from setuptools import find_packages, setup


package_name = "omni_safety_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/onboard.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Omni Safety Maintainer",
    maintainer_email="maintainer@example.invalid",
    description="ROS 2 adapters for the Omni Safety core",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "safety_supervisor = omni_safety_ros.safety_supervisor:main",
            "px4_command_guard = omni_safety_ros.px4_command_guard:main",
            "safety_planner = omni_safety_ros.safety_planner_node:main",
            "remote_perception_client = omni_safety_ros.remote_perception_client:main",
            "navigation_adapter = omni_safety_ros.navigation_adapter:main",
            "temporal_fisheye_mapper = omni_safety_ros.temporal_fisheye_mapper:main",
        ]
    },
)
