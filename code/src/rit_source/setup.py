import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, find_packages, setup

MODULES = (
    "_utils",
    "_criterion",
    "_splitter",
    "_tree",
)

extensions = [
    Extension(
        name=f"rit.tree.{module}",
        sources=[f"rit/tree/{module}.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-O3"],
    )
    for module in MODULES
]

setup(
    name="rit",
    version="0.1.0",
    packages=find_packages(include=["rit", "rit.*"]),
    package_data={"rit.tree": ["*.pxd"]},
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": 3},
    ),
    install_requires=[
        "numpy>=2.3.4",
        "scipy>=1.16",
        "scikit-learn>=1.9,<2",
    ],
    zip_safe=False,
)
