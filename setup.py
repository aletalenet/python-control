from setuptools import Extension, setup
import numpy as np

ext_modules = [
    Extension(
        "control._native.lti_sim",
        sources=["control/_native/lti_sim.c"],
        include_dirs=[np.get_include()],
    )
]

setup(ext_modules=ext_modules)
