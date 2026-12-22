from setuptools import Extension, setup
from Cython.Build import cythonize


setup(ext_modules=cythonize([
    Extension('hcm.signal._filter_kernels', ['hcm/signal/_filter_kernels.py'], optional=True),
    Extension('hcm.signal._synthesis_kernels', ['hcm/signal/_synthesis_kernels.py'], optional=True),
], build_dir='build/cython', compiler_directives={'language_level': 3}))
