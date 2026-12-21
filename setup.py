# Copyright (c) 2025, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may
# not use this file except in compliance with the License. You may obtain
# a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from setuptools import setup, Extension, find_packages
import os

possible_paths = ['LD_LIBRARY_PATH', 'LIBRARY_PATH', 'CUDA_PATH']
inc_dirs = []
lib_dirs = []
for p in possible_paths:
    if p not in os.environ.keys():
        continue
    dirs = os.environ[p]
    dir_list = dirs.split(':')
    for d in dir_list:
        if d.endswith(('corex/lib64', 'corex/lib64/')):
            lib_dirs.append(d)
            inc_dirs.append(d.replace('lib64', 'include'))
        if d.endswith(('corex/lib', 'corex/lib/')):
            lib_dirs.append(d)
            inc_dirs.append(d.replace('lib', 'include'))

print("include dirs: ", inc_dirs)
print("library dirs: ", lib_dirs)

def get_pybind11_include():
    import pybind11
    return pybind11.get_include()

functions_module = Extension(
    name="_Pyixjpeg",
    sources=["pyixjpeg.cpp"],
    include_dirs=[get_pybind11_include()] + inc_dirs,
    libraries=["pthread", "cudart", "nvjpeg"],
    library_dirs=lib_dirs,
    extra_compile_args=["-fPIC", "-Wall", "-MD", "-std=c++11"],
    extra_link_args=["-Wl,--fatal-warning"],
)

setup(
    name='pyixjpeg',
    version='1.0.0',
    author='Iluvatar CoreX Team',
    description="Python interface for ixjpeg. Encode/Decode Jpeg with Iluvatar GPU Hardware Acceleration.",
    keywords=[
       "pyixjpeg",
       "ixjpeg",
       "jpeg",
       "jpg",
       "encode",
       "decode",
       "jpg encode",
       "jpg decode",
       "jpeg encode",
       "jpeg decode",
       "gpu",
       "iluvatar"
    ],
    packages=find_packages(),
    py_modules=["decode_example", "encode_example"],
    ext_modules=[functions_module],
    data_files=[
        ("", ["usage.txt"])
    ]
)
