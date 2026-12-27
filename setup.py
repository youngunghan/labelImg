#!/usr/bin/env python
# -*- coding: utf-8 -*-

from setuptools import setup, find_packages
from sys import platform as _platform
from setuptools.command.build_py import build_py as _build_py
import sys
import os

here = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, here)
from libs.build_resources import compile_qt_resources

NAME = 'labelImg'
# The [ai] extra sets the Python 3.8 floor because onnxruntime>=1.15 includes
# 3.8 wheels. On Python 3.8, pip picks an older compatible release.
# CI pip-installs base dependencies and runs the suite on 3.8, 3.9, 3.12, and 3.13 ([ai] on 3.12 only).
REQUIRES_PYTHON = '>=3.8'
REQUIRED_DEP = ['pyqt5!=5.15.12,!=5.15.13', 'lxml']
# `pip install -e ".[ai]"`: what the ONNX model backends (libs/inference/yolo_onnx.py)
# need, and nothing else. Deliberately OUT of REQUIRED_DEP -- labelImg stays a plain
# annotation tool on a base install, where build_backend() simply returns None and the
# AI actions are greyed out. onnxruntime>=1.15 is the first release whose wheels cover
# the Python range above; numpy is unpinned because onnxruntime already pins what it can
# work with. No opencv: the letterbox resize is done in numpy (libs/inference/yolo_onnx.py),
# and cv2 is not needed until the mask work of a later phase.
EXTRA_DEP = {
    'ai': ['onnxruntime>=1.15', 'numpy'],
}
about = {}

with open(os.path.join(here, 'libs', '__init__.py'), encoding='utf-8') as f:
    exec(f.read(), about)

with open(os.path.join(here, 'README.rst'), encoding='utf-8') as readme_file:
    readme = readme_file.read()

with open(os.path.join(here, 'HISTORY.rst'), encoding='utf-8') as history_file:
    history = history_file.read()

required_packages = find_packages(exclude=('tests', 'tests.*', 'build-tools', 'tools'))
required_packages.append('labelImg')

APP = [NAME + '.py']
OPTIONS = {
    'argv_emulation': True,
    'iconfile': 'resources/icons/app.icns'
}

extra_setup_kwargs = {}
if _platform == 'darwin' and 'py2app' in sys.argv:
    # py2app is only used for dedicated manual macOS .app bundle builds, never
    # for PEP 517 isolated sdist/wheel builds.
    extra_setup_kwargs['app'] = APP
    extra_setup_kwargs['options'] = {'py2app': OPTIONS}


class BuildPyCommand(_build_py):
    """Build Python modules and compile the Qt resource collection."""

    def run(self):
        super().run()
        qrc = os.path.join(here, 'resources.qrc')
        output = os.path.join(self.build_lib, 'libs', 'resources.py')
        compile_qt_resources(qrc, output, here)


setup(
    name=NAME,
    version=about['__version__'],
    description="LabelImg is a graphical image annotation tool and label object bounding boxes in images",
    long_description=readme + '\n\n' + history,
    long_description_content_type='text/x-rst',
    author="TzuTa Lin",
    author_email='tzu.ta.lin@gmail.com',
    url='https://github.com/youngunghan/labelImg',
    project_urls={
        'Source': 'https://github.com/youngunghan/labelImg',
        'Issues': 'https://github.com/youngunghan/labelImg/issues',
        'Changelog': 'https://github.com/youngunghan/labelImg/blob/master/FORK_CHANGES.md',
        'Upstream': 'https://github.com/HumanSignal/labelImg',
    },
    python_requires=REQUIRES_PYTHON,
    package_dir={'labelImg': '.'},
    packages=required_packages,
    entry_points={
        'console_scripts': [
            'labelImg=labelImg.labelImg:main'
        ]
    },
    include_package_data=True,
    install_requires=REQUIRED_DEP,
    extras_require=EXTRA_DEP,
    license="MIT license",
    zip_safe=False,
    keywords='labelImg labelTool development annotation deeplearning',
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Natural Language :: English',
        'Programming Language :: Python :: 3',
        # 3.7 and older dropped: see REQUIRES_PYTHON above.
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
    ],
    package_data={'labelImg': ['data/predefined_classes.txt']},
    cmdclass={
        'build_py': BuildPyCommand,
    },
    **extra_setup_kwargs,
)
