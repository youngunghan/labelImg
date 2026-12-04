#!/usr/bin/env python
# -*- coding: utf-8 -*-

from setuptools import setup, find_packages, Command
from sys import platform as _platform
from shutil import rmtree
from setuptools.command.build_py import build_py as _build_py
import sys
import os

here = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, here)
from libs.build_resources import compile_qt_resources

NAME = 'labelImg'
# 3.7+, not 3.0+: labelImg.py imports libs.inference / libs.assist at module top,
# and those use `from __future__ import annotations` (3.7+) and dataclasses (3.7+).
# On 3.3-3.6 the app would not merely lose the AI feature, it would fail to import
# at all (SyntaxError / ImportError), so the declared support matrix has to move
# with the code. Keep this in step with the classifiers below.
REQUIRES_PYTHON = '>=3.7'
REQUIRED_DEP = ['pyqt5', 'lxml']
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

with open(os.path.join(here, 'libs', '__init__.py')) as f:
    exec(f.read(), about)

with open("README.rst", "rb") as readme_file:
    readme = readme_file.read().decode("UTF-8")

with open("HISTORY.rst", "rb") as history_file:
    history = history_file.read().decode("UTF-8")

# OS specific settings
SET_REQUIRES = []
if _platform == "linux" or _platform == "linux2":
   # linux
   print('linux')
elif _platform == "darwin":
   # MAC OS X
   SET_REQUIRES.append('py2app')

required_packages = find_packages()
required_packages.append('labelImg')

APP = [NAME + '.py']
OPTIONS = {
    'argv_emulation': True,
    'iconfile': 'resources/icons/app.icns'
}

class UploadCommand(Command):
    """Support setup.py upload."""

    description=readme + '\n\n' + history,

    user_options = []

    @staticmethod
    def status(s):
        """Prints things in bold."""
        print('\033[1m{0}\033[0m'.format(s))

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        try:
            self.status('Removing previous builds…')
            rmtree(os.path.join(here, 'dist'))
        except OSError:
            self.status('Fail to remove previous builds..')
            pass

        self.status('Building Source and Wheel (universal) distribution…')
        os.system(
            '{0} setup.py sdist bdist_wheel --universal'.format(sys.executable))

        self.status('Uploading the package to PyPI via Twine…')
        os.system('twine upload dist/*')

        self.status('Pushing git tags…')
        os.system('git tag -d v{0}'.format(about['__version__']))
        os.system('git tag v{0}'.format(about['__version__']))
        # os.system('git push --tags')

        sys.exit()


class BuildPyCommand(_build_py):
    """Build Python modules and compile the Qt resource collection."""

    def run(self):
        super().run()
        qrc = os.path.join(here, 'resources.qrc')
        output = os.path.join(self.build_lib, 'libs', 'resources.py')
        compile_qt_resources(qrc, output, here)


setup(
    app=APP,
    name=NAME,
    version=about['__version__'],
    description="LabelImg is a graphical image annotation tool and label object bounding boxes in images",
    long_description=readme + '\n\n' + history,
    author="TzuTa Lin",
    author_email='tzu.ta.lin@gmail.com',
    url='https://github.com/tzutalin/labelImg',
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
        # 3.3-3.6 dropped: see REQUIRES_PYTHON above.
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
    ],
    package_data={'labelImg': ['data/predefined_classes.txt']},
    options={'py2app': OPTIONS},
    setup_requires=SET_REQUIRES,
    # $ setup.py publish support.
    cmdclass={
        'upload': UploadCommand,
        'build_py': BuildPyCommand,
    }
)
