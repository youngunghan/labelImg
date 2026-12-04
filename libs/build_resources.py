"""Build helper for compiling the Qt resource collection."""

import os


def compile_qt_resources(qrc, output, repo_root):
    if not os.path.isfile(qrc):
        raise RuntimeError('Qt resource build failed: resources.qrc was not found')
    os.makedirs(os.path.dirname(output), exist_ok=True)
    previous_cwd = os.getcwd()
    try:
        os.chdir(repo_root)
        try:
            from PyQt5 import pyrcc_main
        except ImportError as exc:
            raise RuntimeError('Qt resource build failed: PyQt5 is required') from exc
        if not pyrcc_main.processResourceFile([qrc], output, False):
            raise RuntimeError('Qt resource build failed: pyrcc5 returned failure')
    finally:
        os.chdir(previous_cwd)
    if not os.path.isfile(output):
        raise RuntimeError('Qt resource build failed: no resources.py was generated')
