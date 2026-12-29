import ast
from pathlib import Path

from libs import utils

ROOT = Path(__file__).resolve().parent.parent


def _runtime_py_files():
    return [ROOT / 'labelImg.py', *sorted((ROOT / 'libs').rglob('*.py'))]


def test_ustr_module_removed():
    assert not (ROOT / 'libs' / 'ustr.py').exists()


def test_no_pyqt4_ustr_or_sip_setapi_in_runtime():
    for path in _runtime_py_files():
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith('PyQt4'), path
                    assert alias.name != 'libs.ustr', path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith('PyQt4'), path
                assert node.module != 'libs.ustr', path
            elif isinstance(node, ast.Attribute) and node.attr == 'setapi':
                if isinstance(node.value, ast.Name) and node.value.id == 'sip':
                    raise AssertionError(f'sip.setapi found in {path}')
        assert 'PyQt4' not in source, path


def test_utils_py2_qt4_helpers_removed_and_trimmed_works():
    for name in ('have_qstring', 'util_qt_strlistclass', 'QT5'):
        assert not hasattr(utils, name), name
    assert utils.trimmed('  hello  ') == 'hello'


def test_label_to_csv_classes_reader_handles_bom_and_newlines(tmp_path):
    csv_source = (ROOT / 'tools' / 'label_to_csv.py').read_text(encoding='utf-8')
    assert 'codecs' not in csv_source
    assert "encoding='utf-8-sig', newline=''" in csv_source
    for ending in ('\n', '\r\n', '\r'):
        classes = tmp_path / 'classes.txt'
        classes.write_bytes(('\ufeffcat' + ending + 'dog' + ending).encode('utf-8'))
        with open(classes, 'r', encoding='utf-8-sig', newline='') as f:
            labels = [line.rstrip('\r\n') for line in f]
        assert labels == ['cat', 'dog']


def test_no_pyqt5_imports_in_runtime():
    for path in _runtime_py_files():
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith('PyQt5'), path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith('PyQt5'), path


def test_fresh_interpreter_startup_blocks_pyqt5(tmp_path):
    import os
    import subprocess
    import sys

    profile = tmp_path / 'profile'
    profile.mkdir()
    # Seed a legacy PyQt5-format settings file to exercise migration at startup.
    import pickle
    pkl = profile / '.labelImgSettings.pkl'
    pkl.write_bytes(
        b'\x80\x04}'
        + pickle.dumps('window/size', protocol=4)[2:-1]
        + b'csip\n_unpickle_type\n'
        + pickle.dumps(('PyQt5.QtCore', 'QSize', (800, 600)), protocol=4)[2:-1]
        + b'Rs.'
    )
    script = (
        "import sys\n"
        "class _BlockPyQt5:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PyQt5' or fullname.startswith('PyQt5.'):\n"
        "            raise AssertionError('Blocked PyQt5 import: ' + fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPyQt5())\n"
        "from PySide6.QtCore import QSize\n"
        "from labelImg import get_main_app\n"
        "app, win = get_main_app(['labelImg.py'])\n"
        "assert win.size() == QSize(800, 600), win.size()\n"
        "win.set_clean()\n"
        "win.close()\n"
        "assert not any(m == 'PyQt5' or m.startswith('PyQt5.') for m in sys.modules)\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', HOME=str(profile),
               USERPROFILE=str(profile), APPDATA=str(profile), XDG_CONFIG_HOME=str(profile))
    proc = subprocess.run(
        [sys.executable, '-c', script],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
