import ntpath
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

import labelImg
from libs.labelDialog import LabelDialog
from test_predefined_classes import _finish_box
from test_save_integrity import qt_app


@pytest.fixture
def class_files(qt_app, tmp_path, monkeypatch):
    windows, messages, editor_inputs, slot_errors = [], [], [], []
    editor_reply = ('', False)

    def reply_to_editor(parent, title, prompt, current):
        editor_inputs.append(current)
        return editor_reply

    def record_window(window):
        windows.append(window)
        return window

    monkeypatch.setattr(QInputDialog, 'getMultiLineText', reply_to_editor)
    for method in ('critical', 'warning', 'information', 'question'):
        monkeypatch.setattr(QMessageBox, method,
                            lambda parent, title, message, *args, method=method:
                            messages.append((method, title, message)) or QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'exec', lambda box: messages.append(
        ('exec', box.windowTitle(), box.text())) or QMessageBox.Cancel)
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: slot_errors.append(error))

    def launch(path=None, *, cli=False):
        if not cli:
            return record_window(labelImg.MainWindow(default_prefdef_class_file=path))
        args = ['labelImg']
        if path is not None:
            args += ['', str(path)]
        return record_window(labelImg.get_main_app(args)[1])

    def edit(window, text, *, accept=True):
        nonlocal editor_reply
        editor_reply = (text, accept)
        action = next(action for action in window.findChildren(QAction)
                      if action.text() == 'Edit Default Classes')
        action.trigger()

    def configure(location='source', *, frozen=False, bundled_data=b'bundled\n'):
        package = tmp_path / location / 'labelImg'
        monkeypatch.setattr(labelImg, '__file__', str(package / 'labelImg.py'))
        monkeypatch.setattr(sys, 'frozen', frozen, raising=False)
        bundled = package / 'data' / 'predefined_classes.txt'
        bundled.parent.mkdir(parents=True)
        if bundled_data is not None:
            bundled.write_bytes(bundled_data)
        exe_dir = tmp_path / 'exe'
        exe_dir.mkdir()
        monkeypatch.setattr(sys, 'executable', str(exe_dir / 'labelImg.exe'))
        return SimpleNamespace(bundled=bundled, adjacent=exe_dir / 'predefined_classes.txt',
                               user=tmp_path / 'labelImg' / 'predefined_classes.txt')

    yield SimpleNamespace(configure=configure, launch=launch, edit=edit, messages=messages,
                          editor_inputs=editor_inputs, record_window=record_window)
    for window in windows:
        window.set_clean()
        window.close()
    assert slot_errors == []


def _make_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _assert_classes(window, path, classes):
    assert Path(window.predefined_classes_file) == path
    assert window.label_hist == classes
    combo = window.default_label_combo_box.cb
    assert [combo.itemText(index) for index in range(combo.count())] == classes


@pytest.mark.parametrize('location', ['source', 'site-packages'])
def test_explicit_file_is_read_and_edited(class_files, tmp_path, location):
    paths = class_files.configure(location)
    _make_file(paths.user, b'profile\n')
    explicit = _make_file(tmp_path / 'explicit.txt', '\ufeff버스\r\n\r\ncar\r\n'.encode('utf-8'))

    window = class_files.launch(str(explicit), cli=True)
    _assert_classes(window, explicit, ['버스', 'car'])
    class_files.edit(window, '  기차\n\ncar\n')

    assert class_files.editor_inputs == ['버스\ncar']
    _assert_classes(window, explicit, ['기차', 'car'])
    assert explicit.read_bytes() == '기차\ncar\n'.encode('utf-8')
    assert paths.user.read_bytes() == b'profile\n'
    assert paths.bundled.read_bytes() == b'bundled\n'
    assert class_files.messages == []


def test_main_missing_explicit_file_stays_missing_until_editor_save(class_files, tmp_path, monkeypatch):
    class_files.configure()
    explicit = tmp_path / 'missing.txt'
    get_main_app = labelImg.get_main_app
    windows = []

    def record_app(argv):
        app, window = get_main_app(argv)
        windows.append(class_files.record_window(window))
        return app, window

    monkeypatch.delenv('LABELIMG_SELF_TEST', raising=False)
    monkeypatch.setattr(sys, 'argv', ['labelImg', '', str(explicit)])
    monkeypatch.setattr(labelImg, 'get_main_app', record_app)
    monkeypatch.setattr(QApplication, 'exec', lambda *args: 0)

    assert labelImg.main() == 0
    [window] = windows
    _assert_classes(window, explicit, [])
    [(method, title, message)] = class_files.messages
    assert (method, title) == ('critical', 'Class file missing')
    assert str(explicit) in message
    assert not explicit.exists()

    class_files.edit(window, 'cancelled', accept=False)
    assert not explicit.exists()
    class_files.edit(window, 'created')
    _assert_classes(window, explicit, ['created'])
    assert explicit.read_bytes() == b'created\n'


def test_cli_empty_class_file_uses_implicit_classes(class_files, tmp_path):
    paths = class_files.configure('site-packages')
    save_dir = tmp_path / 'labels'
    save_dir.mkdir()

    _, window = labelImg.get_main_app(['labelImg', '', '', str(save_dir)])
    class_files.record_window(window)
    _assert_classes(window, paths.bundled, ['bundled'])
    assert Path(window.default_save_dir) == save_dir
    class_files.edit(window, 'edited')

    _assert_classes(window, paths.user, ['edited'])
    assert paths.user.read_bytes() == b'edited\n'
    assert paths.bundled.read_bytes() == b'bundled\n'
    assert class_files.messages == []


def test_missing_explicit_classes_prompt_for_default_label(class_files, tmp_path, monkeypatch):
    class_files.configure('site-packages')
    explicit = tmp_path / 'missing.txt'
    window = class_files.launch(str(explicit))
    _assert_classes(window, explicit, [])
    prompts = []
    monkeypatch.setattr(LabelDialog, 'pop_up',
                        lambda self, *, text: prompts.append(text) or 'manual')
    window.use_default_label_checkbox.setChecked(True)
    window.single_class_mode.setChecked(True)
    window.lastLabel = 'previous'
    box = _finish_box(window)

    window.new_shape()

    assert prompts == ['']
    assert box.label == 'manual' and window.label_hist == ['manual']
    assert class_files.messages[0][1] == 'Class file missing'
    assert not explicit.exists()


def test_reload_empty_classes_clears_previous_default(class_files):
    paths = class_files.configure()
    window = class_files.launch()
    assert window.default_label == 'bundled'

    window.reload_predefined_classes([])

    _assert_classes(window, paths.bundled, [])
    assert window.default_label is None


def test_source_uses_and_edits_checkout_file(class_files):
    paths = class_files.configure()
    _make_file(paths.user, b'profile\n')

    window = class_files.launch(cli=True)
    _assert_classes(window, paths.bundled, ['bundled'])
    class_files.edit(window, 'source edit')

    assert paths.bundled.read_bytes() == b'source edit\n'
    assert paths.user.read_bytes() == b'profile\n'
    assert class_files.messages == []


def test_source_bootstrap_publishes_person(class_files, monkeypatch):
    paths = class_files.configure(bundled_data=None)
    replaced = _record_publish(monkeypatch, paths.bundled)

    window = class_files.launch()

    _assert_classes(window, paths.bundled, ['person'])
    assert replaced == [(False, b'person\n')]
    assert not paths.user.exists()
    assert class_files.messages == []


@pytest.mark.parametrize('location', ['site-packages', 'dist-packages'])
def test_pip_migrates_edited_package_to_profile(class_files, location):
    package_edit = '\ufeff버스\r\n\r\ncar\r\n'.encode('utf-8')
    paths = class_files.configure(location, bundled_data=package_edit)

    window = class_files.launch(cli=True)
    _assert_classes(window, paths.bundled, ['버스', 'car'])
    assert not paths.user.exists()
    class_files.edit(window, '버스\ncar\n기차')

    assert class_files.editor_inputs == ['버스\ncar']
    _assert_classes(window, paths.user, ['버스', 'car', '기차'])
    assert paths.user.read_bytes() == '버스\ncar\n기차\n'.encode('utf-8')
    assert paths.bundled.read_bytes() == package_edit
    _assert_classes(class_files.launch(), paths.user, ['버스', 'car', '기차'])
    assert class_files.messages == []


def test_pip_missing_packaged_classes_waits_for_editor_save(class_files):
    paths = class_files.configure('site-packages', bundled_data=None)

    window = class_files.launch(cli=True)
    _assert_classes(window, paths.bundled, [])
    assert not list(paths.bundled.parent.iterdir())
    assert not paths.user.parent.exists()
    assert not list(paths.adjacent.parent.iterdir())
    assert class_files.messages == []

    class_files.edit(window, 'created')

    _assert_classes(window, paths.user, ['created'])
    assert paths.user.read_bytes() == b'created\n'
    assert not list(paths.bundled.parent.iterdir())
    assert class_files.messages == []


@pytest.mark.parametrize('profile', ['appdata', 'xdg', 'config'])
def test_pip_already_migrated_uses_profile(class_files, tmp_path, monkeypatch, profile):
    paths = class_files.configure('site-packages')
    if profile == 'appdata':
        monkeypatch.setattr(labelImg.platform, 'system', lambda: 'Windows')
        monkeypatch.setenv('APPDATA', str(tmp_path / 'appdata'))
        paths.user = tmp_path / 'appdata' / 'labelImg' / 'predefined_classes.txt'
    else:
        monkeypatch.setattr(labelImg.platform, 'system', lambda: 'Linux')
    if profile == 'xdg':
        monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'xdg'))
        paths.user = tmp_path / 'xdg' / 'labelImg' / 'predefined_classes.txt'
    if profile == 'config':
        monkeypatch.delenv('XDG_CONFIG_HOME')
        paths.user = tmp_path / '.config' / 'labelImg' / 'predefined_classes.txt'
    _make_file(paths.user, b'prior edit\n')

    window = class_files.launch()
    _assert_classes(window, paths.user, ['prior edit'])
    class_files.edit(window, 'second edit')

    assert paths.user.read_bytes() == b'second edit\n'
    assert paths.bundled.read_bytes() == b'bundled\n'
    assert class_files.messages == []


@pytest.mark.parametrize(('os_name', 'override', 'subdirs'), [
    ('Linux', 'XDG_CONFIG_HOME', ('.config',)),
    ('Windows', 'APPDATA', ('AppData', 'Roaming')),
], ids=['xdg', 'appdata'])
def test_pip_ignores_relative_profile_override(class_files, tmp_path, monkeypatch, os_name, override, subdirs):
    paths = class_files.configure('site-packages')
    home = tmp_path / 'home'
    home.mkdir()
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv(override, 'relcfg')
    monkeypatch.setattr(labelImg.platform, 'system', lambda: os_name)
    monkeypatch.chdir(first)
    profile = home.joinpath(*subdirs, 'labelImg', 'predefined_classes.txt')

    window = class_files.launch(cli=True)
    _assert_classes(window, paths.bundled, ['bundled'])
    class_files.edit(window, 'profile edit')
    assert not (first / 'relcfg').exists()
    assert profile.read_bytes() == b'profile edit\n'

    monkeypatch.chdir(second)
    _assert_classes(class_files.launch(cli=True), profile, ['profile edit'])
    assert class_files.messages == []


@pytest.mark.parametrize(('os_name', 'override', 'subdirs'), [
    ('Linux', 'XDG_CONFIG_HOME', ('.config',)),
    ('Windows', 'APPDATA', ('AppData', 'Roaming')),
], ids=['config', 'appdata'])
def test_profile_fallback_uses_native_separators(tmp_path, monkeypatch, os_name, override, subdirs):
    home = ntpath.normpath(str(tmp_path))
    monkeypatch.setenv('USERPROFILE', home)
    monkeypatch.delenv(override)
    # Exercise Windows path semantics even on POSIX, without touching global os.path.
    monkeypatch.setattr(labelImg, 'os', SimpleNamespace(environ=os.environ, path=ntpath))

    path = labelImg.MainWindow._profile_classes_file(SimpleNamespace(os_name=os_name))

    assert path == ntpath.join(home, *subdirs, 'labelImg', 'predefined_classes.txt')


def _record_publish(monkeypatch, target):
    replaced = []
    replace = os.replace

    def inspect(source, destination):
        if Path(destination) == target:
            temp = Path(source)
            assert temp.parent == target.parent and temp != target
            replaced.append((target.exists(), temp.read_bytes()))
        return replace(source, destination)

    monkeypatch.setattr(os, 'replace', inspect)
    return replaced


def test_frozen_explicit_seeds_adjacent_once(class_files, tmp_path, monkeypatch):
    paths = class_files.configure(frozen=True)
    seed_data = b'\xef\xbb\xbfseed\r\n\r\n'
    explicit = _make_file(tmp_path / 'explicit.txt', seed_data)
    _make_file(paths.user, b'profile\n')
    replaced = _record_publish(monkeypatch, paths.adjacent)

    window = class_files.launch(explicit, cli=True)
    _assert_classes(window, paths.adjacent, ['seed'])
    assert paths.adjacent.read_bytes() == seed_data
    assert replaced == [(False, seed_data)]

    explicit.write_bytes(b'new seed\n')
    window = class_files.launch(str(explicit))
    _assert_classes(window, paths.adjacent, ['seed'])
    class_files.edit(window, 'exe edit')
    assert replaced == [(False, seed_data), (True, b'exe edit\n')]
    assert paths.adjacent.read_bytes() == b'exe edit\n'
    assert paths.user.read_bytes() == b'profile\n'
    assert explicit.read_bytes() == b'new seed\n'
    assert class_files.messages == []


def test_frozen_explicit_bootstrap_failure_uses_cli_file(class_files, tmp_path, monkeypatch):
    paths = class_files.configure(frozen=True)
    explicit = _make_file(tmp_path / 'explicit.txt', b'cli seed\n')
    attempted = []
    atomic_write_bytes = labelImg.atomic_write_bytes

    def deny_adjacent_write(target, data):
        if Path(target) == paths.adjacent:
            attempted.append(data)
            raise PermissionError('read-only executable directory')
        return atomic_write_bytes(target, data)

    monkeypatch.setattr(labelImg, 'atomic_write_bytes', deny_adjacent_write)

    window = class_files.launch(explicit, cli=True)

    _assert_classes(window, explicit, ['cli seed'])
    assert attempted == [b'cli seed\n']
    assert explicit.read_bytes() == b'cli seed\n'
    assert not paths.adjacent.exists()
    assert not paths.user.parent.exists()
    assert class_files.messages == []


@pytest.mark.parametrize('winner', ['adjacent', 'user'])
def test_frozen_existing_class_file_wins(class_files, winner):
    paths = class_files.configure(frozen=True)
    paths.adjacent.write_bytes(b'legacy edit\n')
    classes = ['legacy edit']
    if winner == 'user':
        _make_file(paths.user, b'profile edit\n')
        classes = ['profile edit']

    window = class_files.launch()
    _assert_classes(window, getattr(paths, winner), classes)
    class_files.edit(window, 'updated')

    assert getattr(paths, winner).read_bytes() == b'updated\n'
    if winner == 'user':
        assert paths.adjacent.read_bytes() == b'legacy edit\n'
    else:
        assert not paths.user.exists()
    assert class_files.messages == []


@pytest.mark.parametrize('seed', [b'bundled\n', None], ids=['bundled', 'person'])
def test_frozen_bootstrap_publishes_next_to_exe(class_files, monkeypatch, seed):
    paths = class_files.configure(frozen=True, bundled_data=seed)
    expected = seed or b'person\n'
    replaced = _record_publish(monkeypatch, paths.adjacent)

    window = class_files.launch()

    _assert_classes(window, paths.adjacent, [expected.decode('utf-8').strip()])
    assert paths.adjacent.read_bytes() == expected
    assert replaced == [(False, expected)]
    assert not paths.user.exists()
    assert class_files.messages == []


def test_frozen_read_only_exe_directory_bootstraps_profile(class_files, monkeypatch):
    paths = class_files.configure(frozen=True)
    directory = paths.adjacent.parent
    mode = stat.S_IMODE(directory.stat().st_mode)
    if os.name == 'posix':
        directory.chmod(0o555)
    if os.name != 'posix' or os.access(directory, os.W_OK):
        # Windows needs an ACL for directory access. Root bypasses POSIX mode bits.
        open_fd = os.open

        def deny_create(path, flags, *args, **kwargs):
            if Path(path).parent == directory and flags & os.O_CREAT:
                raise PermissionError('read-only executable directory')
            return open_fd(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, 'open', deny_create)

    try:
        replaced = _record_publish(monkeypatch, paths.user)
        window = class_files.launch()
        _assert_classes(window, paths.user, ['bundled'])
        assert replaced == [(False, b'bundled\n')]
        _assert_classes(class_files.launch(), paths.user, ['bundled'])
        [(method, _, message)] = class_files.messages
        assert method == 'critical' and str(paths.user) in message
        assert not paths.adjacent.exists()
        assert paths.bundled.read_bytes() == b'bundled\n'
    finally:
        if os.name == 'posix':
            directory.chmod(mode)


@pytest.mark.parametrize('frozen', [True, False], ids=['implicit-frozen', 'explicit-source'])
def test_edit_read_only_class_file(class_files, frozen):
    paths = class_files.configure(frozen=frozen)
    target = paths.adjacent if frozen else paths.bundled
    target.write_bytes(b'existing\n')
    mode = stat.S_IMODE(target.stat().st_mode)
    target.chmod(stat.S_IREAD)
    try:
        window = class_files.launch(None if frozen else str(target))
        _assert_classes(window, target, ['existing'])
        class_files.edit(window, 'replacement')

        [(method, _, message)] = class_files.messages
        assert target.read_bytes() == b'existing\n'
        if frozen:
            _assert_classes(window, paths.user, ['replacement'])
            assert paths.user.read_bytes() == b'replacement\n'
            assert method == 'warning' and str(paths.user) in message
        else:
            _assert_classes(window, target, ['existing'])
            assert not paths.user.exists()
            assert method == 'critical' and str(target) in message
    finally:
        target.chmod(mode)


@pytest.mark.parametrize('location', ['source', 'site-packages'])
def test_failed_editor_replace_leaves_previous_state(class_files, monkeypatch, location):
    paths = class_files.configure(location, bundled_data=b'old contents\r\n')
    target = paths.bundled if location == 'source' else paths.user
    window = class_files.launch()
    replace = os.replace
    attempted = []

    def reject_publish(source, destination):
        if Path(destination) == target:
            attempted.append(Path(source).read_bytes())
            raise OSError('injected replace failure')
        return replace(source, destination)

    monkeypatch.setattr(os, 'replace', reject_publish)
    class_files.edit(window, 'replacement')

    assert attempted == [b'replacement\n']
    _assert_classes(window, paths.bundled, ['old contents'])
    assert paths.bundled.read_bytes() == b'old contents\r\n'
    assert not paths.user.exists()
    assert list(target.parent.glob('.labelimg-*.tmp')) == []
    [(method, _, message)] = class_files.messages
    assert method == 'critical' and 'injected replace failure' in message
