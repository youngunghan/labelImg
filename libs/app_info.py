"""Fork metadata and Help dialog text builders (no top-level Qt imports)."""

import sys

from libs import __version__


FORK_REPO_URL = 'https://github.com/youngunghan/labelImg'
FORK_TUTORIAL_URL = 'https://github.com/youngunghan/labelImg#usage'
FORK_HOTKEYS_URL = 'https://github.com/youngunghan/labelImg#hotkeys'


def build_info_dialog_text(
    app_name,
    *,
    version=None,
    python_version=None,
    qt_version=None,
    pyqt_version=None,
):
    """Build the text shown in Help > Information."""
    resolved_version = __version__ if version is None else version
    resolved_python = sys.version.split()[0] if python_version is None else python_version
    lines = [
        f'Name: {app_name} (youngunghan fork)',
        f'App Version: {resolved_version}',
        f'Repository: {FORK_REPO_URL}',
        f'Python: {resolved_python}',
    ]
    if qt_version is not None:
        lines.append(f'Qt: {qt_version}')
    if pyqt_version is not None:
        lines.append(f'PyQt5: {pyqt_version}')
    lines.extend([
        '',
        'Source License: MIT License (original upstream by Tzutalin and contributors).',
        'Binary Runtime: PyQt5 (GPL v3) / Qt (LGPL v3); packaged Windows binaries',
        'are distributed under GPL v3 terms. See THIRD_PARTY_NOTICES.md and',
        'Help > About Qt for third-party licensing details.',
    ])
    return '\n'.join(lines)
