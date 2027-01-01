from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools.check_release_version import check, read_version


VERSION = '1.8.6+fork.15'
RELEASE_TAG = 'v1.8.6-fork.15'
TESTS_DIR = Path(__file__).resolve().parent
SCRIPT = TESTS_DIR.parent / 'tools' / 'check_release_version.py'


def test_matching_tag():
    ok, message = check(f'refs/tags/{RELEASE_TAG}', VERSION)
    assert ok
    assert RELEASE_TAG in message
    assert VERSION in message


@pytest.mark.parametrize('tag', ['v1.8.6-fork.14', 'v1.8.6-fork.13', 'v1.8.6-fork.12', 'v1.8.6-fork.11', 'v1.8.6-fork.10', 'v1.8.6-fork.9', 'v1.8.6-fork.1', 'v1.8.6', 'v1.8.6-Fork.15'])
def test_mismatched_tag(tag):
    ok, message = check(f'refs/tags/{tag}', VERSION)
    assert not ok
    assert f'release tag {tag} does not match' in message
    assert VERSION in message
    assert f'expected {RELEASE_TAG}' in message


@pytest.mark.parametrize(('tag', 'matches'), [('V1.8.6-fork.15', True), ('V1.8.6-fork.14', False)])
def test_uppercase_v_tag_is_enforced(tag, matches):
    ok, message = check(f'refs/tags/{tag}', VERSION)
    assert ok is matches
    assert tag in message
    assert 'not a release tag' not in message
    assert VERSION in message


@pytest.mark.parametrize('ref', ['refs/heads/master', 'refs/pull/1/merge', 'refs/tags/release-1'])
def test_non_release_ref(ref):
    ok, message = check(ref, VERSION)
    assert ok
    assert ref in message
    assert 'not a release tag' in message
    assert VERSION in message


def test_repository_version_is_pep440():
    version = read_version()
    assert version == VERSION
    try:
        from packaging.version import Version
    except ImportError:
        assert re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+\+fork\.[0-9]+', version)
    else:
        assert str(Version(version)) == version


@pytest.mark.parametrize(('tag', 'exit_code'), [(RELEASE_TAG, 0), ('v1.8.6-fork.13', 1)])
def test_cli_exit_code(tag, exit_code):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), f'refs/tags/{tag}'],
        cwd=TESTS_DIR, capture_output=True, text=True, check=False,
    )
    assert result.returncode == exit_code
    message = result.stdout if exit_code == 0 else result.stderr
    assert tag in message
    assert VERSION in message


def test_cli_without_ref_prints_usage_to_stderr():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=TESTS_DIR, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert result.stderr.strip() == 'Usage: python tools/check_release_version.py <git-ref>'
    assert result.stdout == ''


def test_release_workflow_passes_ref_through_environment():
    workflow_path = TESTS_DIR.parent / '.github' / 'workflows' / 'release.yml'
    workflow = workflow_path.read_text(encoding='utf-8')

    _, check_header, after_check = workflow.partition('      - name: Check tag matches version\n')
    assert check_header
    assert '      - name: Install dependencies\n' in after_check

    check_step = after_check.split('\n      - ', 1)[0].splitlines()
    run_line, = (line.strip() for line in check_step if line.startswith('        run:'))
    assert '${{' not in run_line
    assert run_line == 'run: python tools/check_release_version.py "$env:RELEASE_REF"'
    assert '        shell: pwsh' in check_step
    env_header = check_step.index('        env:')
    assert check_step[env_header + 1] == '          RELEASE_REF: ${{ github.ref }}'
