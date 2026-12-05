"""Check that a release ref matches the version used by setup.py."""

from pathlib import Path
import sys


def read_version():
    version_file = Path(__file__).resolve().parent.parent / 'libs' / '__init__.py'
    about = {}
    exec(version_file.read_text(encoding='utf-8'), about)
    return about['__version__']


def check(ref, version):
    tag_prefix = 'refs/tags/'
    if not ref.lower().startswith(tag_prefix + 'v'):
        return True, f'{ref} is not a release tag (version {version}).'

    tag = ref[len(tag_prefix):]
    expected = 'v' + version.replace('+', '-', 1)
    if tag[0].lower() + tag[1:] == expected:
        return True, f'Release tag {tag} matches version {version}.'

    return False, f'Error: release tag {tag} does not match version {version} (expected {expected}).'


def main(args):
    if len(args) != 1:
        print('Usage: python tools/check_release_version.py <git-ref>', file=sys.stderr)
        return 2

    ok, message = check(args[0], read_version())
    print(message, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
