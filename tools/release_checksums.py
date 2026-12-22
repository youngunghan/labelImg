"""Write and strictly verify lowercase SHA-256 checksum files for releases."""

import argparse
import hashlib
from pathlib import Path
import re
import sys


_HEX64_LINE_RE = re.compile(r'^([a-f0-9]{64})\r?\n\Z')


def sha256_file(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def write_checksum(path):
    target = Path(path)
    if not target.is_file():
        raise ValueError(f'Missing file for checksum generation: {target}')
    digest = sha256_file(target)
    checksum_path = target.with_name(target.name + '.sha256')
    checksum_path.write_text(digest + '\n', encoding='ascii')
    return checksum_path, digest


def verify_checksum(path):
    target = Path(path)
    checksum_path = target.with_name(target.name + '.sha256')
    if not target.is_file():
        raise ValueError(f'Missing release file: {target}')
    if not checksum_path.is_file():
        raise ValueError(f'Missing checksum file: {checksum_path}')
    try:
        with checksum_path.open('r', encoding='ascii', newline='') as handle:
            raw = handle.read()
    except UnicodeDecodeError as exc:
        raise ValueError(f'Invalid non-ASCII checksum file: {checksum_path}') from exc
    match = _HEX64_LINE_RE.match(raw)
    if match is None:
        raise ValueError(
            f'Invalid SHA256 digest in {checksum_path}: expected exactly 64 lowercase hex characters and a single newline'
        )
    expected = match.group(1)
    actual = sha256_file(target)
    if actual != expected:
        raise ValueError(f'SHA256 mismatch for {target}: expected {expected}, got {actual}')
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description='Write or verify strict lowercase SHA-256 checksum files.')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('write', 'verify'):
        cmd = sub.add_parser(name)
        cmd.add_argument('files', nargs='+')
    args = parser.parse_args(argv)

    try:
        for file_path in args.files:
            if args.command == 'write':
                checksum_path, digest = write_checksum(file_path)
                print(f'{digest}  {checksum_path}')
            else:
                digest = verify_checksum(file_path)
                print(f'OK {digest}  {file_path}')
        return 0
    except ValueError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
