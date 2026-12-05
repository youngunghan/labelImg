import pytest

pytest.importorskip('pandas')

import os
import subprocess
import sys

from tools.label_to_csv import txt2csv


SCRIPT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..',
                                     'tools', 'label_to_csv.py'))


def _make_dataset(root, entries):
    labels = root / 'location' / 'train' / 'class-a'
    labels.mkdir(parents=True)
    for name, contents in entries.items():
        (labels / name).write_text(contents, encoding='utf-8')
    classes = root / 'classes.txt'
    classes.write_text('cat\n', encoding='utf-8')
    return root / 'location', classes


def _run_cli(root, location, classes, *extra):
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    return subprocess.run(
        [sys.executable, SCRIPT, '-p', 'bucket', '-l', str(location),
         '-m', 'txt', '-c', str(classes), *extra],
        cwd=root, env=env, capture_output=True, text=True, check=False)


def test_cli_skips_empty_txt_and_honors_output(tmp_path):
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    baseline_location, baseline_classes = _make_dataset(
        baseline, {'image.txt': '0 0.5 0.5 0.4 0.2\n'})
    baseline_result = _run_cli(baseline, baseline_location, baseline_classes)
    assert baseline_result.returncode == 0, baseline_result.stderr

    mixed = tmp_path / 'mixed'
    mixed.mkdir()
    location, classes = _make_dataset(
        mixed, {'image.txt': '0 0.5 0.5 0.4 0.2\n',
                'empty.txt': '', 'whitespace.txt': ' \t\n  '})
    output = mixed / 'chosen.csv'
    result = _run_cli(mixed, location, classes, '-o', str(output))

    assert result.returncode == 0, result.stderr
    assert output.read_bytes() == (baseline / 'res.csv').read_bytes()
    assert not (mixed / 'res.csv').exists()


def test_imported_txt2csv_uses_passed_class_list(tmp_path):
    labels = tmp_path / 'labels'
    labels.mkdir()
    (labels / 'image.txt').write_text(
        '0 0.5 0.5 0.4 0.2\n', encoding='utf-8')

    rows = txt2csv(str(labels), 'train', 'gs://bucket/class-a', ['cat'])

    assert rows == [[
        'train', 'gs://bucket/class-a/image.jpg', 'cat',
        0.3, 0.4, '', '', 0.7, 0.6, '', '']]


def test_cli_default_output_name_is_res_csv(tmp_path):
    location, classes = _make_dataset(
        tmp_path, {'image.txt': '0 0.5 0.5 0.4 0.2\n'})

    result = _run_cli(tmp_path, location, classes)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'res.csv').is_file()
