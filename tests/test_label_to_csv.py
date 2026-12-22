import pytest

pytest.importorskip('pandas')

import os
from pathlib import Path
import subprocess
import sys
from unittest import mock

from tools.label_to_csv import txt2csv, xml2csv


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


def _run_cli(root, location, classes=None, *extra):
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    command = [sys.executable, SCRIPT, '-p', 'bucket', '-l', str(location),
               '-m', 'txt']
    if classes is not None:
        command.extend(['-c', str(classes)])
    command.extend(extra)
    return subprocess.run(
        command,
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


@pytest.mark.parametrize('class_id', [1, -1])
def test_cli_rejects_out_of_range_class_ids_without_partial_csv(tmp_path, class_id):
    location, classes = _make_dataset(
        tmp_path, {'valid.txt': '0 0.5 0.5 0.2 0.2\n',
                   'invalid.txt': f'0 0.5 0.5 0.2 0.2\n{class_id} 0.5 0.5 0.2 0.2\n'})
    result = _run_cli(tmp_path, location, classes)

    assert result.returncode != 0
    assert 'invalid.txt:2' in result.stderr
    assert not (tmp_path / 'res.csv').exists()


def test_cli_reads_bom_classes_and_accepts_trailing_whitespace(tmp_path):
    location, classes = _make_dataset(
        tmp_path, {'image.txt': '0\t0.5\t0.5\t0.4\t0.2 \t\n'})
    classes.write_bytes(b'\xef\xbb\xbfcat\n')
    result = _run_cli(tmp_path, location, classes)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'res.csv').read_text(encoding='utf-8').startswith(
        'train,gs://bucket/class-a/image.jpg,cat,')


def test_default_classes_uses_only_label_root_and_excludes_class_file(tmp_path):
    location, explicit_classes = _make_dataset(
        tmp_path, {'image.txt': '0 0.5 0.5 0.2 0.2\n'})
    root_classes = location / 'classes.txt'
    root_classes.write_text('root-class\n', encoding='utf-8')
    output = tmp_path / 'root.csv'
    result = _run_cli(tmp_path, location, None, '-o', str(output))

    assert result.returncode == 0, result.stderr
    assert ',root-class,' in output.read_text(encoding='utf-8')

    explicit_output = tmp_path / 'explicit.csv'
    explicit_result = _run_cli(
        tmp_path, location, explicit_classes, '-o', str(explicit_output))
    assert explicit_result.returncode == 0, explicit_result.stderr
    assert ',cat,' in explicit_output.read_text(encoding='utf-8')

    nested_only = tmp_path / 'nested-only'
    nested_location, nested_classes = _make_dataset(
        nested_only, {'image.txt': '0 0.5 0.5 0.2 0.2\n'})
    (nested_location / 'train' / 'class-a' / 'classes.txt').write_text(
        nested_classes.read_text(encoding='utf-8'), encoding='utf-8')
    nested_result = _run_cli(nested_only, nested_location)
    assert nested_result.returncode == 0, nested_result.stderr
    assert 'Warning: using default class file' in nested_result.stdout
    bundled_first = (Path(__file__).resolve().parents[1] / 'data' / 'predefined_classes.txt').read_text(
        encoding='utf-8-sig').splitlines()[0]
    nested_csv = (nested_only / 'res.csv').read_text(encoding='utf-8')
    assert f',{bundled_first},' in nested_csv
    assert ',cat,' not in nested_csv

    direct_labels = tmp_path / 'direct-labels'
    direct_labels.mkdir()
    (direct_labels / 'image.txt').write_text(
        '0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
    (direct_labels / 'classes.txt').write_text(
        'not-an-annotation\n', encoding='utf-8')
    assert txt2csv(str(direct_labels), 'train', 'gs://bucket/class-a',
                   ['cat']) == [[
                       'train', 'gs://bucket/class-a/image.jpg', 'cat',
                       0.4, 0.4, '', '', 0.6, 0.6, '', '']]


def test_xml2csv_normalizes_non_square_dimensions_and_clamps_coordinates(tmp_path):
    xml = tmp_path / 'sample.xml'
    xml.write_text('''<annotation>
  <size><width>200</width><height>100</height></size>
  <object><name>cat</name><bndbox>
    <xmin>-20</xmin><ymin>20</ymin><xmax>240</xmax><ymax>120</ymax>
  </bndbox></object>
</annotation>''', encoding='utf-8')
    rows = xml2csv(str(tmp_path), 'train', 'gs://bucket/class-a')

    assert rows == [[
        'train', 'gs://bucket/class-a/sample.jpg', 'cat',
        0.0, 0.2, '', '', 1.0, 1.0, '', '']]


def test_txt2csv_clamps_all_normalized_coordinates(tmp_path):
    labels = tmp_path / 'labels'
    labels.mkdir()
    (labels / 'image.txt').write_text(
        '0 0.5 0.5 2.0 2.0\n', encoding='utf-8')

    rows = txt2csv(str(labels), 'train', 'gs://bucket/class-a', ['cat'])

    assert rows == [[
        'train', 'gs://bucket/class-a/image.jpg', 'cat',
        0.0, 0.0, '', '', 1.0, 1.0, '', '']]


def test_txt2csv_reads_bom_label_like_plain_utf8(tmp_path):
    plain = tmp_path / 'plain'
    bom = tmp_path / 'bom'
    plain.mkdir()
    bom.mkdir()
    (plain / 'image.txt').write_bytes(b'0 0.5 0.5 0.2 0.2\n')
    (bom / 'image.txt').write_bytes(b'\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n')
    (bom / 'empty.txt').write_bytes(b'\xef\xbb\xbf')

    plain_rows = txt2csv(str(plain), 'train', 'gs://bucket/class-a', ['cat'])
    with mock.patch('tools.label_to_csv.pd.read_csv',
                    wraps=__import__('pandas').read_csv) as read_csv:
        bom_rows = txt2csv(str(bom), 'train', 'gs://bucket/class-a', ['cat'])

    assert bom_rows == plain_rows
    assert read_csv.call_args.kwargs['encoding'] == 'utf-8-sig'


def test_cli_converts_bom_label_and_writes_expected_row(tmp_path):
    location, classes = _make_dataset(tmp_path, {})
    label_dir = location / 'train' / 'class-a'
    (label_dir / 'image.txt').write_bytes(
        b'\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n')

    result = _run_cli(tmp_path, location, classes)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'res.csv').read_text(encoding='utf-8').splitlines() == [
        'train,gs://bucket/class-a/image.jpg,cat,0.4,0.4,,,0.6,0.6,,'
    ]


def test_cli_preserves_spaces_in_class_names(tmp_path):
    location, classes = _make_dataset(
        tmp_path, {'image.txt': '0 0.5 0.5 0.2 0.2\n'})
    classes.write_text('  bus  \n', encoding='utf-8')
    result = _run_cli(tmp_path, location, classes)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'res.csv').read_text(encoding='utf-8').splitlines() == [
        'train,gs://bucket/class-a/image.jpg,  bus  ,0.4,0.4,,,0.6,0.6,,'
    ]
