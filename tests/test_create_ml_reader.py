import json
import os
import sys
import tempfile
import unittest

dir_name = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(dir_name, '..'))

from unittest import mock

from PySide6.QtGui import QImage

from libs.create_ml_io import CreateMLReader, CreateMLWriter, load_create_ml_annotations
from libs.labelFile import LabelFile


class TestCreateMLReader(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def write_json(self, entries):
        path = os.path.join(self.dir, 'ann.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(entries, f, ensure_ascii=False)
        return path

    @staticmethod
    def entry(image, verified, label='person'):
        return {'image': image, 'verified': verified,
                'annotations': [{'label': label,
                                 'coordinates': {'x': 50, 'y': 50, 'width': 20, 'height': 20}}]}

    def test_verified_read_from_matching_entry_not_first(self):
        # first entry verified=True, ours=False — the badge must be ours
        path = self.write_json([self.entry('other.png', True),
                                self.entry('mine.png', False)])
        self.assertFalse(CreateMLReader(path, 'mine.png').verified)
        # and the other way around
        path = self.write_json([self.entry('other.png', False),
                                self.entry('mine.png', True)])
        self.assertTrue(CreateMLReader(path, 'mine.png').verified)
        # image not in the file at all -> stays False
        path = self.write_json([self.entry('other.png', True)])
        self.assertFalse(CreateMLReader(path, 'absent.png').verified)

    def test_non_ascii_label_roundtrips_as_utf8(self):
        # utf-8 JSON with a Korean label must load regardless of the OS
        # locale encoding (used to be opened with the platform default).
        path = self.write_json([self.entry('mine.png', False, label='사람')])
        reader = CreateMLReader(path, 'mine.png')
        shapes = reader.get_shapes()
        self.assertEqual(1, len(shapes))
        self.assertEqual('사람', shapes[0][0])

    def test_reader_rejects_invalid_and_overflowing_boxes(self):
        bad_coords = [
            {'x': 10 ** 400, 'y': 50, 'width': 20, 'height': 20},
            {'x': 1.7e308, 'y': 50, 'width': 1e308, 'height': 20},
            {'x': 1e20, 'y': 50, 'width': 1.0, 'height': 20},
            {'x': 50, 'y': 50, 'width': -5, 'height': 20},
            {'x': 50, 'y': 50, 'width': 0, 'height': 0},
        ]
        for coords in bad_coords:
            with self.subTest(coords=coords):
                path = os.path.join(self.dir, 'bad.json')
                with open(path, 'w', encoding='utf-8') as f:
                    if isinstance(coords['x'], int) and coords['x'] > 10 ** 100:
                        f.write('[{"image": "a.png", "annotations": [{"label": "p", '
                                '"coordinates": {"x": %d, "y": 50, "width": 20, "height": 20}}]}]'
                                % coords['x'])
                    else:
                        json.dump([{'image': 'a.png', 'annotations': [
                            {'label': 'p', 'coordinates': coords}]}], f)
                with self.assertRaises(ValueError):
                    load_create_ml_annotations(path)
                with self.assertRaises(ValueError):
                    CreateMLReader(path, 'a.png')

    def test_reader_rejects_float_underflow_while_allowing_explicit_zero(self):
        for raw_coords in (
            '{"x": 50, "y": 50, "width": 1e-400, "height": 20}',
            '{"x": 50, "y": 50, "width": 20, "height": 1e-400}',
        ):
            with self.subTest(raw_coords=raw_coords):
                path = os.path.join(self.dir, 'underflow.json')
                with open(path, 'w', encoding='utf-8') as f:
                    f.write('[{"image": "a.png", "annotations": [{"label": "p", "coordinates": %s}]}]'
                            % raw_coords)
                with self.assertRaises(ValueError):
                    load_create_ml_annotations(path)
                with self.assertRaises(ValueError):
                    CreateMLReader(path, 'a.png')
        zero_path = os.path.join(self.dir, 'explicit_zero.json')
        with open(zero_path, 'w', encoding='utf-8') as f:
            f.write('[{"image": "a.png", "annotations": [{"label": "p", '
                    '"coordinates": {"x": 50, "y": 50, "width": 0.0, "height": 20}}]}]')
        self.assertEqual(1, len(CreateMLReader(zero_path, 'a.png').get_shapes()))

    def test_writer_rejects_invalid_boxes_and_preserves_existing_file(self):
        path = self.write_json([self.entry('existing.png', True)])
        with open(path, 'rb') as f:
            before = f.read()

        bad_shapes = [
            [{'label': 'p', 'points': [(float('nan'), 0), (10, 0), (10, 10), (0, 10)]}],
            [{'label': 'p', 'points': [(10 ** 400, 0), (10, 0), (10, 10), (0, 10)]}],
            [{'label': 'p', 'points': [(float('inf'), 0), (10, 0), (10, 10), (0, 10)]}],
            [{'label': 'p', 'points': [(10, 10), (10, 10), (10, 10), (10, 10)]}],
            [{'label': 'p', 'points': [(-1e308, 0), (1e308, 0), (1e308, 10), (-1e308, 10)]}],
            [{'label': 'p', 'points': [(10 ** 20, 0), (10 ** 20 + 1, 0), (10 ** 20 + 1, 10), (10 ** 20, 10)]}],
            [{'label': 'p', 'points': [(0, 10 ** 20), (10, 10 ** 20), (10, 10 ** 20 + 1), (0, 10 ** 20 + 1)]}],
        ]
        for shapes in bad_shapes:
            with self.subTest(shapes=shapes):
                writer = CreateMLWriter(self.dir, 'new.png', (100, 100, 3), shapes, path)
                with self.assertRaises(ValueError):
                    writer.write()
                with open(path, 'rb') as f:
                    self.assertEqual(before, f.read())

        # Precision collapse via non-zero width collapsed by large center offset in calculate_coordinates
        writer = CreateMLWriter(
            self.dir, 'new.png', (100, 100, 3),
            [{'label': 'p', 'points': [(10, 0), (20, 0), (20, 10), (10, 10)]}], path)
        with mock.patch.object(writer, 'calculate_coordinates', return_value=(20.0, 1.0, 1e20, 50.0)):
            with self.assertRaises(ValueError):
                writer.write()
        with open(path, 'rb') as f:
            self.assertEqual(before, f.read())

        with mock.patch.object(writer, 'calculate_coordinates', return_value=(20.0, -5.0, 50.0, 50.0)):
            with self.assertRaises(ValueError):
                writer.write()
        with open(path, 'rb') as f:
            self.assertEqual(before, f.read())

    def test_writer_deduplicates_matching_basename_entries(self):
        path = self.write_json([
            self.entry('dup.png', False, label='old1'),
            self.entry('other.png', True, label='keep'),
            self.entry('dup.png', True, label='old2'),
        ])
        shapes = [{'label': 'new', 'points': [(10, 20), (30, 20), (30, 50), (10, 50)]}]
        writer = CreateMLWriter(self.dir, 'dup.png', (100, 100, 3), shapes, path)
        writer.write()
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.assertEqual(['dup.png', 'other.png'], [entry['image'] for entry in data])
        self.assertEqual('new', data[0]['annotations'][0]['label'])
        self.assertEqual('keep', data[1]['annotations'][0]['label'])

    def test_save_create_ml_format_reuses_qimage_without_reloading(self):
        output = os.path.join(self.dir, 'out.json')
        image_path = os.path.join(self.dir, 'img.png')
        image = QImage(64, 64, QImage.Format_RGB32)
        shapes = [{'label': 'car', 'points': [(5, 5), (25, 5), (25, 25), (5, 25)]}]
        with mock.patch.object(QImage, 'load', side_effect=AssertionError('must not reload QImage')):
            LabelFile().save_create_ml_format(output, shapes, image_path, image, [])
        self.assertTrue(os.path.isfile(output))


if __name__ == '__main__':
    unittest.main()
