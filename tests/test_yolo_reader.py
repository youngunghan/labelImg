import os
import sys
import tempfile
import unittest

dir_name = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(dir_name, '..'))

from unittest import mock

from PySide6.QtGui import QImage

from libs.labelFile import LabelFile, LabelFileError
from libs.yolo_io import (YOLOWriter, YoloParseError, YoloReader, YoloSaveError,
                          _publish_outputs, _yolo_pixel_bounds,
                          parse_yolo_classes, parse_yolo_row)


class TestYoloReader(unittest.TestCase):
    """Crash-safety of YoloReader: a missing classes.txt or malformed lines
    must not abort loading (upstream crashed on both)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        # width=200, height=100
        self.image = QImage(200, 100, QImage.Format_RGB32)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, content):
        path = os.path.join(self.dir, name)
        with open(path, 'w') as f:
            f.write(content)
        return path

    def test_valid_file_loads_all_shapes(self):
        self.write('classes.txt', 'person\ncar\n')
        txt = self.write('img.txt',
                         '0 0.5 0.5 0.5 0.5\n'
                         '1 0.25 0.25 0.1 0.1\n')
        reader = YoloReader(txt, self.image)
        shapes = reader.get_shapes()
        self.assertEqual(2, len(shapes))
        label, points, _, _, difficult = shapes[0]
        self.assertEqual('person', label)
        # center (0.5, 0.5), size (0.5, 0.5) on 200x100 -> x 50..150, y 25..75
        self.assertEqual([(50, 25), (150, 25), (150, 75), (50, 75)], points)
        self.assertFalse(difficult)
        self.assertEqual('car', shapes[1][0])
        self.assertEqual(0, reader.skipped_lines)

    def test_missing_classes_txt_raises_clear_error(self):
        txt = self.write('img.txt', '0 0.5 0.5 0.5 0.5\n')
        with self.assertRaises(YoloParseError) as ctx:
            YoloReader(txt, self.image)
        self.assertIn('classes.txt', str(ctx.exception))

    def test_malformed_lines_are_skipped_not_fatal(self):
        self.write('classes.txt', 'person\n')
        txt = self.write('img.txt', '\n'.join([
            '0 0.5 0.5 0.5 0.5',        # valid
            '',                          # blank -> ignored silently
            '0 0.1 0.1',                 # too few fields
            'x 0.5 0.5 0.5 0.5',         # non-numeric class index
            '0 a 0.5 0.5 0.5',           # non-numeric coordinate
            '5 0.5 0.5 0.5 0.5',         # class index out of range
            '1 0.5 0.5 0.5 0.5',         # index equal to class_count is out of range
            '-1 0.5 0.5 0.5 0.5',        # negative class index
            '0 0.2 0.2 0.1 0.1 extra',   # too many fields
            '0 nan 0.5 0.1 0.1',         # NaN coordinate (round() ValueError)
            '0 1e308 0.5 0.1 0.1',       # overflows to inf (OverflowError)
        ]) + '\n')
        reader = YoloReader(txt, self.image)
        self.assertEqual(1, len(reader.get_shapes()))
        self.assertEqual('person', reader.get_shapes()[0][0])
        self.assertEqual(9, reader.skipped_lines)

    def test_bom_in_classes_txt_is_stripped(self):
        # Windows Notepad writes a BOM; it must not leak into the first name.
        with open(os.path.join(self.dir, 'classes.txt'), 'w', encoding='utf-8-sig') as f:
            f.write('person\ncar\n')
        txt = self.write('img.txt', '0 0.5 0.5 0.2 0.2\n')
        reader = YoloReader(txt, self.image)
        self.assertEqual('person', reader.get_shapes()[0][0])

    def test_non_ascii_classes_read_as_utf8(self):
        # classes.txt is written utf-8 by YOLOWriter; the reader must decode
        # it as utf-8 too, independent of the OS locale (cp949 on Korean
        # Windows used to mangle or reject these).
        with open(os.path.join(self.dir, 'classes.txt'), 'w', encoding='utf-8') as f:
            f.write('사람\n자동차\n')
        txt = self.write('img.txt', '1 0.5 0.5 0.2 0.2\n')
        reader = YoloReader(txt, self.image)
        self.assertEqual('자동차', reader.get_shapes()[0][0])
        self.assertEqual(0, reader.skipped_lines)

    def test_class_parser_preserves_leading_blank_entry(self):
        self.assertEqual([' ', 'car'], parse_yolo_classes(' \ncar\n'))

    def test_invalid_normalized_bounds_raise_and_skip(self):
        bad_rows = [
            (0.5, 0.5, 1.5, 0.5),
            (0.5, 0.5, 1e200, 0.5),
            (1.5, 0.5, 0.2, 0.2),
            (-0.1, 0.5, 0.2, 0.2),
            (1e308, 0.5, 0.2, 0.2),
            (0.5, 0.5, -0.2, 0.2),
            (0.5, 0.5, 0.0, 0.0),
            (float('inf'), 0.5, 0.2, 0.2),
            (float('nan'), 0.5, 0.2, 0.2),
            (0.5, 0.5, 1e-6, 1e-6),
            (0.5, 0.5, 0.000001, 0.5),
            (0.5, 0.5, 0.5, 0.000001),
        ]
        for coords in bad_rows:
            with self.subTest(coords=coords):
                with self.assertRaises(ValueError):
                    _yolo_pixel_bounds(*coords, 200, 100)

        self.write('classes.txt', 'person\n')
        lines = ['0 0.5 0.5 0.5 0.5'] + [
            '0 %r %r %r %r' % coords for coords in bad_rows
        ]
        txt = self.write('bad.txt', '\n'.join(lines) + '\n')
        reader = YoloReader(txt, self.image)
        self.assertEqual(1, len(reader.get_shapes()))
        self.assertEqual(len(bad_rows), reader.skipped_lines)

    def test_legacy_single_axis_zero_extent_remains_readable(self):
        self.assertEqual((12, 20, 12, 60),
                         _yolo_pixel_bounds(12 / 200, 40 / 100, 0.0, 40 / 100, 200, 100))

    def test_boundary_degenerate_boxes_round_trip_without_inversion(self):
        image_path = os.path.join(self.dir, 'edge.png')
        self.image.save(image_path)
        for label, points in (
            ('vert', [(0, 20), (0, 20), (0, 60), (0, 60)]),
            ('horiz', [(20, 0), (60, 0), (60, 0), (20, 0)]),
            ('vert_top', [(0, 0), (0, 0), (0, 1), (0, 1)]),
            ('horiz_left', [(0, 0), (1, 0), (1, 0), (0, 0)]),
            ('unit_corner', [(0, 0), (1, 0), (1, 1), (0, 1)]),
            ('edge_x_1px', [(0, 10), (1, 10), (1, 20), (0, 20)]),
            ('edge_y_1px', [(10, 0), (20, 0), (20, 1), (10, 1)]),
        ):
            with self.subTest(label=label):
                target = os.path.join(self.dir, '%s.txt' % label)
                LabelFile().save_yolo_format(
                    target, [{'label': label, 'points': points, 'difficult': False}],
                    image_path, self.image, [label])
                with open(target, 'r', encoding='utf-8') as f:
                    _cls, _cx, _cy, w, h = f.read().split()
                self.assertGreaterEqual(float(w), 0.0)
                self.assertGreaterEqual(float(h), 0.0)
                reader = YoloReader(target, self.image)
                self.assertEqual(0, reader.skipped_lines)
                shapes = reader.get_shapes()
                self.assertEqual(1, len(shapes))
                if label in ('unit_corner', 'edge_x_1px', 'edge_y_1px'):
                    self.assertEqual(points, shapes[0][1])

    def test_underflow_tokens_are_rejected_while_explicit_zero_is_allowed(self):
        for parts in (
            ['0', '0.5', '0.5', '1e-400', '0.5'],
            ['0', '0.5', '0.5', '0.5', '1e-400'],
            ['0', '0.5', '0.5', '1.0000000000000001', '0.2'],
            ['0', '1.0000000000000001', '0.5', '0.2', '0.2'],
        ):
            with self.subTest(parts=parts):
                with self.assertRaises(ValueError):
                    parse_yolo_row(parts, 1, 200, 100)
        self.write('classes.txt', 'person\n')
        txt = self.write(
            'underflow.txt',
            '0 0.5 0.5 1e-400 0.5\n0 0.5 0.5 0.5 1e-400\n0 0.5 0.5 1.0000000000000001 0.2\n0 0.5 0.5 0.0 0.5\n')
        reader = YoloReader(txt, self.image)
        self.assertEqual(3, reader.skipped_lines)
        self.assertEqual(1, len(reader.get_shapes()))

    def test_large_image_one_pixel_legacy_box_round_trips(self):
        class LargeImage:
            def __init__(self, width, height):
                self._width = width
                self._height = height

            def width(self):
                return self._width

            def height(self):
                return self._height

            def isGrayscale(self):
                return False

        for label, img_w, img_h, box in (
            ('horiz_1px', 3_000_000, 3_000_000, (1, 0, 1, 1)),
            ('vert_1px', 3_000_000, 3_000_000, (0, 1, 1, 1)),
            ('offset_x1', 3_000_000, 100, (1, 20, 1, 60)),
        ):
            with self.subTest(label=label):
                target = os.path.join(self.dir, '%s.txt' % label)
                writer = YOLOWriter(self.dir, 'large.png', (img_h, img_w, 3))
                writer.add_bnd_box(*box, label, False)
                writer.save(class_list=[label], target_file=target)
                reader = YoloReader(target, LargeImage(img_w, img_h))
                self.assertEqual(0, reader.skipped_lines)
                shapes = reader.get_shapes()
                self.assertEqual(1, len(shapes))
                pts = shapes[0][1]
                self.assertEqual(box, (pts[0][0], pts[0][1], pts[2][0], pts[2][1]))

    def test_writer_rejects_unreadable_boxes_before_publishing(self):
        target = self.write('existing.txt', '0 0.500000 0.500000 0.200000 0.200000\n')
        classes = self.write('classes.txt', 'person\n')
        with open(target, 'rb') as f:
            before_target = f.read()
        with open(classes, 'rb') as f:
            before_classes = f.read()
        for img_size, box in (
            ((100, 200, 3), (-10, 10, 220, 80)),
            ((100, 200, 3), (-10, 10, 50, 50)),
            ((100, 200, 3), (10, 10, 210, 50)),
            ((100, 200, 3), (10, 10, 10, 10)),
            ((100, 200, 3), (50, 10, 40, 20)),
            ((3_000_000, 3_000_000, 3), (2, 0, 1, 100)),
            ((100, 200, 3), (0, 0, 10 ** 400, 10)),
            ((0, 100, 3), (10, 10, 20, 20)),
            ((100, 0, 3), (10, 10, 20, 20)),
        ):
            with self.subTest(img_size=img_size, box=box):
                writer = YOLOWriter(self.dir, 'img.png', img_size)
                writer.add_bnd_box(*box, 'person', False)
                with self.assertRaises(YoloSaveError):
                    writer.save(class_list=['person'], target_file=target)
                with open(target, 'rb') as f:
                    self.assertEqual(before_target, f.read())
                with open(classes, 'rb') as f:
                    self.assertEqual(before_classes, f.read())

    def test_label_file_save_yolo_rejects_fractional_axis_collapse(self):
        image_path = os.path.join(self.dir, 'img.png')
        self.image.save(image_path)
        target = self.write('existing.txt', '0 0.500000 0.500000 0.200000 0.200000\n')
        classes = self.write('classes.txt', 'person\n')
        with open(target, 'rb') as f:
            before_target = f.read()
        with open(classes, 'rb') as f:
            before_classes = f.read()
        for points in (
            [(10.1, 20), (10.9, 20), (10.9, 60), (10.1, 60)],
            [(10, 20.1), (50, 20.1), (50, 20.9), (10, 20.9)],
            [(float('nan'), 10), (10, 10), (40, 10), (40, 40)],
            [(float('inf'), 10), (10, 10), (40, 10), (40, 40)],
            [(10 ** 400, 10), (10, 10), (40, 10), (40, 40)],
            [(-0.5, 10), (10, 10), (10, 40), (-0.5, 40)],
            [(10, 10), (200.5, 10), (200.5, 40), (10, 40)],
            [(10, 10), (40, 10), (40, 100.5), (10, 100.5)],
        ):
            with self.subTest(points=points):
                with self.assertRaises(LabelFileError):
                    LabelFile().save_yolo_format(
                        target, [{'label': 'person', 'points': points, 'difficult': False}],
                        image_path, self.image, ['person'])
                with open(target, 'rb') as f:
                    self.assertEqual(before_target, f.read())
                with open(classes, 'rb') as f:
                    self.assertEqual(before_classes, f.read())

    def test_symlinked_annotation_uses_link_adjacent_classes_txt(self):
        target_dir = os.path.join(self.dir, 'target')
        link_dir = os.path.join(self.dir, 'link')
        os.makedirs(target_dir)
        os.makedirs(link_dir)
        target_txt = os.path.join(target_dir, 'sample.txt')
        with open(target_txt, 'w', encoding='utf-8') as f:
            f.write('0 0.5 0.5 0.5 0.5\n')
        with open(os.path.join(target_dir, 'classes.txt'), 'w', encoding='utf-8') as f:
            f.write('wrong\n')
        with open(os.path.join(link_dir, 'classes.txt'), 'w', encoding='utf-8') as f:
            f.write('right\n')
        link_txt = os.path.join(link_dir, 'sample.txt')
        try:
            os.symlink(target_txt, link_txt)
        except (OSError, NotImplementedError) as exc:
            self.skipTest('symlinks unavailable: %s' % exc)
        reader = YoloReader(link_txt, self.image)
        self.assertEqual('right', reader.get_shapes()[0][0])

    def test_publish_outputs_never_calls_os_umask(self):
        dest = os.path.join(self.dir, 'out.txt')
        with mock.patch('os.umask', side_effect=AssertionError('os.umask must not be called')):
            _publish_outputs([(dest, b'hello\n')])
        with open(dest, 'rb') as f:
            self.assertEqual(b'hello\n', f.read())


if __name__ == '__main__':
    unittest.main()
