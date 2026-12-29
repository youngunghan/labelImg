import json
import pytest

from PySide6.QtGui import QImage

from libs.create_ml_io import CreateMLReader
from libs.pascal_voc_io import PascalVocReader, PascalVocWriter
from libs.labelFile import LabelFile
from libs.yolo_io import YOLOWriter, _yolo_pixel_bounds


def test_pascal_voc_non_square_write_read_round_trip(tmp_path):
    image_path = tmp_path / 'test.bmp'
    xml_path = tmp_path / 'test.xml'
    writer = PascalVocWriter(str(tmp_path), image_path.name, (100, 200, 1),
                             local_img_path=str(image_path))
    writer.add_bnd_box(10, 20, 80, 90, 'person', 1)
    writer.save(str(xml_path))

    reader = PascalVocReader(str(xml_path))
    assert reader.get_shapes()[0][1] == [(10, 20), (80, 20), (80, 90), (10, 90)]
    assert reader.get_shapes()[0][4] is True
    assert '<width>200</width>' in xml_path.read_text(encoding='utf-8')
    assert '<height>100</height>' in xml_path.read_text(encoding='utf-8')


def test_create_ml_write_and_read_round_trip(tmp_path):
    output_file = tmp_path / 'tests.json'
    image_path = tmp_path / 'test.bmp'
    shapes = [
        {'label': 'person', 'points': ((65, 45), (420, 45), (420, 512), (65, 512))},
        {'label': 'face', 'points': ((245, 250), (350, 250), (350, 365), (245, 365))},
    ]
    image = QImage(512, 512, QImage.Format_RGB32)
    assert image.save(str(image_path))
    label_file = LabelFile()
    label_file.verified = True
    label_file.save_create_ml_format(str(output_file), shapes, str(image_path), image, [])

    data = json.loads(output_file.read_text(encoding='utf-8'))[0]
    assert data['verified'] is True
    assert data['image'] == image_path.name
    assert len(data['annotations']) == len(shapes)
    assert data['annotations'][1]['coordinates'] == {
        'x': 297.5, 'y': 307.5, 'width': 105, 'height': 115,
    }
    restored = CreateMLReader(str(output_file), str(image_path)).get_shapes()
    assert len(restored) == len(shapes)
    assert restored[1][0] == 'face'
    assert restored[1][1] == [(245, 250), (350, 250), (350, 365), (245, 365)]


def test_yolo_writer_uses_width_and_height_axes_and_clips_edges(tmp_path):
    writer = YOLOWriter(str(tmp_path), 'image.png', (100, 200, 3))
    writer.add_bnd_box(-10, 10, 220, 80, 'car', 0)

    class_index, x_center, y_center, width, height = writer.bnd_box_to_yolo_line(
        writer.box_list[0], ['car'])

    assert class_index == 0
    assert (x_center, y_center, width, height) == (0.525, 0.45, 1.15, 0.7)


@pytest.mark.parametrize(('center', 'size', 'expected'), [
    (0.1, 0.4, (0, 40, 60, 60)),
    (0.9, 0.4, (140, 40, 200, 60)),
])
def test_yolo_reader_clips_left_and_right_edges(center, size, expected):
    assert _yolo_pixel_bounds(center, 0.5, size, 0.2, 200, 100) == expected


def test_label_file_preserves_voc_verified_and_difficult_flags(tmp_path):
    image_path = tmp_path / 'frame.png'
    image = QImage(200, 100, QImage.Format_RGB32)
    target = tmp_path / 'frame.xml'
    label_file = LabelFile()
    label_file.verified = True
    shapes = [{'label': 'car', 'points': [(10, 10), (80, 10), (80, 100), (10, 100)],
               'difficult': True}]

    label_file.save_pascal_voc_format(str(target), shapes, str(image_path), image)
    reader = PascalVocReader(str(target))

    assert reader.verified is True
    assert reader.get_shapes()[0][4] is True
    assert '<height>100</height>' in target.read_text(encoding='utf-8')
    assert '<truncated>1</truncated>' in target.read_text(encoding='utf-8')


def test_pascal_voc_preserves_consecutive_spaces_without_tabs(tmp_path):
    image_path = tmp_path / 'two  spaces.png'
    xml_path = tmp_path / 'two  spaces.xml'
    writer = PascalVocWriter(str(tmp_path), image_path.name, (100, 200, 3),
                             local_img_path=str(image_path))
    writer.add_bnd_box(10, 20, 80, 90, '  bus  ', 0)
    writer.save(str(xml_path))

    reader = PascalVocReader(str(xml_path))
    assert reader.get_shapes()[0][0] == '  bus  '
    raw = xml_path.read_text(encoding='utf-8')
    assert '<name>  bus  </name>' in raw
    assert '<filename>two  spaces.png</filename>' in raw
    assert '<path>%s</path>' % image_path in raw
