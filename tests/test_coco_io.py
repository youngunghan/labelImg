import json
import ntpath
import os
import re
import sys
import tempfile
import unittest
from copy import deepcopy
from types import SimpleNamespace

import pytest

dir_name = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(dir_name, '..'))

from libs import coco_io
from libs.coco_io import (COCOBindingError, COCOBoxEdit, COCOReader, COCOSaveRequest, COCOWriter, COCOParseError,
                          dataset_relative_name, is_coco_json)


class TestCOCORW(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.dataset = os.path.join(self.dir, 'annotations.json')

    def tearDown(self):
        self.tmp.cleanup()

    def write_image(self, filename, boxes, class_list=None, img_size=(512, 512, 3)):
        """Merge one image (list of (x_min, y_min, x_max, y_max, name)) into the dataset."""
        writer = COCOWriter('tests', filename, img_size,
                            local_img_path=os.path.join('tests', filename))
        for x_min, y_min, x_max, y_max, name in boxes:
            writer.add_bnd_box(x_min, y_min, x_max, y_max, name, 0)
        writer.save(class_list=class_list, target_file=self.dataset)
        return writer

    def read_dataset(self):
        with open(self.dataset, 'r', encoding='utf-8') as file:
            return json.load(file)

    def test_round_trip(self):
        self.write_image('test.512.512.bmp',
                         [(60, 40, 430, 504, 'person'),
                          (113, 40, 450, 403, 'face')],
                         class_list=['person', 'face'])

        shapes = COCOReader(self.dataset, 'tests/test.512.512.bmp').get_shapes()
        self.assertEqual(2, len(shapes), 'shape count is wrong')

        person, face = shapes
        self.assertEqual('person', person[0])
        self.assertEqual([(60, 40), (430, 40), (430, 504), (60, 504)], person[1])
        self.assertEqual('face', face[0])
        self.assertEqual([(113, 40), (450, 40), (450, 403), (113, 403)], face[1])

    def test_bbox_is_xywh_in_raw_json(self):
        # COCO stores [x, y, width, height] from the top-left corner, not the
        # [xmin, ymin, xmax, ymax] the rest of labelImg passes around.
        self.write_image('test.512.512.bmp', [(60, 40, 430, 504, 'person')],
                         class_list=['person'])

        data = self.read_dataset()
        annotation = data['annotations'][0]
        self.assertEqual([60, 40, 370, 464], annotation['bbox'])
        self.assertEqual(370 * 464, annotation['area'])
        self.assertEqual(0, annotation['iscrowd'])

        image = data['images'][0]
        self.assertEqual('test.512.512.bmp', image['file_name'])
        self.assertEqual(512, image['width'])
        self.assertEqual(512, image['height'])
        self.assertEqual(image['id'], annotation['image_id'])

    def test_merge_preserves_other_images(self):
        self.write_image('a.bmp', [(10, 10, 20, 20, 'person')], class_list=['person'])
        before = self.read_dataset()
        a_image = before['images'][0]
        a_annotations = [a for a in before['annotations'] if a['image_id'] == a_image['id']]
        a_category_ids = {c['name']: c['id'] for c in before['categories']}

        self.write_image('b.bmp', [(30, 30, 60, 60, 'face')], class_list=['person', 'face'])
        after = self.read_dataset()

        # image A survives untouched...
        self.assertEqual(['a.bmp', 'b.bmp'], sorted(i['file_name'] for i in after['images']))
        self.assertIn(a_image, after['images'])
        for annotation in a_annotations:
            self.assertIn(annotation, after['annotations'])
        # ...and so do its category ids.
        for name, category_id in a_category_ids.items():
            self.assertEqual(category_id, {c['name']: c['id'] for c in after['categories']}[name])

        # both images still read back their own boxes
        self.assertEqual([(10, 10), (20, 10), (20, 20), (10, 20)],
                         COCOReader(self.dataset, 'a.bmp').get_shapes()[0][1])
        self.assertEqual([(30, 30), (60, 30), (60, 60), (30, 60)],
                         COCOReader(self.dataset, 'b.bmp').get_shapes()[0][1])

    def test_category_ids_stable_across_merge(self):
        self.write_image('a.bmp', [(10, 10, 20, 20, 'person')], class_list=['person', 'face'])
        first = {c['name']: c['id'] for c in self.read_dataset()['categories']}

        # a merge that introduces a new class must not renumber the old ones —
        # every annotation already in the file points at those ids.
        self.write_image('b.bmp', [(30, 30, 60, 60, 'cat')], class_list=['person', 'face', 'cat'])
        second = {c['name']: c['id'] for c in self.read_dataset()['categories']}

        self.assertEqual(first['person'], second['person'])
        self.assertEqual(first['face'], second['face'])
        self.assertNotIn(second['cat'], (first['person'], first['face']))
        self.assertEqual(len(set(second.values())), len(second), 'category ids must be unique')

    def test_rewriting_same_image_replaces_only_its_annotations(self):
        self.write_image('a.bmp', [(10, 10, 20, 20, 'person')], class_list=['person'])
        self.write_image('b.bmp', [(30, 30, 60, 60, 'person')], class_list=['person'])
        # re-save image A with a different box
        self.write_image('a.bmp', [(11, 11, 25, 25, 'person')], class_list=['person'])

        data = self.read_dataset()
        self.assertEqual(2, len(data['images']), 'image A must not be duplicated')
        self.assertEqual(2, len(data['annotations']))

        a_shapes = COCOReader(self.dataset, 'a.bmp').get_shapes()
        self.assertEqual(1, len(a_shapes))
        self.assertEqual([(11, 11), (25, 11), (25, 25), (11, 25)], a_shapes[0][1])
        # B is untouched
        self.assertEqual([(30, 30), (60, 30), (60, 60), (30, 60)],
                         COCOReader(self.dataset, 'b.bmp').get_shapes()[0][1])

    def test_non_ascii_label_roundtrips_as_utf8(self):
        self.write_image('a.bmp', [(10, 10, 20, 20, '사람')], class_list=['사람'])

        with open(self.dataset, 'r', encoding='utf-8') as file:
            raw = file.read()
        self.assertIn('사람', raw, 'class name must be stored as utf-8, not escaped bytes')

        shapes = COCOReader(self.dataset, 'a.bmp').get_shapes()
        self.assertEqual('사람', shapes[0][0])

    def test_difficult_is_dropped_and_reads_back_false(self):
        writer = COCOWriter('tests', 'a.bmp', (512, 512, 3))
        writer.add_bnd_box(10, 10, 20, 20, 'person', 1)
        writer.save(class_list=['person'], target_file=self.dataset)

        # COCO has no difficult field, so it cannot survive the write...
        annotation = self.read_dataset()['annotations'][0]
        self.assertNotIn('difficult', annotation)

        # ...and the 5-tuple the canvas consumes reports False.
        shapes = COCOReader(self.dataset, 'a.bmp').get_shapes()
        self.assertEqual(False, shapes[0][4])

    def test_absent_image_reads_no_shapes(self):
        self.write_image('a.bmp', [(10, 10, 20, 20, 'person')], class_list=['person'])

        reader = COCOReader(self.dataset, 'absent.bmp')
        self.assertFalse(reader.found_image)
        self.assertEqual([], reader.get_shapes())

    def test_sniff_distinguishes_coco_from_create_ml(self):
        # both formats use .json — the dispatch in labelImg.py relies on this.
        self.write_image('a.bmp', [(10, 10, 20, 20, 'person')], class_list=['person'])
        self.assertTrue(is_coco_json(self.dataset))

        create_ml = os.path.join(self.dir, 'create_ml.json')
        with open(create_ml, 'w', encoding='utf-8') as file:
            json.dump([{'image': 'a.bmp', 'verified': False, 'annotations': []}], file)
        self.assertFalse(is_coco_json(create_ml))

        self.assertFalse(is_coco_json(os.path.join(self.dir, 'missing.json')))

    def test_save_refuses_to_clobber_a_non_coco_json(self):
        # the dataset target is user-pickable, so it can be aimed at a CreateML
        # file by mistake — that must fail loudly, not silently overwrite it.
        with open(self.dataset, 'w', encoding='utf-8') as file:
            json.dump([{'image': 'a.bmp', 'verified': False, 'annotations': []}], file)

        writer = COCOWriter('tests', 'a.bmp', (512, 512, 3))
        writer.add_bnd_box(10, 10, 20, 20, 'person', 0)
        with self.assertRaises(COCOParseError):
            writer.save(class_list=['person'], target_file=self.dataset)


class TestSameBasenameInDifferentSubfolders(unittest.TestCase):
    """MainWindow.scan_all_images walks the directory tree RECURSIVELY, so
    `train/0001.jpg` and `val/0001.jpg` are two different images sharing one
    basename — and, COCO being a dataset-level format, one shared json.

    Keying images[] on the basename (as the writer and reader used to) makes them
    overwrite each other's entry and union each other's annotations on read:
    silent data corruption in exactly the workflow this format is built for.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.dataset = os.path.join(self.dir, 'annotations.json')
        for sub in ('train', 'val', 'other'):
            os.makedirs(os.path.join(self.dir, sub))

    def tearDown(self):
        self.tmp.cleanup()

    def image(self, *parts):
        # Absolute, like MainWindow.file_path always is.
        return os.path.join(self.dir, *parts)

    def write(self, image_path, boxes, class_list=None, img_size=(512, 512, 3)):
        writer = COCOWriter(os.path.basename(os.path.dirname(image_path)),
                            os.path.basename(image_path), img_size,
                            local_img_path=image_path)
        for x_min, y_min, x_max, y_max, name in boxes:
            writer.add_bnd_box(x_min, y_min, x_max, y_max, name, 0)
        writer.save(class_list=class_list, target_file=self.dataset)

    def read_dataset(self):
        with open(self.dataset, 'r', encoding='utf-8') as file:
            return json.load(file)

    def write_raw(self, dataset):
        with open(self.dataset, 'w', encoding='utf-8') as file:
            json.dump(dataset, file)

    def test_two_images_one_basename_get_one_entry_each(self):
        self.write(self.image('train', '0001.jpg'), [(10, 10, 20, 20, 'person')],
                   class_list=['person'])
        self.write(self.image('val', '0001.jpg'), [(30, 30, 60, 60, 'face')],
                   class_list=['person', 'face'])

        data = self.read_dataset()
        self.assertEqual(['train/0001.jpg', 'val/0001.jpg'],
                         sorted(image['file_name'] for image in data['images']),
                         'the two images must not collapse into one images[] entry')
        self.assertEqual(2, len(data['images']))
        self.assertEqual(2, len(data['annotations']))
        # file_name is dataset-relative and slash-normalised even on Windows.
        for image in data['images']:
            self.assertNotIn('\\', image['file_name'])

    def test_each_image_reads_back_only_its_own_boxes(self):
        self.write(self.image('train', '0001.jpg'), [(10, 10, 20, 20, 'person')],
                   class_list=['person'])
        self.write(self.image('val', '0001.jpg'), [(30, 30, 60, 60, 'face')],
                   class_list=['person', 'face'])

        train = COCOReader(self.dataset, self.image('train', '0001.jpg'))
        self.assertTrue(train.found_image)
        self.assertEqual(1, len(train.get_shapes()), "val's boxes leaked into train")
        self.assertEqual('person', train.get_shapes()[0][0])
        self.assertEqual([(10, 10), (20, 10), (20, 20), (10, 20)], train.get_shapes()[0][1])

        val = COCOReader(self.dataset, self.image('val', '0001.jpg'))
        self.assertEqual(1, len(val.get_shapes()), "train's boxes leaked into val")
        self.assertEqual('face', val.get_shapes()[0][0])
        self.assertEqual([(30, 30), (60, 30), (60, 60), (30, 60)], val.get_shapes()[0][1])

    def test_rewriting_one_does_not_clobber_the_other(self):
        self.write(self.image('train', '0001.jpg'), [(10, 10, 20, 20, 'person')],
                   class_list=['person'], img_size=(512, 512, 3))
        self.write(self.image('val', '0001.jpg'), [(30, 30, 60, 60, 'face')],
                   class_list=['person', 'face'], img_size=(256, 128, 3))
        # re-save train with a different box; val must be untouched, including
        # its width/height (the basename writer used to overwrite those too).
        self.write(self.image('train', '0001.jpg'), [(11, 11, 25, 25, 'person')],
                   class_list=['person'], img_size=(512, 512, 3))

        data = self.read_dataset()
        self.assertEqual(2, len(data['images']))
        val_entry = next(i for i in data['images'] if i['file_name'] == 'val/0001.jpg')
        self.assertEqual((128, 256), (val_entry['width'], val_entry['height']))

        self.assertEqual([(11, 11), (25, 11), (25, 25), (11, 25)],
                         COCOReader(self.dataset, self.image('train', '0001.jpg')).get_shapes()[0][1])
        val_shapes = COCOReader(self.dataset, self.image('val', '0001.jpg')).get_shapes()
        self.assertEqual(1, len(val_shapes))
        self.assertEqual([(30, 30), (60, 30), (60, 60), (30, 60)], val_shapes[0][1])

    def test_legacy_basename_entry_is_adopted_and_migrated(self):
        # A dataset written by the previous (basename-keyed) writer, or by a tool
        # that stores bare names: its entry is reused — id and annotations kept —
        # and rewritten to the relative key, so the NEXT same-basename image
        # cannot latch onto it.
        self.write_raw({
            'images': [{'id': 4, 'file_name': '0001.jpg', 'width': 512, 'height': 512}],
            'annotations': [{'id': 9, 'image_id': 4, 'category_id': 1,
                             'bbox': [10, 10, 10, 10], 'area': 100, 'iscrowd': 0}],
            'categories': [{'id': 1, 'name': 'person', 'supercategory': ''}],
        })

        self.write(self.image('train', '0001.jpg'), [(11, 11, 25, 25, 'person')],
                   class_list=['person'])
        data = self.read_dataset()
        self.assertEqual(1, len(data['images']), 'the legacy entry must be reused, not doubled')
        self.assertEqual(4, data['images'][0]['id'], 'existing ids must not be renumbered')
        self.assertEqual('train/0001.jpg', data['images'][0]['file_name'])
        self.assertEqual(1, data['categories'][0]['id'])

        # ...and now the second image with that basename gets its own entry.
        self.write(self.image('val', '0001.jpg'), [(30, 30, 60, 60, 'person')],
                   class_list=['person'])
        data = self.read_dataset()
        self.assertEqual(2, len(data['images']))
        self.assertEqual(['train/0001.jpg', 'val/0001.jpg'],
                         sorted(image['file_name'] for image in data['images']))
        self.assertEqual([(11, 11), (25, 11), (25, 25), (11, 25)],
                         COCOReader(self.dataset, self.image('train', '0001.jpg')).get_shapes()[0][1])

    def test_reader_falls_back_to_a_unique_basename(self):
        # Datasets authored elsewhere key file_name to THEIR root, not to this
        # json's directory. A unique basename is unambiguous, so it still resolves.
        self.write_raw({
            'images': [{'id': 7, 'file_name': 'images/train/0001.jpg',
                        'width': 512, 'height': 512}],
            'annotations': [{'id': 1, 'image_id': 7, 'category_id': 1,
                             'bbox': [5, 5, 10, 10], 'area': 100, 'iscrowd': 0}],
            'categories': [{'id': 1, 'name': 'person', 'supercategory': ''}],
        })

        reader = COCOReader(self.dataset, self.image('train', '0001.jpg'))
        self.assertTrue(reader.found_image)
        self.assertEqual([(5, 5), (15, 5), (15, 15), (5, 15)], reader.get_shapes()[0][1])

    def test_reader_refuses_to_guess_between_two_same_basename_entries(self):
        # THE corruption path: with two entries sharing a basename and no exact
        # match, the old reader unioned BOTH images' annotations onto whichever
        # image was open. Refusing to guess is the only safe answer.
        self.write(self.image('train', '0001.jpg'), [(10, 10, 20, 20, 'person')],
                   class_list=['person'])
        self.write(self.image('val', '0001.jpg'), [(30, 30, 60, 60, 'face')],
                   class_list=['person', 'face'])

        reader = COCOReader(self.dataset, self.image('other', '0001.jpg'))
        self.assertFalse(reader.found_image)
        self.assertEqual([], reader.get_shapes(), 'annotations were cross-contaminated')


class TestDatasetRelativeName(unittest.TestCase):

    def test_relative_to_the_dataset_directory_with_forward_slashes(self):
        root = os.path.abspath(os.path.join(os.sep, 'data'))
        dataset = os.path.join(root, 'annotations.json')
        image = os.path.join(root, 'train', '0001.jpg')
        self.assertEqual('train/0001.jpg', dataset_relative_name(image, dataset))

    def test_image_outside_the_dataset_directory_still_gets_a_unique_key(self):
        # A separate save dir is legal in labelImg; the key just walks up.
        dataset = os.path.abspath(os.path.join(os.sep, 'labels', 'annotations.json'))
        image = os.path.abspath(os.path.join(os.sep, 'photos', 'train', '0001.jpg'))
        name = dataset_relative_name(image, dataset)
        self.assertTrue(name.endswith('photos/train/0001.jpg'), name)
        self.assertNotIn('\\', name)

    def test_unrelatable_paths_degrade_to_the_basename(self):
        # Relative input (no anchor to compute from) -> basename, as before.
        self.assertEqual('0001.jpg',
                         dataset_relative_name(os.path.join('train', '0001.jpg'),
                                               os.path.abspath('annotations.json')))
        self.assertEqual('', dataset_relative_name(None, 'annotations.json'))


def test_classifier_covers_odd_ids_names_crowd_values_and_hidden_geometry(tmp_path):
    path = tmp_path / 'dataset.json'
    data = {'images': [{'id': 1, 'file_name': 'a.png'}, {'id': True, 'file_name': 'b.png'},
                       {'id': [], 'file_name': 'c.png'}, {'id': None}, {'id': float('inf')}],
            'categories': [{'id': 'valid', 'name': 'person'}, {'id': 2}, {'id': 3, 'name': ''},
                           {'id': 4, 'name': []}, {'id': {}, 'name': 'odd'}, {'id': True, 'name': 'bool'},
                           {'id': 1.0, 'name': 'vehicle'}], 'annotations': []}

    def row(**changes):
        data['annotations'].append(dict({'id': len(data['annotations']), 'image_id': 1,
                                         'category_id': 'valid', 'bbox': [1, 2, 3, 4]}, **changes))

    row()
    for value in (None, 0, 0.0, False, True, 2, '0', [], {}):
        row(iscrowd=value)
    for category_id in (2, 3, 4, 7, [], {}, True, None, float('inf')):
        row(category_id=category_id)
    row(iscrowd=True)
    del data['annotations'][-1]['bbox']
    row(bbox=[1e308, 2, 1e308, 4])
    for image_id in (True, False, None, [], {}, '1', float('inf')):
        row(image_id=image_id)
    row(category_id=1, image_id=1.0)
    path.write_text(json.dumps(data), encoding='utf-8')
    reader = COCOReader(path, 'a.png')
    assert reader.found_image and reader.hidden_rows == 11 and reader.crowd_rows == 6
    assert reader.shape_metadata == [(i, i >= 5) for i in range(10)] + [(21, False)]
    assert [shape[0] for shape in reader.get_shapes()] == ['person'] * 10 + ['vehicle']
    assert all(len(shape) == 5 for shape in reader.get_shapes())
    assert not COCOReader(path, 'b.png').found_image
    assert not COCOReader(path, 'c.png').found_image

    writer = COCOWriter('', 'a.png', (16, 16))
    writer.add_bnd_box(2, 3, 5, 7, 'vehicle', False)
    result = writer.save(target_file=path)
    output = json.loads(path.read_bytes())
    removed = {0, 1, 2, 3, 4, len(data['annotations']) - 1}
    assert output['annotations'][:-1] == [row for i, row in enumerate(data['annotations']) if i not in removed]
    assert output['annotations'][-1] == {'id': 29, 'image_id': 1, 'category_id': 1.0,
                                         'bbox': [2, 3, 3, 4], 'area': 12, 'iscrowd': 0}
    assert result.records_written == (5, 24, 7)


@pytest.mark.parametrize('kind', ['exact', 'legacy', 'id'])
def test_ambiguous_image_write_preserves_original_bytes(tmp_path, kind):
    path = tmp_path / 'dataset.json'
    filename = 'train/a.png' if kind != 'legacy' else 'a.png'
    rows = [{'id': 1, 'file_name': filename}, {'id': 2, 'file_name': filename}]
    if kind == 'id':
        rows[1] = {'id': 1.0, 'file_name': 'val/a.png'}
    path.write_text(json.dumps({'images': rows}), encoding='utf-8')
    image = tmp_path / 'train' / 'a.png'
    before = path.read_bytes()
    assert not COCOReader(path, image).found_image
    with pytest.raises(COCOParseError, match='Ambiguous COCO image entry'):
        COCOWriter('', 'a.png', (16, 16), local_img_path=image).save(target_file=path)
    assert path.read_bytes() == before


def test_fractional_numeric_allocation_reserves_orphan_references(tmp_path):
    path = tmp_path / 'dataset.json'
    data = {'images': [{'id': -2, 'file_name': 'a.png'}, {'id': True}, {'id': '10000'}, {'id': []}],
            'annotations': [{'id': 99.75, 'image_id': 8.9, 'category_id': 20.99},
                            {'id': False, 'image_id': False, 'category_id': []},
                            {'id': {}, 'image_id': {}, 'category_id': False}, {'id': float('inf')}],
            'categories': [{'id': 10.9, 'name': 'person', 'attributes': {'color': 'blue'}},
                           {'id': True, 'name': 'bool'}, {'id': '10000', 'name': 'string'}]}
    path.write_text(json.dumps(data), encoding='utf-8')
    writer = COCOWriter('', 'b.png', (16, 16))
    writer.add_bnd_box(1, 2, 5, 6, 'fresh', False)
    writer.add_bnd_box(2, 3, 6, 7, 'person', False)
    result = writer.save(target_file=path)
    merged = json.loads(path.read_bytes())
    assert merged['images'] == data['images'] + [{'id': 9, 'file_name': 'b.png', 'width': 16, 'height': 16}]
    assert merged['annotations'][:4] == data['annotations']
    assert [(row['id'], row['image_id'], row['category_id']) for row in merged['annotations'][4:]] == [
        (100, 9, 21), (101, 9, 10.9)]
    assert merged['categories'] == data['categories'] + [{'id': 21, 'name': 'fresh', 'supercategory': ''}]
    assert result.records_written == (5, 6, 4)


@pytest.mark.parametrize('ordinal,entry_id,repeat', [(0, 1, True), (0, 9, False), (3, 1, False), (1, 1, False)])
def test_writer_rejects_invalid_identity_token(tmp_path, ordinal, entry_id, repeat):
    path = tmp_path / 'dataset.json'
    data = {'images': [{'id': 1, 'file_name': 'a.png'}], 'categories': [{'id': 1, 'name': 'person'}],
            'annotations': [{'id': 10, 'image_id': 1, 'category_id': 1, 'bbox': [1, 2, 3, 4]},
                            {'id': 11, 'image_id': 1, 'category_id': 1, 'bbox': [1, 2, 3, 4], 'iscrowd': 1}]}
    path.write_text(json.dumps(data), encoding='utf-8')
    before = path.read_bytes()
    writer = COCOWriter('', 'a.png', (16, 16))
    edit = COCOBoxEdit(entry_id, ordinal, False, False)
    writer.box_list = [{'edit': edit, 'name': 'person'} for _ in range(2 if repeat else 1)]
    request = COCOSaveRequest(writer.entry_for(data, path), True, (), lambda: None, True)
    with pytest.raises(COCOParseError, match='Invalid COCO annotation identity'):
        writer.save(target_file=path, request=request)
    assert path.read_bytes() == before


def test_result_snapshot_describes_serialized_utf8_bytes(tmp_path, monkeypatch):
    path = tmp_path / 'dataset.json'
    row = {'id': 7, 'image_id': 1, 'category_id': 1, 'bbox': [1, 2, 3, 4], 'custom': 1}
    data = {'images': [{'id': 1, 'file_name': 'a.png'}], 'categories': [{'id': 1, 'name': '사람'}],
            'annotations': [row]}
    path.write_text(json.dumps(data), encoding='utf-8')
    writer = COCOWriter('', 'a.png', (16, 16))
    writer.box_list.append({'edit': COCOBoxEdit(1, 0, False, False), 'name': '사람'})
    request = COCOSaveRequest(writer.entry_for(data, path), True, (), lambda: None, True)
    dumps = json.dumps

    def serialize(value, **kwargs):
        serialized = deepcopy(value)
        serialized['annotations'][0]['custom'] = 1.0
        assert kwargs == {'ensure_ascii': False, 'indent': 2}
        return dumps(serialized, **kwargs)

    monkeypatch.setattr(coco_io.json, 'dumps', serialize)
    monkeypatch.setattr(os, 'linesep', '\r\n')
    result = writer.save(target_file=path, request=request)
    output = path.read_bytes()
    assert type(result.entry.snapshot[1][0]['custom']) is float
    assert output == dumps(json.loads(output), ensure_ascii=False, indent=2).replace('\n', '\r\n').encode('utf-8')
    assert '사람'.encode('utf-8') in output and result.box_ordinals == (0,) and result.records_written == (1, 1, 1)


def test_writer_refuses_mismatched_request_entry_with_stable_observation(tmp_path):
    target = tmp_path / 'annotations.json'
    image = tmp_path / 'a.png'
    writer = COCOWriter('', image.name, (16, 16), local_img_path=image)
    recorded = {'images': [{'id': 7, 'file_name': 'a.png', 'width': 8}],
                'annotations': [], 'categories': []}
    current = deepcopy(recorded)
    current['images'][0]['width'] = 16
    target.write_text(json.dumps(current), encoding='utf-8')
    before = target.read_bytes()
    observed = []
    request = COCOSaveRequest(writer.entry_for(recorded, target), True, (), lambda: observed.append(True), True)
    writer.add_bnd_box(2, 3, 5, 7, 'person', False)
    with pytest.raises(COCOParseError, match='changed while saving'):
        writer.save(target_file=target, request=request)
    assert observed == [True, True]
    assert target.read_bytes() == before


def test_coco_limits_owner_probes_to_current_basename(tmp_path, monkeypatch):
    image = tmp_path / '000001.jpg'
    image.touch()
    count = 1200
    rows = [dict(id=i, file_name='seq%04d/000001.jpg' % i) for i in range(count)]
    rows.append(dict(id=count, file_name='000001.jpg'))
    ignored = [dict(id=i + count + 1, file_name='seq%04d/ignored-%04d.jpg' % (i, i)) for i in range(count)]
    scan = [tmp_path / row['file_name'] for row in rows + ignored]
    target = tmp_path / 'labels' / 'annotations.json'
    target.parent.mkdir()
    # Half the dense scan entries have vanished. The rest have tier-3 owners.
    for path in scan[:count // 2]:
        path.parent.mkdir()
        path.touch()
    rows[-1]['file_name'] = '../000001.jpg'
    data = {'images': rows + ignored, 'annotations': [], 'categories': []}
    probes = {kind: [] for kind in ('stat', 'realpath', 'drive')}

    def count_calls(kind, call):
        def counted(path, *args, **kwargs):
            probes[kind].append(os.fspath(path))
            return call(path, *args, **kwargs)
        return counted

    with monkeypatch.context() as patch:
        patch.setattr(coco_io.os, 'stat', count_calls('stat', os.stat))
        patch.setattr(coco_io.os.path, 'realpath', count_calls('realpath', os.path.realpath))
        patch.setattr(coco_io, '_drive_type', count_calls('drive', lambda _: 3))
        reader = COCOReader(target, image, dataset=data, scan_images=scan)
    assert reader.owned_entry.id == count
    assert len(probes['stat']) >= count
    assert all('ignored-' not in path for paths in probes.values() for path in paths)
    assert sum(map(len, probes.values())) <= 4 * count + 10
    assert len(probes['stat']) == len(set(probes['stat']))
    assert len(probes['realpath']) == len(set(probes['realpath']))


@pytest.mark.skipif(os.name != 'posix', reason='asserts exact POSIX probe spellings')
@pytest.mark.parametrize('dotdot', [False, True], ids=['present-owners', 'present-dotdot'])
def test_dense_coco_binding_probes_each_required_spelling_once(tmp_path, monkeypatch, dotdot):
    directory = tmp_path / 'labels' if dotdot else tmp_path
    directory.mkdir(exist_ok=True)
    rows, scan, raw_paths = [], [], []
    for index in range(4):
        name = 'seq%05d/000001.jpg' % index
        image = tmp_path / name
        image.parent.mkdir()
        image.touch()
        scan.append(str(image))
        file_name = '../' + name if dotdot else name
        rows.append(dict(id=index, file_name=file_name))
        raw_paths.append(os.path.join(directory, file_name))

    stat_paths, canon_calls = [], []
    stat, realpath = os.stat, os.path.realpath

    def counted_stat(path, *args, **kwargs):
        stat_paths.append(os.fspath(path))
        return stat(path, *args, **kwargs)

    def counted_realpath(path, **kwargs):
        canon_calls.append((path, kwargs))
        return realpath(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(coco_io.os, 'stat', counted_stat)
        patch.setattr(coco_io.os.path, 'realpath', counted_realpath)
        binding = coco_io._ImageBinding(directory / 'annotations.json', scan[0], scan)
        assert binding._image_for_name(dict(images=rows)) == (rows[0], 1)

    expected = set(scan + raw_paths)
    assert len(stat_paths) == len(expected)
    assert set(stat_paths) == expected
    strict = {'strict': True} if coco_io._STRICT_REALPATH else {}
    expected_canons = expected if dotdot else {scan[0]}
    assert len(canon_calls) == len(expected_canons)
    assert {path for path, kwargs in canon_calls} == expected_canons
    assert all(kwargs == strict for _, kwargs in canon_calls)


def _simulated_windows(monkeypatch, files, *, drive_types=None):
    """Resolve Windows spellings against local fixture files without network I/O."""
    probes = []
    drive_types = drive_types or {}
    files_by_key = {ntpath.normcase(path): actual for path, actual in files.items()}

    def get_file(path, kind):
        probes.append((kind, path))
        key = ntpath.normcase(path)
        if key.startswith('\\\\?\\') and '..' in key.split('\\'):
            raise FileNotFoundError(path)
        try:
            return files_by_key[ntpath.normpath(key)]
        except KeyError:
            raise FileNotFoundError(path) from None

    def drive_type(drive):
        probes.append(('drive', drive))
        return drive_types.get(drive, 3)

    def realpath(path, **kwargs):
        get_file(path, 'realpath')
        return ntpath.normpath(path)

    def abspath(path):
        if not ntpath.splitdrive(path)[0]:
            path = ntpath.join('X:\\cwd', path)
        return ntpath.normpath(path)

    fake_os = SimpleNamespace(path=SimpleNamespace(**vars(ntpath)), stat=lambda path: os.stat(get_file(path, 'stat')),
                              fspath=os.fspath, sep='\\', altsep='/')
    fake_os.path.realpath = realpath
    fake_os.path.abspath = abspath
    monkeypatch.setattr(coco_io, 'os', fake_os)
    monkeypatch.setattr(coco_io, '_WINDOWS', True)
    monkeypatch.setattr(coco_io, '_drive_type', drive_type)
    return probes


def test_coco_tier_three_folded_name_requires_identity(tmp_path, monkeypatch):
    opened, stored = tmp_path / 'opened', tmp_path / 'stored'
    opened.touch()
    stored.touch()
    target = r'C:\R\annotations\annotations.json'
    image = r'C:\R\images\photo.png'
    owner = r'C:\R\images\Photo.png'
    name = 'images/Photo.png'
    _simulated_windows(monkeypatch, {image: opened})
    stat = coco_io.os.stat

    def case_sensitive_stat(path):
        return stored.stat() if ntpath.normpath(path) == owner else stat(path)

    monkeypatch.setattr(coco_io.os, 'stat', case_sensitive_stat)
    binding = coco_io._ImageBinding(target, image, ())
    assert binding.row_owner(name) == (owner, 3)
    assert coco_io._match_key(owner) == binding.current_key
    assert binding.identity(owner, image) is False

    data = dict(images=[dict(id=9, file_name=name)])
    assert binding._image_for_name(data, reader=True) == (None, None)


@pytest.mark.parametrize('spelling', [r'\data\img1.png', '/data/img1.png'])
def test_windows_rooted_coco_name_uses_dataset_drive(tmp_path, monkeypatch, spelling):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.touch()
    second.touch()
    assert not first.samefile(second)
    target = r'Y:\labels\annotations.json'
    image = r'Y:\data\img1.png'
    other_drive = r'X:\data\img1.png'
    data = {'images': [dict(id=7, file_name=spelling)], 'annotations': [], 'categories': []}
    probes = _simulated_windows(monkeypatch, {image: second, other_drive: first})
    reader = COCOReader(target, image, dataset=data)
    assert reader.owned_entry.id == 7
    # Opening another same-name image forces positive stat evidence at Y:.
    reader = COCOReader(target, other_drive, dataset=data)
    assert not reader.found_image and not reader.binding_error
    anchored = 'Y:' + spelling
    assert ('stat', anchored) in probes
    assert [path for kind, path in probes if kind == 'stat' and path == other_drive] == [other_drive]

    probes = _simulated_windows(monkeypatch, {other_drive: first})
    reader = COCOReader(target, other_drive, dataset=data)
    assert reader.found_image and reader.owned_entry is None
    assert ('stat', anchored) in probes

    probes = _simulated_windows(monkeypatch, {other_drive: first}, drive_types={'Y:': 1})
    assert COCOReader(target, other_drive, dataset=data).found_image
    assert ('drive', 'Y:') in probes and ('stat', anchored) not in probes


@pytest.mark.parametrize('name,drive_type', [
    (r'X:img1.png', 3),
    (r'X:\data\img1.png', 4),
    (r'X:\data\img1.png', 0),
    (r'\\nas\share\img1.png', 4),
    (r'\\?\UNC\nas\share\img1.png', 4),
    ('//nas/other/img1.png', 4),
], ids=['drive-relative', 'drive-remote', 'drive-unknown', 'mapped-vs-unc', 'extended-unc', 'slash-unc'])
def test_windows_foreign_and_drive_relative_rows_are_unprobed(tmp_path, monkeypatch, name, drive_type):
    local = tmp_path / 'image'
    local.touch()
    target = r'Y:\labels\annotations.json'
    image = r'Y:\data\img1.png'
    probes = _simulated_windows(monkeypatch, {image: local}, drive_types={'X:': drive_type, 'Y:': 4})
    data = {'images': [dict(id=7, file_name=name)], 'annotations': [], 'categories': []}
    before = deepcopy(data)
    reader = COCOReader(target, image, dataset=data)
    assert not reader.found_image and 'cannot be verified' in reader.binding_error
    assert str(target) in reader.binding_error and repr(name) in reader.binding_error
    with pytest.raises(COCOBindingError, match=r'ownership of row .*id 7'):
        COCOWriter('', 'img1.png', (16, 16), local_img_path=image).sync_image(data, target)
    assert data == before
    assert {path for kind, path in probes if kind != 'drive'} == {image}


@pytest.mark.skipif(os.name != 'posix', reason='A1-5 item 2 uses POSIX path spelling')
def test_posix_drive_and_extended_names_are_probed_under_dataset_anchors(tmp_path, monkeypatch):
    # A1-5 item 2 replaces the round-2 drive-relative refusal on POSIX.
    target = tmp_path / 'labels' / 'annotations.json'
    target.parent.mkdir()
    image = tmp_path / 'img1.png'
    image.touch()
    monkeypatch.chdir(tmp_path)
    probe = coco_io._ImageBinding.regular_stat
    probes = []

    def observe(binding, path, **kwargs):
        probes.append(path)
        return probe(binding, path, **kwargs)

    monkeypatch.setattr(coco_io._ImageBinding, 'regular_stat', observe)
    for name in ('C:/data/img1.png', '//?/C:/missing/../data/img1.png', 'X:img1.png'):
        data = dict(images=[dict(id=7, file_name=name)], annotations=[], categories=[])
        probes.clear()
        reader = COCOReader(target, image, dataset=data)
        relative = name.lstrip('/')
        anchors = (target.parent, tmp_path)
        if name.startswith('X:'):
            assert not reader.found_image and not reader.binding_error
            assert set(probes) == {str(image)}
        else:
            assert reader.found_image and reader.owned_entry is None and reader.entry.id == 7
            expected = {str(anchor / relative) for anchor in anchors} | {str(image)}
            if '..' in name:
                expected.update(os.path.normpath(anchor / relative) for anchor in anchors)
            assert set(probes) == expected

    literal = target.parent / 'C:/data/img1.png'
    literal.parent.mkdir(parents=True)
    literal.touch()
    data['images'][0]['file_name'] = 'C:/data/img1.png'
    assert COCOReader(target, literal, dataset=data).owned_entry.id == 7
    assert COCOWriter('', literal.name, (16, 16), local_img_path=literal).sync_image(data, target) == 7


@pytest.mark.parametrize('target,image,name', [
    (r'\\Nas\Share\project\labels\annotations.json',
     r'\\NAS\SHARE\project\images\img1.png', 'images/img1.png'),
    (r'\\Nas\Share\project\labels\coco\annotations.json',
     r'\\NAS\SHARE\project\images\img1.png', '../../images/img1.png'),
    (r'\\Nas\Share\project\labels\annotations.json',
     r'\\NAS\SHARE\project\images\img1.png', r'\project\images\img1.png'),
    (r'Y:\project\labels\annotations.json', r'Y:\project\images\img1.png', 'images/img1.png'),
], ids=['unc-a1-1', 'same-share-outside-r', 'unc-rooted', 'remote-drive'])
def test_same_share_coco_binding(tmp_path, monkeypatch, target, image, name):
    local = tmp_path / 'image'
    local.touch()
    foreign = r'\\Nas\Other\img1.png'
    probes = _simulated_windows(monkeypatch, {image: local}, drive_types={'Y:': 4})
    data = {'images': [dict(id=7, file_name=name), dict(id=8, file_name=foreign)],
            'annotations': [], 'categories': []}
    reader = COCOReader(target, image, dataset=data)
    assert reader.owned_entry.id == 7
    assert COCOWriter('', 'img1.png', (16, 16), local_img_path=image).sync_image(data, target) == 7
    assert data['images'] == [dict(id=7, file_name=name, width=16, height=16), dict(id=8, file_name=foreign)]
    assert all('other' not in path.lower() for _, path in probes)


@pytest.mark.parametrize('prefix', ['\\\\?\\', '//?/'])
def test_extended_drive_spelling_classified_by_drive(tmp_path, monkeypatch, prefix):
    file = tmp_path / 'image'
    file.touch()
    target = r'Y:\labels\annotations.json'
    image = r'X:\data\img1.png'
    name = prefix + image
    probes = _simulated_windows(monkeypatch, {image: file, name: file})
    data = {'images': [dict(id=7, file_name=name)], 'annotations': [], 'categories': []}
    assert COCOReader(target, image, dataset=data).owned_entry.id == 7
    assert ('drive', 'X:') in probes
    assert ('stat', name) in probes and ('stat', image) in probes
    data['images'][0]['file_name'] = image
    assert COCOReader(target, name, dataset=data).owned_entry.id == 7
    raw = prefix + r'X:\data\missing\..\img1.png'
    binding = coco_io._ImageBinding(target, r'Y:\labels\other.png', ())
    probes.clear()
    assert binding.join_owner(raw, 1, use_presence_table=True) == image
    assert [path for kind, path in probes if kind == 'stat'] == [raw, image]


def test_coco_tier_three_scan_does_not_prove_owner(tmp_path):
    image = tmp_path / 'images' / 'img1.png'
    target = tmp_path / 'labels' / 'annotations.json'
    data = {'images': [dict(id=7, file_name='images/img1.png')], 'annotations': [], 'categories': []}
    reader = COCOReader(target, image, dataset=data, scan_images=[image])
    assert reader.found_image and reader.owned_entry is None


@pytest.mark.parametrize('case', ['stat-fails', 'same-stat', 'zero-ino', 'zero-dev', 'wrong-realpath', 'realpath-fails'])
def test_coco_identity_precedence_and_unresolved_save(tmp_path, monkeypatch, case):
    image, other = (tmp_path / name / 'x.png' for name in ('opened', 'stored'))
    for path in (image, other):
        path.parent.mkdir()
        path.touch()
    target = tmp_path / 'annotations.json'
    target.write_text(json.dumps(dict(images=[dict(id=7, file_name='stored/x.png')])), encoding='utf-8')
    before = target.read_bytes()
    stat, realpath = os.stat, os.path.realpath
    if case == 'wrong-realpath':
        monkeypatch.setattr(coco_io, '_STRICT_REALPATH', False)

    def file_stat(path, *args, **kwargs):
        if path == str(other):
            if case == 'stat-fails':
                raise FileNotFoundError(path)
            if case.startswith('zero-'):
                info = stat(other)
                return SimpleNamespace(st_mode=info.st_mode, st_ino=0 if case == 'zero-ino' else info.st_ino,
                                       st_dev=0 if case == 'zero-dev' else info.st_dev)
        return stat(path, *args, **kwargs)

    def resolve(path, **kwargs):
        if case == 'wrong-realpath' and path in (str(other), str(image)):
            assert not kwargs
            return str(image)
        if case == 'realpath-fails' and path in (str(other), str(image)):
            raise OSError('injected realpath failure')
        return realpath(path, **kwargs)

    monkeypatch.setattr(coco_io.os, 'stat', file_stat)
    monkeypatch.setattr(coco_io.os.path, 'realpath', resolve)
    if case == 'same-stat':
        monkeypatch.setattr(coco_io.os.path, 'samestat', lambda *_: True)
    binding = coco_io._ImageBinding(target, image, ())
    distinct = case in ('wrong-realpath', 'realpath-fails')
    assert binding.identity(str(other), str(image)) is (False if distinct else None)
    writer = COCOWriter('', 'x.png', (16, 16), local_img_path=image)
    reader = COCOReader(target, image)
    assert reader.owned_entry is None
    if case in ('same-stat', 'zero-dev', 'zero-ino'):
        assert "alias could not be verified" in reader.binding_error and 'id 7' in reader.binding_error
        with pytest.raises(COCOBindingError, match='alias could not be verified'):
            writer.save(target_file=target)
        assert target.read_bytes() == before
    else:
        assert not reader.binding_error
        assert writer.save(target_file=target).entry.id == 8
        assert [row['id'] for row in json.loads(target.read_bytes())['images']] == [7, 8]


@pytest.mark.skipif(os.name != 'nt', reason='Windows CI checks case-preserving Windows cpaths')
@pytest.mark.parametrize('case', ['same-stat', 'zero-id', 'different-stat'])
def test_windows_cpath_leaf_case_does_not_bind(tmp_path, monkeypatch, case):
    opened, stored = tmp_path / 'opened', tmp_path / 'stored'
    opened.touch()
    stored.touch()
    image = r'C:\ci\photo.png'
    alias = r'C:\alias\Photo.png'
    target = r'C:\labels\annotations.json'
    _simulated_windows(monkeypatch, {image: opened, alias: stored if case == 'different-stat' else opened})
    stat = coco_io.os.stat

    def file_stat(path):
        info = stat(path)
        if case == 'zero-id' and path == alias:
            return SimpleNamespace(st_mode=info.st_mode, st_ino=0, st_dev=info.st_dev)
        return info

    realpath = coco_io.os.path.realpath
    monkeypatch.setattr(coco_io.os, 'stat', file_stat)
    monkeypatch.setattr(coco_io.os.path, 'realpath',
                        lambda path, **kw: r'C:\ci\Photo.png' if path == alias else realpath(path, **kw))
    data = dict(images=[dict(id=7, file_name=alias)], annotations=[], categories=[])
    binding = coco_io._ImageBinding(target, image, ())
    assert binding.identity(alias, image) is (False if case == 'different-stat' else None)
    reader = COCOReader(target, image, dataset=data)
    assert reader.owned_entry is None and not reader.shapes
    if case == 'different-stat':
        assert not reader.binding_error
    else:
        assert 'alias could not be verified' in reader.binding_error
        with pytest.raises(COCOBindingError, match='alias could not be verified'):
            COCOWriter('', 'photo.png', (16, 16), local_img_path=image).sync_image(data, target)


@pytest.mark.parametrize('left,right,same', [
    (r'c:\ci\Photo.png', r'C:\ci\Photo.png', True),
    (r'\\Nas\SHARE\ci\Photo.png', r'\\NAS\share\ci\Photo.png', True),
    (r'\\NÄS\SHARE\ci\Photo.png', r'\\näs\share\ci\Photo.png', None),
], ids=['drive', 'unc', 'unc-unicode'])
def test_windows_cpath_folds_only_ascii_in_prefix(tmp_path, monkeypatch, left, right, same):
    local = tmp_path / 'image'
    local.touch()
    target, alias, image = r'C:\labels\a.json', r'C:\alias\Photo.png', r'C:\ci\Photo.png'
    _simulated_windows(monkeypatch, {image: local, alias: local})
    monkeypatch.setattr(coco_io.os.path, 'realpath', lambda path, **kw: left if path == alias else right)
    assert coco_io._ImageBinding(target, image, ()).identity(alias, image) is same


@pytest.mark.parametrize('windows', [False, True], ids=['posix-spellings', 'windows-spellings'])
@pytest.mark.parametrize('filter_kind', ['row', 'scan-basename', 'scan-keys'])
def test_coco_binding_filters_cover_adversarial_spellings(tmp_path, monkeypatch, windows, filter_kind):
    # Each filter has a separate exact oracle over the full corpus.
    names = ['x.png', 'X.png', 'x.png/', 'x.png\\', 'x.png/.', 'x.png/sub/..', 'x.png/sub/../..', '..',
             'a/../x.png', r'a\b.png', 'a/b.png', 'a:b.png', r'C:x.png', 'C:/x.png', r'C:\x.png',
             r'\\?\C:\x.png', '//?/C:/x.png', 'bad\0/../x.png', 'bad\0/x.png', 'bad\0.png']
    if windows:
        _simulated_windows(monkeypatch, {})
    elif os.name != 'posix':
        pytest.skip('native POSIX spelling required')
    path = coco_io.os.path
    target = path.join(r'C:\data' if windows else str(tmp_path), 'annotations.json')
    image = path.join(path.dirname(target), 'x.png')

    def exact_key(value):
        return path.normcase(value.replace('\\', '/') if windows else value)

    def exact_lex(value):
        return exact_key(path.abspath(path.normpath(value)))

    portable = [name.replace('\\', '/') for name in names]
    if windows:
        portable = [ntpath.splitdrive(name)[1] for name in portable]
    rows = [dict(id=index + 1, file_name=name) for index, name in enumerate(names)]
    if filter_kind == 'row':
        exact = [{exact_key(path.basename(path.normpath(value))) for value in (name, normalized)}
                 for name, normalized in zip(names, portable)]
        assert [coco_io._basename_keys(name) for name in names] == exact
        for key in set().union(*exact):
            binding = coco_io._ImageBinding(target, image, names)
            binding.basename_keys = {key}
            attempted = []
            monkeypatch.setattr(binding, 'row_owner',
                                lambda name: (attempted.append(name) or coco_io._INVALID, None))
            binding._image_for_name(dict(images=rows))
            assert attempted == [name for name, keys in zip(names, exact) if key in keys]
    elif filter_kind == 'scan-basename':
        exact = [exact_key(path.basename(path.abspath(path.normpath(name)))) for name in names]
        for key in set(exact):
            binding = coco_io._ImageBinding(target, image, names)
            binding.basename_keys = {key}
            monkeypatch.setattr(binding, 'canon', lambda spelling, **kw: image)
            monkeypatch.setattr(binding, 'identity', lambda *_: True)
            expected = tuple(name for name in (*names, image)
                             if exact_key(path.basename(path.abspath(path.normpath(name)))) == key)
            assert binding.scan_aliases(image) == expected
    else:
        binding = coco_io._ImageBinding(target, image, names)
        assert all(binding.scanned_lexically(path.abspath(path.normpath(name))) for name in names)
        assert binding.scan_keys == {exact_lex(name) for name in (*names, image)}
        assert not coco_io._ImageBinding(target, image, ()).scanned_lexically(path.abspath('a/b.png'))


@pytest.mark.parametrize('windows', [False, True], ids=['posix-spellings', 'windows-spellings'])
def test_coco_presence_table_filter_matches_exact_components(tmp_path, monkeypatch, windows):
    spellings = ['a..b.png', 'img..png', 'x...jpg', '..', '../x.png', 'x/../y.png',
                 '...', 'x..', '..x', 'a/..b/c.png', 'a/b../c.png']
    extended_names = ()
    if windows:
        _simulated_windows(monkeypatch, {})
        extended_names = (r'\\?\C:\x.png', '//?/C:/x.png')
        spellings.append(r'x\..\y.png')
    elif os.name != 'posix':
        pytest.skip('native POSIX spelling required')
    path = coco_io.os.path
    directory = r'C:\R' if windows else str(tmp_path)
    binding = coco_io._ImageBinding(path.join(directory, 'annotations.json'), path.join(directory, 'x.png'), ())
    decisions = []

    def record_join(raw, tier, *, use_presence_table):
        decisions.append(use_presence_table)
        return raw

    monkeypatch.setattr(binding, 'join_owner', record_join)
    for spelling in (*spellings, *extended_names):
        decisions.clear()
        binding.row_owner(spelling)
        expected = '..' in re.split(r'[/\\]', spelling) or spelling in extended_names
        assert decisions == [expected], spelling


@pytest.mark.parametrize('tier', [1, 3])
@pytest.mark.parametrize('raw_state,lex_state,expected', [
    ('absent', 'absent', 'absent'),
    ('present', 'absent', 'raw'),
    ('absent', 'present', 'lex-at-one'),
    ('present', 'present', 'lex'),
    ('present', 'different', 'unknown'),
    ('unknown', 'present', 'unknown'),
    ('present', 'unknown', 'unknown'),
])
def test_coco_dotdot_presence_table(tmp_path, monkeypatch, tier, raw_state, lex_state, expected):
    raw = str(tmp_path / 'missing' / '..' / 'a.png')
    lex = str(tmp_path / 'a.png')
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.touch()
    second.touch()
    existing = os.stat(first)
    different = os.stat(second)
    stat = os.stat
    realpath = os.path.realpath
    probes = []

    def probe(path, *args, **kwargs):
        if path not in (raw, lex):
            return stat(path, *args, **kwargs)
        probes.append(path)
        state = raw_state if path == raw else lex_state
        if state == 'absent':
            raise FileNotFoundError(path)
        if state == 'unknown':
            raise PermissionError(path)
        return different if state == 'different' else existing

    def canon(path, *args, **kwargs):
        return lex if path in (raw, lex) else realpath(path, *args, **kwargs)

    monkeypatch.setattr(coco_io.os, 'stat', probe)
    monkeypatch.setattr(coco_io.os.path, 'realpath', canon)
    binding = coco_io._ImageBinding(tmp_path / 'annotations.json', first, (lex,))
    expected_owner = {
        'absent': coco_io._ABSENT,
        'raw': raw,
        'lex': lex,
        'lex-at-one': lex if tier == 1 else coco_io._ABSENT,
    }
    result = binding.join_owner(raw, tier, use_presence_table=True)
    if expected == 'unknown':
        reason = ('`..` resolves to two different files' if lex_state == 'different'
                  else 'inaccessible: PermissionError')
        assert result == coco_io._UnknownPath(reason, (raw, lex))
    else:
        assert result == expected_owner[expected]
    assert probes == [raw, lex]


@pytest.mark.parametrize('mode', ['relative', 'different-unc', 'invalid-bare', 'unknown', 'present-other'])
def test_coco_writer_bare_fallback(tmp_path, monkeypatch, mode):
    if mode == 'invalid-bare' and os.name != 'posix':
        pytest.skip('literal backslashes in basenames require POSIX')
    if mode == 'relative':
        monkeypatch.chdir(tmp_path)
    output = tmp_path / 'labels'
    output.mkdir()
    name = r'a\b.png' if mode == 'invalid-bare' else 'img1.png'
    current = tmp_path / 'train' / name
    current.parent.mkdir()
    current.touch()
    target = output / 'annotations.json'
    occupied = output / name
    target.write_bytes(b'{"images":[]}')
    before = target.read_bytes()
    image = os.path.relpath(current, os.getcwd()) if mode == 'relative' else current
    if mode == 'invalid-bare':
        monkeypatch.chdir(tmp_path)
        image = os.path.join('train', name)
    if mode in ('different-unc', 'unknown', 'present-other'):
        def cross_share(*args):
            raise ValueError('different UNC shares')
        monkeypatch.setattr(coco_io.os.path, 'relpath', cross_share)
    if mode == 'unknown':
        original_stat = os.stat

        def stat(path, *args, **kwargs):
            if path == str(occupied):
                raise PermissionError(path)
            return original_stat(path, *args, **kwargs)
        monkeypatch.setattr(coco_io.os, 'stat', stat)
    if mode == 'present-other':
        occupied.touch()
    writer = COCOWriter('', name, (16, 16), local_img_path=image)
    assert writer.file_name_for(target) == name
    if mode in ('invalid-bare', 'unknown', 'present-other'):
        with pytest.raises(COCOBindingError) as error:
            writer.save(target_file=target)
        assert repr(name) in str(error.value) and target.read_bytes() == before
        assert ('cannot be verified' in str(error.value)) == (mode == 'unknown')
        if mode == 'unknown':
            assert 'inaccessible: PermissionError' in str(error.value)
    else:
        assert writer.save(target_file=target).entry.id == 1
        assert COCOReader(target, current).owned_entry.id == 1
        second = tmp_path / 'val' / name
        second.parent.mkdir()
        second.touch()
        assert not second.samefile(current)
        assert COCOReader(target, second).owned_entry.id == 1
        # With relpath unavailable the first-saver migration is a no-op.
        writer.save(target_file=target)
        assert json.loads(target.read_bytes())['images'] == [dict(id=1, file_name=name, width=16, height=16)]


@pytest.mark.parametrize('override', [False, True], ids=['default', 'override'])
def test_profile_isolation_allows_test_overrides(tmp_path, monkeypatch, override):
    variables = ('HOME', 'USERPROFILE', 'APPDATA', 'XDG_CONFIG_HOME')
    assert [os.environ[key] for key in variables] == [str(tmp_path)] * len(variables)
    assert os.path.expanduser('~') == str(tmp_path)
    if override:
        other = tmp_path / 'custom-profile'
        other.mkdir()
        for key in variables:
            monkeypatch.setenv(key, str(other))
        assert os.path.expanduser('~') == str(other)
        assert [os.environ[key] for key in variables] == [str(other)] * len(variables)
        monkeypatch.setattr(os.path, 'expanduser', lambda _: str(tmp_path))
        assert os.path.expanduser('~') == str(tmp_path)


if __name__ == '__main__':
    unittest.main()
