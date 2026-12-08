#!/usr/bin/env python
# -*- coding: utf8 -*-
from xml.etree import ElementTree
from xml.etree.ElementTree import Element, SubElement
from lxml import etree
from libs.atomic_io import atomic_write_bytes
from libs.constants import DEFAULT_ENCODING
from libs.ustr import ustr


XML_EXT = '.xml'
ENCODE_METHOD = DEFAULT_ENCODING

class PascalVocWriter:

    def __init__(self, folder_name, filename, img_size, database_src='Unknown', local_img_path=None):
        self.folder_name = folder_name
        self.filename = filename
        self.database_src = database_src
        self.img_size = img_size
        self.box_list = []
        self.local_img_path = local_img_path
        self.verified = False

    def prettify(self, elem):
        """
            Return a pretty-printed XML string for the Element.
        """
        rough_string = ElementTree.tostring(elem, 'utf8')
        root = etree.fromstring(rough_string)
        return etree.tostring(root, pretty_print=True, encoding=ENCODE_METHOD).replace("  ".encode(), "\t".encode())
        # minidom does not support UTF-8
        # reparsed = minidom.parseString(rough_string)
        # return reparsed.toprettyxml(indent="\t", encoding=ENCODE_METHOD)

    def gen_xml(self):
        """
            Return XML root
        """
        # Check conditions
        if self.filename is None or \
                self.folder_name is None or \
                self.img_size is None:
            return None

        top = Element('annotation')
        if self.verified:
            top.set('verified', 'yes')

        folder = SubElement(top, 'folder')
        folder.text = self.folder_name

        filename = SubElement(top, 'filename')
        filename.text = self.filename

        if self.local_img_path is not None:
            local_img_path = SubElement(top, 'path')
            local_img_path.text = self.local_img_path

        source = SubElement(top, 'source')
        database = SubElement(source, 'database')
        database.text = self.database_src

        size_part = SubElement(top, 'size')
        width = SubElement(size_part, 'width')
        height = SubElement(size_part, 'height')
        depth = SubElement(size_part, 'depth')
        width.text = str(self.img_size[1])
        height.text = str(self.img_size[0])
        if len(self.img_size) == 3:
            depth.text = str(self.img_size[2])
        else:
            depth.text = '1'

        segmented = SubElement(top, 'segmented')
        segmented.text = '0'
        return top

    def add_bnd_box(self, x_min, y_min, x_max, y_max, name, difficult):
        bnd_box = {'xmin': x_min, 'ymin': y_min, 'xmax': x_max, 'ymax': y_max}
        bnd_box['name'] = name
        bnd_box['difficult'] = difficult
        self.box_list.append(bnd_box)

    def append_objects(self, top):
        for each_object in self.box_list:
            object_item = SubElement(top, 'object')
            name = SubElement(object_item, 'name')
            name.text = ustr(each_object['name'])
            pose = SubElement(object_item, 'pose')
            pose.text = "Unspecified"
            truncated = SubElement(object_item, 'truncated')
            if int(float(each_object['ymax'])) == int(float(self.img_size[0])) or (int(float(each_object['ymin'])) == 1):
                truncated.text = "1"  # max == height or min
            elif (int(float(each_object['xmax'])) == int(float(self.img_size[1]))) or (int(float(each_object['xmin'])) == 1):
                truncated.text = "1"  # max == width or min
            else:
                truncated.text = "0"
            difficult = SubElement(object_item, 'difficult')
            difficult.text = str(bool(each_object['difficult']) & 1)
            bnd_box = SubElement(object_item, 'bndbox')
            x_min = SubElement(bnd_box, 'xmin')
            x_min.text = str(each_object['xmin'])
            y_min = SubElement(bnd_box, 'ymin')
            y_min.text = str(each_object['ymin'])
            x_max = SubElement(bnd_box, 'xmax')
            x_max.text = str(each_object['xmax'])
            y_max = SubElement(bnd_box, 'ymax')
            y_max.text = str(each_object['ymax'])

    def save(self, target_file=None):
        if target_file is None:
            target_file = self.filename + XML_EXT
        try:
            root = self.gen_xml()
            self.append_objects(root)
            data = self.prettify(root)
        except (etree.LxmlError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('Could not serialize "%s": %s' % (target_file, error)) from error
        atomic_write_bytes(target_file, data)


class PascalVocReader:

    def __init__(self, file_path):
        # shapes type:
        # [labbel, [(x1,y1), (x2,y2), (x3,y3), (x4,y4)], color, color, difficult]
        self.shapes = []
        self.file_path = file_path
        self.verified = False
        self.parse_xml()

    def get_shapes(self):
        return self.shapes

    @staticmethod
    def read_provenance(file_path):
        """Return the recorded path and filename without decoding any boxes."""
        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
        try:
            root = etree.parse(file_path, parser).getroot()
            if root.tag != 'annotation':
                raise ValueError('expected an <annotation> root')
        except (OSError, etree.LxmlError, ValueError) as error:
            raise ValueError('Invalid VOC annotation "%s": %s' % (file_path, error)) from error
        paths = root.findall('path')
        filenames = root.findall('filename')
        filename = filenames[0].text if len(filenames) == 1 and not len(filenames[0]) else None
        if not paths:
            return True, None, filename
        if len(paths) != 1 or len(paths[0]):
            return False, None, filename
        return bool(paths[0].text), paths[0].text, filename

    @staticmethod
    def _parse_object(obj):
        label = obj.findtext('name')
        if not label or obj.find('bndbox') is None:
            raise ValueError('each object needs a name and a bndbox')
        x_min, y_min, x_max, y_max = (
            int(float(obj.findtext('bndbox/' + field, '')))
            for field in ('xmin', 'ymin', 'xmax', 'ymax')
        )
        difficult = obj.find('difficult')
        difficult = bool(int(difficult.text)) if difficult is not None else False
        points = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        return label, points, None, None, difficult

    def parse_xml(self):
        try:
            parser = etree.XMLParser(encoding=ENCODE_METHOD, resolve_entities=False, no_network=True)
            root = etree.parse(self.file_path, parser=parser).getroot()
            if root.tag != 'annotation':
                raise ValueError('expected an <annotation> root')
            shapes = [self._parse_object(obj) for obj in root.findall('object')]
        except (etree.LxmlError, OSError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('Invalid VOC annotation "%s": %s' % (self.file_path, error)) from error
        self.shapes = shapes
        self.verified = root.get('verified') == 'yes'
        return True
