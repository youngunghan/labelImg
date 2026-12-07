from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication

import libs.resources  # noqa: F401


def test_format_coco_resource_resolves_to_pixmap():
    app = QApplication.instance() or QApplication([])

    pixmap = QPixmap(':/format_coco')

    assert not pixmap.isNull()
    assert pixmap.width() == 60
    assert pixmap.height() == 60
