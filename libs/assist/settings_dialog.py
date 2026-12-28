#!/usr/bin/env python
# -*- coding: utf8 -*-
"""ModelSettingsDialog -- the AI menu's "Model Settings..." action.

This is a THIN SHELL on purpose: it only collects a backend choice and model
path(s) and hands them to ``AssistController.apply_model_settings``, which owns
every actual decision (validate, persist, rebuild the backend live).
"""

try:
    from PyQt5.QtWidgets import (QComboBox, QDialog, QDialogButtonBox,
                                 QFileDialog, QFormLayout, QHBoxLayout,
                                 QLabel, QLineEdit, QPushButton, QVBoxLayout,
                                 QWidget)
except ImportError:  # pragma: no cover - the app's PyQt4 fallback path
    from PyQt4.QtGui import (QComboBox, QDialog, QDialogButtonBox,
                             QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QVBoxLayout, QWidget)

from libs.assist.controller import ModelSettingsError

MODEL_WEIGHTS_HINT = (
    'No model weights ship with this app (AGPL licensing -- see '
    'data/models/README.md). Point this at your own .onnx file.')


class ModelSettingsDialog(QDialog):
    """Lets the user pick a backend + model path(s) and apply immediately."""

    BACKEND_CHOICES = (
        ('Disabled', None),
        ('YOLO (ONNX)', 'yolo_onnx'),
        ('MobileSAM (ONNX)', 'mobile_sam'),
    )

    def __init__(self, controller, parent=None):
        super(ModelSettingsDialog, self).__init__(parent)
        self.controller = controller
        self.setWindowTitle('AI Model Settings')

        layout = QVBoxLayout(self)

        hint = QLabel(MODEL_WEIGHTS_HINT)
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()

        self.backend_combo = QComboBox()
        for label, _backend_name in self.BACKEND_CHOICES:
            self.backend_combo.addItem(label)
        form.addRow('Backend', self.backend_combo)

        path_row = QWidget()
        path_layout = QHBoxLayout(path_row)
        path_layout.setContentsMargins(0, 0, 0, 0)
        self.path_edit = QLineEdit()
        self.path_edit.setMinimumWidth(280)
        browse_button = QPushButton('Browse...')
        browse_button.clicked.connect(self._browse)
        path_layout.addWidget(self.path_edit)
        path_layout.addWidget(browse_button)
        form.addRow('Model path (.onnx)', path_row)

        self.decoder_row_label = QLabel('Decoder path (.onnx)')
        self.decoder_path_row = QWidget()
        decoder_layout = QHBoxLayout(self.decoder_path_row)
        decoder_layout.setContentsMargins(0, 0, 0, 0)
        self.decoder_path_edit = QLineEdit()
        self.decoder_path_edit.setMinimumWidth(280)
        self.decoder_path_edit.setPlaceholderText('Optional: auto-discovered sibling decoder')
        self.decoder_browse_button = QPushButton('Browse...')
        self.decoder_browse_button.clicked.connect(self._browse_decoder)
        decoder_layout.addWidget(self.decoder_path_edit)
        decoder_layout.addWidget(self.decoder_browse_button)
        form.addRow(self.decoder_row_label, self.decoder_path_row)

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.backend_combo.currentIndexChanged.connect(self._update_decoder_row)
        self._prefill()

    # -- setup ---------------------------------------------------------

    def _prefill(self):
        current_backend = self.controller.backend_name
        index = 0
        for i, (_label, backend_name) in enumerate(self.BACKEND_CHOICES):
            if backend_name == current_backend:
                index = i
                break
        self.backend_combo.setCurrentIndex(index)
        self.path_edit.setText(self.controller.model_path or '')
        self.decoder_path_edit.setText(getattr(self.controller, 'decoder_model_path', None) or '')
        self._update_decoder_row()

    def _update_decoder_row(self, _index=None):
        _label, backend_name = self.BACKEND_CHOICES[self.backend_combo.currentIndex()]
        is_sam = backend_name == 'mobile_sam'
        self.decoder_row_label.setVisible(is_sam)
        self.decoder_path_row.setVisible(is_sam)
        self.decoder_path_edit.setEnabled(is_sam)
        self.decoder_browse_button.setEnabled(is_sam)

    # -- slots -----------------------------------------------------------

    @staticmethod
    def _extract_picked_path(result):
        if isinstance(result, (tuple, list)):
            return result[0] if result else ''
        return result

    def _browse(self):
        result = QFileDialog.getOpenFileName(
            self, 'Select ONNX model', self.path_edit.text(), 'ONNX Model (*.onnx)')
        path = self._extract_picked_path(result)
        if path:
            self.path_edit.setText(path)

    def _browse_decoder(self):
        result = QFileDialog.getOpenFileName(
            self, 'Select MobileSAM decoder ONNX model',
            self.decoder_path_edit.text(), 'ONNX Model (*.onnx)')
        path = self._extract_picked_path(result)
        if path:
            self.decoder_path_edit.setText(path)

    def _on_accept(self):
        _label, backend_name = self.BACKEND_CHOICES[self.backend_combo.currentIndex()]
        model_path = self.path_edit.text()
        decoder_model_path = (
            self.decoder_path_edit.text() if backend_name == 'mobile_sam' else None
        )
        try:
            self.controller.apply_model_settings(
                backend_name, model_path, decoder_model_path
            )
        except ModelSettingsError as exc:
            self.controller.app.error_message('AI Model Settings', str(exc))
            return
        self.accept()
