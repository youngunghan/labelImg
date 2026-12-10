.. image:: /readme/images/labelimg.png
        :target: https://github.com/heartexlabs/label-studio

Label Studio is a modern, multi-modal data annotation tool
=======

LabelImg, the popular image annotation tool created by Tzutalin with the help of dozens contributors, is no longer actively being developed and has become part of the Label Studio community. Check out `Label Studio <https://github.com/heartexlabs/label-studio>`__, the most flexible open source data labeling tool for images, text, hypertext, audio, video and time-series data. `Install <https://labelstud.io/guide/install.html>`__ Label Studio and join the `slack community <https://label-studio.slack.com/>`__ to get started.

.. image:: /readme/images/label-studio-1-6-player-screenshot.png
        :target: https://github.com/heartexlabs/label-studio

About LabelImg
========

.. image:: https://img.shields.io/pypi/v/labelimg.svg
        :target: https://pypi.python.org/pypi/labelimg

.. image:: https://github.com/youngunghan/labelImg/actions/workflows/ci.yml/badge.svg
        :target: https://github.com/youngunghan/labelImg/actions/workflows/ci.yml
        :alt: CI status

.. image:: https://img.shields.io/badge/lang-en-blue.svg
        :target: https://github.com/tzutalin/labelImg

.. image:: https://img.shields.io/badge/lang-zh-green.svg
        :target: https://github.com/youngunghan/labelImg/blob/master/readme/README.zh.rst

.. image:: https://img.shields.io/badge/lang-jp-green.svg
        :target: https://github.com/youngunghan/labelImg/blob/master/readme/README.jp.rst

LabelImg is a graphical image annotation tool.

It is written in Python and uses Qt for its graphical interface.

Annotations are saved as XML files in PASCAL VOC format, the format used
by `ImageNet <http://www.image-net.org/>`__.  Besides, it also supports YOLO and CreateML formats.

.. image:: https://raw.githubusercontent.com/tzutalin/labelImg/master/demo/demo3.jpg
     :alt: Demo Image

.. image:: https://raw.githubusercontent.com/tzutalin/labelImg/master/demo/demo.jpg
     :alt: Demo Image

`Watch a demo video <https://youtu.be/p0nR2YsCY_U>`__

About this fork
------------------

This repository is a fork of `HumanSignal/labelImg <https://github.com/HumanSignal/labelImg>`__,
which was archived in February 2024 (read-only) when LabelImg joined the Label
Studio community. Changes can no longer be merged upstream, so this fork
carries them independently.

.. image:: /readme/images/demo-triage.gif
        :alt: Keyboard triage demo — g/b classify an image with its label (atomic move), Ctrl+Z undo

What this fork adds on top of upstream ``b33f965``:

- **AI-assisted auto-labeling** (``Ctrl+I`` / ``Ctrl+Return`` / ``Ctrl+Backspace``,
  new **AI** menu) — run an ONNX YOLOv5/v8 detector on the current image and get
  provisional (dashed) suggestion boxes back; reject any suggestion individually
  (``Delete``), or accept or reject all of them at once (per-box accept is not yet
  implemented — see the roadmap), with a confidence-threshold slider that re-filters
  suggestions on screen without re-running the model. Inference runs on a
  background thread, so it never blocks the UI, and a suggestion is never written
  to disk until you accept it. Requires the optional ``ai`` extra, installed from
  this checkout (``pip install -e ".[ai]"`` — see *Build from source* below; this
  fork is not published to PyPI, so ``pip install labelImg[ai]`` would fetch the
  unrelated upstream package instead; adds ``onnxruntime`` + ``numpy``) and a model file
  you supply yourself — see `data/models/README.md <data/models/README.md>`__ for
  why no weights ship with this MIT-licensed app (Ultralytics YOLOv5/v8 weights are
  AGPL-3.0) and for permissively-licensed alternatives. Without the extra and a
  configured model, AI actions other than **Model Settings...** stay disabled;
  the rest of the app is unaffected. Choose ``YOLO (ONNX)`` and an ``.onnx``
  file there. Other AI actions become available when the extra and model are ready.
- **COCO import/export** (*File > Import COCO...* / *Export COCO...*) — a fourth
  annotation format alongside PASCAL VOC/YOLO/CreateML, selectable through the
  format button or ``Ctrl+Y``. COCO is dataset-level (one JSON describes many
  images): Save and auto-save merge the current image into a shared dataset
  ``.json`` (``annotations.json`` in the save directory by default), preserving
  other images' entries. Import/Export COCO... selects the dataset target;
  saving does not create an individual JSON sidecar for each image.
- **Good/Bad image triage** — ``g`` / ``b``로 현재 이미지와 이동할 라벨을
  형제 폴더 ``<folder>_good`` / ``<folder>_bad``로 옮긴다. 남겨 둔 별도
  플랫 파일은 상태바에 표시하며 ``Ctrl+Z``로 이동을 되돌릴 수 있다.
- **Edit Default Classes in-app** (``Ctrl+Shift+E``) — edit the predefined
  class list from the File menu; changes persist (written back to the class
  file, or stored next to the executable for the packaged exe).
- **Command-line save dir respected at startup** —
  ``labelImg.py <image_dir> [class_file] [save_dir]`` now prefers the folder
  given on the command line over the remembered ``lastOpenDir``, so existing
  labels are found where you expect.
- **Single Class Mode moved to** ``Ctrl+Shift+C`` (upstream's ``Ctrl+Shift+S``
  collided with Save As).
- **Robustness fixes** — ``tools/label_to_csv.py`` no longer crashes when a
  stray file sits in a set folder; Copy Previous Bounding Boxes no longer
  crashes on a standalone (Open File) image; saving with an unsupported format
  raises a clear error instead of an ``AttributeError``.
- **Developer documentation** — a `docs/ <docs/README.md>`__ tree (Korean)
  covering architecture, annotation formats, the ML-assist design, shortcuts
  and the fork features, plus a PyInstaller ``labelImg.spec``.

The PyPI package (``pip3 install labelImg``) is the upstream project and does
not include these changes — build from source to use them.

See `FORK_CHANGES.md <FORK_CHANGES.md>`__ for a change-by-change comparison
against upstream (with numbers) and the improvement roadmap, and the
`releases page <https://github.com/youngunghan/labelImg/releases>`__ for
working snapshots.

Installation
------------------

Get from PyPI but only python3.0 or above
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
This is the simplest (one-command) install method on modern Linux distributions such as Ubuntu and Fedora.

Note: the PyPI package is the upstream labelImg and does NOT include this
fork's additions (AI-assisted auto-labeling, COCO import/export, g/b classify,
Ctrl+Z undo classify, Ctrl+Shift+E class editing, Ctrl+Shift+C
single-class-mode shortcut). To use this fork, build from source in this
repository instead.

.. code:: shell

    pip3 install labelImg
    labelImg
    labelImg [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]


Build from source
~~~~~~~~~~~~~~~~~

This fork requires Python 3.8 or later and PyQt5. Python 2 and PyQt4 are not
supported.

The upstream Python 2 / Qt4 Docker image cannot run this fork.

The **Python 3.8+** floor comes from ``[ai]``'s ``onnxruntime>=1.15`` (pip selects
an older compatible wheel on 3.8). CI tests with base dependencies on 3.8, 3.9, and
3.12, and with ``[ai]`` only on 3.12.
The AI-assisted auto-labeling *model backend* itself is an additional, optional
extra on top of the ``pyqt5``/``lxml`` base install below:

.. code:: shell

    pip install -e ".[ai]"   # from the repository root; adds onnxruntime>=1.15 and numpy

Note: this fork is not published to PyPI under the ``labelImg`` name, so
``pip install labelImg[ai]`` would install the unrelated upstream package
(which has none of this fork's AI code) instead of these extras — always run
the command above from a checkout of *this* repository.

No model weights ship with labelImg. Install the ``[ai]`` extra, then use
**AI > Model Settings...**, choose ``YOLO (ONNX)`` and select your ``.onnx``
file. That dialog remains available without a model; other AI actions stay
disabled until the backend is ready. See `data/models/README.md <data/models/README.md>`__.


Ubuntu Linux
^^^^^^^^^^^^

Python 3 + Qt5

.. code:: shell

    sudo apt-get install pyqt5-dev-tools
    python3 -m venv .venv
    . .venv/bin/activate
    pip install .
    make qt5py3
    python3 labelImg.py
    python3 labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]

macOS
^^^^^

Python 3 + Qt5

.. code:: shell

    brew install qt  # Install qt-5.x.x by Homebrew
    brew install libxml2

    or using pip

    pip3 install pyqt5 lxml # Install qt and lxml by pip

    make qt5py3
    python3 labelImg.py
    python3 labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]


Python 3 Virtualenv (Recommended)

Virtualenv can avoid a lot of the QT / Python version issues

.. code:: shell

    brew install python3
    pip3 install pipenv
    pipenv run pip install pyqt5 lxml
    pipenv run make qt5py3
    pipenv run python3 labelImg.py
    [Optional] rm -rf build dist; pipenv run python setup.py py2app -A;mv "dist/labelImg.app" /Applications

Note: The Last command gives you a nice .app file with a new SVG Icon in your /Applications folder. You can consider using the script: build-tools/build-for-macos.sh


Windows
^^^^^^^

Install `Python <https://www.python.org/downloads/windows/>`__,
`PyQt5 <https://www.riverbankcomputing.com/software/pyqt/download5>`__
and `install lxml <http://lxml.de/installation.html>`__.

Open cmd and go to the `labelImg <#labelimg>`__ directory

.. code:: shell

    pyrcc4 -o libs/resources.py resources.qrc
    For pyqt5, pyrcc5 -o libs/resources.py resources.qrc

    python labelImg.py
    python labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]

If you want to package it into a separate EXE file

.. code:: shell

    Install pyinstaller and execute:

    pip install pyinstaller
    pyrcc5 -o libs/resources.py resources.qrc
    pyinstaller labelImg.spec

Use ``labelImg.spec`` for PyInstaller builds; it bundles ``data/`` and the
onnxruntime runtime and fixes the MSVC runtime clash with onnxruntime.
The source startup preload only protects entry points that import ``labelImg.py``
(``labelImg`` and ``python labelImg.py``); on python.org Python for Windows, other
code that imports PyQt5 before onnxruntime receives no protection.

``pip install .`` now compiles Qt resources during the build (the PyQt5 build
requirement needs network access); running from source and editable installs
still need ``make qt5py3``. On Windows, AI from source also requires the current
Microsoft Visual C++ 2015-2022 Redistributable (14.40 or newer).

Set ``LABELIMG_SELF_TEST`` to a report path to check Qt resources, the main
window, strings, the bundled predefined-classes file, and ONNX inference. The
JSON report includes ``bundled_class_file`` (``ok`` or an ``error:`` message);
the ONNX smoke model is resolved from onnxruntime's bundled ``datasets`` data,
and a missing model is reported as an error. It exits 0 on success, 1 on check
failure, or 2 if it cannot write the report; set
``LABELIMG_SELF_TEST_REQUIRE_AI=1`` to make the ONNX check required.

Windows + Anaconda
^^^^^^^^^^^^^^^^^^

Download and install `Anaconda <https://www.anaconda.com/download/#download>`__ (Python 3+)

Open the Anaconda Prompt and go to the `labelImg <#labelimg>`__ directory

.. code:: shell

    conda install pyqt=5
    conda install -c anaconda lxml
    pyrcc5 -o libs/resources.py resources.qrc
    python labelImg.py
    python labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]

Usage
-----

Steps (PascalVOC)
~~~~~~~~~~~~~~~~~

1. Build and launch using the instructions above.
2. 'Open Dir'에서 이미지 폴더를 선택한다. 미저장 편집은 선택 후 한 번 확인한다.
   Yes로 저장을 마쳐야 새 폴더가 열리고, No를 누르면 편집을 버리고 첫 이미지를 연다.
   폴더 선택이나 저장을 취소했거나 저장이 실패하면 현재 이미지와 편집을 유지한다.
3. 다른 저장 폴더가 필요하면 'Open Dir' 이후 File 메뉴에서
   'Change Save Dir'를 선택한다. 폴더 열기에 성공하면
   기본 저장 폴더가 새 이미지 루트가 된다. 시작할 때는 명령줄 세 번째 인자로
   지정한 저장 폴더가 우선한다.
4. Click 'Create RectBox'
5. Click and release left mouse to select a region to annotate the rect
   box
6. You can use right mouse to drag the rect box to copy or move it

이미지 루트가 ``R``, 저장 루트가 ``S``일 때 VOC, YOLO, CreateML은 이미지의
상대 경로를 보존한다.

- ``R/train/0001.png`` → ``S/train/0001.xml``, ``S/train/0001.txt``, ``S/train/0001.json``
- ``R/val/0001.png`` → ``S/val/0001.xml``, ``S/val/0001.txt``, ``S/val/0001.json``
- ``R/0001.png`` → ``S/0001.xml``, ``S/0001.txt``, ``S/0001.json``

기본값 ``S = R``에서는 이미지 옆에 저장한다. 루트 밖 이미지에는 저장 폴더의
플랫 경로를 사용한다. 저장 폴더 없이 단일 이미지를 열면 첫 Save에서 경로를
고르고, 이후 기본 Save는 이미지 옆에 쓴다. Save As는 선택한 경로를 사용한다.
COCO는 지정한 데이터셋 JSON 또는 기본 ``<save dir>/annotations.json``에 쓴다.
Windows에서는 더 깊게 미러링된 경로가 ``MAX_PATH`` 한도를 넘기 쉽다.
경로 길이로 저장이 실패하면 오류를 표시하고 편집을 유지한다.
Python 3.8 이상이 필요하다. VOC, CreateML, COCO writer는 원자적으로 파일을
교체하며, 엄격한 reader는 잘못된 파일을 부분적으로 불러오지 않고 거부한다.

자동 로드는 기본 위치를 먼저 확인하고, 그 위치에 대상 사이드카가 없을 때만
조건에 맞는 별도 플랫 파일을 확인한다. 각 위치에서는 읽을 수 있는 사이드카 중
수정 시각이 가장 최신인 파일을 연다. 시각이 같으면 XML → TXT → CreateML JSON
순서로 고른다. 읽을 수 없는 후보가 있거나 읽을 수 있는 후보의 수정 시각을
확인할 수 없어 선택이 모호하면 해당 위치의 사이드카를 열지 않고 사용자의
선택을 기다린다.
VOC의 절대 ``<path>``가 현재 이미지와 일치하면 그 XML을 열 수 있다.
경로 없는 VOC와 YOLO·CreateML은 스캔 목록에서 같은 stem의 이미지가 유일할
때 열 수 있다. 플랫 파일을 건너뛰면
상태바에 파일 경로와 사유를 표시한다. VOC에 기록된 경로가 현재 시스템에서
절대 경로가 아니면 경로 값과 함께 다른 컴퓨터나 OS에서 작성했을 가능성을 알린다.
자동 로드에서 제외된 플랫 VOC는 File → Open Annotation으로 직접 열 수 있다.

미러링 경로에 새로 저장해도 기존 플랫 파일은 그대로 남는다. 그 경로를 직접
읽거나 저장 트리를 glob하는 학습 파이프라인에는 기존 라벨도 계속 보인다.
분류에서 선택된 절대 경로 일치 VOC는 이미지와 함께 옮길 수 있다. 최상위
이미지처럼 기본 경로와 플랫 경로가 같으면 해당 파일은 기본 사이드카로 취급한다.

You can refer to the below hotkeys to speed up your workflow.

Steps (YOLO)
~~~~~~~~~~~~

1. Use File > Edit Default Classes (Ctrl+Shift+E) to change the active class file. Its
   location depends on install mode; see the note below.

2. Build and launch using the instructions above.

3. Right below "Save" button in the toolbar, click "PascalVOC" button to switch to YOLO format.

4. You may use Open/OpenDIR to process single or multiple images. When finished with a single image, click save.

YOLO는 라벨 TXT 바로 옆의 ``classes.txt``를 읽는다. 이미지 루트를 열어서
저장할 때는 저장 루트의 ``classes.txt``도 공통 ID 할당에 사용한다. 기존 사전의
인덱스는 그대로 두고 새 이름만 끝에 추가한다. 읽은 클래스 순서가 같으면 기존
사전의 바이트도 유지한다. 새 사전과 기존 사전의 확장분은 라벨 TXT보다 먼저
반영된다. 빈 사전, 읽을 수 없는 사전, 충돌하는 클래스 순서, 읽기 형식으로
되돌릴 수 없는 이름, 사전을 만들 위치에 고아 라벨이 있으면 저장을 거부한다.
사전 없는 기존 TXT에 공백 이외의 내용이 있거나, TXT를 읽을 수 없거나 UTF-8로
디코딩할 수 없으면 고아 라벨로 간주한다. 비어 있거나 공백뿐인 TXT가 있어도
사전을 새로 만들 수 있다.
클래스 목록과 박스가 모두 비어 있으면 빈 TXT를 쓰고 ``classes.txt``는 만들지
않는다. YOLO가 교체할 위치에 심볼릭 링크가 있으면 링크 자체가 일반 파일로 바뀌며
링크 대상의 내용은 유지된다.

하위 폴더를 직접 열면 해당 폴더의 사전만으로 작업할 수 있다. 루트에서 다시
열었을 때 하위 사전이 기존 순서의 호환 확장이면 채택한다. 순서가 다르면
수동으로 정리해야 한다. 저장 트리마다 YOLO 쓰기 세션을 하나만 사용한다.
루트 사전이 없는 경우, 예를 들어 ``R/train/notes.png``와 같은 stem을 가진 무관한
``R/notes.txt``도 ``S = R``에서는 검사 대상이다. 공백 이외의 내용이 있거나
읽기 또는 UTF-8 디코딩에 실패하면 오류를 표시하고 라벨이나 사전을 쓰지 않는다.

- YOLO의 ``difficult`` 플래그는 저장 시 사라진다.

Create pre-defined classes
~~~~~~~~~~~~~~~~~~~~~~~~~~

The bundled ``data/predefined_classes.txt`` supplies the initial classes for source
and pip installs. Edit Default Classes writes to the resolved persistent class file.

In this fork you can also edit the class list in-app via File > Edit Default
Classes (Ctrl+Shift+E); changes are saved atomically. Source mode writes the
explicit class-file argument when supplied, otherwise ``data/predefined_classes.txt``.
Pip mode reads the explicit argument when supplied, and Edit Default Classes
writes to that file. Without an explicit argument, pip reads the per-user file
if it exists; otherwise it reads the packaged default. Edit Default Classes
writes to the per-user file in that case: ``$XDG_CONFIG_HOME/labelImg/predefined_classes.txt``
(default ``~/.config/labelImg/predefined_classes.txt``) or
``%APPDATA%\labelImg\predefined_classes.txt``. Frozen mode without an explicit
argument prefers the per-user file, then the exe-adjacent file. With an explicit
argument it reads and edits the exe-adjacent file; the argument seeds that file
only when it is missing. Relative
Relative ``XDG_CONFIG_HOME`` and ``APPDATA`` values are ignored. In source and pip mode, a missing explicit path
is not created; the app shows an error and loads no classes from it. An empty class-file argument is
treated as omitted. A frozen exe with an explicit path only seeds a missing
exe-adjacent file. A pip upgrade replaces edits made in site-packages; only the
per-user file survives upgrades. The per-user file is shared by pip and all
frozen exes on the machine and takes precedence over an exe-adjacent file.

Annotation visualization
~~~~~~~~~~~~~~~~~~~~~~~~

1. Copy the existing lables file to same folder with the images. The labels file name must be same with image file name.

2. Click File and choose 'Open Dir' then Open the image folder.

3. Select image in File List, it will appear the bounding box and label for all objects in that image.

(Choose Display Labels mode in View to show/hide lablels)


Hotkeys
~~~~~~~

+--------------------+--------------------------------------------+
| Ctrl + u           | Load all of the images from a directory    |
+--------------------+--------------------------------------------+
| Ctrl + r           | Change the default annotation target dir   |
+--------------------+--------------------------------------------+
| Ctrl + s           | Save                                       |
+--------------------+--------------------------------------------+
| Ctrl + Shift + s   | Save As                                    |
+--------------------+--------------------------------------------+
| Ctrl + Shift + c   | Toggle single class mode                   |
|                    | (changed from Ctrl+Shift+S in this fork)   |
+--------------------+--------------------------------------------+
| Ctrl + d           | Copy the current label and rect box        |
+--------------------+--------------------------------------------+
| Ctrl + Shift + d   | Delete the current image                   |
+--------------------+--------------------------------------------+
| Space              | Toggle verified (both modes)               |
+--------------------+--------------------------------------------+
| w                  | Create a rect box                          |
+--------------------+--------------------------------------------+
| d                  | Next image                                 |
+--------------------+--------------------------------------------+
| a                  | Previous image                             |
+--------------------+--------------------------------------------+
| del                | Delete the selected rect box               |
+--------------------+--------------------------------------------+
| Ctrl++             | Zoom in                                    |
+--------------------+--------------------------------------------+
| Ctrl--             | Zoom out                                   |
+--------------------+--------------------------------------------+
| ↑→↓←               | Keyboard arrows to move selected rect box  |
+--------------------+--------------------------------------------+
| g                  | Move image + label to <folder>_good (fork) |
+--------------------+--------------------------------------------+
| b                  | Move image + label to <folder>_bad (fork)  |
+--------------------+--------------------------------------------+
| Ctrl + z           | Undo the last good/bad classify (fork)     |
+--------------------+--------------------------------------------+
| Ctrl + Shift + e   | Edit default classes in-app (fork)         |
+--------------------+--------------------------------------------+
| Ctrl + I           | Auto-label current image (fork)            |
+--------------------+--------------------------------------------+
| Ctrl + Return      | Accept all AI suggestions (fork)           |
+--------------------+--------------------------------------------+
| Ctrl + Backspace   | Reject all AI suggestions (fork)           |
+--------------------+--------------------------------------------+

``g`` / ``b``는 현재 이미지와 기본 위치의 사이드카를 형제 폴더
``<folder>_good`` / ``<folder>_bad``로 옮긴다. 기본 사이드카가 없고 절대 경로가
일치하는 플랫 VOC가 선택됐다면 그 XML만 함께 옮긴다. 나머지 별도 플랫 파일은
그대로 두고 상태바에 ``label left at <path>``로 경로를 표시한다. COCO 데이터셋
파일과 YOLO의 ``classes.txt``는 기존 위치에 유지된다. ``Ctrl+Z``로 분류 이동을 되돌린다.

Ctrl+I / Ctrl+Return / Ctrl+Backspace are fork-specific AI-assist hotkeys: run
the model on the current image, accept every suggestion it made, or reject
every suggestion it made. There is also a confidence-threshold slider in the
new **AI** menu that re-filters suggestions on screen without re-running the
model.

**Verify Image:**

Press Space in either mode to toggle verified. The canvas background is green while verified.
This is used when creating a dataset automatically, the user can then through all the pictures and flag them instead of annotate them.

**Difficult:**

The difficult field is set to 1 indicates that the object has been annotated as "difficult", for example, an object which is clearly visible but difficult to recognize without substantial use of context.
According to your deep neural network implementation, you can include or exclude difficult objects during training.

How to reset the settings
~~~~~~~~~~~~~~~~~~~~~~~~~

Reset All and deleting `.labelImgSettings.pkl` reset UI settings only. They do not
change the class list. Edit it with File > Edit Default Classes (Ctrl+Shift+E).



How to contribute
~~~~~~~~~~~~~~~~~

Send a pull request

License
~~~~~~~
`Free software: MIT license <https://github.com/tzutalin/labelImg/blob/master/LICENSE>`_

Citation: Tzutalin. LabelImg. Git code (2015). https://github.com/tzutalin/labelImg

Third-party software
~~~~~~~~~~~~~~~~~~~~
The Windows release exe bundles the components listed in
`THIRD_PARTY_NOTICES.md <THIRD_PARTY_NOTICES.md>`__. This notice file is kept in
the repository only. This repository's own source is MIT-licensed.

Related and additional tools
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. `Label Studio <https://github.com/heartexlabs/label-studio>`__ to label images, text, audio, video and time-series data for machine learning and AI
2. `ImageNet Utils <https://github.com/tzutalin/ImageNet_Utils>`__ to
   download image, create a label text for machine learning, etc
3. `Generating the PASCAL VOC TFRecord files <https://github.com/tensorflow/models/blob/4f32535fe7040bb1e429ad0e3c948a492a89482d/research/object_detection/g3doc/preparing_inputs.md#generating-the-pascal-voc-tfrecord-files>`__
4. `App Icon based on Icon by Nick Roach (GPL) <https://www.elegantthemes.com/>`__
5. `Setup python development in vscode <https://tzutalin.blogspot.com/2019/04/set-up-visual-studio-code-for-python-in.html>`__
6. `The link of this project on iHub platform <https://code.ihub.org.cn/projects/260/repository/labelImg>`__
7. `Convert annotation files to CSV format or format for Google Cloud AutoML <https://github.com/tzutalin/labelImg/tree/master/tools>`__



Stargazers over time
~~~~~~~~~~~~~~~~~~~~

.. image:: https://starchart.cc/tzutalin/labelImg.svg

