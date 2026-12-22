============
Contributing
============

Original Credits
----------------

- TzuTa Lin
- `LabelMe <http://labelme2.csail.mit.edu/Release3.0/index.php>`_
- Ryan Flynn

Fork Context
------------

This repository (``youngunghan/labelImg``) is an independently maintained fork
of the archived ``HumanSignal/labelImg`` project. All pull requests should
target ``master`` on this fork.

Development Setup
-----------------

1. Create and activate a virtual environment with Python 3.8 or later (CI
   tests 3.8, 3.9, 3.12, and 3.13):

   .. code:: shell

       python -m venv .venv
       # POSIX:
       source .venv/bin/activate
       # Windows PowerShell:
       # .\.venv\Scripts\Activate.ps1
       python -m pip install -e ".[ai]"
       python -m pip install pytest ruff==0.12.0 docutils pygments

2. Compile Qt resources (SHA-256 content-stamped):

   .. code:: shell

       python -m libs.build_resources

Verification Commands
---------------------

Run these checks before opening a pull request:

.. code:: shell

    python -m libs.build_resources --check
    QT_QPA_PLATFORM=offscreen python -m pytest tests -q
    ruff check .
    python -c "import io, sys; from pathlib import Path; from docutils.core import publish_parts; errs = []; [errs.append((p, s.getvalue())) for p in ('README.rst', 'CONTRIBUTING.rst') for s in (io.StringIO(),) if (publish_parts(Path(p).read_text(encoding='utf-8'), writer_name='html', settings_overrides={'report_level': 2, 'halt_level': 5, 'warning_stream': s}) or True) and s.getvalue().strip()]; sys.exit(1 if errs else 0)"

Pull Request & Compliance Expectations
--------------------------------------

- Keep changes narrowly scoped and include regression tests for bug fixes.
- Update ``file:line`` documentation citations and run
  ``python tests/test_doc_citations.py --fix`` when cited lines move; verify
  every anchor change before running ``--record``.
- Do not bundle model weights with restrictive licenses (e.g., AGPL-3.0) or
  unattributed third-party assets.
- Do not commit generated ``libs/resources.py`` or personal settings files.

Pre-Tag Release Verification Gate
---------------------------------

Before pushing any ``v*`` tag (which publishes artifacts from
``.github/workflows/release.yml``):

1. Confirm ``.github/workflows/ci.yml`` passes on the exact candidate commit
   (including isolated PEP 517 sdist-to-wheel build, test matrix, ``ruff``,
   and ``docutils`` RST validation).
2. Maintainer ``@youngunghan`` triggers a non-publishing ``workflow_dispatch``
   run of ``.github/workflows/release.yml`` on that exact candidate commit and
   confirms the ``build`` job passes (pinned Python 3.12.10 venv, unit tests,
   PyInstaller exe, frozen ``LABELIMG_SELF_TEST_REQUIRE_AI=1`` smoke test,
   licence completeness gate, dual SHA-256 verification, and 4 uploaded
   artifacts).
3. Only after CI and the non-publishing ``workflow_dispatch`` run both pass on
   the identical commit SHA may ``master`` be fast-forwarded and tagged.

Conduct & Security
------------------

- Please follow `CODE_OF_CONDUCT.md <CODE_OF_CONDUCT.md>`_.
- Report security issues privately via `SECURITY.md <SECURITY.md>`_.
