# ex: set ts=8 noet:

PYTHON ?= python3

all: qt6 test

test: testpy3

testpy3:
	$(PYTHON) -m pytest tests

qt6: qt6py3

qt6py3:
	$(PYTHON) -m libs.build_resources

clean:
	rm -rf build dist labelImg.egg-info libs/resources.py __pycache__ .pytest_cache .ruff_cache

.PHONY: all test testpy3 qt6 qt6py3 clean
