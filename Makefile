PYTHON ?= $(or $(wildcard .venv/bin/python .venv/Scripts/python.exe),python)
.PHONY: setup preflight test check smoke all submit-check clean
setup preflight test smoke all submit-check clean:
	$(PYTHON) run.py $@
check:
	$(PYTHON) run.py check CP$(CP)
