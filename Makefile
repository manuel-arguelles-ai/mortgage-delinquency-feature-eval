PY ?= .venv/bin/python

.PHONY: install test clean
install:
	python3 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt

test:
	$(PY) tests/test_guarda.py
	$(PY) tests/test_corte_t.py
	$(PY) tests/test_corte_t_externas.py
	$(PY) agent/validar_bitacora.py --cobertura
	$(PY) tools/criterios.py estado

clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
