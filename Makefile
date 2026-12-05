PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: run test bench stress dashboard local

run:
	@mkdir -p outputs
	@if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then \
		docker build -t yubi-pms . && \
		docker run --rm -v "$(CURDIR)/outputs:/app/outputs" yubi-pms; \
	else \
		echo "Docker not available; running local pipeline via $(PYTHON)..."; \
		$(MAKE) local; \
	fi

local:
	@mkdir -p outputs
	$(PYTHON) -m src.main

test:
	$(PYTHON) -m pytest -v

bench:
	@mkdir -p outputs
	$(PYTHON) -m src.main --bench

stress:
	@mkdir -p outputs
	$(PYTHON) -m src.main --stress

dashboard:
	$(PYTHON) -m src.main --dashboard-only
