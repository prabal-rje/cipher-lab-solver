# Paper tasks. REPRODUCE.md explains each level. Targets that spend money on Modal stop
# unless APPROVE=1 is given.
#
#   make setup         install the locked environment with uv
#   make check         lint, format check, strict types and the test suite ($0)
#   make smoke-local   offline synthetic run: plan, CPU fits, grade, tables, checks ($0)
#   make plan          price the paper run and write RUN_DIR/plan.json ($0)
#   make smoke-modal   the Modal smoke run (paid; APPROVE=1)
#   make paper         the full paper run on Modal (paid; APPROVE=1)
#   make artifacts     grade RUN_DIR, then build the tables, figures and checks ($0)
#   make anon-export   write the anonymous artifact to dist/anon.tar.gz ($0)
#
# Data: set CIPHERLAB_DATA, or pass DATA_ROOT=... (and CYPHERSOLVER=..., TRANSCRIPTIONS=...).

VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
CLI ?= $(VENV)/bin/cipher-lab-paper
MODE ?= full-b2w
INVENTORY ?= 150-150-150
MAX_USD ?= 475
RUN_DIR ?= runs/paper
SMOKE_USD ?= 15
# The smoke run shares the folder of the full run, so the full run skips the shared jobs.
SMOKE_DIR ?= $(RUN_DIR)
DATA_ARGS = $(if $(DATA_ROOT),--data-root $(DATA_ROOT)) \
	$(if $(CYPHERSOLVER),--cyphersolver-repo $(CYPHERSOLVER)) \
	$(if $(TRANSCRIPTIONS),--transcriptions-repo $(TRANSCRIPTIONS))
LINT = benchmarks/paper_suite replication/grading replication/diagnostics \
	replication/grade.py replication/stats.py replication/tables.py replication/figures.py \
	replication/style.py replication/checks.py replication/build_paper_artifacts.py \
	scripts tests/conventions tests/unit tests/differential tests/sim tests/smoke
TESTS = tests/conventions tests/unit tests/differential tests/sim tests/smoke $(wildcard tests/local)

.PHONY: setup check smoke-local plan smoke-modal paper artifacts anon-export approved

setup:
	UV_LINK_MODE=clone uv sync --frozen --all-extras

check:
	$(VENV)/bin/ruff check $(LINT)
	$(VENV)/bin/ruff format --check $(LINT)
	$(VENV)/bin/pyright $(LINT)
	$(VENV)/bin/pytest $(TESTS)

smoke-local:
	$(VENV)/bin/pytest tests/smoke

plan:
	$(CLI) plan --mode $(MODE) --inventory $(INVENTORY) --max-usd $(MAX_USD) --run-dir $(RUN_DIR)
	$(CLI) run --run-dir $(RUN_DIR) --dry-run

approved:
	@test "$(APPROVE)" = "1" || { echo "This target spends money on Modal. Add APPROVE=1." >&2; exit 2; }

smoke-modal: approved
	$(CLI) plan --mode smoke --inventory $(INVENTORY) --max-usd $(SMOKE_USD) --run-dir $(SMOKE_DIR)
	$(CLI) prepare --run-dir $(SMOKE_DIR) --stage 2 $(DATA_ARGS)
	$(PYTHON) -m replication.diagnostics.true_key --run-dir $(SMOKE_DIR) $(DATA_ARGS)
	$(CLI) run --run-dir $(SMOKE_DIR) --stage 2 --execute
	$(MAKE) artifacts RUN_DIR=$(SMOKE_DIR)

paper: approved
	$(CLI) plan --mode $(MODE) --inventory $(INVENTORY) --max-usd $(MAX_USD) --run-dir $(RUN_DIR)
	$(CLI) prepare --run-dir $(RUN_DIR) $(DATA_ARGS)
	$(PYTHON) -m replication.diagnostics.true_key --run-dir $(RUN_DIR) $(DATA_ARGS)
	$(CLI) run --run-dir $(RUN_DIR) --stage 1 --execute
	$(PYTHON) -m replication.grade --run-dir $(RUN_DIR) $(DATA_ARGS)
	$(CLI) prepare --run-dir $(RUN_DIR) --stage 2 --winners $(RUN_DIR)/graded/winners.json $(DATA_ARGS)
	$(CLI) run --run-dir $(RUN_DIR) --stage 2 --winners $(RUN_DIR)/graded/winners.json --execute
	$(MAKE) artifacts RUN_DIR=$(RUN_DIR)

artifacts:
	$(PYTHON) -m replication.grade --run-dir $(RUN_DIR) $(DATA_ARGS)
	$(PYTHON) -m replication.build_paper_artifacts --run-dir $(RUN_DIR) $(DATA_ARGS)

anon-export:
	$(PYTHON) scripts/export_anonymous_artifact.py --out dist/anon.tar.gz
