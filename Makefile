UV ?= uv
RUN = $(UV) run
MODELS ?= all
LIVE_OUT ?= runs/live-$(shell date +%Y%m%d)

.PHONY: setup lint format test demo results data-verify data-synth data-fetch live ci clean

setup:
	$(UV) sync --all-extras

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

test:
	$(RUN) pytest -q

demo:
	rm -rf runs/demo
	$(RUN) plbench data verify
	$(RUN) plbench run --offline --out runs/demo
	$(RUN) plbench report runs/demo --out runs/demo
	@cat runs/demo/leaderboard.md

results:
	rm -rf runs/results
	$(RUN) plbench run --offline --out runs/results
	$(RUN) plbench report runs/results --out results --readme README.md

data-verify:
	$(RUN) plbench data verify

data-synth:
	$(RUN) plbench data synth --check

data-fetch:
	$(RUN) plbench data fetch --check

live:
	$(RUN) plbench run --models $(MODELS) --out $(LIVE_OUT)
	$(RUN) plbench report $(LIVE_OUT) --out $(LIVE_OUT)

ci: lint test demo

clean:
	rm -rf runs .pytest_cache .ruff_cache
