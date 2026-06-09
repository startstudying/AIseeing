PYTHON ?= python

.PHONY: test api validate-data demo-mock demo-timeline

test:
	$(PYTHON) -m pytest tests/ -q

api:
	$(PYTHON) -m uvicorn api.app:app --reload

validate-data:
	$(PYTHON) tools/validate_datasets.py --dataset all

demo-mock:
	$(PYTHON) pipeline/image_to_report.py mock \
		--actions-json examples/mock_actions.json \
		--output output/report.json

demo-timeline:
	$(PYTHON) pipeline/image_to_report.py timeline \
		--actions-json examples/timeline_actions.json \
		--window-seconds 20 \
		--output output/timeline_report.json
