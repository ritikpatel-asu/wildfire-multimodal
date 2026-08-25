.PHONY: setup data train evaluate api frontend demo test lint docker-up docker-down

PY := .venv/Scripts/python.exe

setup:
	uv venv .venv --python 3.12
	uv pip install -p .venv -e ".[vision,nlp,dev]"
	uv pip install -p .venv torch torchvision --index-url https://download.pytorch.org/whl/cu121
	$(PY) -m spacy download en_core_web_sm

data:
	$(PY) -m kaggle datasets download -d abdelghaniaaba/wildfire-prediction-dataset -p data/raw/vision --unzip
	$(PY) src/etl/build_vision_splits.py
	$(PY) scripts/run_vision_data_quality.py
	$(PY) src/etl/build_text_datasets.py
	$(PY) src/etl/prepare_crisislex.py
	$(PY) src/etl/fetch_firms.py
	$(PY) src/etl/build_events.py
	$(PY) src/etl/geocode_places.py
	$(PY) src/etl/build_demo_events.py

train:
	$(PY) -m src.vision.train --architecture resnet18
	$(PY) -m src.vision.train --architecture resnet50
	$(PY) -m src.nlp.train
	$(PY) -m src.fusion.features
	$(PY) -m src.fusion.attach_vision_evidence
	$(PY) -m src.fusion.train

evaluate:
	$(PY) scripts/check_vision_leakage.py
	$(PY) -m pytest tests/ -m "not integration" -v

api:
	$(PY) -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

frontend:
	cd frontend && npm install && npm run dev

demo:
	@echo "Start the API (make api) and frontend (make frontend) in separate terminals, then open http://localhost:5173"

test:
	$(PY) -m pytest tests/ -m "not integration" -v
	$(PY) -m pytest tests/ -m "integration" -v

lint:
	$(PY) -m ruff check src api tests scripts

docker-up:
	docker compose up --build

docker-down:
	docker compose down
