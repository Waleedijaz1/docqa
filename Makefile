.PHONY: install corpus index api web ui test eval-retrieval eval-e2e eval

install:
	pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements.txt

corpus:
	python scripts/build_corpus.py

index:
	python -m docqa.ingest --strategy all

api:
	uvicorn api.main:app --reload --port 8000

web:
	uvicorn api.main:app --port 8000   # web UI at http://localhost:8000

ui:
	streamlit run ui/streamlit_app.py

test:
	pytest -q

eval-retrieval:
	python -m eval.retrieval_eval

eval-e2e:
	python -m eval.e2e_eval

eval: eval-retrieval eval-e2e
