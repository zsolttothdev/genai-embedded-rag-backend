-include .env
export

.DEFAULT_GOAL := help
.PHONY: help check-env download-embedding clean-embedding seed-documents

help: ## Show this help
	@awk -F':.*## ' '/^[a-zA-Z0-9_-]+:.*## / {printf "  %-22s %s\n", $$1, $$2}' $(firstword $(MAKEFILE_LIST))

check-env:
	@test -n "$(EMBEDDING_REPO)" || { echo "ERROR: EMBEDDING_REPO is empty."; exit 1; }
	@test -n "$(EMBEDDING_LOCAL_PATH)" || { echo "ERROR: EMBEDDING_LOCAL_PATH is empty."; exit 1; }
	@test -n "$(OLLAMA_MODEL)" || { echo "ERROR: OLLAMA_MODEL is empty."; exit 1; }

download-embedding: check-env ## Download the embedding model
	uv run hf download "$(EMBEDDING_REPO)" \
		--local-dir "$(EMBEDDING_LOCAL_PATH)" \
		--exclude "onnx/*" \
		--exclude "openvino/*" \
		--exclude "*.h5" \
		--exclude "*.ot" \
		--exclude "*.msgpack"

clean-embedding: check-env ## Delete the downloaded model
	uv run python -c 'import shutil, sys, pathlib; p = pathlib.Path(sys.argv[1]); p.exists() and shutil.rmtree(p)' "$(EMBEDDING_LOCAL_PATH)"

build-ollama:
	docker compose up -d ollama

download-ollama-model:
	docker compose exec -T ollama ollama pull $(OLLAMA_MODEL) </dev/null


build: download-embedding
	$(MAKE) build-ollama
	$(MAKE) download-ollama-model
	docker compose up -d --build backend
	$(MAKE) seed-documents

seed-documents: ## Index sample documents into the vector store
	docker compose exec backend uv run python -m app.seed_documents

run:
	docker compose up -d

start:
	docker compose start

stop:
	docker compose stop

destroy: check-env
	docker compose down -v --remove-orphans
	clean-embedding

integration-tests:
	docker compose exec backend uv run pytest tests/integration

unit-tests:
	docker compose exec backend uv run pytest tests/unit

tests:
	docker compose exec backend uv run pytest tests