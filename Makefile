# Top-level build: native components + quality gates + tests.  `make check` is what CI runs.
PY ?= python

native:
	$(MAKE) -C flight/c all
	$(MAKE) -C cpp all
	$(MAKE) -C java all
	cd rust && cargo build --release

proto:
	python -m grpc_tools.protoc -I proto --python_out=comms --grpc_python_out=comms proto/opc.proto
	sed -i 's/^import opc_pb2 as opc__pb2/from . import opc_pb2 as opc__pb2/' comms/opc_pb2_grpc.py

deploy:
	python -m deploy.generate --planes 3 --per-plane 4 --gateways 2 --out deploy/generated

local-demo:
	python -m deploy.local_demo --sats 8 --seconds 30 --fail-at 12

docker:
	docker build -f docker/Dockerfile -t orbital-prime:0.3.0 .

quality: native
	$(MAKE) -C flight/c test sanitize cppcheck
	$(MAKE) -C cpp test sanitize cppcheck
	cd rust && cargo test --release

trace:
	$(PY) tools/traceability.py

test: native
	$(PY) -m pytest -q

check: quality trace test

bench: native
	$(PY) -m benchmarks.run_all

demo:
	$(PY) -m demo.integrated_sat

clean:
	$(MAKE) -C flight/c clean
	$(MAKE) -C cpp clean
	$(MAKE) -C java clean
	cd rust && cargo clean

.PHONY: native proto deploy local-demo docker quality trace test check bench demo clean
