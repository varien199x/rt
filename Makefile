# Minimal reproducible build, test, package, and benchmark targets for `rt`
SHELL := /bin/sh
CARGO_TARGET_DIR ?= target

.PHONY: build test dist-lite dist-standalone dist-both clean-dist doctor

build:
	cargo build --release -p qwen4-cli --bin rt-bin --features cuda

test:
	cargo test --workspace --features cuda

dist-lite:
	python3 scripts/package_dist.py --profile lite

dist-standalone:
	python3 scripts/package_dist.py --profile standalone

dist-both:
	python3 scripts/package_dist.py --profile both

doctor:
	./dist-lite/rt doctor

clean-dist:
	rm -rf dist dist-lite dist-standalone
