PACKAGE         := iadpython

BLACK_TARGETS   := $(PACKAGE) tests tests_iadc docs .github/scripts
PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py tests_iadc/*.py docs/images/*.py .github/scripts/*.py
# the round-trip tests are slow, so run four at a time.  Only files in tests/data
# are tested here; those in ../iad_rxt have their own target below
RXT_TESTS       := tests/test_rxt2.py
TEST_ARGS       := -n 4 tests --ignore=tests/test_all_notebooks.py --ignore=$(RXT_TESTS)
WHEEL_TEST_DEPS := pytest pytest-xdist
# GitHub skips the slow tests, except when the workflow is started by hand before a release.
# `make test` and `make rcheck` always run them.
ifdef GITHUB_ACTIONS
ifneq ($(GITHUB_EVENT_NAME),workflow_dispatch)
TEST_ARGS       += -m "not slow"
endif
endif
# On Linux and Windows numpy starts a thread on every core, even for tiny matrices.  With
# several tests at once these threads wait for each other, which took 30 times longer.
export OPENBLAS_NUM_THREADS := 1
# these notebooks need the C programs or files that are not in this repository
LITE_SKIP_NOTEBOOKS := $(filter %.ipynb,$(notdir $(shell cat .testignore)))
EXTRA_RCHECKS   := iadplus-check rxt-check
EXTRA_LINTS     := pathlib-check

# the C version, https://github.com/scottprahl/iad
IAD_REPO        ?= ../iad

# the test files for iad and iadpython, a private repository
RXT_REPO        ?= ../iad_rxt

include common.mk

## rxt-test       - Test files in ../iad_rxt that are not shipped (local only)
.PHONY: rxt-test
rxt-test:
	RXT_REPO=$(abspath $(RXT_REPO)) $(RUN) pytest $(PYTEST_OPTS) -n 4 $(RXT_TESTS)

## sync-rxt       - Copy the test files that are shipped from ../iad_rxt
.PHONY: sync-rxt
sync-rxt:
	cp $(RXT_REPO)/[012]_sphere/base/*.rxt tests/data/

## rxt-check      - Check that the shipped test files match ../iad_rxt
.PHONY: rxt-check
rxt-check:
	@if [ ! -f "$(RXT_REPO)/index.csv" ]; then echo "no $(RXT_REPO); skipping"; exit 0; fi; \
	for f in $(RXT_REPO)/[012]_sphere/base/*.rxt; do cmp "$$f" "tests/data/$${f##*/}" || \
	  { echo "❌ Make changes in $(RXT_REPO), then run 'make sync-rxt'"; exit 1; }; done

## iadc-test      - Compare with the C programs in ../iad (local only, about 25 minutes)
.PHONY: iadc-test
iadc-test:
	$(MAKE) -C $(IAD_REPO) iad mc_lost lib
	IAD_REPO=$(abspath $(IAD_REPO)) RXT_REPO=$(abspath $(RXT_REPO)) $(RUN) pytest $(PYTEST_OPTS) -n 8 -m "not slow" tests_iadc

## parity         - Compare iadp and iadc with iad on the same measurements (local only, under 2 minutes)
.PHONY: parity
parity:
	$(MAKE) -C $(IAD_REPO) iad mc_lost
	IAD_REPO=$(abspath $(IAD_REPO)) RXT_REPO=$(abspath $(RXT_REPO)) $(RUN) pytest $(PYTEST_OPTS) -n 7 tests_iadc/parity.py

## note-test-local - Run notebooks that note-test skips, except lost light (local only)
.PHONY: note-test-local
note-test-local:
	$(MAKE) -C $(IAD_REPO) lib
	IAD_REPO=$(abspath $(IAD_REPO)) $(RUN) pytest --verbose -n $(NOTE_JOBS) tests_iadc/local_notebooks.py

# iadplus and iadsum are exact copies of the scripts in the iad repository
IAD_SCRIPTS     := iadplus iadsum

## sync-iadplus   - Copy iadplus and iadsum from ../iad
.PHONY: sync-iadplus
sync-iadplus:
	cp $(addprefix $(IAD_REPO)/,$(IAD_SCRIPTS)) $(PACKAGE)/

# ruff-check skips the notebooks, and these scripts because their names do not end in .py
## pathlib-check  - Check that notebooks, iadplus, and iadsum use pathlib
.PHONY: pathlib-check
pathlib-check:
	$(RUN) ruff check --isolated --select PTH docs $(addprefix $(PACKAGE)/,$(IAD_SCRIPTS))

## iadplus-check  - Check that iadplus and iadsum match ../iad
.PHONY: iadplus-check
iadplus-check:
	@if [ ! -f "$(IAD_REPO)/iadplus" ]; then echo "no $(IAD_REPO); skipping"; exit 0; fi; \
	for f in $(IAD_SCRIPTS); do cmp "$(IAD_REPO)/$$f" "$(PACKAGE)/$$f" || \
	  { echo "❌ Make changes in $(IAD_REPO), then run 'make sync-iadplus'"; exit 1; }; done
