PACKAGE         := iadpython

BLACK_TARGETS   := $(PACKAGE) tests tests_iadc docs .github/scripts
# iadc.py needs the C library and still has to be sorted out
PYLINT_TARGETS  := $(filter-out %/iadc.py,$(wildcard $(PACKAGE)/*.py)) tests/*.py tests_iadc/*.py docs/images/*.py .github/scripts/*.py
# the round-trip tests are slow, so run four at a time
TEST_ARGS       := -n 4 tests --ignore=tests/test_all_notebooks.py
WHEEL_TEST_DEPS := pytest pytest-xdist
# these notebooks need the C programs
LITE_SKIP_NOTEBOOKS := $(filter %.ipynb,$(notdir $(shell cat .testignore)))

include common.mk

## iadc-test      - Compare with the C programs in iad/ (local only, about 10 minutes)
.PHONY: iadc-test
iadc-test:
	$(RUN) pytest $(PYTEST_OPTS) -n 8 -m "not slow" tests_iadc
