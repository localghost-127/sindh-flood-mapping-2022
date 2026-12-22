.PHONY: install test numbers figures paper reproduce

install:            ## editable install with test and figure extras
	pip install -e ".[dev]"

test:               ## unit tests + checks that every quoted number matches data/
	pytest

numbers:            ## recompute every headline number derivable from data/ and compare with the README
	python -m floodmap.results

figures:            ## rebuild the figures that only need files in data/
	cd docs/scripts && python make_exposure_figure.py && python make_stage2b_figure.py && python make_stage3_figure.py && python make_stage2d_figure.py

paper:              ## build paper/build/main.pdf (needs Tectonic, see paper/build.py)
	python paper/build.py

reproduce: test numbers figures   ## everything that runs without a GPU or Earth Engine
	@echo "Done. Training (notebooks/) and Earth Engine steps (gee/) are listed in README > Reproduce."
