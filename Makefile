# All logic lives in tools/tasks.py; without `make`, run: python tools/tasks.py <target> KEY=VALUE
PY ?= python
T = $(PY) tools/tasks.py

.PHONY: setup check smoke notebook kaggle-run kaggle-status kaggle-pull quota reproduce tables bench

setup:          ; $(T) setup                    # virtual environment and dependencies
check:          ; $(T) check                    # lint and tests, including the split-leakage test
smoke:          ; $(T) smoke                    # the whole pipeline on synthetic data, on the CPU
notebook:       ; $(T) notebook ACC=$(ACC) MODE=$(MODE) BUDGET=$(BUDGET) SOURCES=$(SOURCES)
kaggle-run:     ; $(T) kaggle-run HOURS=$(HOURS) ACC=$(ACC)
kaggle-status:  ; $(T) kaggle-status RUN=$(RUN)
kaggle-pull:    ; $(T) kaggle-pull RUN=$(RUN)   # download one kernel's output into results/kaggle/
quota:          ; $(T) quota
reproduce:      ; $(T) reproduce                # every analysis, table and figure from the pulled outputs
tables:         ; $(T) tables                   # tables and figures only
bench:          ; $(T) bench DEVICE=$(DEVICE) SERIAL=$(SERIAL) STEP=$(STEP) RUNS=$(RUNS) THREADS=$(THREADS)   # phone, over adb
