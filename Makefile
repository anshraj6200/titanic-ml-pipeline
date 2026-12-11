PY ?= python

install:
	$(PY) -m pip install -r requirements-dev.txt

train:
	$(PY) -m titanic.train

eda:
	$(PY) -m titanic.eda

test:
	$(PY) -m pytest -q

api:
	uvicorn api.main:app --reload

site:
	$(PY) -m http.server 8080 --directory web

all: train eda test
