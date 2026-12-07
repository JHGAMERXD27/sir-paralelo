PYTHON ?= python3

.PHONY: all datos tests scaling curvas animacion informe limpiar

all:
	PYTHON=$(PYTHON) bash run_all.sh

datos:
	$(PYTHON) data/generar_poblacion.py --tamanos 20 50 500 1000

tests: datos
	$(PYTHON) -m pytest -v tests

scaling: datos
	PYTHON=$(PYTHON) bash experimentos/run_scaling.sh

curvas:
	$(PYTHON) experimentos/curvas.py

animacion: datos
	$(PYTHON) visualizacion/animar.py --rehacer

informe:
	$(PYTHON) informe/generar_informe.py

limpiar:
	rm -rf resultados experimentos/tiempos.csv visualizacion/*.mp4 visualizacion/*.gif informe/informe.pdf
