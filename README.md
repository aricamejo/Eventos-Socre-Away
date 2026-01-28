# eventing2csv (StatsPerform / Scoresway)

Convierte el JSON/JSONP de `matchevents` (descargado manualmente desde DevTools en Scoresway) a un CSV compatible tipo eventing2csv.

## Requisitos
- Python 3.10+
- pandas

## Instalación
```bash
pip install -r requirements.txt
## Uso rápido

1) Instalá dependencias:
```bash
pip install -r requirements.txt
python run_eventing_pipeline.py --json partido.json --model "eventing-marsevsbrest.json-2025-11-12.csv"
