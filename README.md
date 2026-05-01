# DateRangeResolve

Baseline evaluation project for extracting `start_date` and `end_date` from Spanish rental leads using NuExtract.

## Dataset

- `data/dataset_fechas_ranges_only.csv`

Columns:

- `message`
- `start_date`
- `end_date`
- `temporal_text`
- `parse_type`
- `confidence`
- `count`

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
# completar HF_TOKEN en .env
.\run_eval.ps1 --limit 10
```

If you want the full run:

```powershell
.\run_eval.ps1
```

Results are written to `results/`.
