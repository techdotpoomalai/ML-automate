# ML Automate & Finetune Studio

End-to-end AutoML web application built with **FastAPI + scikit-learn** (`Backend/`) and **React + Bootstrap + MUI X Charts** (`frontend/`).

## Features

1. **Upload (`1. Upload`)**: Drag-and-drop CSV upload (UTF-8 / CP1252 / Latin-1) or one-click sample datasets (`Iris`, `Wine`, `Diabetes`, `my_data.csv`), schema summary, and searchable data preview.
2. **Exploratory Data Analysis (`2. Analysis`)**: Dataset KPIs (rows, columns, missing cells, duplicates, memory), per-column distributions & histograms, summary statistics, and Pearson correlation matrix.
3. **Preprocessing (`3. Preprocess`)**: Reproducible transformation pipeline (`fillna_mean`, `fillna_median`, `fillna_mode`, `dropna`, `drop_duplicates`, `labelencode`, `onehotencode`, `standard_scale`, `minmax_scale`, `to_numeric`, `to_string`, `reduction`) with history tracking, reset support, and training-readiness checks.
4. **Model Training (`4. Train`)**: Regression (`linear`, `polynomial`, `ridge`, `lasso`, `decisiontree`, `randomforest`, `gradientboosting`, `svr`) and Classification (`logistic`, `knn`, `svc`, `decisiontree`, `randomforest`, `gradientboosting`, `naivebayes`) with interactive gauges, confusion matrix, actual-vs-predicted charts, feature importance, and `.pkl` export.
5. **Hyperparameter Tuning (`5. Finetune`)**: Automated `RandomizedSearchCV` and `GridSearchCV` comparison against the baseline model with selectable production variant.
6. **Prediction (`6. Predict`)**: Single-row inference form (auto-generated from raw feature schema with preprocessing pipeline replay and class probabilities) plus batch CSV inference with downloadable `predictions.csv`.

## Running Locally

### Backend

```bash
cd Backend
/usr/local/bin/python3 -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend

```bash
cd frontend
npm start
```

### Running Tests

```bash
# Backend tests
/usr/local/bin/python3 -m unittest discover -s Backend/tests -v

# Frontend tests & production build
cd frontend && CI=true npm test && npm run build
```
