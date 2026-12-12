# Results policy

Only compact, reproducible summary CSV files under `portable_summaries/` belong in Git.
Raw predictions, model checkpoints, Kaggle ZIP/TAR bundles and large generated result trees remain local or in external storage.

`portable_summaries/labram_finetune/` was generated directly from the six complete Kaggle archives with:

```powershell
$files = Get-ChildItem C:\Users\mabe\Downloads -Filter 'labram_finetune_results_seed*_folds-01-50.zip'
ml-service\.venv\Scripts\python.exe ml-service\scripts\aggregate_labram_kaggle_archives.py --archives $files.FullName --output-dir results\portable_summaries\labram_finetune
```
