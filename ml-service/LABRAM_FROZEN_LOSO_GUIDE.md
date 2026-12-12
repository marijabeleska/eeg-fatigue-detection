# LaBraM frozen LOSO benchmark

Овој workflow го споредува frozen pretrained LaBraM-base со истиот
subject-independent LOSO принцип што се користи за другите модели.

## Што извршува

- LaBraM embeddings за `O1`, `O1/O2` и `C3/C4/O1/O2`;
- 30-fold LOSO со посебен validation subject во секој fold;
- threshold избран само врз validation data;
- training-majority baseline;
- резултати по fold и предвидувања по EEG-прозорец;
- subject-bootstrap 95% confidence intervals;
- paired Wilcoxon тестови со Holm correction;
- целосно повторување со subject 08 отстранет од сите поделби.

Frozen encoder-от и Logistic Regression probe-от се детерминистички, па за
овој benchmark не се потребни три seeds. Три seeds ќе се користат за EEGNet и
за идниот LaBraM fine-tuning benchmark.

## 1. Подготви ја Colab архивата

Од коренот на проектот:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\build_labram_loso_bundle.py
```

Се создава:

```text
artifacts/colab_upload/labram_frozen_loso_bundle.tar
```

Архивата ги содржи 30-те претпроцесирани LaBraM datasets и потребните
benchmark-скрипти. NPZ датотеките се веќе компресирани, па TAR намерно не се
компресира повторно.

## 2. Прикачи на Google Drive

Прикачи ја архивата во:

```text
MyDrive/eeg-fatigue-labram/labram_frozen_loso_bundle.tar
```

Потоа отвори:

```text
ml-service/notebooks/LaBraM_Frozen_LOSO_Colab.ipynb
```

Избери GPU runtime и извршувај ги ќелиите по ред. Embeddings и резултатите се
зачувуваат директно на Drive. Ако runtime-от се прекине, повторното извршување
ги прескокнува валидните embeddings и завршените fold-ови.

## Главни резултати

```text
MyDrive/eeg-fatigue-labram/results/labram_frozen_loso/
  all_30_subjects/
    loso_splits.csv
    loso_summary_all_configurations.csv
    paired_wilcoxon.csv
    O1/
      loso_fold_metrics.csv
      loso_summary_ci.csv
      predictions/test_subject_01.csv ...
    O1-O2/
    C3-C4-O1-O2/
    majority_class_baseline/
  without_subject_08/
    ...
```

`balanced_accuracy_n_valid` и `roc_auc_n_valid` ќе бидат помали од бројот на
fold-ови кога test subject има само една класа. Ова е очекувано за subject 22
и се прикажува експлицитно наместо `NaN` вредностите тивко да се сокријат.

