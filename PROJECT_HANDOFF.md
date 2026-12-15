# EEG fatigue detection — complete project handoff

Последно ажурирање: 14 декември 2026.

## 1. Цел и приказна на трудот

Проектот истражува subject-independent детекција на возачки/когнитивен замор од EEG. Главната научна идеја е:

1. фер споредба на Logistic Regression, Random Forest, EEGNet и pretrained LaBraM под ист protocol;
2. споредба со 1, 2 и 4 заеднички EEG канали;
3. проверка дали pretrained transformer generalizes подобро од мал CNN и класични модели;
4. повторување на benchmark-от на независен driving dataset;
5. zero-shot cross-dataset transfer во двете насоки, што е најважниот тест на generalization;
6. анализа на грешките според fatigue severity.

## 2. Барања од менторот

- LaBraM мора да се тестира со истиот protocol како EEGNet/LR/RF; стар LaBraM split со 3 test subjects не е директно споредлив.
- LOSO на сите испитаници, per-fold резултати, 3 seeds за deep models.
- 2 и 4 канали, а и 1 канал за иста споредба со EEGNet; full-channel може да биде upper bound подоцна.
- Threshold се избира само од validation data, не фиксно 0.5.
- Mean и 95% CI, paired Wilcoxon и majority-class baseline.
- Sensitivity analysis без subject 08, кој има само 4 fatigue windows.
- Втор dataset: прво ист benchmark, потоа transfer MPD-DF → second dataset и обратно.
- Error analysis по severity нивоа 1–4.
- За Figshare, Alert RT се пресметува одделно за секоја recording session;
  transition trials се исклучуваат.
- BA, AUC, F1, sensitivity и specificity се известуваат по fold само врз
  идентичниот фиксиран подсклоп test subjects што ги имаат двете класи.

## 3. MPD-DF dataset и preprocessing

- 50 испитаници; 72,524 EEG windows.
- Сите 50 EDF фајлови имаат идентичен распоред од 32 EEG канали на 500 Hz.
  Главниот завршен benchmark досега користи `C3`, `C4`, `O1`, `O2`.
- Предефинираната expanded конфигурација `MPD-16CH` е:
  `Fp1,Fp2,F7,F3,Fz,F4,F8,T7,C3,C4,T8,P3,Pz,P4,O1,O2`.
  Таа е дополнителен computational upper bound, не full-32 result.
- Binary target: `0=alert`, `1=fatigue`; `raw_labels` ги чува оригиналните 0–4 severity нивоа.
- EEGNet input: `eeg_windows_4ch_5s.npz`, 5 s, 128 Hz, volts, 0.5–40 Hz.
- LaBraM input: `eeg_windows_4ch_5s_200hz_uv.npz`, 5 s, 200 Hz, microvolts, 0.1–75 Hz и 50 Hz notch; 1000 samples/window.
- Subject 08 има само 4 fatigue windows. Не се брише од главниот benchmark; дополнително се известува резултат без него.

## 4. Финален фер protocol

Protocol ID: `mpd-df-loso-5validation-threshold-v2`.

Секој од 50 LOSO folds користи:

- 1 unseen test subject;
- 5 цели validation subjects;
- 44 training subjects.

Истиот детерминистички split manifest мора да се користи за секој модел, channel configuration и seed. Validation служи за early stopping и threshold selection. Test subject не смее да влијае врз normalization, model/epoch selection или threshold.

Deep-model seeds: `42`, `123`, `2026`.

Channel configurations:

- `O1` — 1 канал;
- `O1-O2` — 2 канали;
- `C3-C4-O1-O2` — 4 канали.
- `MPD-16CH` — дополнителна MPD-DF-only анализа; исти labels, windows и splits.

Статистичка единица е subject, не window. За 3-seed резултат прво се просечува метриката на трите seeds за истиот test subject, па врз 50 subject вредности се пресметуваат mean и bootstrap 95% CI. Paired Wilcoxon исто се прави врз matched subject резултати.

Majority-class predictor има balanced accuracy 0.5, fatigue F1 0 и ROC AUC 0.5 кога секогаш предвидува alert.

## 5. Завршени EEGNet експерименти

Завршени се 50 folds × 3 seeds × сите три конфигурации. EEGNet defaults: максимум 20 epochs, patience 4, batch 64, learning rate 1e-3.

Комбинираните резултати, правилно агрегирани по subject:

| Configuration | Balanced accuracy (95% CI) | F1 (95% CI) | ROC AUC (95% CI) |
|---|---|---|---|
| O1 | 0.6642 (0.6356–0.6950) | 0.3912 (0.3271–0.4562) | 0.7550 (0.7207–0.7899) |
| O1-O2 | 0.6522 (0.6225–0.6836) | 0.3747 (0.3093–0.4409) | 0.7417 (0.7042–0.7800) |
| C3-C4-O1-O2 | 0.6538 (0.6260–0.6823) | 0.3766 (0.3133–0.4422) | 0.7559 (0.7189–0.7927) |

Клучни фајлови:

- `results/eegnet_fair_loso_5val_50subjects/combined_3seeds/loso_summary_ci_3seeds.csv`
- `results/eegnet_fair_loso_5val_50subjects/combined_3seeds/paired_wilcoxon_3seeds.csv`

## 6. Завршени LaBraM fine-tuning експерименти

Завршени се 50 folds × 3 seeds за `O1-O2` и `C3-C4-O1-O2`. `O1` е следна задача; постојниот runner треба прво да се прошири да прифаќа една channel конфигурација.

LaBraM defaults: максимум 15 epochs, patience 3, batch 32, gradient accumulation 2, encoder LR 1e-5, head LR 1e-4, weight decay 0.05.

Official LaBraM commit: `c431221e6cfd23dbfa9950e0180682fb322b0548`; pretrained checkpoint: `labram-base.pth`.

Per-seed проверени резултати:

| Configuration | Seed | Balanced accuracy (95% CI) | F1 (95% CI) | ROC AUC (95% CI) |
|---|---:|---|---|---|
| O1-O2 | 42 | 0.6692 (0.6346–0.7038) | 0.3932 (0.3245–0.4636) | 0.7397 (0.7025–0.7779) |
| O1-O2 | 123 | 0.6728 (0.6404–0.7065) | 0.3944 (0.3285–0.4625) | 0.7493 (0.7118–0.7864) |
| O1-O2 | 2026 | 0.6738 (0.6422–0.7073) | 0.3981 (0.3337–0.4612) | 0.7422 (0.7018–0.7813) |
| C3-C4-O1-O2 | 42 | 0.6714 (0.6427–0.7004) | 0.4001 (0.3356–0.4673) | 0.7602 (0.7269–0.7947) |
| C3-C4-O1-O2 | 123 | 0.6789 (0.6492–0.7099) | 0.4079 (0.3444–0.4720) | 0.7606 (0.7258–0.7958) |
| C3-C4-O1-O2 | 2026 | 0.6700 (0.6421–0.6986) | 0.3949 (0.3305–0.4605) | 0.7685 (0.7368–0.8000) |

Комбинирани 3-seed резултати, добиени со просек на seeds во рамките на subject:

| Configuration | Balanced accuracy (95% CI) | F1 (95% CI) | ROC AUC (95% CI) |
|---|---|---|---|
| O1-O2 | 0.6719 (0.6392–0.7063) | 0.3952 (0.3301–0.4601) | 0.7437 (0.7048–0.7811) |
| C3-C4-O1-O2 | 0.6735 (0.6447–0.7027) | 0.4010 (0.3368–0.4652) | 0.7631 (0.7301–0.7963) |

Subjects 22, 42 и 49 имаат single-class test labels, па balanced accuracy и ROC AUC се undefined; затоа тие две метрики имаат `n=47`, додека F1 и accuracy имаат `n=50`. Скриптата го запишува точниот `n_subjects` за секоја метрика.

Шесте ZIP архиви се во `C:\Users\mabe\Downloads`, секоја околу 1 GB. Секоја содржи 50 fold metrics, predictions, histories и checkpoints. Не треба да се распакуваат за статистика: `ml-service/scripts/aggregate_labram_kaggle_archives.py` директно ги чита `test_subject_metrics_all_folds.csv` фајловите од ZIP и создава мали reproducible CSV summaries.

Важно: `benchmark_labram_finetune_loso.py` е LOSO entry point, но користи shared training engine од `benchmark_labram_finetune_grouped_cv.py`. Финалните експерименти се LOSO, не grouped CV.

Kaggle bundle: `artifacts/kaggle/labram_finetune_loso_kaggle_bundle.tar`; приближно 1.073 GB; SHA-256 `ADF5632965EDC6E4A25C80195AEF439A0DAF3847189EA9B35192750E8CC49E3E`. Истиот bundle ги поддржува 2/4-channel jobs; O1 бара мала code промена. Kaggle notebook бара GPU и Internet On за official LaBraM code/checkpoint.

## 7. Classical models — важна неусогласеност

Постојните 50-subject LR/RF резултати во `results/classical_loso_50subjects` се од постар protocol `mpd-df-loso-validation-threshold-v1`: 48 train + 1 validation + 1 test. Затоа не смеат да се претстават како конечна фер споредба со EEGNet/LaBraM v2. Треба повторно да се пуштат со истиот 44/5/1 manifest.

Постојните, само ориентирни balanced accuracy резултати се:

| Configuration | Logistic Regression | Random Forest |
|---|---:|---:|
| O1 | 0.6386 | 0.6423 |
| O1-O2 | 0.6444 | 0.6412 |
| C3-C4-O1-O2 | 0.6531 | 0.6452 |

## 8. Втор dataset, SEED-VIG и cross-dataset transfer

Dataset од `https://doi.org/10.6084/m9.figshare.6427334.v5` не е SEED-VIG. Тој е multi-channel sustained-attention driving EEG dataset: 27 subjects, 62 sessions, околу 82 часа, 32 EEG канали, 500 Hz, EEGLAB `.set/.fdt`, околу 19.4 GB compressed / 36.4 GB unpacked. Има заеднички канали `C3/C4/O1/O2`.

Финалното label правило е session-relative: за секоја сесија `ART` е 5-тиот
перцентил на valid local RT; alert бара local и 90-second global RT да се под
`1.5×ART`, fatigue бара двата да се над `2.5×ART`, а transition случаите се
исклучуваат. Primary Figshare metrics се пресметуваат на истите 19/27 subjects
со двете класи. За MPD-DF истиот both-class reporting rule дава 47/50 subjects.

Кога download-от ќе заврши:

1. Провери archive integrity, 62 sessions, `.set/.fdt` парови, channel names, events, subject/session IDs.
2. Дефинирај fatigue labels од reaction-time event markers и документирај ја нивната хармонизација со MPD-DF.
3. Направи subject-grouped preprocessing; sessions од ист subject никогаш да не се делат меѓу train/test.
4. Повтори within-dataset LR/RF, EEGNet и LaBraM benchmark.
5. Zero-shot MPD-DF → Figshare и Figshare → MPD-DF со заеднички channels/preprocessing/label mapping.
6. Дури потоа optional target fine-tuning.

SEED-VIG е посебен restricted dataset (23 subjects, 17 channels; често 21 usable subjects во литература). Потребна е лиценца/апликација до dataset сопствениците; не треба да се меша со Figshare dataset-от.

Основната severity error analysis на MPD-DF не бара retraining: зачуваните per-window predictions се спојуваат со `raw_labels` 0–4, па false negatives/recall/calibration се анализираат по ниво. Retraining е потребен само ако задачата се смени од binary во ordinal/multiclass.

## 9. Следни задачи по приоритет

1. Додај O1 support и пушти LaBraM O1 за seeds 42, 123, 2026.
2. Повтори LR/RF со v2 44/5/1 manifest.
3. Направи paired Wilcoxon и анализа со/без subject 08.
4. Заврши download и preprocessing inspection за вториот Figshare dataset.
5. Within-dataset benchmark, па bidirectional zero-shot transfer.
6. Поднеси посебна SEED-VIG application.

## 10. GitHub и друг лаптоп

Не commit-ирај raw datasets, `artifacts/`, Kaggle bundles, `.zip`, `.tar`, `.pt`, checkpoints или огромни prediction trees. На GitHub треба да одат кодот, notebooks, split manifest, документацијата и малите CSV summaries.

На другиот лаптоп:

```powershell
git clone https://github.com/marijabeleska/eeg-fatigue-detection.git
cd eeg-fatigue-detection
py -m venv ml-service\.venv
ml-service\.venv\Scripts\python.exe -m pip install -r ml-service\requirements.txt
```

За GPU инсталирај PyTorch CUDA build што одговара на GPU driver/CUDA околината; CPU wheel не дава GPU support.

Во новиот Codex напиши: „Прочитај ги `AGENTS.md` и `PROJECT_HANDOFF.md` целосно, провери `git status`, па продолжи од следните задачи без да го менуваш protocol-от.“

Codex chat history не е сигурен механизам за пренос на локален проект меѓу компјутери. Најсигурен handoff се GitHub + овие два документи; големите datasets/results се префрлаат одделно преку external disk/cloud storage.
