# SAMVAAD · UCS551 evaluation guide

Use the mini-project assignment, pages 1–5 and 7–8, for the assessed tasks. The lab notebooks illustrate the calculations. The lecture decks establish the notation. The extra integration experiments answer project questions and are separate from the core classification exercise.

## Walk through the nine tasks

| Task and course reference | Where to look | What to demonstrate |
|---|---|---|
| 1 · Collection and annotation. Assignment p. 1, collection labs I–II | [Sources](SOURCES.md), [annotation guide](ANNOTATION_GUIDE.md), notebooks 01–07 | Trace a record from a source row to a label. The grievance labels describe the intended departments of synthetic messages. No survey rows entered training. The source and privacy limitations below matter here. |
| 2 · EDA and preparation. Assignment p. 1, missing-value, outlier and text labs | [Preparation notebooks](../notebooks/collection%20%26%20preprocessing/) 08–11, report §§2–3 | Explain why a missing target cannot be filled with the most frequent department. Use the missing-value summary, IQR and z-score diagnostics, distribution plot and grouped split. Keep negation because it changes the message. |
| 3 · Representation and reduction. Assignment p. 2, feature matrix and reduction labs | Notebooks 12–13, report §§3–4 | Compare BoW counts with TF-IDF and word with character n-grams. A selector retains columns. SVD projects onto new axes. Fit learned transformations only on training data. For CV the training portion changes with every fold. |
| 4 · Traditional classifiers. Assignment p. 2, Classification I–V and labs 8–9 | [ML notebook](../notebooks/02_ml_baselines.ipynb) §§1–3, [grouped search](../results/tables/grouped_train_cv.csv) | Work out one Naive Bayes posterior, then compare KNN, a tree, a forest and Naive Bayes on the same examples. The assignment permits scikit-learn. The live smoothing search uses grouped training folds. The separate four-family grid covers both tasks. |
| 5 · Scratch DNN. Assignment pp. 2–3, Deep Learning I–IV and the neural-network lab | [DNN notebook](../notebooks/03_dnn_scratch.ipynb) §1, [network](../src/nn/network.py) | Trace a batch through initialization, matrix multiplication, ReLU, softmax, cross-entropy and backpropagation. Explain the change from one binary sigmoid output in the lab to eight department probabilities. Show the manual update check. |
| 6 · Optimizers. Assignment p. 3, Deep Learning V | [Optimizer module](../src/nn/optimizers.py), report §6.1 | Compare full batch, SGD, mini-batch, momentum, RMSProp and Adam. State what is held fixed and what changes. Calculate updates and compare convergence, time, loss, stability and classification scores. |
| 7 · Tuning. Assignment pp. 3–4 | [NumPy search](../src/nn/tuning.py), [16 validation trials](../results/tables/grievance_dnn_tuning_by_epoch.csv), report §6.4 | Explain the trial space, selection metric and refit. The SVD search maximizes validation accuracy with validation loss as the tie-breaker. The separate character and language sweeps use validation macro F1. |
| 8 · Generalization. Assignment p. 4, Deep Learning VI | DNN notebook §3, report §6.3 | Read both loss curves. Explain the L1 sign term, the L2 weight term, inverted dropout scaling and the restored validation checkpoint. The language stopping run also used L2, so it cannot isolate stopping alone. |
| 9 · Evaluation. Assignment pp. 4–5, Classification VI | [Report](../report/SAMVAAD_Project_Report.md) §§7 and 11, [confusion matrices](../report/test_confusion_matrices.html) | Read a row of the confusion matrix, compare macro and weighted F1 and explain an error. AUC needs class probabilities. Timings exclude raw-text preprocessing. Check the replay qualification below. |

## Five calculations to practice

1. **Reconcile the row counts.** Notebook 07 screened 81,687 candidates. Removing 11,936 left 69,751. Replacing 179 eligible articles with 785 segments gave 70,357. Removing 4,388 duplicates left 65,969 examples across both tasks.
2. **Explain the leakage check.** The exported χ² selector had already seen every outer training label. For the grievance SVC the original grouped CV score was 0.6127 macro F1. Fitting extraction and selection inside the same folds gave 0.4863. These are training-fold measurements. Neither value is test performance.
3. **Give the matrix shapes.** For 32 grievances with 128 features each, the first input is 128 × 32. Multiplying by a 64 × 128 weight matrix and adding a 64 × 1 bias gives 64 × 32. The final residual has shape 8 × 32. Divide the parameter gradients by 32 once.
4. **Count the updates.** With 1,800 examples and a batch size of 32, there are 56 full batches and eight remaining examples. That makes 57 updates per epoch, or 2,850 in 50 epochs. Full-batch GD makes 50 updates in those same 50 epochs.
5. **Interpret a routing score.** Fusion got 280 of 555 test messages right, compared with 277 for the direct SVC. Seven errors were corrected and four correct predictions became errors. The net gain is three examples. Only 16 topics were held out, two per department.

## What remains open

- **Collection and privacy.** The [synthetic batch record](SYNTHETIC_PROVENANCE.md) documents exact CSV replay for 5,800 rows. The older 200-row import lacks a generator. The historical ChatGPT version and decoding settings are unknown. The [contact review](CONTACT_REVIEW.md) withholds 1,557 retained examples in separate copies. The original files remain private.
- **Evaluation limits.** The DNN batch-GD language replay changed macro F1 from 0.3627 to 0.3626. The index retains both sets of scores. The original tuning and regularization exports remain historical. Use the tables ending in `_by_epoch.csv` for checkpoint comparisons. A saved checkpoint supports prediction. Exact continuation of training would also require optimizer and sampling state.
- **Submission.** The private rehearsal uses the original inputs. Confirm which data and artifacts may be shared before preparing an upload. Repeat extraction and verification if the content changes. The model-ready handover alone does not satisfy the submission list.
- **Team plans.** Independent fluent review, agreement statistics and evaluation on original student submissions are unfinished team goals. The assignment requires annotation and documentation. It specifies no minimum survey count or mandatory agreement threshold.

## Scope of the checks

The source replay covered 06 through 11B. Using the corrected NLP exports, the saved transformers and reducers reproduced the values of 114 feature matrices across the two tasks and three partitions. The maximum absolute difference was below 0.00000018. This verifies transformation parity with existing fitted objects. A separate [refit comparison](REFIT.md) covers notebooks 12–14. It distinguishes exact matches from numerical differences after learning the reducers again.

Both model notebooks previously ran in fresh Jupyter kernels. The report contains the four required visualization groups and the six additional categories from pages 7–8. Keep the same evaluation splits. Opening the saved results, running the demonstrations and refitting the full experiments serve different purposes.
