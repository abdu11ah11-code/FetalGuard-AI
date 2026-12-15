# FetalGuard AI: Literature review

2026-12-15

## 1. Introduction and problem setting

Machine learning on cardiotocography (CTG) is a mature research area with two distinct branches, and FetalGuard AI sits in the first one: classifying pre-extracted CTG features into Normal, Suspect or Pathological.

**What a CTG is.** A cardiotocograph records two signals during pregnancy or labour: the fetal heart rate (FHR, in beats per minute) and uterine contractions (UC). Clinicians read the trace for baseline heart rate, variability, accelerations and decelerations, and judge whether the fetus is coping. Visual reading is known to be inconsistent between clinicians, which is the main motivation for automated analysis.

**The two research branches.**

1. **Feature-based classification.** The trace has already been summarised into numeric features (baseline, accelerations, decelerations, short- and long-term variability, histogram statistics). A tabular classifier predicts the clinical class. Almost all work in this branch uses the UCI Cardiotocography dataset or its Kaggle copy, `fetal_health.csv`.
2. **Signal-based prediction.** The model reads the raw FHR (and sometimes UC) time series directly, usually with deep learning, and predicts an objective outcome such as low umbilical-artery pH (acidemia). Most open work here uses the CTU-UHB intrapartum database on PhysioNet.

**The dataset FetalGuard uses.** The [UCI Cardiotocography dataset](https://doi.org/10.24432/C51S4N) (Campos and Bernardes, 2000) holds 2,126 third-trimester CTG recordings processed by the SisPorto 2.0 program. Each has 21 features and a fetal-state label (NSP) agreed by three expert obstetricians. The classes are imbalanced, roughly 78% Normal, 14% Suspect and 8% Pathological, so accuracy alone flatters a model and per-class recall matters more. The Kaggle `fetal_health.csv` file is the same 2,126 records with the same 21 features.

## 2. The algorithms, in plain terms

Each method below appears in the CTG literature. The four FetalGuard trains are marked **(used in FetalGuard)**.

**Decision Tree (DT).** The model asks a chain of yes/no questions about the features, such as "is ASTV above 60?", and each leaf gives a class. It is easy to read but overfits: a deep tree memorises the training set. Introduced in modern form by [Quinlan (1986), ID3](https://doi.org/10.1007/BF00116251).

**k-Nearest Neighbours (KNN).** To classify a new trace, find the k most similar training traces and take a majority vote. It needs no training, but it is sensitive to feature scaling and slow on large data. Analysed by [Cover and Hart (1967)](https://doi.org/10.1109/TIT.1967.1053964).

**Naive Bayes (NB).** Uses Bayes' rule to compute the probability of each class, assuming the features are independent of each other given the class. It is fast and works with little data, but CTG features are strongly correlated (the histogram mean, median and mode move together), so the independence assumption is badly broken and NB usually scores lowest in CTG comparisons.

**Support Vector Machine (SVM) (used in FetalGuard).** Finds the boundary that separates classes with the widest possible margin. With a kernel such as RBF, it can draw curved boundaries by implicitly mapping the data into a higher-dimensional space. Strong on small, clean tabular data; needs scaled inputs and gives no native probabilities. Introduced by [Cortes and Vapnik (1995)](https://doi.org/10.1007/BF00994018).

**Random Forest (RF) (used in FetalGuard).** Trains hundreds of decision trees, each on a bootstrap sample of the rows and a random subset of features at every split, then takes a vote. Averaging many noisy trees cancels out their overfitting. Robust and needs little tuning. Introduced by [Breiman (2001)](https://doi.org/10.1023/A:1010933404324).

**Gradient boosting: XGBoost (used in FetalGuard), LightGBM, CatBoost.** Instead of independent trees, boosting builds small trees one after another; each new tree is fitted to the mistakes (the gradient of the loss) of the trees so far. [XGBoost (Chen and Guestrin, 2016)](https://doi.org/10.1145/2939672.2939785) adds regularisation and fast, sparsity-aware split finding. [LightGBM (Ke et al., 2017)](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) grows trees leaf-wise and bins features into histograms for speed. [CatBoost (Prokhorenkova et al., 2018)](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html) uses ordered boosting to reduce target leakage and handles categorical features natively. On tabular data of this size, boosted trees are usually the strongest single model family.

**Multilayer Perceptron (MLP) / Artificial Neural Network (ANN) (used in FetalGuard).** Layers of neurons, each computing a weighted sum followed by a non-linear activation, trained by backpropagation ([Rumelhart, Hinton and Williams, 1986](https://doi.org/10.1038/323533a0)). On 21 tabular features an MLP is a flexible non-linear classifier, but it rarely beats tuned boosted trees.

**Convolutional Neural Network (CNN).** Slides small learned filters along a signal (1D) or image (2D) to detect local patterns, such as a deceleration shape in an FHR trace. Used in the signal-based branch, either on the raw FHR series or on a time-frequency image of it.

**Long Short-Term Memory (LSTM).** A recurrent network that reads a sequence step by step and keeps a gated memory, so it can relate events minutes apart in a trace ([Hochreiter and Schmidhuber, 1997](https://doi.org/10.1162/neco.1997.9.8.1735)).

**SMOTE (used in FetalGuard).** Synthetic Minority Over-sampling Technique: creates new minority-class examples by interpolating between a minority sample and one of its nearest minority neighbours ([Chawla et al., 2002](https://doi.org/10.1613/jair.953)). Must be applied to training folds only; applying it before the split leaks synthetic copies of test points into training.

**Class weighting (used in FetalGuard).** Instead of creating data, the loss function counts each minority-class error more heavily, in inverse proportion to class frequency.

**SHAP (used in FetalGuard).** SHapley Additive exPlanations assigns each feature a contribution to a single prediction, based on Shapley values from cooperative game theory, so that the contributions add up to the model's output ([Lundberg and Lee, 2017](https://arxiv.org/abs/1705.07874)). TreeSHAP computes these exactly and quickly for tree ensembles such as XGBoost.

## 3. Classic machine learning on CTG

Early work established that conventional classifiers separate Normal from Pathological CTGs very well on the UCI features, while the Suspect class and objective outcomes (pH) remain hard.

**Spilka et al. (2012), nonlinear FHR features.** [Biomedical Signal Processing and Control 7(4):350–357](https://doi.org/10.1016/j.bspc.2011.06.008). Using 217 intrapartum recordings from Prague (the forerunner of CTU-UHB), the authors extracted 33 features: FIGO-style morphology, heart-rate-variability measures and nonlinear measures such as sample entropy, Lempel-Ziv complexity and fractal dimension. Naive Bayes, RBF-SVM and a C4.5 decision tree were compared against an objective label (umbilical-artery pH < 7.15). The best SVM reached 73.4% sensitivity and 76.3% specificity; dropping the nonlinear features cut sensitivity to 53.2%. *Lesson:* against an objective outcome, even good features give modest accuracy, far below the 90%+ seen on expert-labelled UCI data.

**Ocak (2013), SVM with genetic-algorithm feature selection.** [Journal of Medical Systems 37:9913](https://doi.org/10.1007/s10916-012-9913-4). A genetic algorithm searched for the feature subset that maximised SVM performance on CTG features labelled by three obstetricians. Reported accuracy was 99.3% for normal and 100% for pathological cases; the Suspect class was not part of the evaluation. *Lesson:* dropping the Suspect class makes the task much easier, so binary results are not comparable with three-class ones.

**Sahin and Subasi (2015), comparison of eight classifiers.** [Applied Soft Computing 33:231–238](https://doi.org/10.1016/j.asoc.2015.04.038). Eight machine-learning classifiers were compared on the UCI CTG data. The study found small differences between classifiers, with a best reported accuracy of about 99.2%.

**Subasi, Kadasa and Kremic (2020), bagging ensembles.** [Procedia Computer Science 168:34–39](https://doi.org/10.1016/j.procs.2020.02.248). Bagging ensembles were used to classify antepartum CTGs as normal or abnormal. Bagging with Random Forest base learners performed best, at 99.02% accuracy. *Lesson:* ensembles of trees are consistently at the top of the CTG leaderboard.

**Mehbodniya et al. (2022), SVM vs RF vs MLP vs KNN.** [Expert Systems 39(6):e12899](https://doi.org/10.1111/exsy.12899). Four classifiers were compared on the three-class fetal-health data, alongside correlation and regression analysis of the CTG attributes. Random Forest outperformed SVM, MLP and KNN on accuracy, precision, recall and F1. This is the closest published match to FetalGuard's own model line-up (SVM, RF, MLP), minus boosting.

## 4. Gradient boosting on CTG features

Since about 2019, gradient-boosted trees (XGBoost, LightGBM, CatBoost) have been the best-performing family on the three-class fetal-health data, which is why FetalGuard's selected model is XGBoost.

**Hoodbhoy et al. (2019), ten classifiers with SMOTE.** [International Journal of Applied and Basic Medical Research 9(4):226–230](https://doi.org/10.4103/ijabmr.IJABMR_370_18). On the 2,126 UCI records, ten algorithms were compared: MLP, linear and RBF SVM, KNN, XGBoost, AdaBoost, Random Forest, logistic regression, Gaussian Naive Bayes and a decision tree. SMOTE was applied to training folds only, with k-fold cross-validation. XGBoost was best, with about 93% overall accuracy and per-class test scores of about 92% on Pathological but only about 73% on Suspect. *Lesson:* the Suspect class is the weak point for every model, which FetalGuard also finds.

**Innab et al. (2024), LightGBM with SHAP.** [Frontiers in Public Health 12:1462693](https://doi.org/10.3389/fpubh.2024.1462693). On the Kaggle `fetal_health.csv` data, LightGBM was compared with CatBoost, Extra Trees, XGBoost, Random Forest, Gradient Boosting, Decision Tree, KNN, AdaBoost, logistic regression, linear SVM and Naive Bayes. The data was split 80/20 first and SMOTE was applied to the training part only. LightGBM reported 99.89% test accuracy, F1 0.983 and AUC 0.999, with 10-fold CV accuracy of 97.9%. SHAP summary and per-class plots explained the model. *Note:* the gap between 99.9% test and 97.9% CV accuracy suggests a lucky split; the authors do not report removing the duplicate rows in the dataset.

**Nazli et al. (2025), imbalance-aware boosting.** [Diagnostics 15(10):1250](https://doi.org/10.3390/diagnostics15101250). CatBoost, Decision Tree, Extra Trees, Gradient Boosting, KNN, LightGBM, Random Forest, SVM and a two-layer DNN were compared on the UCI data, with SMOTE on training data only. LightGBM was best, at 95.67% accuracy and 90.93% balanced accuracy on an 80/20 split (95.16% and 91.34% with 5-fold CV). The DNN did not beat the tree models. Explainability was limited to Random Forest feature importance, which ranked abnormal short- and long-term variability highest. *Lesson:* when balanced accuracy is reported honestly, state-of-the-art sits near 91%, not 99%.

**Mandala (arXiv preprint), LightGBM with SMOTE.** [arXiv:2310.00505](https://arxiv.org/abs/2310.00505). A LightGBM classifier with SMOTE and an 80/20 split reported 98.3% test accuracy and AUC 0.998. Not peer reviewed; listed because it is widely cited as a Kaggle-data benchmark.

## 5. Neural networks and deep learning

Neural networks appear in both branches, but deep learning earns its keep only on raw signals; on the 21 tabular features it does not reliably beat boosted trees.

### 5.1 Neural networks on tabular CTG features

**Sundar, Chitradevi and Geetharamani (2012), ANN.** [International Journal of Computer Applications 47(14):19–25](https://doi.org/10.5120/7256-0279). A supervised artificial neural network classified CTG records as Normal, Suspicious or Pathologic, evaluated with precision, recall, F-score and Rand index. One of the earliest three-class neural-network studies on this data; the abstract reports "very good accuracy" without a headline number.

**Hussain et al. (2022), AlexNet-SVM hybrid.** [Sensors 22(14):5103](https://doi.org/10.3390/s22145103). An AlexNet CNN with transfer learning was used as a feature extractor and SVMs replaced its fully connected layers. The minority classes were upsampled in the training split only. Reported accuracy was 99.72%, with 96.67% sensitivity on Suspect and 100% on Pathological. The paper does not clearly explain how 23 tabular attributes become a 227×227 image input, which makes the result hard to reproduce.

### 5.2 Deep learning on raw CTG signals (CTU-UHB and hospital archives)

**Chudáček et al. (2014), the CTU-UHB database.** [BMC Pregnancy and Childbirth 14:16](https://doi.org/10.1186/1471-2393-14-16). 552 intrapartum CTG recordings selected from 9,164 at University Hospital Brno (2010–2012). FHR and UC are sampled at 4 Hz, each trace is 30–90 minutes long, and every record has umbilical-artery pH, base excess and Apgar scores. Hosted free on PhysioNet, it is the standard open benchmark for signal-based work.

**Petrozziello et al. (2018), CNN vs LSTM.** [IEEE EMBC 2018, pp. 5866–5869](https://doi.org/10.1109/EMBC.2018.8513625). The Oxford group applied LSTM and CNN models directly to intrapartum FHR traces to predict fetal compromise; the CNN performed better than the LSTM, and the group carried the CNN forward.

**Petrozziello et al. (2019), multimodal CNN.** [IEEE Access 7:112026–112036](https://doi.org/10.1109/ACCESS.2019.2933368). Trained on about 30,000 Oxford births, the multimodal CNN takes FHR, uterine signal and a signal-quality channel and predicts acidemia (cord pH < 7.05). On 4,429 held-out births it reached AUC 0.77 and detected 53% of acidemic babies at a 15% false-positive rate, against 31% for clinical practice. On CTU-UHB it reached AUC 0.81.

**Zhao et al. (2019), DeepFHR.** [BMC Medical Informatics and Decision Making 19:286](https://doi.org/10.1186/s12911-019-1007-5). FHR signals from CTU-UHB were turned into 2D time-frequency images with a continuous wavelet transform and classified by an 8-layer CNN (pH < 7.15 = abnormal; 447 normal, 105 abnormal). Ten-fold averages were 98.34% accuracy, 98.22% sensitivity and 94.87% specificity. These are far above other CTU-UHB results, which may reflect segment-level splitting.

**Ogasawara et al. (2021), CTG-net.** [Scientific Reports 11:13367](https://doi.org/10.1038/s41598-021-92805-9). A small three-layer CNN (about 2,130 parameters) on 30 minutes of FHR and UC from Keio University Hospital, with abnormal defined as pH < 7.20 or 1-minute Apgar < 7. CTG-net scored F1 0.67 and AUC 0.73, beating an LSTM (F1 0.66, AUC 0.62), SVM (F1 0.55) and k-means (F1 0.52); on CTU-UHB it reached AUC 0.68.

**Rao et al. (2024), multi-scale LSTM.** [Frontiers in Physiology, doi:10.3389/fphys.2024.1398735](https://doi.org/10.3389/fphys.2024.1398735). Several two-layer LSTMs read the CTU-UHB FHR at different sampling rates and their outputs were combined (pH > 7.15 = normal; 439 normal, 111 pathological). Ten-fold results were 85.7% accuracy, 86.1% sensitivity and AUC 0.918.

*Lesson for the branch:* against an objective outcome, honest AUCs sit around 0.70–0.92. That is a harder and clinically more meaningful task than reproducing expert labels, but it needs raw signals that the UCI dataset does not include.

## 6. Class imbalance and explainability

The literature agrees the imbalance must be handled, but not on how, and explanation is still rare and mostly global.

### 6.1 Imbalance handling

With about 8% Pathological records, an untreated model can score 78% accuracy by predicting Normal for everyone. Three strategies appear in the CTG papers above:

- **Oversampling with SMOTE** on training data only: Hoodbhoy et al. (2019), Innab et al. (2024), Nazli et al. (2025). Nazli et al. report SMOTE cut the average error rate by 19% across their models.
- **Class or sample weighting**: [Kuzu and Santur (2023), Diagnostics 13(15):2471](https://doi.org/10.3390/diagnostics13152471) used adaptive class weights inside a Random Forest, XGBoost and logistic-regression ensemble, arguing that oversampling invents data and undersampling throws it away. They reported test accuracy above 99.5%, with XGBoost at 100%.
- **Benchmarking resamplers**: [Hawrami, Cengiz and Dünder (2026), Diagnostics 16(3):485](https://doi.org/10.3390/diagnostics16030485) compared no resampling, SMOTE, Borderline-SMOTE, ADASYN, NearMiss and SCUT across seven classifiers, with resampling and scaling fit on training data only. Random Forest without resampling had the best balanced accuracy (0.912); RF with Borderline-SMOTE had the best macro-F1 (0.907). Their conclusion: resampling effects are model-dependent, and NearMiss undersampling always hurt.

The common methodological trap is leakage: resampling or scaling before the train/test split puts synthetic copies of test points into training and inflates scores. Papers that report 99–100% on this dataset rarely show that their resampling and deduplication happened strictly after the split.

### 6.2 Explainability

Clinicians will not act on a bare label, so explanation matters for adoption.

- **Global feature importance** is the usual form: Nazli et al. (2025) use Random Forest importance and find abnormal short-term variability (ASTV) and abnormal long-term variability (ALTV) dominate.
- **SHAP** is used by Innab et al. (2024) for global summary and per-class plots on LightGBM.
- **Per-patient explanation**, showing why *this* trace was flagged, is almost absent from the published CTG work above.

The [scoping review by Aeberhard et al. (2023)](https://doi.org/10.1016/j.ejogrb.2022.12.008), covering 40 studies, concludes that despite several promising approaches, none has gained wide clinical acceptance and that larger curated, labelled datasets are needed. The large [INFANT trial (Brocklehurst et al., Lancet 2017)](<https://doi.org/10.1016/S0140-6736(17)30568-8>) randomised 47,062 women and found computerised CTG decision support did not change poor neonatal outcomes (0.7% in both arms), a reminder that offline accuracy is not clinical benefit.

## 7. Comparison of published work

Headline numbers are not directly comparable: they differ in classes, splits, outcome labels and leakage control. Read the "Best reported result" column together with the "Classes" and "Imbalance" columns.

| Study | Data | Classes / label | Models | Imbalance | Explainability | Best reported result |
| --- | --- | --- | --- | --- | --- | --- |
| [Spilka 2012](https://doi.org/10.1016/j.bspc.2011.06.008) | 217 raw FHR (Prague) | 2, pH < 7.15 | NB, SVM, C4.5 | None | None | SVM: Se 73.4%, Sp 76.3% |
| [Sundar 2012](https://doi.org/10.5120/7256-0279) | CTG features | 3, expert | ANN | None | None | No headline number given |
| [Ocak 2013](https://doi.org/10.1007/s10916-012-9913-4) | CTG features | 2, expert | SVM + GA | None | None | 99.3% normal, 100% pathological |
| [Chudáček 2014](https://doi.org/10.1186/1471-2393-14-16) | CTU-UHB, 552 raw | pH, BE, Apgar | (database) | n/a | n/a | Open benchmark |
| [Sahin 2015](https://doi.org/10.1016/j.asoc.2015.04.038) | UCI | expert | 8 classifiers | None | None | \~99.2% accuracy |
| [Petrozziello 2018](https://doi.org/10.1109/EMBC.2018.8513625) | Oxford raw FHR | pH | LSTM, CNN | None | None | CNN beat LSTM |
| [Hoodbhoy 2019](https://doi.org/10.4103/ijabmr.IJABMR_370_18) | UCI 2,126 | 3, expert | 10 incl. XGBoost | SMOTE | None | XGBoost \~93% acc. |
| [Petrozziello 2019](https://doi.org/10.1109/ACCESS.2019.2933368) | Oxford 35k + CTU-UHB | pH < 7.05 | Multimodal CNN | None | None | AUC 0.77 (Oxford), 0.81 (CTU-UHB) |
| [Zhao 2019](https://doi.org/10.1186/s12911-019-1007-5) | CTU-UHB | pH < 7.15 | CWT + 2D CNN | None | None | 98.3% acc. |
| [Subasi 2020](https://doi.org/10.1016/j.procs.2020.02.248) | UCI | 2, expert | Bagging + RF | None | None | 99.02% acc. |
| [Ogasawara 2021](https://doi.org/10.1038/s41598-021-92805-9) | Keio raw + CTU-UHB | pH < 7.20 or Apgar | CNN, LSTM, SVM | Subsampling | None | CNN AUC 0.73, F1 0.67 |
| [Mehbodniya 2022](https://doi.org/10.1111/exsy.12899) | UCI | 3, expert | SVM, RF, MLP, KNN | None | None | RF best |
| [Hussain 2022](https://doi.org/10.3390/s22145103) | UCI | 3, expert | AlexNet-SVM | Upsampling | None | 99.72% acc. |
| [Kuzu 2023](https://doi.org/10.3390/diagnostics13152471) | UCI | 3, expert | RF + XGB + LR ensemble | Class weights | None | >99.5% acc. |
| [Rao 2024](https://doi.org/10.3389/fphys.2024.1398735) | CTU-UHB | pH > 7.15 | Multi-scale LSTM | None | None | 85.7% acc., AUC 0.918 |
| [Innab 2024](https://doi.org/10.3389/fpubh.2024.1462693) | Kaggle 2,126 | 3, expert | LightGBM + 11 others | SMOTE | SHAP (global) | 99.89% acc. (CV 97.9%) |
| [Nazli 2025](https://doi.org/10.3390/diagnostics15101250) | UCI | 3, expert | LightGBM + 8 others | SMOTE | RF importance | 95.67% acc., bal. acc. 90.93% |
| [Hawrami 2026](https://doi.org/10.3390/diagnostics16030485) | UCI | 3, expert | 7 classifiers × 6 resamplers | Benchmark | None | RF bal. acc. 0.912, macro-F1 0.907 |
| **FetalGuard AI (this project)** | UCI/Kaggle, deduplicated to 2,113 | 3, expert | SVM, RF, XGBoost, MLP | None vs class weight vs SMOTE | SHAP (global + per patient) | **XGBoost 96.5% acc., bal. acc. 92.8%, macro-F1 0.942, 35/35 Pathological** |

## 8. Research gap and how FetalGuard AI fits

The gap FetalGuard addresses is not a higher accuracy number; it is a leakage-safe, imbalance-aware, explained and deployable pipeline on the standard dataset, with results reported per class.

### 8.1 Gaps in prior work

1. **Inflated, non-comparable accuracy.** Many UCI/Kaggle papers report 99–100% accuracy (Hussain 2022, Kuzu 2023, Innab 2024). Few state that duplicate rows were removed, or that scaling and resampling were fit on training data only. Papers with careful protocols (Nazli 2025, Hawrami 2026) report balanced accuracy near 91%.
2. **Accuracy hides the dangerous error.** Missing a Pathological fetus is far worse than a false alarm, yet most papers lead with overall accuracy and do not report Pathological recall or the confusion matrix.
3. **No agreed answer on imbalance.** SMOTE, class weighting and no resampling each win in different studies; Hawrami et al. (2026) show the effect is model-dependent. Few papers test all options on the same model under the same protocol.
4. **Explanation is global, if present at all.** Most studies have none; the rest show global feature importance or SHAP summary plots. Per-patient explanations that a clinician could check against the trace are rare.
5. **Probabilities are not checked.** Calibration (whether a predicted 80% really means 80%) is almost never reported, although a clinical tool shows probabilities.
6. **Models stay in notebooks.** Very few studies deliver a usable tool, and the INFANT trial and the Aeberhard et al. review show that bridging to clinical use is the real bottleneck.
7. **Expert labels vs outcomes.** The UCI labels reproduce obstetricians' judgement, not measured outcomes such as cord pH; raw-signal work on CTU-UHB targets outcomes but reaches only AUC 0.7–0.9.

### 8.2 FetalGuard AI's position

| Gap | What FetalGuard does | Evidence in the repo |
| --- | --- | --- |
| 1. Leakage and inflated scores | Removes 13 duplicate rows before splitting (2,126 → 2,113); locks a stratified 20% holdout (423 records) before any tuning; scaler and SMOTE live inside the pipeline so CV fits them on training folds only | `ml/preprocessing.py`, `ml/train.py` |
| 2. Pathological recall | Reports per-class precision/recall, balanced accuracy, macro-F1 and confusion matrices; XGBoost catches 35 of 35 Pathological holdout cases with 97.2% precision | `models/metrics.json` |
| 3. Imbalance strategy | Tests no balancing, class weighting and SMOTE on every model. For XGBoost on the holdout: class weighting gave macro-F1 0.942 and 35/35 Pathological; no balancing 0.940 and 34/35; SMOTE 0.908 with 35/35 but Pathological precision down to 87.5%. This agrees with Hawrami et al. that SMOTE is not automatically best | `balancing_holdout` in `metrics.json` |
| 4. Explanation | TreeSHAP global importance (top features ASTV, ALTV, AC, matching Nazli et al.) plus a per-patient SHAP breakdown on every prediction and in the printable report | `ml/explain.py`, `backend/services.py` |
| 5. Calibration | Measures Brier score and expected calibration error; uncalibrated XGBoost already has ECE 0.004, so isotonic calibration was tested and not adopted | `calibration` in `metrics.json` |
| 6. Deployment | FastAPI backend and React dashboard: single and batch CSV assessment, analytics, ML lab, explanation view and history with printable reports | `backend/`, `frontend/` |

**Headline holdout results (423 unseen records).** XGBoost: 96.5% accuracy, 92.8% balanced accuracy, macro-F1 0.942, ROC-AUC (one-vs-rest) above 0.99, Pathological recall 100% (35/35). Random Forest: 94.6% accuracy, macro-F1 0.900. SVM: 92.7%, macro-F1 0.854. FetalGuard's balanced accuracy (92.8%) is above the 90.9–91.3% Nazli et al. (2025) and the 0.912 Hawrami et al. (2026) report under comparable leakage-safe protocols.

### 8.3 Limitations to state in the viva

- **Single dataset, single split.** Results come from one 423-record holdout of the UCI data; there is no external validation set.
- **Expert labels, not outcomes.** FetalGuard predicts the obstetricians' NSP label, not cord pH or neonatal outcome.
- **Suspect remains hard.** Suspect recall is 79% (46 of 58), the same weak spot Hoodbhoy et al. (2019) report.
- **No raw signal.** FetalGuard cannot use the CNN/LSTM approaches of Section 5.2 because the UCI data has no raw traces. A natural extension is to train a signal model on CTU-UHB.

## References

Every entry below was checked against the publisher, PubMed Central, Crossref or arXiv record on 15 December 2026.

**Dataset and clinical context**

1. Campos, D. and Bernardes, J. (2000). Cardiotocography \[Dataset\]. UCI Machine Learning Repository. [doi:10.24432/C51S4N](https://doi.org/10.24432/C51S4N)
2. Ayres-de-Campos, D., Bernardes, J., Garrido, A., Marques-de-Sá, J. and Pereira-Leite, L. (2000). SisPorto 2.0: a program for automated analysis of cardiotocograms. *Journal of Maternal-Fetal Medicine* 9(5):311–318. [doi:10.3109/14767050009053454](https://doi.org/10.3109/14767050009053454)
3. Chudáček, V., Spilka, J., Burša, M., Janků, P., Hruban, L., Huptych, M. and Lhotská, L. (2014). Open access intrapartum CTG database. *BMC Pregnancy and Childbirth* 14:16. [doi:10.1186/1471-2393-14-16](https://doi.org/10.1186/1471-2393-14-16)
4. Brocklehurst, P. et al. (INFANT Collaborative Group) (2017). Computerised interpretation of fetal heart rate during labour (INFANT): a randomised controlled trial. *The Lancet* 389(10080):1719–1729. [doi:10.1016/S0140-6736(17)30568-8](<https://doi.org/10.1016/S0140-6736(17)30568-8>)
5. Aeberhard, J. L., Radan, A.-P., Delgado-Gonzalo, R., Strahm, K. M., Sigurthorsdottir, H. B., Schneider, S. and Surbek, D. (2023). Artificial intelligence and machine learning in cardiotocography: a scoping review. *European Journal of Obstetrics & Gynecology and Reproductive Biology* 281:54–62. [doi:10.1016/j.ejogrb.2022.12.008](https://doi.org/10.1016/j.ejogrb.2022.12.008)

**Algorithms**

6. Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning* 1(1):81–106. [doi:10.1007/BF00116251](https://doi.org/10.1007/BF00116251)
7. Cover, T. and Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory* 13(1):21–27. [doi:10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964)
8. Cortes, C. and Vapnik, V. (1995). Support-vector networks. *Machine Learning* 20(3):273–297. [doi:10.1007/BF00994018](https://doi.org/10.1007/BF00994018)
9. Breiman, L. (2001). Random forests. *Machine Learning* 45(1):5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
10. Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of KDD 2016*, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
11. Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
12. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V. and Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. *Advances in Neural Information Processing Systems 31*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)
13. Rumelhart, D. E., Hinton, G. E. and Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature* 323:533–536. [doi:10.1038/323533a0](https://doi.org/10.1038/323533a0)
14. Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation* 9(8):1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)
15. Chawla, N. V., Bowyer, K. W., Hall, L. O. and Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research* 16:321–357. [doi:10.1613/jair.953](https://doi.org/10.1613/jair.953)
16. Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)

**CTG classification studies**

17. Spilka, J., Chudáček, V., Koucký, M., Lhotská, L., Huptych, M., Janků, P., Georgoulas, G. and Stylios, C. (2012). Using nonlinear features for fetal heart rate classification. *Biomedical Signal Processing and Control* 7(4):350–357. [doi:10.1016/j.bspc.2011.06.008](https://doi.org/10.1016/j.bspc.2011.06.008)
18. Sundar, C., Chitradevi, M. and Geetharamani, G. (2012). Classification of cardiotocogram data using neural network based machine learning technique. *International Journal of Computer Applications* 47(14):19–25. [doi:10.5120/7256-0279](https://doi.org/10.5120/7256-0279)
19. Ocak, H. (2013). A medical decision support system based on support vector machines and the genetic algorithm for the evaluation of fetal well-being. *Journal of Medical Systems* 37:9913. [doi:10.1007/s10916-012-9913-4](https://doi.org/10.1007/s10916-012-9913-4)
20. Sahin, H. and Subasi, A. (2015). Classification of the cardiotocogram data for anticipation of fetal risks using machine learning techniques. *Applied Soft Computing* 33:231–238. [doi:10.1016/j.asoc.2015.04.038](https://doi.org/10.1016/j.asoc.2015.04.038)
21. Petrozziello, A., Jordanov, I., Papageorghiou, A. T., Redman, C. W. G. and Georgieva, A. (2018). Deep learning for continuous electronic fetal monitoring in labor. *Proceedings of IEEE EMBC 2018*, 5866–5869. [doi:10.1109/EMBC.2018.8513625](https://doi.org/10.1109/EMBC.2018.8513625)
22. Hoodbhoy, Z., Noman, M., Shafique, A., Nasim, A., Chowdhury, D. and Hasan, B. (2019). Use of machine learning algorithms for prediction of fetal risk using cardiotocographic data. *International Journal of Applied and Basic Medical Research* 9(4):226–230. [doi:10.4103/ijabmr.IJABMR\_370\_18](https://doi.org/10.4103/ijabmr.IJABMR_370_18)
23. Petrozziello, A., Redman, C. W. G., Papageorghiou, A. T., Jordanov, I. and Georgieva, A. (2019). Multimodal convolutional neural networks to detect fetal compromise during labor and delivery. *IEEE Access* 7:112026–112036. [doi:10.1109/ACCESS.2019.2933368](https://doi.org/10.1109/ACCESS.2019.2933368)
24. Zhao, Z., Deng, Y., Zhang, Y., Zhang, Y., Zhang, X. and Shao, L. (2019). DeepFHR: intelligent prediction of fetal acidemia using fetal heart rate signals based on convolutional neural network. *BMC Medical Informatics and Decision Making* 19:286. [doi:10.1186/s12911-019-1007-5](https://doi.org/10.1186/s12911-019-1007-5)
25. Subasi, A., Kadasa, B. and Kremic, E. (2020). Classification of the cardiotocogram data for anticipation of fetal risks using bagging ensemble classifier. *Procedia Computer Science* 168:34–39. [doi:10.1016/j.procs.2020.02.248](https://doi.org/10.1016/j.procs.2020.02.248)
26. Ogasawara, J. et al. (2021). Deep neural network-based classification of cardiotocograms outperformed conventional algorithms. *Scientific Reports* 11:13367. [doi:10.1038/s41598-021-92805-9](https://doi.org/10.1038/s41598-021-92805-9)
27. Mehbodniya, A. et al. (2022). Fetal health classification from cardiotocographic data using machine learning. *Expert Systems* 39(6):e12899. [doi:10.1111/exsy.12899](https://doi.org/10.1111/exsy.12899)
28. Hussain, N. M., Rehman, A. U., Othman, M. T. B., Zafar, J., Zafar, H. and Hamam, H. (2022). Accessing artificial intelligence for fetus health status using hybrid deep learning algorithm (AlexNet-SVM) on cardiotocographic data. *Sensors* 22(14):5103. [doi:10.3390/s22145103](https://doi.org/10.3390/s22145103)
29. Kuzu, A. and Santur, Y. (2023). Early diagnosis and classification of fetal health status from a fetal cardiotocography dataset using ensemble learning. *Diagnostics* 13(15):2471. [doi:10.3390/diagnostics13152471](https://doi.org/10.3390/diagnostics13152471)
30. Rao, L., Lu, J., Wu, H.-R., Zhao, S., Lu, B.-C. and Li, H. (2024). Automatic classification of fetal heart rate based on a multi-scale LSTM network. *Frontiers in Physiology*. [doi:10.3389/fphys.2024.1398735](https://doi.org/10.3389/fphys.2024.1398735)
31. Innab, N., Alsubai, S., Alabdulqader, E. A., Alarfaj, A. A., Umer, M., Trelova, S. and Ashraf, I. (2024). Automated approach for fetal and maternal health management using light gradient boosting model with SHAP explainable AI. *Frontiers in Public Health* 12:1462693. [doi:10.3389/fpubh.2024.1462693](https://doi.org/10.3389/fpubh.2024.1462693)
32. Nazli, I., Korbeko, E., Dogru, S., Kugu, E. and Sahingoz, O. K. (2025). Early detection of fetal health conditions using machine learning for classifying imbalanced cardiotocographic data. *Diagnostics* 15(10):1250. [doi:10.3390/diagnostics15101250](https://doi.org/10.3390/diagnostics15101250)
33. Hawrami, Z. S. M., Cengiz, M. A. and Dünder, E. (2026). Addressing class imbalance in fetal health classification: rigorous benchmarking of multi-class resampling methods on cardiotocography data. *Diagnostics* 16(3):485. [doi:10.3390/diagnostics16030485](https://doi.org/10.3390/diagnostics16030485)
34. Mandala, S. K. Unveiling the unborn: advancing fetal health classification through machine learning. arXiv preprint (not peer reviewed). [arXiv:2310.00505](https://arxiv.org/abs/2310.00505)
