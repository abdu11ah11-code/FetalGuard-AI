# FetalGuard AI: Phase 1 proposal and literature review


## 1. Project overview

**Project title:** FetalGuard AI: Imbalance-Aware and Explainable Fetal Health Classification from Cardiotocography

**Course:** AI372 Machine Learning, Phase 1 (Proposal and literature review)

**Group members:** \[Name, roll number\] · \[Name, roll number\] · \[Name, roll number\]

**Problem statement.** A cardiotocograph (CTG) records the fetal heart rate and uterine contractions during pregnancy. Obstetricians read the trace to judge whether the fetus is Normal, Suspect or Pathological, but visual reading is inconsistent between clinicians, and a missed Pathological case can lead to fetal injury or death. An accurate, explainable classifier can act as a second reader and flag high-risk traces early.

**Why it matters.** The dataset is imbalanced (about 8% Pathological), so a naive model can reach 78% accuracy by calling every case Normal. The project therefore focuses on catching the dangerous minority class, not just overall accuracy.

**Objectives.**

1. Implement and compare four ML algorithms (SVM, Random Forest, XGBoost, MLP) on the same leakage-safe train/test split.
2. Test three imbalance strategies (none, class weighting, SMOTE) and measure their effect on Pathological recall.
3. Explain predictions with SHAP, both globally and for individual patients.
4. Proposed improvement: probability calibration and a deployable web dashboard for single and batch CTG assessment.

## 2. Dataset

| Item | Detail |
| --- | --- |
| Name | Cardiotocography (UCI), also published on Kaggle as Fetal Health Classification (`fetal_health.csv`) |
| Source link | [UCI Machine Learning Repository, doi:10.24432/C51S4N](https://doi.org/10.24432/C51S4N) |
| Origin | 2,126 third-trimester CTG recordings processed by the SisPorto 2.0 program (Ayres-de-Campos et al., 2000) |
| Records | 2,126 (2,113 after removing 13 duplicate rows) |
| Features | 21 numeric features: baseline heart rate, accelerations, fetal movement, uterine contractions, light/severe/prolonged decelerations, short- and long-term variability (ASTV, MSTV, ALTV, MLTV) and 10 FHR histogram statistics |
| Target | `fetal_health` (NSP), labelled by three expert obstetricians: Normal 1,655 (77.8%), Suspect 295 (13.9%), Pathological 176 (8.3%) |

**Why it is suitable.** It is public, clinically labelled by experts, small enough to run on a laptop or Colab, and it is the standard benchmark used by most published CTG studies, so our results can be compared directly with the literature. Its strong class imbalance also fits the course’s suggested topics of imbalanced learning and explainable AI.

## 3. Literature review

Prior work shows tree ensembles, especially gradient boosting, perform best on CTG features. Most papers, however, report overall accuracy only, handle imbalance inconsistently and rarely explain individual predictions. Those are the gaps this project targets.

### 3.1 Papers and the algorithms each used

| # | Paper | Data | Algorithms used | Imbalance | Explainability | Reported result |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [Spilka et al., 2012](https://doi.org/10.1016/j.bspc.2011.06.008) | 217 raw FHR traces | Naive Bayes, SVM (RBF), C4.5 decision tree | None | None | SVM: sensitivity 73.4%, specificity 76.3% |
| 2 | [Sundar et al., 2012](https://doi.org/10.5120/7256-0279) | CTG features | Artificial neural network (ANN) | None | None | No single accuracy figure reported |
| 3 | [Ocak, 2013](https://doi.org/10.1007/s10916-012-9913-4) | CTG features (2 classes) | SVM + genetic algorithm feature selection | None | None | 99.3% normal, 100% pathological |
| 4 | [Sahin and Subasi, 2015](https://doi.org/10.1016/j.asoc.2015.04.038) | UCI CTG | Eight ML classifiers compared | None | None | About 99.2% best accuracy |
| 5 | [Hoodbhoy et al., 2019](https://doi.org/10.4103/ijabmr.IJABMR_370_18) | UCI CTG, 3 classes | MLP, linear and RBF SVM, KNN, XGBoost, AdaBoost, Random Forest, logistic regression, Gaussian NB, decision tree | SMOTE | None | XGBoost best, about 93% accuracy |
| 6 | [Zhao et al., 2019](https://doi.org/10.1186/s12911-019-1007-5) | CTU-UHB raw FHR | Wavelet images + 2D CNN | None | None | 98.3% accuracy |
| 7 | [Subasi et al., 2020](https://doi.org/10.1016/j.procs.2020.02.248) | UCI CTG, 2 classes | Bagging ensembles (best: bagged Random Forest) | None | None | 99.02% accuracy |
| 8 | [Ogasawara et al., 2021](https://doi.org/10.1038/s41598-021-92805-9) | Hospital raw CTG | CNN (CTG-net), LSTM, SVM, k-means | Subsampling | None | CNN AUC 0.73 |
| 9 | [Mehbodniya et al., 2022](https://doi.org/10.1111/exsy.12899) | CTG, 3 classes | SVM, Random Forest, MLP, KNN | None | None | Random Forest best |
| 10 | [Hussain et al., 2022](https://doi.org/10.3390/s22145103) | UCI CTG, 3 classes | AlexNet CNN + SVM hybrid | Upsampling | None | 99.72% accuracy |
| 11 | [Kuzu and Santur, 2023](https://doi.org/10.3390/diagnostics13152471) | UCI CTG, 3 classes | Random Forest, XGBoost, logistic regression, gradient boosting (weighted-vote ensemble) | Class weighting | None | Above 99.5% accuracy |
| 12 | [Innab et al., 2024](https://doi.org/10.3389/fpubh.2024.1462693) | Kaggle CTG, 3 classes | LightGBM vs CatBoost, Extra Trees, XGBoost, RF, gradient boosting, DT, KNN, AdaBoost, LR, SVM, NB | SMOTE | SHAP (global) | LightGBM 99.89% accuracy |
| 13 | [Nazli et al., 2025](https://doi.org/10.3390/diagnostics15101250) | UCI CTG, 3 classes | CatBoost, DT, Extra Trees, gradient boosting, KNN, LightGBM, RF, SVM, DNN | SMOTE | RF feature importance | LightGBM 95.67% accuracy, 90.93% balanced accuracy |
| 14 | [Hawrami et al., 2026](https://doi.org/10.3390/diagnostics16030485) | UCI CTG, 3 classes | NB, RF, LDA, KNN, SVM, logistic regression, MLP | SMOTE, Borderline-SMOTE, ADASYN, NearMiss, SCUT | None | RF balanced accuracy 0.912 |

### 3.2 Key papers and how they relate to this project

**Hoodbhoy et al. (2019).** Compared ten algorithms on the same UCI data with SMOTE applied to training folds only. XGBoost was best (about 93% accuracy), but the Suspect class stayed weak at about 73%. *Relation:* this is the closest baseline to our project. It supports choosing XGBoost and shows we must report per-class results, not just accuracy.

**Mehbodniya et al. (2022).** Compared SVM, Random Forest, MLP and KNN for three-class fetal health, and Random Forest performed best. *Relation:* three of our four algorithms (SVM, RF, MLP) match this study. We extend it with gradient boosting, imbalance handling and SHAP.

**Nazli et al. (2025).** Compared nine models with SMOTE and found LightGBM best at 90.93% balanced accuracy. Abnormal short- and long-term variability were the top features. *Relation:* it shows the realistic level when imbalance is measured honestly, and gives a benchmark for our balanced accuracy and feature-importance findings.

**Innab et al. (2024).** Used LightGBM with SMOTE and SHAP on the Kaggle data and reported 99.89% test accuracy, but 97.9% in cross-validation. *Relation:* it is the main prior use of SHAP on this dataset. We go further with per-patient explanations and a leakage-safe split.

**Hawrami et al. (2026).** Benchmarked six resampling methods across seven classifiers and found the effect of resampling depends on the model. Random Forest without resampling had the best balanced accuracy. *Relation:* it is why we test none, class weighting and SMOTE for every model instead of assuming SMOTE helps.

**Deep learning on raw signals (Zhao 2019; Ogasawara 2021).** CNNs and LSTMs work on raw FHR traces from the CTU-UHB database (Chudáček et al., 2014) and predict cord pH. *Relation:* our dataset has features, not raw traces, so tabular models are the right choice. Raw-signal deep learning is noted as future work.

### 3.3 Research gap

- Many papers report 99–100% accuracy without showing that duplicates were removed or that resampling was done after the train/test split.
- Few report Pathological recall, the most important clinical error.
- There is no agreement on which imbalance strategy works best.
- Explanations, where present, are global. Per-patient explanations are rare.
- Very few studies deliver a usable tool.

## 4. Proposed methodology

### 4.1 Proposed algorithms

| Algorithm | How it works, in brief | Why chosen |
| --- | --- | --- |
| Support Vector Machine (RBF kernel) | Finds the widest-margin boundary between classes; the kernel allows curved boundaries | Strong classic baseline on small tabular data; used in papers 1, 3, 5, 9 |
| Random Forest | Votes over hundreds of decision trees built on random rows and features | Robust and best in several studies (papers 7, 9, 14) |
| XGBoost | Builds trees one after another, each correcting the previous trees’ errors | Best model in Hoodbhoy et al.; boosting leads recent work |
| Multilayer Perceptron (MLP) | Feed-forward neural network trained by backpropagation | Represents neural networks on tabular data (papers 2, 5, 9) |

### 4.2 Planned experiments

1. **Preprocessing:** remove duplicate rows, then hold out a stratified 20% test set before any tuning. Scale features with StandardScaler fitted on training data only.
2. **Imbalance:** train every algorithm three ways: no balancing, class weighting and SMOTE. SMOTE runs inside the pipeline so it only touches training folds.
3. **Tuning:** stratified 5-fold cross-validation with randomized hyperparameter search on the training set.
4. **Final test:** evaluate all four tuned models once on the same held-out test set, for a fair comparison without data leakage.
5. **Explainability:** SHAP (TreeSHAP for tree models) for global feature importance and per-patient explanations.
6. **Improvement (bonus):** check probability calibration (Brier score, expected calibration error) and deploy the best model in a web dashboard.

### 4.3 Evaluation metrics

- Accuracy, per-class precision, recall and F1-score
- Macro-F1 and balanced accuracy, because the classes are imbalanced
- Pathological-class recall, the most important clinical measure
- Confusion matrix and one-vs-rest ROC-AUC

### 4.4 Tools

Python 3, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), XGBoost, SHAP, Matplotlib/Seaborn and Jupyter Notebook. It runs on a laptop or Google Colab, with no GPU needed. The bonus dashboard uses FastAPI and React.

## References

1. Campos, D. and Bernardes, J. (2000). Cardiotocography \[Dataset\]. UCI Machine Learning Repository. [doi:10.24432/C51S4N](https://doi.org/10.24432/C51S4N)
2. Ayres-de-Campos, D. et al. (2000). SisPorto 2.0: a program for automated analysis of cardiotocograms. *Journal of Maternal-Fetal Medicine* 9(5):311–318. [doi:10.3109/14767050009053454](https://doi.org/10.3109/14767050009053454)
3. Chudáček, V. et al. (2014). Open access intrapartum CTG database. *BMC Pregnancy and Childbirth* 14:16. [doi:10.1186/1471-2393-14-16](https://doi.org/10.1186/1471-2393-14-16)
4. Spilka, J. et al. (2012). Using nonlinear features for fetal heart rate classification. *Biomedical Signal Processing and Control* 7(4):350–357. [doi:10.1016/j.bspc.2011.06.008](https://doi.org/10.1016/j.bspc.2011.06.008)
5. Sundar, C., Chitradevi, M. and Geetharamani, G. (2012). Classification of cardiotocogram data using neural network based machine learning technique. *International Journal of Computer Applications* 47(14):19–25. [doi:10.5120/7256-0279](https://doi.org/10.5120/7256-0279)
6. Ocak, H. (2013). A medical decision support system based on support vector machines and the genetic algorithm for the evaluation of fetal well-being. *Journal of Medical Systems* 37:9913. [doi:10.1007/s10916-012-9913-4](https://doi.org/10.1007/s10916-012-9913-4)
7. Sahin, H. and Subasi, A. (2015). Classification of the cardiotocogram data for anticipation of fetal risks using machine learning techniques. *Applied Soft Computing* 33:231–238. [doi:10.1016/j.asoc.2015.04.038](https://doi.org/10.1016/j.asoc.2015.04.038)
8. Hoodbhoy, Z. et al. (2019). Use of machine learning algorithms for prediction of fetal risk using cardiotocographic data. *International Journal of Applied and Basic Medical Research* 9(4):226–230. [doi:10.4103/ijabmr.IJABMR\_370\_18](https://doi.org/10.4103/ijabmr.IJABMR_370_18)
9. Zhao, Z. et al. (2019). DeepFHR: intelligent prediction of fetal acidemia using fetal heart rate signals based on convolutional neural network. *BMC Medical Informatics and Decision Making* 19:286. [doi:10.1186/s12911-019-1007-5](https://doi.org/10.1186/s12911-019-1007-5)
10. Subasi, A., Kadasa, B. and Kremic, E. (2020). Classification of the cardiotocogram data for anticipation of fetal risks using bagging ensemble classifier. *Procedia Computer Science* 168:34–39. [doi:10.1016/j.procs.2020.02.248](https://doi.org/10.1016/j.procs.2020.02.248)
11. Ogasawara, J. et al. (2021). Deep neural network-based classification of cardiotocograms outperformed conventional algorithms. *Scientific Reports* 11:13367. [doi:10.1038/s41598-021-92805-9](https://doi.org/10.1038/s41598-021-92805-9)
12. Mehbodniya, A. et al. (2022). Fetal health classification from cardiotocographic data using machine learning. *Expert Systems* 39(6):e12899. [doi:10.1111/exsy.12899](https://doi.org/10.1111/exsy.12899)
13. Hussain, N. M. et al. (2022). Accessing artificial intelligence for fetus health status using hybrid deep learning algorithm (AlexNet-SVM) on cardiotocographic data. *Sensors* 22(14):5103. [doi:10.3390/s22145103](https://doi.org/10.3390/s22145103)
14. Kuzu, A. and Santur, Y. (2023). Early diagnosis and classification of fetal health status from a fetal cardiotocography dataset using ensemble learning. *Diagnostics* 13(15):2471. [doi:10.3390/diagnostics13152471](https://doi.org/10.3390/diagnostics13152471)
15. Innab, N. et al. (2024). Automated approach for fetal and maternal health management using light gradient boosting model with SHAP explainable AI. *Frontiers in Public Health* 12:1462693. [doi:10.3389/fpubh.2024.1462693](https://doi.org/10.3389/fpubh.2024.1462693)
16. Nazli, I. et al. (2025). Early detection of fetal health conditions using machine learning for classifying imbalanced cardiotocographic data. *Diagnostics* 15(10):1250. [doi:10.3390/diagnostics15101250](https://doi.org/10.3390/diagnostics15101250)
17. Hawrami, Z. S. M., Cengiz, M. A. and Dünder, E. (2026). Addressing class imbalance in fetal health classification: rigorous benchmarking of multi-class resampling methods on cardiotocography data. *Diagnostics* 16(3):485. [doi:10.3390/diagnostics16030485](https://doi.org/10.3390/diagnostics16030485)
18. Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of KDD 2016*. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
19. Chawla, N. V. et al. (2002). SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research* 16:321–357. [doi:10.1613/jair.953](https://doi.org/10.1613/jair.953)
20. Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
