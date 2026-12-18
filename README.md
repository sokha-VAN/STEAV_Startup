# Startup Survival Prediction (STEAV_Startup)
**Fundamentals of Machine learning Course - Digital Business - Cambodia Academy of Digital Technology**

We tested five different classification models for Startup Success prediction, this project is very useful for invester who want to invest. it will help them prevent risky of fail startups .Logistic Regression as our final model because it provided the best overall performance based on our evaluation metrics.
___
## Content
- [1. Business Question](#1-business-question)
- [2. Dataset](#2-dataset)
- [3. How to Run the Notebooks](#3-how-to-run-the-notebooks)
- [4. How to Run the Demo App](#4-how-to-run-the-demo-app)
- [5. Team Members](#5-team-members)
- [6. Results Summary & Recommended Model](#6-results-summary--recommended-model)
- [7. Repo Structure](#7-repo-structure)
- [8. Limitations & Future Improvements](#8-limitations--future-improvements)
- [9. AI Tools Used](#9-ai-tools-used)
- [10. Team](#10-team)
- [11. Course Information](#11-course-information)
___

## 1. Business Question
**Can we predict whether an early-stage startup will survive (`1`: operating, acquired, or IPO) or close (`0`) based on its funding history, industry category, and location?**

Early-stage startup investing and accelerator screening carry high failure risk. This project trains and compares machine learning models to estimate startup survival likelihood so stakeholders can spot promising ventures earlier and manage closure risk.

---

## 2. Dataset
- **Dataset Source**: 
The Dataset used for this project is the [big_startup_secsees_dataset](https://www.kaggle.com/datasets/lolaosama/big-startup-secsees-dataset)
- **Source**: from [Kaggle](https://www.kaggle.com).
- **Shared Splits (`Data/processed/`):**
  - Training set: `11,881` startups (`8` raw input features)
  - Test set: `2,971` startups (`8` raw input features)
- **Target:** `1` = Survived vs. `0` = Closed

---

## 3. How to Run the Notebooks
1. **Clone the repository and install required packages:**
   ```bash
   git clone [https://github.com/sokha-VAN/STEAV_Startup.git](https://github.com/sokha-VAN/STEAV_Startup.git)
   cd STEAV_Startup
   pip install pandas numpy matplotlib scikit-learn joblib streamlithi
2. **Open and run the notebooks:**

   Open your notebook in Notebooks/ (such as Notebooks/Logistic_Regression_SENG_Chinging.ipynb) in Google Colab (via the Open in Colab badge at the top) or Jupyter Notebook / VS Code.

   Run all cells sequentially (Runtime -> Run all in Colab or Run All in Jupyter).

   Each notebook loads the shared splits from Data/processed/, applies preprocessing and hyperparameter tuning with 5-fold GridSearchCV (cv=5), evaluates on X_test / y_test against             Results/baseline_dummy.csv, generates visualizations and feature coefficients/importance, saves metrics to Results/<name>_<algorithm>.csv, and saves the trained model to Models/.
___
## 4. How to Run the Demo App
 1. Make sure the trained model artifact is available in Models/ (e.g., Models/SENG_Chinging_best_model.joblib).

 2. Run the Streamlit demo app from the root of the repository:
    ```bash
    streamlit run app/app.py

 3. Open the local URL shown in the terminal (usually http://localhost:8501), enter a startup's funding details, category, and location, and view the predicted survival outcome.
<img width="1880" height="952" alt="image" src="https://github.com/user-attachments/assets/2eaa5b2a-e2cb-41fe-87de-c5ef19f4dd05" />

___

## 5. Team Members
| Name | GitHub Username | Algorithm | Notebook | Shared Tasks |
| :--- | :--- | :--- | :--- | :--- |
| SENG Chinging | `@chingingseng8-png` | Logistic Regression | `Notebooks/Logistic_Regression_SENG_Chinging.ipynb` | `Train baseline, Comparison (Finalize, Model Trade-Offs & Business Recommendation)` |
| `Van Sokha` | `@sokha-VAN` | `Support Vector Classifier` | `Notebooks/Support_Vector_Classifier_VAN_Sokha.ipynb` | `EDA, Comparison (Setup workflow & Data/Results loading, Unified F1 Table & ROC/AUC Plots)` |
| `Songly Seakny` | `@seakny12` | `Multi-layer Perceptron` | `Notebooks/MLP_NeuralNetwork_SONGLY_seakny.ipynb` | `Splitting Data into Train & Test set, Comparison (Test F1-Score Comparison)` |
| `Lim Sopha` | `@limsopha94-bot` | `Random Forest` | `Notebooks/Random_Forest_LIM_Sopha.ipynb` | `Data Collection, Comparison (Overfitting & Generalization Analysis)` |
| `Veiy Soklinna` | `@Beanbean06` | `Decision Tree` | `Notebooks/decision_tree_Veiy_Soklinna.ipynb` | `Problem framing & Dataset verification, Data cleaning, Comparison (Computational Efficiency), Demo Creators ` |
___
## 6. Results Summary & Recommended Model
Models were evaluated on the shared test set (`2,971` rows) using **F1-Score** as the main metric alongside **Precision** and **Recall**, benchmarked against the `DummyClassifier` (`most_frequent`) baseline (`Test F1: 0.7408`, `Precision: 0.5884`, `Recall: 1.0000`).

### Key Findings & Model Comparison
* **Logistic Regression (Tuned via 5-Fold `GridSearchCV`, `C=0.1`, `solver='lbfgs'`, `class_weight=None`):**
  * Achieves **Test F1-Score: `0.7661`**, **Precision: `0.7100`**, and **Recall: `0.8318`**, outperforming the baseline F1 by **`+0.0252`**.
  * Shows virtually **no overfitting** (`Train F1: 0.7644` vs. `Test F1: 0.7661`, gap `-0.0017`), trains quickly, and provides clear feature coefficients showing how each feature pushes toward survival or closure.
* **Comparison Across Models & Trade-Offs:**
  * **Performance:** `LogisticRegression` edges out `RandomForest` (`0.7657` test F1). `RandomForest` achieves higher recall (`0.8799`) with lower precision (`0.6778`), while `DecisionTree` attains higher precision (`0.7542`).
  * **Overfitting:** `LogisticRegression` (`0.7644` train vs. `0.7661` test) and `MLPClassifier` (`0.7618` train vs. `0.7562` test) generalize consistently, whereas `SVC` shows a wider train-to-test drop (`0.7949` train vs. `0.7555` test, `+0.0394` gap).
  * **Speed & Explainability:** `LogisticRegression` is fast to train and easy to explain via feature weights/odds direction, whereas larger ensemble, kernel, or neural models (`RandomForest`, `SVC`, `MLPClassifier`, `DecisionTree`) take longer to tune or act more like black boxes.

### Recommended Model
**Logistic Regression** is recommended as the primary model because it achieves the highest test F1-score (`0.7661`), beats the baseline with no overfitting gap, trains rapidly, and is easy to explain to stakeholders. *(If missing surviving startups is far costlier than false positives, `RandomForest` can be considered as a high-recall alternative after weighing its slower training time.)*
___
## 7. Repo Structure
```
Directory structure:
└── sokha-van-steav_startup/
    ├── README.md
    ├── Requirements.txt
    ├── App/
    │   ├── demo_app_template.ipynb
    │   └── .gitkeep
    ├── Data/
    │   ├── .gitkeep
    │   ├── processed/
    │   │   ├── y_test.csv
    │   │   ├── y_train.csv
    │   │   └── .gitkeep
    │   └── raw/
    │       └── .gitkeep
    ├── Models/
    │   └── .gitkeep
    ├── Notebooks/
    │   └── .gitkeep
    ├── Results/
    │   ├── baseline_dummy.csv
    │   ├── Lim_Sopha_Random_Forest (2).csv
    │   ├── SENG_chinging_logistic_regression.csv
    │   ├── SonglySeakny_mlp_classifier.csv
    │   ├── VAN_Sokha_Support_Vector_Classifier.csv
    │   ├── Veiy_Soklinna_decision_tree.csv
    │   └── .gitkeep
    └── Slides/
        └── .gitkeep
```
___


## 8. Limitations & Future Improvements

### Limitations
 
- **Static snapshot bias:** A single Kaggle export captures past conditions at one point in time and may not reflect current market shifts or newer trends.
- **Potential data leakage or prep caveats:** Some cleaning steps in Part A (such as median imputation of `funding_total_usd`) were applied before the train/test split, which can slightly overstate generalization performance. The model notebooks themselves keep scaling and encoding inside a `Pipeline`.
- **Class imbalance or uneven coverage:** Underrepresented categories or sparse segments can make overall accuracy look stronger than minority-class or subgroup performance. Rare categories (fewer than 10 occurrences) are grouped or ignored.
- **Risk of overfitting to sample quirks:** Even after comparing models and picking the top performer, results remain tied to the specific train/test split and dataset structure.
- **Batch/offline workflow constraint:** Built for static dataset analysis rather than real-time streaming or live production pipelines.
- **Limited feature scope and default threshold:** Only funding, category, and location are used, and all models use the default 0.5 classification threshold.
 
### Future Improvements
 
- **Build leak-free validation pipelines:** Move scaling, imputation, and encoding strictly inside cross-validation folds or `Pipeline` objects (including the Part A cleaning steps) so evaluation metrics reflect unseen data more reliably.
- **Engineer domain-specific features:** Create interaction terms, ratios, or aggregated features (such as funding velocity, time between rounds, or funding per round) that capture real-world patterns better than raw columns alone.
- **Tune hyperparameters and decision thresholds:** Run systematic search (such as grid, random, or Bayesian tuning) and adjust classification thresholds to match business costs rather than relying on defaults.
- **Add automated retraining and drift checks:** Set up periodic re-evaluation with fresh data and monitor input feature shifts so performance does not quietly decay over time.
- **Package into a lightweight app or API:** Move the Gradio demo beyond Colab into a hosted web interface or prediction endpoint so non-technical users can test scenarios easily.
---
## 9. AI Tools Used
* **Gemini:** Used to write and debug `scikit-learn` pipeline, hyperparameter tuning, evaluation, and visualization code; explain model concepts and feature coefficients; draft presentation slide content; and structure this `README.md`.
___
## 10. Team
 
| Member | Contribution |
|---|---|
| **Veiy Soklinna** | Problem framing (A1), data cleaning (A3), Decision Tree |
| **Van Sokha** | Exploratory data analysis (A2), Support Vector Classifier |
| **Songly Seakny** | Train/test split (A4), MLP Neural Network |
| **Seng Chinging** | Baseline (A5), Logistic Regression |
| **Lim Sopha** | Random Forest |
___
## 11. Course Information
|**Field**|**Details**|
| :--- | :--- |
|**Institution**|Cambodia Academy of Digital Technology|
|**Course**|Fundamentals of Machine Learning|
|**Lecturer**|Mr. Him Kimlong|
|**Group**|Group 3 - Five members|
|**Project**|STARTUP Survival|
___
