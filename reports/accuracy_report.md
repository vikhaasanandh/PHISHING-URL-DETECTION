# Phishing URL Classifier — Accuracy & Evaluation Report

- **Dataset**: UCI PhiUSIIL Phishing URL Dataset (`235,795` URLs; 80/20 stratified split -> `188,636` train / `47,159` test)
- **Label Mapping**: `1 = Phishing`, `0 = Safe`
- **Best Benchmark Classifier**: `HistGradientBoosting`

## 1. Benchmark Model Comparison (All 44 DSA String Features)

| Model | Accuracy | Precision | Recall | F1_Score | ROC_AUC | CV_5Fold_Acc | Train_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HistGradientBoosting | 0.99813 | 0.99975 | 0.99589 | 0.99782 | 0.99869 | 0.99797 +/- 0.00010 | 2.35 |
| Random Forest | 0.99809 | 0.99965 | 0.99589 | 0.99777 | 0.99882 | 0.99792 +/- 0.00011 | 7.25 |
| Logistic Regression | 0.99809 | 0.9998 | 0.99574 | 0.99777 | 0.99876 | 0.99786 +/- 0.00018 | 0.49 |
| Decision Tree | 0.99779 | 0.99945 | 0.99539 | 0.99742 | 0.99789 | 0.99779 +/- 0.00012 | 1.1 |

## 2. Detailed Classification Report (`HistGradientBoosting`)

```text
precision    recall  f1-score   support

    Safe (0)    0.99693   0.99981   0.99837     26970
Phishing (1)    0.99975   0.99589   0.99782     20189

    accuracy                        0.99813     47159
   macro avg    0.99834   0.99785   0.99809     47159
weighted avg    0.99814   0.99813   0.99813     47159
```

- **Confusion Matrix**: True Negatives (Safe) = `26,965`, False Positives = `5`, False Negatives = `83`, True Positives (Phishing) = `20,106`

## 3. Dataset Bias Observation & Generalizable Model

In the UCI PhiUSIIL dataset, 100% of Safe URLs are root homepages over HTTPS (`path_length = 0`, `num_slashes = 2`, `is_https = 1`) and 99.99% include a `www.` prefix. To avoid false positives on legitimate deep URLs or apex domains (e.g., `https://docs.example.org/guide`), we also trained and evaluated a **17-feature `www.`-normalized Domain-Lexical + Attack-Signal model** excluding those collection artifacts.

| Model | Accuracy | Precision | Recall | F1_Score | ROC_AUC | CV_5Fold_Acc | Train_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.81556 | 0.89704 | 0.64297 | 0.74905 | 0.84402 | N/A | 4.85 |
| HistGradientBoosting | 0.81497 | 0.90111 | 0.63777 | 0.74691 | 0.84634 | N/A | 1.8 |
| Decision Tree | 0.80638 | 0.9149 | 0.60389 | 0.72755 | 0.81649 | N/A | 0.43 |
| Logistic Regression | 0.7955 | 0.89198 | 0.59428 | 0.71332 | 0.81679 | N/A | 0.44 |

## 4. Real-World URL Generalization Check

| URL | Expected | Full_Model_Pred | Full_Phish_Prob | Robust_Model_Pred | Robust_Phish_Prob |
| --- | --- | --- | --- | --- | --- |
| https://www.example.com | Safe | Safe | 0.001 | Safe | 0.2156 |
| https://www.example.com/search?q=phishing+detection | Safe | Phishing | 1.0 | Safe | 0.2156 |
| https://portal.example.org/app/session?lang=en | Safe | Phishing | 1.0 | Safe | 0.2147 |
| https://docs.example.net/reference/guide | Safe | Phishing | 1.0 | Safe | 0.2081 |
| http://example.com | Safe | Phishing | 1.0 | Safe | 0.2156 |
| http://192.168.1.10/account/login.php | Phishing | Phishing | 1.0 | Phishing | 0.9999 |
| https://verify-account.secure-login-update.xyz/auth?cmd=login | Phishing | Phishing | 1.0 | Phishing | 0.997 |
| http://account-verify.support-check.tk/signin | Phishing | Phishing | 1.0 | Phishing | 0.9948 |
| http://login-check.site//verify%20account@example.tk | Phishing | Phishing | 1.0 | Phishing | 0.9446 |

## 5. Generated Visualizations

- `reports/figures/feature_comparison.png`
- `reports/figures/domain_age_comparison.png`
- `reports/figures/model_evaluation.png`
- `reports/figures/feature_importance.png`