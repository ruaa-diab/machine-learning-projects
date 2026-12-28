# Machine learning projects

Two prediction projects from my computer science degree at Birzeit University, written in Python with pandas and scikit-learn. The results are saved in the notebooks, so you can read them here without running anything.

| Project | Question | Best result on the test set |
|---|---|---|
| [Heart failure](heart-failure/heart_failure.ipynb) | Will this patient survive the follow-up period? | Logistic regression: 80% accuracy, 0.82 AUC |
| [Diabetes](diabetes/diabetes.ipynb) | Does this person have diabetes? | Tuned logistic regression: 77.3% accuracy |

For my deep learning work, see [fall detection](https://github.com/ruaa-diab/fall-detection).

## Heart failure

Records of 299 patients. I explored the data, then compared logistic regression with KNN on 60 patients the models hadn't seen.

| Model | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|
| Logistic regression | 80% | 93% | 56% | 0.82 |
| KNN (k=5) | 68% | 88% | 28% | 0.74 |

<img src="heart-failure/images/roc.png" width="480" alt="ROC curves: logistic regression 0.82, KNN 0.74">

Logistic regression wins, but it still misses 11 of the 25 deaths. It also uses the length of the follow-up, which nobody knows in advance, so the next step is training without it.

## Diabetes

642 rows with a lot wrong in them: numbers saved as text, duplicates, missing values, and "obese" spelled three ways. I cleaned it, put the preparation steps into pipelines, tuned the model with a grid search, and compared it with two others.

| Model | Training | Test | Cross-validation |
|---|---|---|---|
| Logistic regression, tuned | 75.9% | 77.3% | 76.3% |
| Logistic regression | 75.9% | 76.6% | 75.7% |
| SVM | 76.9% | 76.6% | 74.6% |
| Random forest | 100% | 73.4% | 72.6% |

<img src="diabetes/images/confusion.png" width="480" alt="Confusion matrix of the tuned model: 71 and 28 right, 16 and 13 wrong">

The random forest learned the training data by heart and did worst on new people. The simplest model did best.

## Running them

```bash
pip install -r requirements.txt
jupyter notebook
```

The heart failure notebook downloads its data from [UCI](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records). The diabetes file came from my course, so it isn't included.
