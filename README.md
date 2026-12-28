# Machine learning projects

Four projects from my computer science degree at Birzeit University, written in Python with TensorFlow, scikit-learn and pandas. The results are saved in the notebooks, so you can read them here without running anything.

| Project | Question | Best result on the test set |
|---|---|---|
| [Pneumonia](pneumonia-xray-cnn/pneumonia_cnn.ipynb) (with Amal Alwahidi) | Does this chest X-ray show pneumonia? | CNN: 94.8% accuracy, 96.8% recall |
| [Crop recommendation](crop-recommendation/crop_recommendation.ipynb) | Which crop suits this soil and weather? | Decision tree: 98.4% average accuracy over 5 folds |
| [Heart failure](heart-failure/heart_failure.ipynb) | Will this patient survive the follow-up period? | Logistic regression: 80% accuracy, 0.82 AUC |
| [Diabetes](diabetes/diabetes.ipynb) | Does this person have diabetes? | Tuned logistic regression: 77.3% accuracy |

My graduation project is in its own repo: [fall detection](https://github.com/ruaa-diab/fall-detection).

## Pneumonia

Amal Alwahidi and I made this one together. We trained two convolutional networks on 4,077 chest X-rays, a small baseline and a deeper one, and tested them on 582 others.

| Model | Accuracy | Precision | Recall | Missed pneumonia |
|---|---|---|---|---|
| Baseline | 93.8% | 95.2% | 96.1% | 16 |
| Deeper model | 94.8% | 95.9% | 96.8% | 13 |

<img src="pneumonia-xray-cnn/images/deeper.png" width="480" alt="Confusion matrix of the deeper model: 154 and 398 right, 17 and 13 wrong">

The deeper model does better, but only by a few images, and it was starting to overfit by the last epochs. Early stopping would be the first thing to add.

## Crop recommendation

A decision tree that picks one of 22 crops from the soil and the weather. I checked it with 5-fold cross-validation, and the folds went from 97.3% to 99.8%.

<img src="crop-recommendation/images/importance.png" width="560" alt="Feature importance: rainfall first, then phosphorus and humidity">

Rainfall matters the most, while pH and temperature barely count. The data is very clean, with exactly 100 rows for each crop, so a real field would be harder.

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

The heart failure notebook downloads its data from [UCI](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records). The crop data is on [Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset); put the file next to the notebook as `crop_recommendation.csv`. The diabetes file and the X-ray images aren't included.
