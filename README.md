# Amazon Review Classification & Clustering

Text classification and clustering of Amazon product reviews using Python and scikit-learn. Final project for COSC 74 (Machine Learning) at Dartmouth.

## What it does
- **Classification:** predicts whether a review is good or bad at four rating cutoffs, and predicts the exact 1-5 star rating, from 29,000 reviews.
- **Clustering:** tests whether review text alone can separate 4,500 unlabeled reviews by product category (6 categories).

## Methods
- TF-IDF text features (plus review length, verified purchase and vote counts)
- Logistic Regression, Linear SVM and Naive Bayes
- 5-fold cross-validation to tune hyperparameters
- K-Means clustering on TF-IDF features reduced with SVD

## Results
- Binary classification: best cross-validated macro F1 of 0.80 to 0.87 depending on the cutoff, with AUC around 0.93.
- 5-class rating prediction: macro F1 of about 0.60.
- Clustering: cosine silhouette score of 0.64. The clusters only partly match the true categories (Adjusted Rand Index of 0.12), and music/CD reviews separated most cleanly.

## Files
- `Amazon_Code.ipynb`: full code and outputs
- `Amazon_Report.pdf`: written report
- `predictions.csv`: model predictions on the 4,500 test reviews

The dataset is not included.
