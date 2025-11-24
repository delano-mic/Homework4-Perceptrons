import pandas as pd
import numpy as np

LABEL_COLUMN = 'Class'
PREDICTED_LABEL_COLUMN = 'Predicted Label'

def predict_many(features_rows: np.ndarray, weights_column: np.ndarray, predictions_buffer: np.ndarray):
    """

    Predict assign the predicted_label attr in each record to the result of calling predict1 

    param features_row: An array of features
    param weights_column: An array of weights
    param predictions_buffer: a numpy array to store predictions

    """
    # Vectorized prediction using features_rows dot weights_column
    scores = np.dot(features_rows, weights_column)
    # Threshold > 0 -> 1, else 0
    predictions_buffer[:] = (scores > 0).astype(int) #[:] Thank you gemini

def calculate_score(actual_labels: np.ndarray, prediction_labels: np.ndarray):
    """
    Calculates the prediction accuracy

    param actual_labels: an array of actual labels
    param prediction_labels: an array of predicted label

    returns: The predictive accuracy (proportion of correct predictions)

    """
    return np.mean(actual_labels == prediction_labels)

def update_single(features_row: np.ndarray, actual: int, predicted: int, weights_column: np.ndarray):
    """
    Updates the perceptron weights for errors

    param features_row: A numpy array of features
    param actual: The actual label
    param predicted: The predicted label
    param weights_column: A numpy array of weights

    returns: None (mutates the weights attr)

    """
    # An error is anything that's not zer since a correct prediction would always = zero
    error = actual - predicted
    weights_column += error * features_row

def update_all(features_row: np.ndarray, actuals: np.ndarray, predictions: np.ndarray, weights_column: np.ndarray):
    """
    Iterates through a list of records. 

    Calls update_single on any record where prediction and actual label do not match

    param features_row: A numpy array of feature records
    param actuals: An array of actual labels
    param predictions: An array of predicted labels
    param weights_column: A array of weights

    returns: None (updates the weights attr)
    """
    for i in range(len(features_row)):
        if actuals[i] != predictions[i]:
            update_single(features_row[i], actuals[i], predictions[i], weights_column)

def train_model(records: pd.DataFrame, weights: pd.DataFrame, iterations: int):
    """
    Repeatedly calls predict_many, then score, then update_all for a number of iterations

    param records: A pandas DataFrame of records where each row corresponds to a record
    param weights: A pandas DataFrame where each row corresponds to the attribute_n in the row of the record
    param iterations: the number of times to repeat this process. The epoch.

    """
    # 'Class' and 'Predicted Label' are in the last 2 indexes
    cols_to_exclude = [LABEL_COLUMN, PREDICTED_LABEL_COLUMN]
    feature_cols = [c for c in records.columns if c not in cols_to_exclude]
    
    feature_matrix = records[feature_cols].values
    labels = records[LABEL_COLUMN].values
    _weights = weights.iloc[:, 0].values # (M,)
    
    for i in range(iterations):
        predictions = np.zeros(len(labels), dtype=int)
        predict_many(feature_matrix, _weights, predictions)
        
        if i % 10 == 0:
             print(f"DEBUG: Iter {i} Weights Sum: {np.sum(_weights):.4f} Preds Sum: {np.sum(predictions)}")
             
        # Score
        current_score = calculate_score(labels, predictions)
        yield i, current_score
        
        # Update All
        update_all(feature_matrix, labels, predictions, _weights)