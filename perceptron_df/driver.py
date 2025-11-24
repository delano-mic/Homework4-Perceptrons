import os
import perceptron
import pandas as pd

TRAINING_ITTERATIONS = 100

def get_data_path(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, '..', 'data', filename)

def train_model(should_plot: bool = False):
    training_data = pd.read_csv(get_data_path('sonar_training.csv'))
    # Map Class to 0/1 labels
    training_data['Class'] = training_data['Class'].map({'Mine': 0, 'Rock': 1})
    
    # Add leading 1
    training_data.insert(0, 'Bias', 1)
    
    training_data['Predicted Label'] = -1 # Add an additional column for predicted labels
    
    # Initialize weights as a single column DataFrame
    feature_cols = training_data.columns[:-2] # Exclude Class and Predicted Label
    weights = pd.DataFrame([1.0] * len(feature_cols), index=feature_cols, columns=['weight'])

    itt = TRAINING_ITTERATIONS

    scores = []
    max_score = 0
    best_iteration = None
    best_weights = None 

    for i, score in perceptron.train_model(training_data, weights, itt):
        scores.append(score)
        print("Iteration", i, "score:", score, "max_score:", max_score, "best_itteration:", best_iteration)
        if score > max_score:
            max_score = score
            best_iteration = i
            best_weights = weights.copy() # Save the best weights

    ## This is crucialll important. Originally, I was getting training scores > 90% 
    # but, test scores below 70%. It turned out that I was not saving the best weights 
    # and was only taking the final weights from training. This was particulalry 
    # problematic given how volatile scores from training runs were.
    if best_weights is not None:
        weights = best_weights # Restore best weights
        print(f"Restoring best weights from iteration {best_iteration} with score {max_score}")

    return weights

if __name__ == "__main__":
    weights = train_model()