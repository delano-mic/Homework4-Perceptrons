import os
from utils import make_records, plot_scores
from perceptron import Perceptron

TRAINING_ITTERATIONS = 100

def get_data_path(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, '..', 'data', filename)

def train_model(should_plot: bool = False):
    training_data = make_records(get_data_path('sonar_training.csv'))
    weights = [1,] * (len(training_data[0].attrs)) # Use the first record to determine how many weights we need
    model = Perceptron(weights)
    itt = TRAINING_ITTERATIONS

    scores = []
    max_score = 0
    best_iteration = None
    best_weights = None 

    for i, score in model.train_model(training_data, itt):
        scores.append(score)
        print("Iteration", i, "score:", score, "max_score:", max_score, "best_itteration:", best_iteration)
        if score > max_score:
            max_score = score
            best_iteration = i
            best_weights = list(model.weights) # Save the best weights

    ## This is crucialll important. Originally, I was getting training scores > 90% 
    # but, test scores below 70%. It turned out that I was not saving the best weights 
    # and was only taking the final weights from training. This was particulalry 
    # problematic given how volatile scores from training runs were.
    if best_weights:
        model.weights = best_weights # Restore best weights
        print(f"Restoring best weights from iteration {best_iteration} with score {max_score}")

    if should_plot:
        plot_scores(scores, itt)

    return model

def test_model(perceptron: Perceptron):
    test_data = make_records(get_data_path('sonar_test.csv'))
    perceptron.predict_many(test_data)
    return perceptron.score(test_data)

if __name__ == "__main__":
    model = train_model()
    score = test_model(model)
    print("Test score:", score)