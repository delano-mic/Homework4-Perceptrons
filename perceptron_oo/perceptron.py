class Perceptron:
    def __init__(self, weights):
        self.weights = weights

    def predict_one(self, record):
        """
        Predict the class of a single Record object.

        Uses the Record's attrs field and the weights in the Perceptron to calculate a weighted sum. Then returns 1 if that sum is greater than 0. Else 0

        param record: An object of Record 

        returns: The predicted output (0 or 1).
        """

        if len(self.weights) != len(record.attrs):
            raise ValueError("Weights and record attributes must be the same length.")

        total = 0 # This is oiur weighted sum
        for attr, weight in zip(record.attrs, self.weights):
            total += attr * weight

        

        if total > 0:
            record.predicted_label = 1
        else:
            record.predicted_label = 0

        return record.predicted_label

    def predict_many(self, records):
        """
        Predict assign the predicted_label attr in each record to the result of calling predict_one 

        Param records: a list of Record objects

        """
        for record in records:
            self.predict_one(record)

    def score(self, records):
        """
        Calculates the prediction accuracy for a list of sample input/output pairs.

        param records: a list of record objects.

        returns: The predictive accuracy, the proportion of correct predictions

        """
        correct_predictions = 0
        for record in records:
            if record.actual_label == record.predicted_label:
                correct_predictions += 1
        return correct_predictions / len(records)

    def update_single(self, record):
        """
        Updates the perceptron weights

        param record: An object of record

        returns: None, updates the input weights

        """
        for i, (attr, weight) in enumerate(zip(record.attrs, self.weights)):
            self.weights[i] = weight + (record.actual_label - record.predicted_label) * attr

    def update_all(self, records):
        """
        Iterates through a list of records. 

        Calls update_single on any record where prediction and actual label do not match
        

        param records: An list of Record objects

        returns: None, updates the input weights
        """
        for record in records:
            if record.actual_label != record.predicted_label:
                self.update_single(record)

    def train_model(self, records, iterations):
        """
        Repeatedly calls predict_many, then score, then update_all for a number of iterations

        param records: An list of Record objects

        param iterations: the number of times to repeat this process

        """
        for i in range(iterations):
            self.predict_many(records)
            score = self.score(records)
            yield i, score # Yeild for logging purposes
            self.update_all(records)