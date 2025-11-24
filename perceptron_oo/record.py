class Record:
    def __init__(self, input_values, actual_label):
        # create a tuple of values to represent x (that always starts with our bias value)
        self.attrs = (1,) + input_values 
        self.actual_label = actual_label
        self.predicted_label = None