

from perceptron import Perceptron
from record import Record
from utils import plot_scores

## Run Instruction 1
# x = (-1, 1) # input values
# actual_label = 0 # should be classified as a 0
# r = Record(x, actual_label) # make our Record object

# w = (-5,1,1) # weights 
# p = Perceptron(w) # Perceptron object 

# r.predicted_label = p.predict1(r)  #returns 0 because -7 is less than 0
# print(r.predicted_label)

## Run Instruction 2
# records = [
#     Record((-1, -1), 0),
#     Record((-5, -2.5), 0),
#     Record((-7.5, -7.5), 0),
#     Record((10, 7.5), 1),
#     Record((-2.5, 12.5), 0),
#     Record((5, 10), 1),
#     Record((5, 5), 1)
# ]
# model = Perceptron(weights=[-5, 1, 1])
# model.predict_many(records)
# score = (model.score(records))

# print("weights were...", model.weights) # prints "weights were... [-5, 1, 1]"
# model.update_all(records)
# print("weights are now...", model.weights) # prints "weights are now... [-6, 3.5, -11.5]"


# print("model now can accurately predict records[4]. Predict1 should be 0 and is:", model.predict_one(records[4]))

## Run Instruction 3
# records = [
#     Record((-1, -1), 0),
#     Record((-5, -2.5), 0),
#     Record((-7.5, -7.5), 0),
#     Record((10, 7.5), 1),
#     Record((-2.5, 12.5), 0),
#     Record((5, 10), 1),
#     Record((5, 5), 1)
# ]
# model = Perceptron(weights=[-5, 1, 1])
# model.predict_many(records)
# score1 = (model.score(records))

# print("weights were...", model.weights) # prints "weights were... [-5, 1, 1]"
# model.update_all(records)
# print("weights are now...", model.weights) # prints "weights are now... [-6, 3.5, -11.5]"

# model.predict_many(records)
# score2 = (model.score(records))

# print("score was", score1, "and is now", score2)

## Run Instruction 4
records = [
    Record((-1, -1), 0),
    Record((-5, -2.5), 0),
    Record((-7.5, -7.5), 0),
    Record((10, 7.5), 1),
    Record((-2.5, 12.5), 0),
    Record((5, 10), 1),
    Record((5, 5), 1)
]
model = Perceptron(weights=[-5, 1, 1])
model.train_model(records, 5)

scores = []
for i, score in model.train_model(records, 5):
    scores.append(score)
    print("Iteration", i, "score:", score)

plot_scores(scores, 5)