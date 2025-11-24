# Homework4-Perceptrons

## Run
### OO Version
`python3 perceptron_oo/driver.py`

### DF Version
`python3 perceptron_df/driver.py`

## Report
### 1. How many iterations did you decide to train your model on?

While training showed a high prediction score with higher epochs, the final score was not as high as expected. I settled on 1000 epochs because it had the best final score ot the options 100, 1,000, 10,000, and 100,000
#### Test Scores
- 100 Epochs: 0.6826923076923077
- 1000 Epochs: 0.8028846153846154
- 10000 Epochs: 0.7067307692307693

### 2. What was the result of predicting and scoring sonar_test.csv?
|Epochs|Best Iteration|Best Score|Test Score|
|---|---|---|---|
|100|11|0.677|0.649|0.682
|1,000|708|0.831|0.802|
|10,000|9,786|0.903|0.706|
|100,000|9,7258|0.942|0.649|

### 3. When training our perceptron with different magnitudes of iterations, what happened as the number increased?

There was an overfitting problem. Prediction scores declined as training itterations increased.

### 4. Add in our time profiling context manager to both implementations.  What's the average time for a run using the OO implementation over 100 runs?  What about for the dataframe implementation?  One would assume the df version is faster but, how much faster?  What methods get the most out of being vectored and what doesn't?

_Note: These benchmarks were run on a backed potato_

The DF version was much faster.

|Epochs|OO Run Duration|DF Run Duration|
|---|---|---|
|100|1.01s|0.57s|
|1,000|3.03s|0.89s|
|10,000|31.37s|4.13s|
|100,000|282.26s|36.87s|

## Notes

### Notes on the Requirements
**Requirement**: _"Running sonar_training.csv through your model (with all weights set to 1 initially) should have a final score of 0.6346153846153846 after 100 iterations. - 0.68751- 10 points"_

**Note**: The weights of the final training itteration do in fact result in a score of 0.6346153846153846. However, the best score achieved in the 100 itterations was 0.6778846153846154

**Requirement**: _"Running sonar_training.csv through your model should have a final score of 0.6875 after 1000 iterations"_

**Note**: The weights of the final training itteration do in fact result in a score of 0.6875. However, the best score achieved in the 100 itterations was 0.8317307692307693

### General Notes
The internet says I'd get better results if I randomized the order of the records with each itteration/epoch. I tried that and noticed that it learned faster. But, I took it out since it was tangential to the original requirements and I didn't completely understand the reason behind it.

