# ACOUSTIC_SIDE_CHAIN_ATTACK

A controlled research project comparing machine-learning models for classifying keyboard keystrokes from acoustic signals.

## Classification tasks

- **Binary:** keys A and L
- **Five-class:** keys A, L, M, N, and O

## Models compared

SVM, K-Nearest Neighbors, Decision Tree, Perceptron, Logistic Regression, Naive Bayes, Random Forest, Neural Network, and 2D CNN.

## Reported results

| Task | Best reported model | Accuracy |
|---|---|---:|
| Binary | 2D CNN | 83.33% |
| Five-class | 2D CNN | 89.60% |

The report notes that CNN accuracy varied between training runs. Results depend on the dataset and experiment setup and are not a guarantee of performance on other recordings.

## Scope

This project studies acoustic keystroke classification in a controlled setting. Use recordings collected with permission. It is not a general-purpose acoustic attack detector.

## Setup

Add the exact install and run instructions after confirming the project files and dependencies. Do not upload private or unconsented audio recordings.
