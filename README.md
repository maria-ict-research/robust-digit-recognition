
# Robust Digit Recognition

AI4BD Student Research Intern Assessment - Research-to-Implementation

## 1. Research Question

How can a lightweight machine learning model improve handwritten digit recognition under noisy input conditions?

## 2. Research Hypothesis

Training with noise-augmented data can improve model robustness against noisy images while maintaining clean-image performance.

## 3. Dataset

We used the Scikit-learn Digits dataset.

- Total samples: 1,797
- Image dimensions: 8 × 8 pixels
- Number of classes: 10 (digits 0–9)
- Pixel values normalized to [0, 1].

Dataset source:
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

## 4. Experimental Setup

The dataset was divided using stratified splitting:

- Training: 60% (1,077 samples)
- Validation: 20% (360 samples)
- Testing: 20% (360 samples)
- Random seed: 42

Gaussian noise was added to images using:

- Mean: 0
- Standard deviation: 0.20
- Pixel values clipped to [0, 1].

The same noisy validation and test images were used for both models.

## 5. Baseline Model

Logistic Regression was used as the baseline classifier.

Configuration:
- max_iter = 1000
- random_state = 42

## 6. Proposed Method

Noise Data Augmentation

The training data was augmented with Gaussian noise to help the model learn more robust representations.

The baseline and proposed models were evaluated on the same clean and noisy validation/test data.

## 7. Experimental Results

### Validation Results

| Evaluation | Baseline | Proposed |
|---|---:|---:|
| Clean Accuracy | 97.22% | 97.50% |
| Noisy Accuracy | 91.39% | 93.33% |

### Final Test Results

| Evaluation | Baseline | Proposed |
|---|---:|---:|
| Clean Accuracy | 95.56% | 95.56% |
| Noisy Accuracy | 92.22% | 93.33% |

The proposed method improved noisy test accuracy by 1.11 percentage points while maintaining the same clean test accuracy.

## 8. Validation Case Analysis

Three validation cases were inspected:

| Case ID | True Digit | Predicted Digit | Confidence | Result |
|---|---:|---:|---:|---|
| 77 | 2 | 7 | 0.5288 | Incorrect |
| 1 | 1 | 1 | 0.9928 | Correct |
| 7 | 7 | 7 | 0.9838 | Correct |

Case 77 demonstrates a classification error despite a confidence score above the selected threshold.

## 9. Confidence-Based Decision

The inference component returns:

- Predicted digit
- Confidence score
- ACCEPT or REVIEW decision

Selected confidence threshold: 0.4994

Validation analysis:
- Accepted cases: 337
- Review cases: 23
- Incorrect accepted cases: 16

## 10. Inference Tests

- Normal prediction: digit 1, confidence 0.9974, ACCEPT.
- Uncertain prediction: digit 7, confidence 0.4671, REVIEW.
- Invalid input: incorrect image shape handled with an error message.

## 11. Performance

Mean inference latency: 0.316 ms per image.

The experiment was executed locally on CPU.

## 12. Limitations

- The dataset contains small 8 × 8 images.
- Only one dataset was evaluated.
- Only Gaussian noise was investigated.
- The proposed method produced a modest improvement.
- Some incorrect predictions were still accepted.
- The selected threshold may not generalize to other datasets.
- Performance on real-world handwriting remains untested.

## 13. Research Reference

Wang, J., Wu, Z., Lu, M., & Ai, J. (2024).
An Empirical Study on the Effect of Training Data Perturbations on Neural Network Robustness.
Sensors, 24(15), 4874.

https://doi.org/10.3390/s24154874

This paper investigates how training-data perturbations, including Gaussian noise, affect model robustness. It provides conceptual motivation for the noise augmentation experiment in this project. The paper uses different datasets and neural network architectures; this project does not reproduce its experiments.

## 14. How to Run

Install dependencies:

```bash
py -m pip install -r requirements.txt

## AI Use Disclosure

AI tools were used to assist with code generation, implementation guidance, debugging, and documentation. The project was executed locally, and the reported experimental results were obtained from the local execution.
