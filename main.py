
import time
import numpy as np

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =====================================
# 1. SETTINGS
# =====================================

SEED = 42
NOISE_STD = 0.20
TARGET_ACCEPTED_ACCURACY = 0.95


# =====================================
# 2. ADD GAUSSIAN NOISE
# =====================================

def add_noise(X, seed=42):

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=NOISE_STD,
        size=X.shape
    )

    noisy_data = X + noise

    return np.clip(noisy_data, 0.0, 1.0)


# =====================================
# 3. LOAD DATASET
# =====================================

digits = load_digits()

X = digits.images.astype(float) / 16.0

# Convert 8x8 images into 64 features
X = X.reshape(len(X), 64)

y = digits.target

# Original row index as case ID
case_ids = np.arange(len(y))


# =====================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# =====================================

trainval_ids, test_ids = train_test_split(
    case_ids,
    test_size=0.20,
    stratify=y,
    random_state=SEED
)

train_ids, val_ids = train_test_split(
    trainval_ids,
    test_size=0.25,
    stratify=y[trainval_ids],
    random_state=SEED
)

train_ids = np.sort(train_ids)
val_ids = np.sort(val_ids)
test_ids = np.sort(test_ids)

X_train = X[train_ids]
y_train = y[train_ids]

X_val = X[val_ids]
y_val = y[val_ids]

X_test = X[test_ids]
y_test = y[test_ids]

print("Dataset loaded successfully!")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))


# =====================================
# 5. CREATE NOISY VALIDATION AND TEST
# =====================================

X_val_noisy = add_noise(X_val, seed=42)

X_test_noisy = add_noise(X_test, seed=42)


# =====================================
# 6. BASELINE MODEL
# =====================================

baseline = LogisticRegression(
    max_iter=1000,
    random_state=42
)

baseline.fit(X_train, y_train)

print("\nBaseline model trained!")


# =====================================
# 7. PROPOSED MODEL
# NOISE DATA AUGMENTATION
# =====================================

X_train_noisy = add_noise(X_train, seed=42)

X_augmented = np.vstack([
    X_train,
    X_train_noisy
])

y_augmented = np.concatenate([
    y_train,
    y_train
])

proposed = LogisticRegression(
    max_iter=1000,
    random_state=42
)

proposed.fit(X_augmented, y_augmented)

print("Proposed model trained!")


# =====================================
# 8. VALIDATION EVALUATION
# =====================================

baseline_val_clean = accuracy_score(
    y_val,
    baseline.predict(X_val)
)

baseline_val_noisy = accuracy_score(
    y_val,
    baseline.predict(X_val_noisy)
)

proposed_val_clean = accuracy_score(
    y_val,
    proposed.predict(X_val)
)

proposed_val_noisy = accuracy_score(
    y_val,
    proposed.predict(X_val_noisy)
)

print("\n===== VALIDATION RESULTS =====")

print("Baseline Clean:", baseline_val_clean)
print("Baseline Noisy:", baseline_val_noisy)

print("Proposed Clean:", proposed_val_clean)
print("Proposed Noisy:", proposed_val_noisy)


# =====================================
# 9. SELECT REVIEW THRESHOLD
# VALIDATION DATA ONLY
# =====================================

val_probabilities = proposed.predict_proba(
    X_val_noisy
)

val_predictions = proposed.predict(
    X_val_noisy
)

confidence = val_probabilities.max(axis=1)

thresholds = np.unique(
    np.concatenate(([0.0], confidence, [1.0]))
)

best_threshold = None
best_accuracy = -1
best_coverage = -1

for threshold in thresholds:

    accepted = confidence >= threshold

    if accepted.sum() == 0:
        continue

    accepted_accuracy = accuracy_score(
        y_val[accepted],
        val_predictions[accepted]
    )

    coverage = accepted.sum() / len(y_val)

    if accepted_accuracy >= TARGET_ACCEPTED_ACCURACY:

        if coverage > best_coverage:

            best_coverage = coverage
            best_threshold = threshold
            best_accuracy = accepted_accuracy


# If target is not achieved, choose best observed
# accepted accuracy on validation data.

if best_threshold is None:

    for threshold in thresholds:

        accepted = confidence >= threshold

        if accepted.sum() == 0:
            continue

        accepted_accuracy = accuracy_score(
            y_val[accepted],
            val_predictions[accepted]
        )

        coverage = accepted.sum() / len(y_val)

        if (
            accepted_accuracy > best_accuracy
            or (
                accepted_accuracy == best_accuracy
                and coverage > best_coverage
            )
        ):

            best_accuracy = accepted_accuracy
            best_coverage = coverage
            best_threshold = threshold

print("\nSelected Threshold:", best_threshold)


# =====================================
# 10. FINAL TEST EVALUATION
# =====================================

baseline_test_clean = accuracy_score(
    y_test,
    baseline.predict(X_test)
)

baseline_test_noisy = accuracy_score(
    y_test,
    baseline.predict(X_test_noisy)
)

proposed_test_clean = accuracy_score(
    y_test,
    proposed.predict(X_test)
)

proposed_test_noisy = accuracy_score(
    y_test,
    proposed.predict(X_test_noisy)
)

print("\n===== FINAL TEST RESULTS =====")

print("Baseline Test Clean:", baseline_test_clean)
print("Baseline Test Noisy:", baseline_test_noisy)

print("Proposed Test Clean:", proposed_test_clean)
print("Proposed Test Noisy:", proposed_test_noisy)


# =====================================
# 11. FAILURE ANALYSIS
# =====================================

print("\n===== THREE VALIDATION CASES =====")

errors = np.where(
    val_predictions != y_val
)[0]

correct = np.where(
    val_predictions == y_val
)[0]

selected_cases = []

if len(errors) > 0:
    selected_cases.append(errors[0])

for index in correct:

    if index not in selected_cases:
        selected_cases.append(index)

    if len(selected_cases) == 3:
        break

for index in selected_cases[:3]:

    print(
        "Case ID:", val_ids[index],
        "| True:", y_val[index],
        "| Predicted:", val_predictions[index],
        "| Confidence:", round(confidence[index], 4),
        "| Correct:", val_predictions[index] == y_val[index]
    )


# =====================================
# 12. REVIEW ANALYSIS
# =====================================

accepted = confidence >= best_threshold

review_count = np.sum(~accepted)

accepted_count = np.sum(accepted)

accepted_errors = np.sum(
    val_predictions[accepted] != y_val[accepted]
)

print("\n===== REVIEW ANALYSIS =====")

print("Threshold:", best_threshold)

print("Accepted cases:", accepted_count)

print("Review cases:", review_count)

print("Incorrect accepted cases:", accepted_errors)


# =====================================
# 13. REUSABLE INFERENCE FUNCTION
# =====================================

def predict_digit(image, model=proposed):

    image = np.asarray(image, dtype=float)

    if image.shape != (8, 8):

        raise ValueError(
            "Input image must have shape 8x8"
        )

    if not np.isfinite(image).all():

        raise ValueError(
            "Input must contain finite numbers"
        )

    if image.min() < 0 or image.max() > 1:

        raise ValueError(
            "Image must be normalized between 0 and 1"
        )

    features = image.reshape(1, 64)

    probabilities = model.predict_proba(features)[0]

    digit = int(
        model.classes_[np.argmax(probabilities)]
    )

    confidence_score = float(
        np.max(probabilities)
    )

    if confidence_score >= best_threshold:

        decision = "ACCEPT"

    else:

        decision = "REVIEW"

    return {
        "digit": digit,
        "confidence": confidence_score,
        "decision": decision
    }


# =====================================
# 14. NORMAL PREDICTION
# =====================================

normal_image = X_val[0].reshape(8, 8)

print("\n===== NORMAL PREDICTION =====")

print(
    predict_digit(normal_image)
)


# =====================================
# 15. REVIEW EXAMPLE
# =====================================

review_indices = np.where(
    confidence < best_threshold
)[0]

print("\n===== REVIEW EXAMPLE =====")

if len(review_indices) > 0:

    index = review_indices[0]

    review_image = X_val_noisy[index].reshape(8, 8)

    print(
        predict_digit(review_image)
    )

else:

    print(
        "No REVIEW case found in validation data."
    )


# =====================================
# 16. INVALID INPUT TEST
# =====================================

print("\n===== INVALID INPUT TEST =====")

try:

    invalid_image = np.zeros((7, 7))

    predict_digit(invalid_image)

except ValueError as error:

    print("Invalid input handled:", error)


# =====================================
# 17. LATENCY EVALUATION
# =====================================

# Warm-up
predict_digit(
    X_val[0].reshape(8, 8)
)

times = []

for image in X_val[:20]:

    image = image.reshape(8, 8)

    start = time.perf_counter()

    predict_digit(image)

    end = time.perf_counter()

    elapsed_ms = (end - start) * 1000

    times.append(elapsed_ms)

mean_latency = np.mean(times)

print("\n===== LATENCY =====")

print(
    "Mean latency:",
    round(mean_latency, 4),
    "ms/image"
)


# =====================================
# 18. FINAL SUMMARY
# =====================================

print("\n===== ASSESSMENT COMPLETED =====")

print("Research method: Noise Data Augmentation")

print("Baseline noisy accuracy:", baseline_test_noisy)

print("Proposed noisy accuracy:", proposed_test_noisy)

print("Mean latency:", round(mean_latency, 4), "ms/image")
