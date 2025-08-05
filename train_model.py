import pickle
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import time

# Load dữ liệu đã tối ưu
print("Loading optimized data...")
with open('data_optimized.pickle', 'rb') as f:
    data = pickle.load(f)

with open('scaler.pickle', 'rb') as f:
    scaler = pickle.load(f)

# Tách feature và label
features = []
labels = []

for feature, label in data:
    features.append(feature)
    labels.append(label)

print(f"Loaded {len(features)} samples")

# Chia train/validation/test (60/20/20)
X_temp, X_test, y_temp, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"Train set: {len(X_train)} samples")
print(f"Validation set: {len(X_val)} samples") 
print(f"Test set: {len(X_test)} samples")

print("\n=== LOGARITHMIC SEARCH FOR SOFT-MARGIN SVM ===")

# Tạo logarithmic scale từ 10^-1 đến 10^2 (0.1 đến 100)
log_C_values = np.logspace(-1, 2, 20)  # 20 điểm đều trên log scale
log_C_values = [round(c, 6) for c in log_C_values]  # Round để tránh floating errors

print(f"Logarithmic C values ({len(log_C_values)} points):")
print(f"  Range: {log_C_values[0]} -> {log_C_values[-1]}")
print(f"  Sample: {log_C_values[:5]} ... {log_C_values[-3:]}")

param_grid = [
    {
        'C': log_C_values,
        'kernel': ['linear']
    }
]

start_time = time.time()

# Logarithmic Grid Search
svm = SVC(random_state=42)
grid_search = GridSearchCV(
    svm, 
    param_grid, 
    cv=5,
    scoring='accuracy',
    n_jobs=2,  # Giảm n_jobs để tránh memory leak
    verbose=1
)

grid_search.fit(X_train, y_train)

search_time = time.time() - start_time
best_C = grid_search.best_params_['C']
best_score = grid_search.best_score_

print(f"Logarithmic search completed in {search_time:.2f} seconds")
print(f"Best C: {best_C}")
print(f"Best CV score: {best_score:.4f}")

# Lấy model tốt nhất
best_model = grid_search.best_estimator_

print(f"\n=== LOGARITHMIC SEARCH RESULTS ===")
print(f"Search method: Logarithmic only")
print(f"Search time: {search_time:.2f} seconds")
print(f"Values tested: {len(log_C_values)}")
print(f"FINAL BEST C: {best_C}")
print(f"FINAL BEST SCORE: {best_score:.4f}")

# Phân tích soft-margin SVM
print(f"\n=== SOFT-MARGIN SVM ANALYSIS ===")
print(f"Search method: Logarithmic")
print(f"Kernel: {best_model.kernel}")
print(f"Final C parameter: {best_model.C}")
print(f"Support vectors per class: {best_model.n_support_}")
print(f"Total support vectors: {sum(best_model.n_support_)}/{len(X_train)}")
print(f"Support vector ratio: {sum(best_model.n_support_)/len(X_train)*100:.1f}%")

# Phân tích ý nghĩa của C
C = best_model.C
if C < 0.1:
    print(f"C = {C} (rất nhỏ): Margin rất rộng, regularization mạnh")
elif C < 1:
    print(f"C = {C} (nhỏ): Margin rộng, regularization vừa phải")
elif C <= 10:
    print(f"C = {C} (vừa phải): Cân bằng tốt giữa bias và variance")
elif C <= 100:
    print(f"C = {C} (lớn): Margin hẹp, ít regularization")
else:
    print(f"C = {C} (rất lớn): Margin rất hẹp, gần như hard margin")

# Đánh giá trên validation set
val_predictions = best_model.predict(X_val)
val_accuracy = accuracy_score(y_val, val_predictions)
print(f"Validation accuracy: {val_accuracy:.4f}")

# Đánh giá trên test set
test_predictions = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_predictions)
print(f"Test accuracy: {test_accuracy:.4f}")

# Classification report
categories = ['Dog', 'Cat']
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, test_predictions, target_names=categories))

# Cross-validation score với model tốt nhất
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)
print(f"\n=== CROSS-VALIDATION SCORES ===")
print(f"CV Scores: {cv_scores}")
print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Lưu soft-margin SVM model
with open('soft_margin_model.sav', 'wb') as f:
    pickle.dump(best_model, f)

print("\nĐã lưu soft-margin SVM model vào 'soft_margin_model.sav'")

# Test visualization với một vài ảnh
print("\n=== SOFT-MARGIN SVM PREDICTIONS ===")
sample_indices = np.random.choice(len(X_test), 10, replace=False)

fig, axes = plt.subplots(2, 5, figsize=(20, 8))  # 2 hàng, 5 cột
axes = axes.ravel()

for i, idx in enumerate(sample_indices):
    # Lấy dữ liệu ảnh đã chuẩn hóa
    image_scaled = np.array(X_test[idx])
    
    # Denormalize ảnh để hiển thị (reverse StandardScaler)
    # Reshape về 2D để inverse transform
    image_denorm = scaler.inverse_transform(image_scaled.reshape(1, -1))
    # Reshape về ảnh gốc (64x64x3)
    image = image_denorm.reshape(64, 64, 3)
    
    # Clamp values to [0,1] range for display
    image = np.clip(image, 0, 1).astype(np.float32)
    
    # Dự đoán với soft-margin SVM
    prediction = best_model.predict([X_test[idx]])[0]
    actual = y_test[idx]
    
    # Decision function cho soft-margin (khoảng cách đến hyperplane)
    decision_score = best_model.decision_function([X_test[idx]])[0]
    
    # Hiển thị
    axes[i].imshow(image)
    color = 'green' if prediction == actual else 'red'
    axes[i].set_title(f'Pred: {categories[prediction]}\nActual: {categories[actual]}\nDecision: {decision_score:.2f}', 
                     color=color, fontsize=10)
    axes[i].axis('off')

plt.suptitle(f'Logarithmic Search Results - 10 Sample Predictions (C={best_C:.4f})', fontsize=16)
plt.tight_layout()
plt.savefig('logarithmic_predictions_10samples.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nLOGARITHMIC SOFT-MARGIN SVM RESULTS:")
print(f"Final C parameter: {best_C:.6f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Cross-validation Score: {cv_scores.mean():.4f}")
print(f"Support vectors: {sum(best_model.n_support_)}/{len(X_train)} ({sum(best_model.n_support_)/len(X_train)*100:.1f}%)")
print(f"Total search time: {search_time:.2f} seconds")
print(f"Values tested: {len(log_C_values)}")