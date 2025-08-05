import os
import numpy as np
import cv2
import pickle
import random
from sklearn.preprocessing import StandardScaler

# Đường dẫn tới thư mục ảnh
dir = r'C:\Users\QUAN\Videos\HCMUT\DSTT\BTL_SVM\SVM_applicaitions\src\main\ImageClassificationBySVM\PetImages'
categories = ['Dog', 'Cat']
data = []

# Hàm tiền xử lý ảnh nâng cao
def preprocess_image(img_path, target_size=(64, 64)):
    """
    Tiền xử lý ảnh với nhiều kỹ thuật để tăng độ chính xác
    """
    try:
        # Đọc ảnh
        img = cv2.imread(img_path)
        if img is None:
            return None
            
        # Resize với interpolation tốt hơn
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
        
        # Chuyển sang RGB (OpenCV mặc định là BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Chuẩn hóa pixel values về [0,1]
        img = img.astype(np.float32) / 255.0
        
        # Flatten thành vector
        img_vector = img.flatten()
        
        return img_vector
        
    except Exception as e:
        print(f"Lỗi xử lý ảnh {img_path}: {e}")
        return None

# Thu thập dữ liệu với kiểm tra chất lượng
print("Bắt đầu thu thập và xử lý dữ liệu...")

for category in categories:
    path = os.path.join(dir, category)
    label = categories.index(category)
    
    # Lấy danh sách ảnh và shuffle
    images = os.listdir(path)
    random.shuffle(images)
    
    processed_count = 0
    target_count = 2000  # Tăng số lượng ảnh
    
    print(f"\nXử lý category: {category}")
    
    for img in images:
        if processed_count >= target_count:
            break
            
        img_path = os.path.join(path, img)
        
        # Kiểm tra file hợp lệ
        if not img.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
            
        # Tiền xử lý ảnh
        processed_img = preprocess_image(img_path)
        
        if processed_img is not None:
            data.append([processed_img, label])
            processed_count += 1
            
            if processed_count % 500 == 0:
                print(f"Đã xử lý {processed_count}/{target_count} ảnh {category}")

print(f"\nTổng số ảnh đã thu thập: {len(data)}")

# Shuffle toàn bộ dữ liệu
random.shuffle(data)

# Tách features và labels để chuẩn hóa
features = [item[0] for item in data]
labels = [item[1] for item in data]

# Chuẩn hóa features (StandardScaler)
print("Đang chuẩn hóa dữ liệu...")
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Ghép lại dữ liệu đã chuẩn hóa
data_scaled = [[features_scaled[i], labels[i]] for i in range(len(data))]

# Lưu dữ liệu và scaler
with open('data_optimized.pickle', 'wb') as f:
    pickle.dump(data_scaled, f)

with open('scaler.pickle', 'wb') as f:
    pickle.dump(scaler, f)

print(f"Đã chuẩn bị và lưu {len(data_scaled)} ảnh vào 'data_optimized.pickle'")
print("Đã lưu scaler vào 'scaler.pickle'")