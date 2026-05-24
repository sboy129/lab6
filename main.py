import cv2
import os
import numpy as np

# =====================================
# HÀM TÍNH HISTOGRAM
# =====================================

def get_histogram(path):

    img = cv2.imread(path, 0)

    if img is None:
        return None

    # histogram
    hist = cv2.calcHist([img], [0], None, [256], [0,256])

    # normalize
    cv2.normalize(hist, hist)

    return hist


# =====================================
# QUERY IMAGE
# =====================================

query_path = "query.jpg"

query_hist = get_histogram(query_path)

# =====================================
# DATABASE
# =====================================

folder = "images"

best_score = 999999
best_image = ""

# =====================================
# DUYỆT ẢNH
# =====================================

for file in os.listdir(folder):

    path = os.path.join(folder, file)

    hist = get_histogram(path)

    if hist is None:
        continue

    # =====================================
    # TÍNH KHOẢNG CÁCH EUCLIDEAN
    # =====================================

    distance = np.linalg.norm(query_hist - hist)

    print(file, ":", distance)

    # càng nhỏ càng giống
    if distance < best_score:

        best_score = distance
        best_image = path


# =====================================
# KẾT QUẢ
# =====================================

print("\nẢnh giống nhất:")
print(best_image)

print("Khoảng cách:")
print(best_score)