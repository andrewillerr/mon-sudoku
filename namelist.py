import numpy as np
import time
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import copy
import tracemalloc # <-- นำเข้า tracemalloc (ยังคงไว้เพื่อวัด Memory)

# ==========================================
# 1. การเตรียมข้อมูล (Data Preparation & Features)
# ==========================================

def get_row_col_box_features(board, r, c):
    """
    สร้าง Features สำหรับ 1 ช่อง โดยนับว่าเลข 1-9 ปรากฏในแถว หลัก และกล่อง 3x3 อย่างละกี่ครั้ง
    (เป็นฟีเจอร์พื้นฐานสำหรับโมเดล ML ในงานวิจัยนี้)
    """
    features = np.zeros(27) # 9 สำหรับ row, 9 สำหรับ col, 9 สำหรับ box
    
    # Row features
    for val in board[r, :]:
        if val != 0: features[val-1] += 1
            
    # Col features
    for val in board[:, c]:
        if val != 0: features[9 + val-1] += 1
            
    # Box features
    box_r, box_c = (r // 3) * 3, (c // 3) * 3
    for i in range(3):
        for j in range(3):
            val = board[box_r + i, box_c + j]
            if val != 0: features[18 + val-1] += 1
            
    return features

def extract_features_and_labels(X_boards, Y_boards):
    """แปลงกระดาน Sudoku เป็นชุดข้อมูล X, Y สำหรับฝึกสอนโมเดล ML"""
    X_data, Y_data = [], []
    for board_in, board_out in zip(X_boards, Y_boards):
        for r in range(9):
            for c in range(9):
                if board_in[r, c] == 0: # สกัดฟีเจอร์เฉพาะช่องที่ว่าง
                    features = get_row_col_box_features(board_in, r, c)
                    X_data.append(features)
                    Y_data.append(board_out[r, c] - 1) # Label 0-8 (เพื่อทำนายเลข 1-9)
    return np.array(X_data), np.array(Y_data)

def str_to_board(board_str):
    """แปลงสตริง 81 ตัวอักษรเป็น numpy array 9x9"""
    return np.array([int(c) for c in board_str]).reshape(9, 9)

def load_dataset(csv_path="sudoku_dataset_5levels.csv"):
    """โหลดข้อมูลจาก CSV ที่สร้างไว้"""
    print(f"กำลังโหลดข้อมูลจาก {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        X_boards = np.array([str_to_board(s) for s in df['puzzle']])
        Y_boards = np.array([str_to_board(s) for s in df['solution']])
        return X_boards, Y_boards, df
    except FileNotFoundError:
        print(f"ไม่พบไฟล์ {csv_path}! กรุณารัน generate_sudoku_dataset.py ก่อน")
        print("จะใช้ข้อมูลจำลอง (Dummy) แทนชั่วคราว...")
        X, Y = generate_dummy_data(1000)
        return X, Y, None

# สร้างข้อมูลจำลอง (Dummy Data) สำหรับการทดสอบโค้ด
# ในงานวิจัยจริง คุณต้องโหลด Dataset Sudoku นับแสนกระดาน (เช่น จาก Kaggle) มาใช้แทนตรงนี้
def generate_dummy_data(num_samples=1000):
    np.random.seed(42)
    X = np.random.randint(0, 10, size=(num_samples, 9, 9))
    Y = np.random.randint(1, 10, size=(num_samples, 9, 9))
    # จำลองให้บางช่องเว้นว่าง (ค่า 0)
    mask = np.random.rand(*X.shape) > 0.5
    X[mask] = 0
    return X, Y

# ==========================================
# 2. ฟังก์ชัน Backtracking และ กฎของ Sudoku
# ==========================================

def is_valid(board, r, c, num):
    """ตรวจสอบว่าการเติมเลข num ลงในตำแหน่ง (r,c) ผิดกฎ Sudoku หรือไม่"""
    # เช็คแถวและหลัก
    if num in board[r, :] or num in board[:, c]: return False
    # เช็คกล่อง 3x3
    box_r, box_c = (r // 3) * 3, (c // 3) * 3
    if num in board[box_r:box_r+3, box_c:box_c+3]: return False
    return True

def find_empty(board):
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                return r, c
    return None

class BacktrackTracker:
    def __init__(self):
        self.backtracks = 0

def solve_sudoku(board, model=None, tracker=None):
    """
    แกนกลางการทดลอง: Backtracking ที่รับการนำทางจากโมเดล (Guided Backtracking)
    """
    empty_pos = find_empty(board)
    if not empty_pos:
        return True # แก้เสร็จสมบูรณ์
    
    r, c = empty_pos
    
    # ---------------------------------------------------
    # Heuristic Value Ordering: กำหนดลำดับตัวเลขที่จะลองเติม
    # ---------------------------------------------------
    candidates = list(range(1, 10))
    
    if model is not None:
        # หากมีโมเดล ML ให้สกัดฟีเจอร์และทายความน่าจะเป็น
        features = get_row_col_box_features(board, r, c).reshape(1, -1)
        # ดึงค่าความน่าจะเป็นของคลาส (เลข 1-9)
        probabilities = model.predict_proba(features)[0]
        
        # จัดเรียง candidates (1-9) ตามลำดับความน่าจะเป็นจากมากไปน้อย
        # probabilities คืออาเรย์โอกาสของคลาส 0-8 (แทนเลข 1-9)
        candidates = [x + 1 for x in np.argsort(probabilities)[::-1]]
    
    # ---------------------------------------------------
    # Core Backtracking Logic
    # ---------------------------------------------------
    for num in candidates:
        if is_valid(board, r, c, num):
            board[r][c] = num
            
            if solve_sudoku(board, model, tracker):
                return True
                
            # ถ้าย้อนกลับมาถึงตรงนี้ แสดงว่าเดินผิดทาง (Backtrack)
            board[r][c] = 0
            if tracker is not None:
                tracker.backtracks += 1
                
    return False

# ==========================================
# 3. ส่วนหลักจำลองการทดลอง (Experimentation)
# ==========================================

print("1. กำลังสร้างและเตรียมชุดข้อมูล (Data Preparation)...")
# โหลดข้อมูลจากไฟล์ CSV แทนที่ Dummy Data
X_raw, Y_raw, df_meta = load_dataset("sudoku_dataset_5levels.csv")

# แบ่งข้อมูลระดับกระดาน (Board Level) เป็น Train 80% และ Test 20%
split_idx = int(len(X_raw) * 0.8)
X_train_boards, Y_train_boards = X_raw[:split_idx], Y_raw[:split_idx]
X_test_boards = X_raw[split_idx:]
df_test_meta = df_meta.iloc[split_idx:].reset_index(drop=True) if df_meta is not None else None

print(f"จำนวนกระดานสำหรับสอนโมเดล: {len(X_train_boards)} กระดาน")

# สกัดฟีเจอร์เฉพาะช่องว่างจากกระดาน Train
X_features, Y_labels = extract_features_and_labels(X_train_boards, Y_train_boards)
X_train, X_val, y_train, y_val = train_test_split(X_features, Y_labels, test_size=0.2, random_state=42)

print(f"จำนวนฟีเจอร์ (ช่องว่าง) สำหรับ Train: {len(X_train)} ตัวอย่าง")

print("\n2. กำลังฝึกสอนโมเดล ML (Training Models)...")
models = {
    "Baseline (Pure Backtrack)": None,
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Naive Bayes": GaussianNB(),
    # เอาโมเดล SVM ออกจาก Dictionary
    "Decision Tree": DecisionTreeClassifier(max_depth=10),
    "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', max_depth=5, n_jobs=-1)
}

trained_models = {}
for name, model in models.items():
    if model is not None:
        print(f"  - Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        print(f"    * ความแม่นยำ (Validation): {acc*100:.2f}%")
        trained_models[name] = model
    else:
        trained_models[name] = None

print("\n3. เริ่มการประเมิน (Benchmarking ML + Backtracking)...")

# เลือกตารางทดสอบจากแต่ละระดับความยากมาอย่างละ 1 ตาราง
test_cases = []
if df_test_meta is not None:
    for level in df_test_meta['difficulty_level'].unique():
        # เลือกกระดานแรกสุดของระดับความยากนั้นๆ
        idx = df_test_meta[df_test_meta['difficulty_level'] == level].index[0]
        test_cases.append((level, X_test_boards[idx]))
else:
    # กรณีหาไฟล์ไม่เจอ ให้ใช้ตารางจำลองตารางเดียวเหมือนเดิม
    test_cases.append(("Dummy Hard", test_board_template))

# รันประเมินผล
for level_name, test_board in test_cases:
    print(f"\nทดสอบกับกระดานระดับ: {level_name}")
    print("-" * 80)
    # อัปเดตส่วนหัวตารางให้แสดง Memory
    print(f"{'Model Name':<25} | {'Backtracks':<12} | {'Time (s)':<10} | {'Peak Mem (MB)':<12} | {'Status'}")
    print("-" * 80)
    
    for name, model in trained_models.items():
        # ก๊อปปี้ตารางใหม่สำหรับทุกโมเดลเพื่อป้องกันการแก้ไขทับกัน
        current_board = copy.deepcopy(test_board)
        tracker = BacktrackTracker()
        
        # เริ่มการวัด Memory และ เวลา
        tracemalloc.start()
        start_time = time.time()
        
        solve_sudoku(current_board, model, tracker)
        
        elapsed_time = time.time() - start_time
        
        # ดึงค่า Memory สูงสุดที่ใช้ระหว่างรัน (Peak Memory) และหยุดวัด
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak / 1024 / 1024 # แปลงจาก Bytes เป็น Megabytes
        
        is_solved = (current_board == 0).sum() == 0
        status = "Solved" if is_solved else "Failed"
        print(f"{name:<25} | {tracker.backtracks:<12} | {elapsed_time:.4f}s  | {peak_mb:<12.4f} | {status}")

print("\n" + "=" * 80)