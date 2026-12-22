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

# ==========================================
# 2. การตรวจสอบความถูกต้อง (Evaluation) และ Backtracking พื้นฐาน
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

def solve_pure_backtrack(board):
    """
    แก้ Sudoku ด้วย Backtracking ล้วนๆ (ไม่มี ML ช่วย)
    """
    empty_pos = find_empty(board)
    if not empty_pos:
        return True # แก้เสร็จสมบูรณ์
    
    r, c = empty_pos
    
    for num in range(1, 10):
        if is_valid(board, r, c, num):
            board[r][c] = num
            
            if solve_pure_backtrack(board):
                return True
                
            board[r][c] = 0 # ถอยกลับ (Backtrack)
                
    return False

def evaluate_board(board):
    """
    ตรวจว่ากระดานที่เดาเสร็จแล้ว มีการทำผิดกฎ (Violations) กี่จุด
    """
    violations = 0
    for r in range(9):
        for c in range(9):
            val = board[r][c]
            if val == 0:
                violations += 1 # ยังไม่ได้เติม
                continue
            
            # ลบตัวเองออกชั่วคราวเพื่อตรวจ
            board[r][c] = 0
            
            # เช็คแถวและหลัก
            if val in board[r, :] or val in board[:, c]:
                violations += 1
            # เช็คกล่อง
            else:
                box_r, box_c = (r // 3) * 3, (c // 3) * 3
                if val in board[box_r:box_r+3, box_c:box_c+3]:
                    violations += 1
                    
            board[r][c] = val # คืนค่า
            
    return violations

def solve_pure_ml(board, model):
    """
    ให้ ML เดาตัวเลขเติมลงไปเลย (No Backtracking)
    ทายช่องไหนเสร็จ ก็เอาค่านั้นไปเป็นฟีเจอร์ให้ช่องต่อไป (Greedy Approach)
    """
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                features = get_row_col_box_features(board, r, c).reshape(1, -1)
                # ดึงเลขที่มีโอกาสถูกที่สุดอันดับ 1 มาใส่เลย
                best_guess = model.predict(features)[0] + 1 
                board[r][c] = best_guess
    return board

# ==========================================
# 3. ส่วนหลักจำลองการทดลอง (Pure ML Experiment)
# ==========================================

print("1. กำลังสร้างและเตรียมชุดข้อมูล...")
X_raw, Y_raw, df_meta = load_dataset("sudoku_dataset_5levels.csv")

if X_raw is not None:
    split_idx = int(len(X_raw) * 0.8)
    X_train_boards, Y_train_boards = X_raw[:split_idx], Y_raw[:split_idx]
    X_test_boards = X_raw[split_idx:]
    Y_test_boards = Y_raw[split_idx:] # เก็บเฉลยไว้ตรวจ
    df_test_meta = df_meta.iloc[split_idx:].reset_index(drop=True)

    X_features, Y_labels = extract_features_and_labels(X_train_boards, Y_train_boards)
    X_train, X_val, y_train, y_val = train_test_split(X_features, Y_labels, test_size=0.2, random_state=42)

    print("\n2. กำลังฝึกสอนโมเดล ML (Training Models)...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=10),
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', max_depth=5, n_jobs=-1)
    }

    trained_models = {}
    for name, model in models.items():
        print(f"  - Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    import tracemalloc # เพิ่มการ import tracemalloc ตรงนี้เพื่อความแน่ใจ

    print("\n3. เริ่มการประเมิน (Pure ML vs Pure Backtrack)...")
    
    test_cases = []
    for level in df_test_meta['difficulty_level'].unique():
        idx = df_test_meta[df_test_meta['difficulty_level'] == level].index[0]
        test_cases.append((level, X_test_boards[idx], Y_test_boards[idx]))

    for level_name, test_board, solution_board in test_cases:
        print(f"\nทดสอบกับกระดานระดับ: {level_name} (จำนวนช่องว่าง: {(test_board == 0).sum()})")
        print("-" * 110)
        # ปรับความกว้างให้รองรับ Time และ Mem
        print(f"{'Model Name':<25} | {'Accuracy(%)':<12} | {'Violations':<11} | {'Time (s)':<10} | {'Peak Mem (MB)':<13} | {'Status'}")
        print("-" * 110)
        
        # ----------------------------------------------------
        # 1. ทดสอบ Baseline (Pure Backtrack)
        # ----------------------------------------------------
        baseline_board = copy.deepcopy(test_board)
        
        tracemalloc.start()
        start_time = time.time()
        
        solve_pure_backtrack(baseline_board)
        
        baseline_time = time.time() - start_time
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        baseline_mem = peak / 1024 / 1024
        
        baseline_correct = (baseline_board == solution_board).sum()
        baseline_acc = (baseline_correct / 81) * 100
        baseline_violations = evaluate_board(baseline_board)
        baseline_status = "PERFECT!" if baseline_violations == 0 and baseline_acc == 100 else "Failed"
        
        print(f"{'Baseline (Pure Backtrack)':<25} | {baseline_acc:<12.2f} | {baseline_violations:<11} | {baseline_time:<10.4f} | {baseline_mem:<13.4f} | {baseline_status}")
        
        # ----------------------------------------------------
        # 2. ทดสอบ Pure ML Models
        # ----------------------------------------------------
        for name, model in trained_models.items():
            current_board = copy.deepcopy(test_board)
            
            tracemalloc.start()
            start_time = time.time()
            
            # รันการแก้ด้วย ML เพียวๆ
            solved_board = solve_pure_ml(current_board, model)
            
            elapsed_time = time.time() - start_time
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak / 1024 / 1024
            
            # ตรวจสอบความถูกต้องและทำผิดกฎ
            correct_cells = (solved_board == solution_board).sum()
            cell_accuracy = (correct_cells / 81) * 100
            violations = evaluate_board(solved_board)
            
            status = "PERFECT!" if violations == 0 and cell_accuracy == 100 else "Failed"
            
            print(f"{name:<25} | {cell_accuracy:<12.2f} | {violations:<11} | {elapsed_time:<10.4f} | {peak_mb:<13.4f} | {status}")

    print("\n" + "=" * 110)
    print("ข้อสรุป: Pure ML แม้จะทำงานได้เร็ว แต่ผิดกฎ (Violations) จำนวนมาก ขณะที่ Backtrack แม้จะช้า (ในระดับยาก) แต่ถูกต้อง 100%")