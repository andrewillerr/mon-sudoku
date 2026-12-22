import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import xgboost as xgb
import joblib
from solver_core import get_features

def prepare_training_data(csv_path):
    print(f"Reading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # ลบช่องว่างและกรองเฉพาะกระดานที่ตัวอักษรครบ 81 ตัว
    df['puzzle'] = df['puzzle'].astype(str).str.strip()
    df['solution'] = df['solution'].astype(str).str.strip()
    valid_df = df[(df['puzzle'].str.len() == 81) & (df['solution'].str.len() == 81)]
    
    print(f"Valid boards found: {len(valid_df)} / {len(df)}")
    
    # สุ่มข้อมูลมาใช้ระดับละ 500 กระดาน (รวม 5 ระดับ = 2,500 กระดาน) เพื่อกันโน้ตบุ๊กค้าง
    sampled_df = valid_df.groupby('difficulty').sample(n=500, random_state=42)
    print(f"Sampled 500 boards per difficulty. Total: {len(sampled_df)}")
    
    # แบ่ง Train 80% / Test 20%
    train_df, test_df = train_test_split(
        sampled_df, 
        test_size=0.2, 
        stratify=sampled_df['difficulty'], # ใช้ชื่อคอลัมน์ใหม่
        random_state=42
    )
    
    test_df.to_csv("test_dataset.csv", index=False)
    print(f"Saved {len(test_df)} boards for testing -> test_dataset.csv")
    
    X, y = [], []
    for index, row in train_df.iterrows():
        board = np.array([int(c) for c in row['puzzle']]).reshape(9, 9)
        solution = np.array([int(c) for c in row['solution']]).reshape(9, 9)
        
        for r in range(9):
            for c in range(9):
                if board[r][c] == 0:
                    features = get_features(board, r, c)
                    X.append(features)
                    y.append(solution[r][c])
                    
    return np.array(X), np.array(y)

if __name__ == "__main__":
    # ใส่พาธไฟล์ต้นฉบับของคุณ
    X, y = prepare_training_data(r"C:\Users\mcabk\OneDrive\Desktop\Sudoku3\Gensudoku\sudoku_dataset.csv")
    print(f"\nExtracted {len(X)} feature rows. Training models...")
    
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    rf_model.fit(X, y)
    joblib.dump(rf_model, 'rf_model.pkl')
    print("Saved -> rf_model.pkl")
    
    xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=6, n_jobs=-1, random_state=42)
    xgb_model.fit(X, y - 1) 
    xgb_model.save_model('xgb_model.json')
    print("Saved -> xgb_model.json")