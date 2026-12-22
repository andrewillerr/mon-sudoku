import time
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from solver_core import SudokuSolver, get_features, is_valid

def benchmark_board(board_string, rf_model, xgb_model):
    board_array = np.array([int(c) for c in str(board_string)]).reshape(9, 9)
    results = {}

    # 1. Standard Backtracking
    b1 = board_array.copy()
    solver_std = SudokuSolver()
    start = time.time()
    solver_std.solve_standard(b1)
    results['Standard_Time'] = time.time() - start
    results['Standard_Backtracks'] = solver_std.backtracks

    # 2. Random Forest Guided
    b2 = board_array.copy()
    solver_rf = SudokuSolver(model=rf_model, model_type='rf')
    start = time.time()
    solver_rf.solve_ml_guided(b2)
    results['RF_Time'] = time.time() - start
    results['RF_Backtracks'] = solver_rf.backtracks

    # 3. XGBoost Guided
    b3 = board_array.copy()
    solver_xgb = SudokuSolver(model=xgb_model, model_type='xgb')
    start = time.time()
    solver_xgb.solve_ml_guided(b3)
    results['XGB_Time'] = time.time() - start
    results['XGB_Backtracks'] = solver_xgb.backtracks

    return results

if __name__ == "__main__":
    rf_model = joblib.load('rf_model.pkl')
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model('xgb_model.json')

    # โหลดไฟล์ชุดทดสอบที่ถูกแบ่งไว้จากขั้นตอน Train
    df = pd.read_csv("test_dataset.csv")
    
    all_results = []
    print(f"Starting Benchmark on {len(df)} boards...")
    
    for idx, row in df.iterrows():
        diff = row['difficulty']
        puzzle_str = str(row['puzzle']).strip()
        
        res = benchmark_board(puzzle_str, rf_model, xgb_model)
        res['puzzle'] = puzzle_str
        res['difficulty'] = diff
        all_results.append(res)
        
        # ปริ้นอัปเดตทุกๆ 10 กระดานเพื่อไม่ให้รกหน้าจอเกินไป
        if (idx + 1) % 10 == 0:
            print(f"Completed {idx + 1} boards...")
        
    results_df = pd.DataFrame(all_results)
    results_df.to_csv("benchmark_results.csv", index=False)
    print("\nBenchmark saved to benchmark_results.csv")
    
    # สรุปค่าเฉลี่ยแยกตามระดับความยาก 5 ระดับ
    summary = results_df.groupby('difficulty')[
        ['Standard_Time', 'RF_Time', 'XGB_Time', 'Standard_Backtracks', 'RF_Backtracks', 'XGB_Backtracks']
    ].mean()
    print("\n=== Average Results by Difficulty ===")
    print(summary)