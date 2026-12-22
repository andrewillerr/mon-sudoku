import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_benchmark_results(csv_file):
    # อ่านไฟล์ผลลัพธ์
    df = pd.read_csv(csv_file)
    
    # หาค่าเฉลี่ยแยกตามความยาก
    summary = df.groupby('difficulty').mean().reset_index()
    
    # เรียงลำดับความยาก (ถ้า Dataset ของคุณใช้ชื่อระดับแบบนี้)
    # หากชื่อเป็นแบบอื่น เช่น 1_Easy, 2_Medium ให้ปรับ order ตรงนี้ให้ตรงกัน
    difficulty_order = sorted(df['difficulty'].unique()) 
    
    # ตั้งค่ากราฟ
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # เตรียมข้อมูลสำหรับ Plot
    x = np.arange(len(difficulty_order))
    width = 0.25
    
    time_std = summary['Standard_Time']
    time_rf = summary['RF_Time']
    time_xgb = summary['XGB_Time']
    
    bt_std = summary['Standard_Backtracks']
    bt_rf = summary['RF_Backtracks']
    bt_xgb = summary['XGB_Backtracks']
    
    # --- กราฟที่ 1: เปรียบเทียบเวลา (Execution Time) ---
    axes[0].bar(x - width, time_std, width, label='Standard', color='#e74c3c')
    axes[0].bar(x, time_rf, width, label='RF Guided', color='#3498db')
    axes[0].bar(x + width, time_xgb, width, label='XGB Guided', color='#2ecc71')
    axes[0].set_title('Average Execution Time by Difficulty', fontsize=14)
    axes[0].set_ylabel('Time (Seconds)', fontsize=12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(difficulty_order)
    axes[0].legend()
    # ใช้ Log Scale หาก Standard กินเวลาเยอะจนแท่งอื่นมองไม่เห็น
    # axes[0].set_yscale('log') 
    
    # --- กราฟที่ 2: เปรียบเทียบจำนวนการย้อนกลับ (Backtracks) ---
    axes[1].bar(x - width, bt_std, width, label='Standard', color='#e74c3c')
    axes[1].bar(x, bt_rf, width, label='RF Guided', color='#3498db')
    axes[1].bar(x + width, bt_xgb, width, label='XGB Guided', color='#2ecc71')
    axes[1].set_title('Average Number of Backtracks by Difficulty', fontsize=14)
    axes[1].set_ylabel('Backtracks (Count)', fontsize=12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(difficulty_order)
    axes[1].legend()
    # axes[1].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('benchmark_charts.png', dpi=300)
    print("Saved charts to benchmark_charts.png")
    plt.show()

if __name__ == "__main__":
    plot_benchmark_results("benchmark_results.csv")