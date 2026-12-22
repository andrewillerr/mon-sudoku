import numpy as np

def is_valid(board, r, c, num):
    # เช็คแถวและคอลัมน์
    if num in board[r, :]: return False
    if num in board[:, c]: return False
    # เช็คกรอบ 3x3
    br, bc = 3 * (r // 3), 3 * (c // 3)
    if num in board[br:br+3, bc:bc+3]: return False
    return True

def get_features(board, r, c):
    # สกัด 4 ฟีเจอร์หลัก
    empty_in_row = np.sum(board[r, :] == 0)
    empty_in_col = np.sum(board[:, c] == 0)
    br, bc = 3 * (r // 3), 3 * (c // 3)
    empty_in_block = np.sum(board[br:br+3, bc:bc+3] == 0)
    
    valid_candidates = 0
    for num in range(1, 10):
        if is_valid(board, r, c, num):
            valid_candidates += 1
            
    return [valid_candidates, empty_in_row, empty_in_col, empty_in_block]

class SudokuSolver:
    def __init__(self, model=None, model_type=None):
        self.backtracks = 0
        self.model = model
        self.model_type = model_type

    def find_empty_mrv(self, board):
        # ค้นหาช่องว่างที่มีตัวเลือกน้อยที่สุด (Minimum Remaining Values)
        min_candidates = 10
        best_cell = None
        for r in range(9):
            for c in range(9):
                if board[r, c] == 0:
                    valid_count = sum(1 for n in range(1, 10) if is_valid(board, r, c, n))
                    if valid_count < min_candidates:
                        min_candidates = valid_count
                        best_cell = (r, c)
                        if min_candidates <= 1:
                            return best_cell
        return best_cell

    def solve_standard(self, board):
        empty = self.find_empty_mrv(board)
        if not empty: return True
        r, c = empty

        for num in range(1, 10):
            if is_valid(board, r, c, num):
                board[r, c] = num
                if self.solve_standard(board): return True
                self.backtracks += 1
                board[r, c] = 0
        return False

    def solve_ml_guided(self, board):
        empty = self.find_empty_mrv(board)
        if not empty: return True
        r, c = empty

        features = get_features(board, r, c)
        
        # ดึงความน่าจะเป็นจากโมเดล
        if self.model_type == 'rf':
            probas = self.model.predict_proba([features])[0]
            classes = self.model.classes_
        else: # xgb
            probas = self.model.predict_proba([features])[0]
            classes = np.arange(1, 10)

        # เรียงลำดับตัวเลขตามความน่าจะเป็นจากมากไปน้อย
        sorted_guesses = [x for _, x in sorted(zip(probas, classes), reverse=True)]

        for num in sorted_guesses:
            if is_valid(board, r, c, int(num)):
                board[r, c] = num
                if self.solve_ml_guided(board): return True
                self.backtracks += 1
                board[r, c] = 0
        return False