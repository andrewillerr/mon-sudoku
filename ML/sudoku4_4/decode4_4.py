def parse(s):
    """'1200/3400/2143/4321' -> [[1,2,0,0], ...]"""
    s = s.strip()
    # รองรับทั้งแบบมี / และแบบ 16 ตัวติดกัน และแบบคั่นด้วย , หรือเว้นวรรค
    digits = [ch for ch in s if ch.isdigit()]
    if len(digits) != 16:
        raise ValueError(f"ต้องมี 16 ตัวเลข แต่ได้ {len(digits)} ตัว")
    if any(d not in "01234" for d in digits):
        raise ValueError("ค่าในตารางต้องเป็น 0-4 เท่านั้น (0 = ช่องว่าง)")
    v = list(map(int, digits))
    return [v[i * 4:(i + 1) * 4] for i in range(4)]

def show(g, blank="."):
    sym = lambda x: blank if x == 0 else str(x)
    line = "+-----+-----+"
    out = [line]
    for r in range(4):
        out.append("| " + " | ".join(
            " ".join(sym(g[r][c]) for c in range(cs, cs + 2))
            for cs in (0, 2)) + " |")
        if r % 2 == 1:
            out.append(line)
    return "\n".join(out)

if __name__ == "__main__":
    while True:
        s = input("ใส่โจทย์: ")
        if s.strip().lower() == "q":
            break
        try:
            print(show(parse(s)))
        except ValueError as e:
            print("ผิดพลาด:", e)