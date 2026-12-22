"""Usage: python make_english.py your_game.py  ->  creates your_game_en.py"""
import re
import sys
from pathlib import Path

T = {
    # difficulty levels (quoted so only exact names match)
    '"ง่ายมาก"': '"Beginner"',
    '"ง่าย"': '"Easy"',
    '"ปานกลาง"': '"Medium"',
    '"ยาก"': '"Difficult"',
    '"ยากมาก"': '"Expert"',
    # main window
    "โหมดเกม:": "Game mode:",
    "ระดับความยาก:": "Difficulty level:",
    "เริ่มเกมใหม่": "New Game",
    "💡 ขอคำใบ้": "💡 Hint",
    "ยอมแพ้": "Give Up",
    "🗑 ลบตัวเลข (บนกติกาพิเศษ)": "🗑 Clear Clues (Special Rules)",
    "🔑 ดูเฉลย": "🔑 Solution",
    "กรุณาเลือกโหมด/ระดับความยาก และกด 'เริ่มเกมใหม่'": "Choose a mode and difficulty level, then press 'New Game'",
    "⏱ เวลา:": "⏱ Time:",
    # game flow
    "กำลังเล่นอยู่": "Game in progress",
    "คุณกำลังเล่นเกมอยู่ ต้องเล่นให้ชนะ หรือกดปุ่ม 'ยอมแพ้' ก่อน จึงจะเริ่มเกมใหม่ได้":
        "A game is in progress. Solve it or press 'Give Up' before starting a new one.",
    "กำลังสร้างกระดาน ({mode} - {diff})... โปรดรอ": "Generating puzzle ({mode} - {diff})... please wait",
    "รัน GA ด้วย ": "Running GA with ",
    " (อาจใช้เวลาสักครู่)...": " (this may take a moment)...",
    "กำลังค้นหาจุดเริ่มต้นและประเมินผลด้วย GA... โปรดรอสักครู่": "Searching and evaluating start points with GA... please wait",
    "กำลัง Decode เพื่อแปลงพิกัดเป็นกติกา... โปรดรอสักครู่": "Decoding coordinates into rules... please wait",
    "สร้างกระดานเสร็จแล้ว กด 'พร้อม' เพื่อเริ่มเล่น": "Puzzle generated. Press 'Ready' to start",
    "เกมเริ่มแล้ว! ระดับ {diff} (มี {actual_clues} ตัวเลข)": "Game started! Level: {diff} ({actual_clues} clues)",
    "พร้อมหรือยัง?": "Are you ready?",
    "🧩 กระดานพร้อมแล้ว!": "🧩 The puzzle is ready!",
    "เมื่อกดปุ่ม 'พร้อม' โจทย์จะปรากฏและเริ่มจับเวลาทันที": "Press 'Ready' to reveal the puzzle and start the timer",
    "✅ พร้อม": "✅ Ready",
    # hints, give up, clear
    "หมดสิทธิ์ขอคำใบ้": "No hints left",
    "ระดับความยากนี้ขอคำใบ้ได้สูงสุด {self.hint_limit} ครั้ง คุณใช้ครบแล้ว":
        "This level allows {self.hint_limit} hints, and you have used them all.",
    "คุณยอมแพ้แล้ว! นี่คือเฉลย": "You gave up! Here is the solution",
    "ยืนยันการลบคำใบ้": "Confirm clue removal",
    "คุณต้องการลบตัวเลขคำใบ้ เฉพาะจุดที่มีกติกาพิเศษทับอยู่ใช่หรือไม่?": "Remove the clues in cells covered by special rules?",
    "ลบคำใบ้บนกติกาพิเศษสำเร็จ (ลบไป {cleared_count} ตัวเลข)!": "Removed {cleared_count} clues from special-rule cells!",
    # solution windows
    "ยังไม่มีเกม": "No game yet",
    "กรุณาเริ่มเกมใหม่ก่อนดูเฉลย": "Start a new game before viewing the solution.",
    "กรอกรหัสเพื่อดูเฉลย": "Enter the code to view the solution",
    "🔒 กรุณากรอกรหัสเพื่อดูเฉลย": "🔒 Enter the code to view the solution",
    "รหัสไม่ถูกต้อง": "Incorrect code",
    "รหัสที่กรอกไม่ถูกต้อง กรุณาลองใหม่อีกครั้ง": "The code is incorrect. Please try again.",
    "ยืนยัน": "OK",
    "ยกเลิก": "Cancel",
    "เฉลยปริศนา": "Puzzle Solution",
    "เฉลยคำตอบทั้งหมด": "Complete Solution",
    "ปิดหน้าต่าง": "Close",
    # results and console
    "❌ ยังไม่ถูกต้อง ลองวางใหม่อีกครั้ง": "❌ Not correct yet. Try again",
    "ยังไม่ถูกต้อง ให้ลองวางใหม่": "Not correct yet. Please try again.",
    "ยังไม่ถูกต้อง": "Not correct",
    "🎉 ยินดีด้วย! คุณแก้ปริศนาสำเร็จ! ใช้เวลา {time_text} 🎉": "🎉 Solved! Time: {time_text} 🎉",
    "ชนะแล้ว!": "You win!",
    r"ยินดีด้วย คุณทำสำเร็จ!\nเวลาที่ทำได้: {time_text}": r"Congratulations, you did it!\nYour time: {time_text}",
    "Phase I (LP) ใช้งานไม่ได้ ถอยไปใช้ backtracking:": "Phase I (LP) failed, falling back to backtracking:",
    "ไม่พบไฟล์ไอคอน:": "Icon file not found:",
}

src = Path(sys.argv[1])
text = src.read_text(encoding="utf-8-sig")
for thai in sorted(T, key=len, reverse=True):
    if thai not in text:
        print("Not found:", thai)
    text = text.replace(thai, T[thai])

out = src.with_name(src.stem + "_en.py")
out.write_text(text, encoding="utf-8")
print("Saved:", out)

for n, line in enumerate(text.splitlines(), 1):
    if re.search("[\u0e00-\u0e7f]", line.split("#")[0]):
        print("Thai text left on line", n, ":", line.strip())