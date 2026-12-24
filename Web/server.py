from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker
import uvicorn
import json
import random
import os

# ==========================================
# 💾 ตั้งค่า Database (SQLite + SQLAlchemy)
# ==========================================
SQLALCHEMY_DATABASE_URL = "sqlite:///./sudoku_game.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# โครงสร้างตารางเก็บข้อมูลผู้เล่น
class DBPlayer(Base):
    __tablename__ = "players"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    total_score = Column(Integer, default=0)
    level = Column(Integer, default=1)

# สร้างไฟล์ Database ถ้ายังไม่มี
Base.metadata.create_all(bind=engine)
# ==========================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def serve_webpage():
    file_path = "index.html"
    if not os.path.exists(file_path):
        return HTMLResponse(content="<h1>หาไฟล์ index.html ไม่เจอ</h1>", status_code=404)
    with open(file_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

def generate_dummy_grid():
    grid = {}
    for r in range(9):
        for c in range(9):
            ans = (r + c) % 9 + 1 
            is_special = random.random() > 0.8
            grid[f"{r},{c}"] = {
                "ans": ans, "base": 3 if is_special else 1, 
                "mult": 2 if is_special else 1, "solved": False, "owner": None
            }
    return grid

class Room:
    def __init__(self, room_id: str, max_players: int):
        self.room_id = room_id
        self.max_players = max_players
        self.players = {} # เก็บข้อมูลชั่วคราวขณะเล่น
        self.grid = generate_dummy_grid()
        self.status = "waiting"

    async def broadcast(self, message: dict):
        for p in self.players.values():
            await p["ws"].send_text(json.dumps(message))

    def get_state(self):
        safe_grid = {k: {"solved": v["solved"], "ans": v["ans"] if v["solved"] else "", "owner": v["owner"]} 
                     for k, v in self.grid.items()}
        return {
            "type": "state_update",
            "room_id": self.room_id,
            "status": self.status,
            "players": {pid: {
                "name": p["name"], 
                "score": p["score"], # คะแนนในแมตช์นี้
                "total_score": p["total_score"], # คะแนนสะสมจาก DB
                "level": p["level"], # เลเวลจาก DB
                "stunned": p["stunned"]
            } for pid, p in self.players.items()},
            "grid": safe_grid
        }

class ConnectionManager:
    def __init__(self):
        self.rooms = {}

    def find_or_create_room(self, max_players=4):
        for room_id, room in self.rooms.items():
            if room.status == "waiting" and len(room.players) < room.max_players:
                return room_id
        new_room_id = str(random.randint(1000, 9999))
        self.rooms[new_room_id] = Room(new_room_id, max_players)
        return new_room_id

manager = ConnectionManager()

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await websocket.accept()
    current_room = None
    db = SessionLocal() # เปิดการเชื่อมต่อ DB สำหรับผู้เล่นคนนี้

    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            action = payload.get("action")

            if action == "join":
                room_id = payload.get("room_id")
                player_name = payload.get("name")
                
                # 🔍 ดึงข้อมูลผู้เล่นจาก Database (ถ้าไม่มีให้สร้างใหม่)
                db_player = db.query(DBPlayer).filter(DBPlayer.name == player_name).first()
                if not db_player:
                    db_player = DBPlayer(name=player_name, total_score=0, level=1)
                    db.add(db_player)
                    db.commit()
                    db.refresh(db_player)

                if not room_id:
                    room_id = manager.find_or_create_room()
                elif room_id not in manager.rooms:
                    manager.rooms[room_id] = Room(room_id, max_players=4)

                room = manager.rooms[room_id]
                if len(room.players) >= room.max_players:
                    await websocket.send_text(json.dumps({"type": "error", "msg": "ห้องเต็มแล้ว!"}))
                    continue

                # เอาข้อมูลจาก DB มาใส่ในห้อง
                room.players[client_id] = {
                    "name": player_name, "ws": websocket, 
                    "score": 0, "stunned": False,
                    "db_id": db_player.id,
                    "total_score": db_player.total_score,
                    "level": db_player.level
                }
                current_room = room_id
                
                if len(room.players) >= 2:
                    room.status = "playing"
                
                await room.broadcast(room.get_state())
                await room.broadcast({"type": "log", "msg": f"👋 {player_name} (Lv.{db_player.level}) เข้าร่วมห้องแล้ว!"})

            elif action == "claim" and current_room:
                room = manager.rooms[current_room]
                player = room.players[client_id]
                
                if player["stunned"]:
                    player["stunned"] = False 
                    await websocket.send_text(json.dumps({"type": "alert", "msg": "คุณติด Stun! พลาดเทิร์นนี้"}))
                    await room.broadcast(room.get_state())
                    continue

                r, c, val = payload.get("row"), payload.get("col"), payload.get("value")
                cell_key = f"{r},{c}"
                
                if cell_key in room.grid and not room.grid[cell_key]["solved"]:
                    cell = room.grid[cell_key]
                    points = cell["base"] * cell["mult"]
                    
                    if str(cell["ans"]) == str(val):
                        # อัปเดตคะแนนในแมตช์
                        player["score"] += points
                        
                        # 💾 อัปเดตลง Database
                        db_player = db.query(DBPlayer).filter(DBPlayer.id == player["db_id"]).first()
                        db_player.total_score += points
                        
                        # ระบบ Level Up (สมมติว่าทุกๆ 50 แต้มขึ้น 1 เลเวล)
                        new_level = (db_player.total_score // 50) + 1
                        if new_level > db_player.level:
                            db_player.level = new_level
                            await room.broadcast({"type": "log", "msg": f"🎉 ยินดีด้วย! {player['name']} เลเวลอัปเป็น Lv.{new_level}!"})
                            
                        db.commit()
                        
                        # ซิงค์ข้อมูลกลับเข้า Memory
                        player["total_score"] = db_player.total_score
                        player["level"] = db_player.level

                        cell["solved"] = True
                        cell["owner"] = player["name"]
                        await room.broadcast({"type": "log", "msg": f"✅ {player['name']} ชิงพื้นที่สำเร็จ! (+{points})"})
                    else:
                        player["score"] -= points
                        player["stunned"] = True
                        await room.broadcast({"type": "log", "msg": f"❌ {player['name']} ตอบผิด! ติดลบ {points} และติด Stun 😵"})
                    
                    await room.broadcast(room.get_state())

    except WebSocketDisconnect:
        if current_room and current_room in manager.rooms:
            player_name = manager.rooms[current_room].players[client_id]["name"]
            del manager.rooms[current_room].players[client_id]
            if len(manager.rooms[current_room].players) == 0:
                del manager.rooms[current_room]
            else:
                await manager.rooms[current_room].broadcast({"type": "log", "msg": f"🏃 {player_name} ออกจากเกมแล้ว"})
                await manager.rooms[current_room].broadcast(manager.rooms[current_room].get_state())
    finally:
        db.close() # ปิดการเชื่อมต่อ DB เมื่อผู้เล่นออก

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)