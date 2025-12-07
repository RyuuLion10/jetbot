import cv2
from ultralytics import YOLO
import requests
import time
import threading
import queue
import torch  # 用來檢查 GPU

# --- 設定 ---
JETBOT_IP = "192.168.0.74" 
VIDEO_URL = f"http://{JETBOT_IP}:5000/video_feed"
CONTROL_URL = f"http://{JETBOT_IP}:5000/control"

# ================= 效能優化模組 =================

# 1. 檢查並鎖定 GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"👉 目前使用推論裝置: {device.upper()}")
if device == 'cpu':
    print("警告: 未偵測到 GPU，推論速度會很慢！請確認 PyTorch CUDA 版本已安裝。")

# 載入模型並移至 GPU
model = YOLO('yolov8n.pt')
model.to(device) 

# 2. 無緩衝影像讀取類別 (解決 OpenCV 影像積累導致的延遲)
class VideoStream:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.q = queue.Queue(maxsize=1) # 只保留最新的一幀
        self.stopped = False
        t = threading.Thread(target=self.update, daemon=True)
        t.start()

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                time.sleep(0.1)
                continue
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # 如果 Queue 滿了，把舊的丟掉 (清空緩衝區關鍵)
            if not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        return self.q.get() # 這裡會拿到最新的

    def stop(self):
        self.stopped = True
        self.cap.release()

# 3. 非同步指令發送 (解決 requests 卡住畫面的問題)
def send_command_thread(speed, turn):
    def _send():
        try:
            requests.get(f"{CONTROL_URL}?speed={speed}&turn={turn}", timeout=0.05)
        except:
            pass
    # 開一個稍縱即逝的執行緒去發送，不擋主程式
    threading.Thread(target=_send, daemon=True).start()

# ================= 主程式邏輯 =================

# 控制參數
Kp = 0.8
TARGET_CLASS = 0 # Person

print("正在連接 JetBot (使用多執行緒加速)...")
# 使用自定義的無緩衝串流
stream = VideoStream(VIDEO_URL)

try:
    while True:
        # 讀取最新影像 (不會讀到舊的緩衝)
        frame = stream.read()
        
        height, width, _ = frame.shape
        center_x = width // 2

        # YOLO 推論 (確保在 GPU 上)
        # verbose=False 減少 print 的時間
        results = model(frame, stream=True, verbose=False, device=device)
        
        cmd_speed = 0.0
        cmd_turn = 0.0
        detected = False

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls == TARGET_CLASS:
                    detected = True
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy() # 轉回 CPU 處理座標
                    
                    obj_center_x = (x1 + x2) / 2
                    error = (obj_center_x - center_x) / width
                    
                    cmd_speed = 0.15
                    cmd_turn = error * Kp
                    
                    # 繪圖
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.circle(frame, (int(obj_center_x), int((y1+y2)/2)), 5, (0, 0, 255), -1)
                    break 
            if detected: break

        # 使用非同步發送指令，不會卡住下一幀的讀取
        send_command_thread(cmd_speed, cmd_turn)

        # 顯示 FPS
        cv2.putText(frame, f"Device: {device.upper()}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Fast System (Low Latency)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            send_command_thread(0, 0)
            break

except KeyboardInterrupt:
    pass
finally:
    stream.stop()
    cv2.destroyAllWindows()
    print("程式已結束")