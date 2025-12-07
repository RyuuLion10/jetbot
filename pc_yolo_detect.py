import cv2
from ultralytics import YOLO
import time
#設定 JetBot 的 IP (請修改成你實際的 JetBot IP)
JETBOT_IP = "192.168.0.13"  # <--- 修改這裡
STREAM_URL = f"http://{JETBOT_IP}:5000/video_feed"

#載入 YOLOv8 模型 (第一次執行會自動下載權重)
print("Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')  # 使用 nano 版本最快

#連接影像串流
print(f"Connecting to {STREAM_URL} ...")
cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("Error: Cannot connect to stream. Check IP and JetBot script.")
    exit()

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame lost, reconnecting...")
        break

    # 4. 進行 YOLOv8 推論
    # stream=True 會讓處理更順暢，verbose=False 減少 terminal 輸出
    results = model(frame, stream=True, verbose=False)

    # 5. 繪製結果
    for result in results:
        # result.plot() 會回傳畫好框的影像
        annotated_frame = result.plot()

#計算並顯示 FPS (PC 端的處理速度)
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(annotated_frame, f"FPS: {int(fps)}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 顯示畫面
        cv2.imshow("PC YOLOv8 Detection", annotated_frame)

    # 按 'q' 離開
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
