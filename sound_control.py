import speech_recognition as sr
import socket

# --- 設定區 ---
JETBOT_IP = '192.168.0.74'  # <=== 請修改成 JetBot 的 IP
PORT = 65432
# -------------

# 建立 Socket 連線
try:
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect((JETBOT_IP, PORT))
    print(f"已連線到 JetBot ({JETBOT_IP})")
except Exception as e:
    print(f"連線失敗: {e}")
    exit()

def send_command(cmd):
    """發送指令給 JetBot"""
    print(f"發送訊號: {cmd}")
    client_socket.sendall(cmd.encode('utf-8'))

def listen_and_control():
    r = sr.Recognizer()
    mic = sr.Microphone()
    
    # 調整麥克風降噪
    with mic as source:
        print("正在校正環境噪音...請安靜")
        r.adjust_for_ambient_noise(source)
        print("準備就緒！請說出指令 (前進、後退、左轉、右轉、停止)")

    while True:
        with mic as source:
            print("聆聽中...")
            try:
                # 這裡設定 timeout，沒聽到聲音會跳過
                audio = r.listen(source, timeout=5, phrase_time_limit=3)
            except sr.WaitTimeoutError:
                continue

        try:
            # 使用 Google 語音辨識 (需連網，但準確度高)
            # 如果要「完全本地離線」，可以使用 r.recognize_sphinx(audio, language='zh-TW')
            # 或者整合 OpenAI Whisper Local 模型
            text = r.recognize_google(audio, language="zh-TW")
            print(f"辨識結果: {text}")

            # 關鍵字判斷邏輯
            if "前進" in text or "向前" in text:
                send_command("forward")
            elif "後退" in text or "向後" in text:
                send_command("backward")
            elif "左轉" in text or "向左" in text:
                send_command("left")
            elif "右轉" in text or "向右" in text:
                send_command("right")
            elif "停" in text:
                send_command("stop")
            elif "結束" in text or "退出" in text:
                print("程式結束")
                break
            else:
                print("--- 無法識別的指令 ---")

        except sr.UnknownValueError:
            print("無法辨識語音")
        except sr.RequestError as e:
            print(f"語音服務錯誤: {e}")
        except Exception as e:
            print(f"發生錯誤: {e}")

    client_socket.close()

if __name__ == "__main__":
    listen_and_control()