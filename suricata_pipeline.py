import time
import json
import os
import argparse

def process_event(event):
    event_type = event.get("event_type", "unknown")
    timestamp = event.get("timestamp", "")
    
    # IP, Port, Protocol
    src_ip = event.get("src_ip", "N/A")
    dest_ip = event.get("dest_ip", "N/A")
    src_port = event.get("src_port", "N/A")
    dest_port = event.get("dest_port", "N/A")
    proto = event.get("proto", "N/A")
    
    # event == 'flow'
    if event_type == "flow":
        flow_data = event.get("flow", {})
        bytes_toserver = flow_data.get("bytes_toserver", 0)
        bytes_toclient = flow_data.get("bytes_toclient", 0)
        pkts_toserver = flow_data.get("pkts_toserver", 0)
        pkts_toclient = flow_data.get("pkts_toclient", 0)
        state = flow_data.get("state", "N/A")
        
        # length of flow & number of packets
        total_bytes = bytes_toserver + bytes_toclient
        total_pkts = pkts_toserver + pkts_toclient
        
        print(f"[{timestamp}] [FLOW] {proto} {src_ip}:{src_port} -> {dest_ip}:{dest_port}")
        print(f"    - Trạng thái: {state}")
        print(f"    - Tổng gói tin (Packets): {total_pkts} (To Server: {pkts_toserver}, To Client: {pkts_toclient})")
        print(f"    - Tổng độ dài (Bytes): {total_bytes} (To Server: {bytes_toserver}, To Client: {bytes_toclient})")
        print("-" * 60)
        
    # Processing alert 
    elif event_type == "alert":
        alert_data = event.get("alert", {})
        signature = alert_data.get("signature", "N/A")
        severity = alert_data.get("severity", "N/A")
        
        print(f"[{timestamp}] [ALERT - Mức độ {severity}] {signature}")
        print(f"    - Nguồn: {src_ip}:{src_port} | Đích: {dest_ip}:{dest_port}")
        print("-" * 60)
        
    # payload
    elif event_type == "payload":
        # Một số file eve cấu hình dump payload sẽ có độ dài payload
        payload = event.get("payload", "")
        payload_len = len(payload)
        print(f"[{timestamp}] [PAYLOAD] {proto} {src_ip}:{src_port} -> {dest_ip}:{dest_port} | Độ dài Payload: {payload_len} chars")

def tail_file(filepath):
    """
    Generator đọc file log theo thời gian thực
    """
    while not os.path.exists(filepath):
        print(f"[*] Đang đợi file {filepath} được tạo...")
        time.sleep(2)
        
    with open(filepath, 'r', encoding='utf-8') as f:
        f.seek(0, os.SEEK_END)
        print(f"[*] Bắt đầu đọc file: {filepath} ở chế độ Real-time...")
        
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.1)
                continue
            yield line

def main():
    parser = argparse.ArgumentParser(description="Suricata eve.json Real-time Custom Pipeline")
    parser.add_argument(
        "-f", "--file",
        help="Đường dẫn tới file eve.json (/var/log/suricata/eve.json)",
        default="/var/log/suricata/eve.json"
    )
    args = parser.parse_args()
    
    eve_log_path = args.file
    print(f"[*] Khởi tạo Custom Pipeline...")
    print(f"[*] Nhấn Ctrl+C để dừng.")
    
    try:
        for line in tail_file(eve_log_path):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
                process_event(event)
            except json.JSONDecodeError:
                print(f"[!] Lỗi phân tích JSON tại dòng: {line[:100]}...")
            except Exception as e:
                print(f"[!] Lỗi khi xử lý event: {e}")
    except KeyboardInterrupt:
        print("\n[*] Quá trình đọc bị hủy bởi người dùng. Đang thoát...")

if __name__ == "__main__":
    main()
