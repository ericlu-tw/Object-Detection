import os
import cv2
import numpy as np
import json

# 定義訓練集路徑
TRAINING_SET_PATH = 'TrainingSet/TrainingSet'

# 存儲標註的字典
annotations = {}

# 當前圖像和邊界框
current_image = None
current_image_name = None
drawing = False
top_left_pt = None
bottom_right_pt = None

# 回調函數：處理滑鼠事件
def draw_rectangle(event, x, y, flags, param):
    global drawing, top_left_pt, bottom_right_pt, current_image
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        top_left_pt = (x, y)
    
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        bottom_right_pt = (x, y)
        # 繪製矩形
        cv2.rectangle(current_image, top_left_pt, bottom_right_pt, (0, 255, 0), 2)
        cv2.imshow('Annotation Tool', current_image)
    
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        # 顯示動態矩形
        img_copy = current_image.copy()
        cv2.rectangle(img_copy, top_left_pt, (x, y), (0, 255, 0), 2)
        cv2.imshow('Annotation Tool', img_copy)

# 保存標註
def save_annotation():
    global top_left_pt, bottom_right_pt, current_image, current_image_name, annotations
    
    if top_left_pt and bottom_right_pt and current_image_name:
        # 獲取圖像尺寸
        height, width = current_image.shape[:2]
        
        # 計算YOLO格式的標註 (x_center, y_center, width, height) - 相對座標
        x1, y1 = top_left_pt
        x2, y2 = bottom_right_pt
        
        # 確保座標順序正確
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        # 轉換為YOLO格式
        x_center = (x1 + x2) / 2 / width
        y_center = (y1 + y2) / 2 / height
        w = (x2 - x1) / width
        h = (y2 - y1) / height
        
        # 保存標註
        annotations[current_image_name] = [x_center, y_center, w, h]
        print(f"已保存 {current_image_name} 的標註: [{x_center:.4f}, {y_center:.4f}, {w:.4f}, {h:.4f}]")
        
        # 重置
        top_left_pt = None
        bottom_right_pt = None

# 主函數
def main():
    global current_image, current_image_name, annotations
    
    # 創建視窗並設置滑鼠回調
    cv2.namedWindow('Annotation Tool')
    cv2.setMouseCallback('Annotation Tool', draw_rectangle)
    
    # 獲取所有圖像文件
    image_files = [f for f in os.listdir(TRAINING_SET_PATH) if f.endswith('.jpg')]
    image_files.sort()
    
    # 嘗試加載現有標註
    if os.path.exists('annotations.json'):
        with open('annotations.json', 'r') as f:
            annotations = json.load(f)
    
    index = 0
    while index < len(image_files):
        # 加載圖像
        current_image_name = image_files[index]
        image_path = os.path.join(TRAINING_SET_PATH, current_image_name)
        current_image = cv2.imread(image_path)
        
        # 顯示已有標註（如果存在）
        if current_image_name in annotations:
            x_center, y_center, w, h = annotations[current_image_name]
            height, width = current_image.shape[:2]
            
            # 轉換回像素座標
            x1 = int((x_center - w/2) * width)
            y1 = int((y_center - h/2) * height)
            x2 = int((x_center + w/2) * width)
            y2 = int((y_center + h/2) * height)
            
            cv2.rectangle(current_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 顯示圖像和指示
        cv2.imshow('Annotation Tool', current_image)
        print(f"\n當前圖像: {current_image_name} ({index+1}/{len(image_files)})")
        print("按 's' 保存當前標註")
        print("按 'n' 下一張圖像")
        print("按 'p' 上一張圖像")
        print("按 'q' 退出並保存")
        
        # 等待按鍵
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('s'):
            save_annotation()
        elif key == ord('n'):
            index += 1
        elif key == ord('p'):
            index = max(0, index - 1)
        elif key == ord('q'):
            break
    
    # 保存所有標註
    with open('annotations.json', 'w') as f:
        json.dump(annotations, f)
    
    print(f"已保存 {len(annotations)} 個標註到 annotations.json")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()