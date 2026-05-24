import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import argparse

# --- Глобальные переменные ---
line_points = []
counter_up = 0  # Пересечения в одну сторону
counter_down = 0  # Пересечения в другую сторону
tracked_ids = set()  # ID, которые уже пересекали линию
crossed_directions = {}  # {track_id: direction}
frame_count = 0

def draw_line_callback(event, x, y, flags, param):
    """Обработка кликов мыши для задания линии"""
    global line_points, counter_up, counter_down, tracked_ids, crossed_directions
    if event == cv2.EVENT_LBUTTONDOWN and len(line_points) < 2:
        line_points.append((x, y))
        if len(line_points) == 2:
            # Сброс счетчиков при задании новой линии
            counter_up = 0
            counter_down = 0
            tracked_ids = set()
            crossed_directions = {}
            print(f"Линия задана: {line_points[0]} -> {line_points[1]}")

def point_to_line_distance(point, line_start, line_end):
    """Расстояние от точки до отрезка"""
    x, y = point
    x1, y1 = line_start
    x2, y2 = line_end
    denom = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    if denom == 0:
        return np.sqrt((x - x1)**2 + (y - y1)**2)
    t = max(0, min(1, ((x - x1)*(x2 - x1) + (y - y1)*(y2 - y1)) / (denom**2)))
    proj_x = x1 + t * (x2 - x1)
    proj_y = y1 + t * (y2 - y1)
    return np.sqrt((x - proj_x)**2 + (y - proj_y)**2)

def is_crossing(prev_pos, curr_pos, line_start, line_end):
    """Проверяет, пересек ли объект линию между двумя позициями"""
    # Используем векторное произведение для определения стороны линии
    def cross_product_sign(p1, p2, p3):
        """Знак векторного произведения (p2-p1) x (p3-p1)"""
        return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
    
    sign_prev = cross_product_sign(line_start, line_end, prev_pos)
    sign_curr = cross_product_sign(line_start, line_end, curr_pos)
    
    # Пересечение произошло, если знаки разные
    return sign_prev * sign_curr < 0

def get_direction(prev_pos, curr_pos, line_start, line_end):
    """Определяет направление пересечения (1 или -1)"""
    # Вектор линии
    line_vec = np.array([line_end[0] - line_start[0], line_end[1] - line_start[1]])
    # Вектор движения
    move_vec = np.array([curr_pos[0] - prev_pos[0], curr_pos[1] - prev_pos[1]])
    # Нормаль к линии
    normal = np.array([-line_vec[1], line_vec[0]])
    
    # Проекция движения на нормаль определяет направление
    return np.sign(np.dot(move_vec, normal))

def process_video(video_path, output_path=None, show=True):
    global line_points, counter_up, counter_down, tracked_ids, crossed_directions, frame_count
    
    # Загрузка моделей
    print("Загрузка YOLOv8...")
    detector = YOLO('yolov8n.pt')  # или yolov8s.pt для лучшего качества
    
    print("Инициализация DeepSORT...")
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        nms_max_overlap=0.5,
        max_cosine_distance=0.6,
        nn_budget=None,
        override_track_class=None
    )
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Ошибка открытия видео")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    else:
        out = None
    
    # Окно для интерактивного задания линии
    cv2.namedWindow('People Counter', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('People Counter', draw_line_callback)
    
    print("\nИнструкция:")
    print("1. ЛКМ на видео 2 раза, чтобы задать линию пересечения")
    print("2. После задания линии счетчик автоматически начнется")
    print("3. Нажать 'r' для сброса линии и счетчиков")
    print("4. Нажать 'q' для выхода\n")
    
    prev_tracks = {}  # {track_id: (x, y)}
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Детекция людей (класс 0 в COCO - person)
        results = detector(frame, classes=[0], verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                if conf > 0.4:  # Порог уверенности
                    detections.append(([x1, y1, x2-x1, y2-y1], conf, 'person'))
        
        # Обновление трекинга
        tracks = tracker.update_tracks(detections, frame=frame)
        
        # Обработка пересечений
        current_tracks = {}
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            bbox = track.to_ltrb()  # left, top, right, bottom
            center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
            current_tracks[track_id] = center
            
            # Если линия задана и есть предыдущая позиция
            if len(line_points) == 2 and track_id in prev_tracks:
                prev_center = prev_tracks[track_id]
                
                # Проверяем пересечение
                if is_crossing(prev_center, center, line_points[0], line_points[1]):
                    # Определяем направление
                    direction = get_direction(prev_center, center, line_points[0], line_points[1])
                    
                    if track_id not in crossed_directions:
                        crossed_directions[track_id] = direction
                        if direction > 0:
                            counter_up += 1
                        else:
                            counter_down += 1
            
            # Отрисовка bbox и ID
            color = (0, 255, 0) if track_id in crossed_directions else (255, 255, 255)
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), color, 2)
            cv2.putText(frame, f'ID:{track_id}', (int(bbox[0]), int(bbox[1]) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        prev_tracks = current_tracks.copy()
        
        # Отрисовка линии
        if len(line_points) == 2:
            cv2.line(frame, line_points[0], line_points[1], (0, 0, 255), 3)
            # Стрелки направления
            mid_x = (line_points[0][0] + line_points[1][0]) // 2
            mid_y = (line_points[0][1] + line_points[1][1]) // 2
            cv2.putText(frame, f'Up: {counter_up}', (mid_x - 50, mid_y - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f'Down: {counter_down}', (mid_x - 50, mid_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(frame, f'Total: {counter_up + counter_down}', (mid_x - 50, mid_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        elif len(line_points) == 1:
            cv2.circle(frame, line_points[0], 5, (0, 0, 255), -1)
            cv2.putText(frame, 'Click 2nd point', (line_points[0][0] + 10, line_points[0][1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(frame, 'Click 2 points to set line', (width//2 - 150, height//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Инфо-панель
        cv2.putText(frame, f'FPS: {1/(cap.get(cv2.CAP_PROP_POS_MSEC)/1000 - cap.get(cv2.CAP_PROP_POS_MSEC)/1000 + 0.01):.1f}', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        if show:
            cv2.imshow('People Counter', frame)
        
        if out:
            out.write(frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            line_points = []
            counter_up = 0
            counter_down = 0
            tracked_ids = set()
            crossed_directions = {}
            prev_tracks = {}
            print("Счетчик сброшен")
    
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    
    print(f"\nИтоговый результат:")
    print(f"Направление 1: {counter_up}")
    print(f"Направление 2: {counter_down}")
    print(f"Всего пересечений: {counter_up + counter_down}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='People Counter через линию')
    parser.add_argument('--video', type=str, default='video.mp4', help='Путь к видео')
    parser.add_argument('--output', type=str, default=None, help='Путь для сохранения результата')
    parser.add_argument('--no-show', action='store_true', help='Не показывать окно')
    args = parser.parse_args()
    
    process_video(args.video, args.output, not args.no_show)