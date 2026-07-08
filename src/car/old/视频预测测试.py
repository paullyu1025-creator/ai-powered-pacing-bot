import cv2
import serial
import numpy as np
import threading
import queue
import time
from ultralytics import YOLO
from concurrent.futures import ThreadPoolExecutor

# PID控制器类
class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0
        self.integral = 0
    
    def update(self, error):
        self.integral += error
        derivative = error - self.prev_error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        return output

# 初始化串口（根据实际情况修改端口和波特率）
try:
    ser = serial.Serial('/dev/ttyUSB0', 9600, timeout=1)
except:
    print("警告：无法打开串口，将在控制台输出")
    ser = None

# 初始化PID控制器（调整参数以适配舵机控制）
# kp: 比例系数，控制响应速度（降低以减小转向幅度）
# ki: 积分系数，消除稳态误差
# kd: 微分系数，减少超调（降低以减小转向幅度）
pid = PIDController(kp=0.12, ki=0.008, kd=0.04)

# 舵机角度限制
SERVO_MIN = 0     # 最小角度（最右转）
SERVO_MAX = 160   # 最大角度（最左转）
SERVO_CENTER = 90  # 中心角度（直行）

# 异步推理管理器（多线程并行推理，充分利用多个NPU核心）
class AsyncInferenceManager:
    def __init__(self, model, buffer_size=5, num_threads=3):
        self.model = model
        self.input_queue = queue.Queue(maxsize=buffer_size)
        self.output_queue = queue.Queue(maxsize=buffer_size)
        self.stopped = False
        self.num_threads = num_threads
        # 创建多个推理线程，充分利用NPU的3个核心
        self.threads = []
        for i in range(num_threads):
            thread = threading.Thread(target=self._inference_loop, args=(i,), daemon=True)
            thread.start()
            self.threads.append(thread)
        print(f"已启动 {num_threads} 个推理线程")
        
    def _inference_loop(self, thread_id):
        """推理循环线程"""
        while not self.stopped:
            try:
                frame = self.input_queue.get(timeout=0.1)
                # 执行推理
                results = self.model(frame, stream=False, stream_buffer=False, iou=0.4, 
                                   visualize=False, show=False, show_boxes=False, verbose=False)
                result = results[0] if results else None
                self.output_queue.put(result)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"推理线程{thread_id}错误: {e}")
                self.output_queue.put(None)
    
    def put(self, frame):
        """提交帧到推理队列"""
        if not self.stopped and not self.input_queue.full():
            self.input_queue.put(frame)
            return True
        return False
    
    def get(self):
        """获取推理结果（非阻塞）"""
        if self.output_queue.empty():
            return None, False
        result = self.output_queue.get()
        return result, True
    
    def release(self):
        """释放资源"""
        self.stopped = True
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=2)

# 加载RKNN模型（使用模型文件夹）
print("正在加载RKNN模型...")
model = YOLO("v4n-best_rknn_model", task='segment')
print("模型加载完成")

# 使用Video文件夹中的视频，从第900帧开始
start_frame = 900
video_path = "Video/29cdf2c474d67012b18cf98e4239670a.mp4"
buffer_size = 3  # 缓冲队列大小

# 获取视频总帧数
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

print(f"视频总帧数: {total_frames}")
print(f"从第{start_frame}帧开始播放")

# 初始化异步推理管理器，使用3个线程充分利用3个NPU核心
inference_manager = AsyncInferenceManager(model, buffer_size=buffer_size, num_threads=3)

print("开始处理视频...")

# 性能统计
fps_start_time = time.time()
fps_frame_count = 0
current_frame = start_frame
init_time = time.time()
# 用于显示的FPS计算
display_fps = 0.0
display_fps_time = time.time()
display_fps_count = 0

# 主循环
while cap.isOpened():
    # 读取新帧并提交到推理队列
    ret, frame = cap.read()
    if not ret:
        print("视频读取完毕")
        break
    
    # 提交当前帧到推理队列
    while not inference_manager.put(frame):
        # 队列满了，先处理一些结果
        result, flag = inference_manager.get()
        if flag and result is not None:
            # 处理这一帧
            fps_frame_count += 1
            current_frame += 1
            # 这里先不显示，继续循环直到能提交新帧
            break
        time.sleep(0.001)
    
    # 尝试获取处理结果
    result, flag = inference_manager.get()
    if not flag or result is None:
        continue
    
    # result 现在是 ultralytics.engine.results.Results 对象
    # 可以直接调用 .plot() 方法进行可视化
    annotated_frame = result.plot()
    
    # 获取图像尺寸
    height, width = annotated_frame.shape[:2]
    
    # 在图像下方绘制横线和分段
    line_y = int(height * 0.85)  # 横线位置在图像下方85%处
    cv2.line(annotated_frame, (0, line_y), (width, line_y), (0, 255, 0), 2)
    
    # 绘制12个分段标记
    segment_width = width / 12
    for i in range(13):
        x = int(i * segment_width)
        cv2.line(annotated_frame, (x, line_y - 10), (x, line_y + 10), (0, 255, 0), 2)
    
    # 标注左转、直行、右转区域
    cv2.putText(annotated_frame, "LEFT", (int(segment_width * 1.5), line_y - 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(annotated_frame, "STRAIGHT", (int(segment_width * 5.5), line_y - 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(annotated_frame, "RIGHT", (int(segment_width * 9.5), line_y - 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # 检测轨迹线并分析弯曲方向
    if result.masks is not None and len(result.masks) > 0:
        # 获取分割掩码
        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes.data.cpu().numpy()
        
        # 在多个高度处采样轨迹线，从远到近
        sample_lines = [
            int(height * 0.4),   # 远处（图像上方）
            int(height * 0.55),  # 中远
            int(height * 0.7),   # 中近
            int(height * 0.85)   # 近处（图像下方）
        ]
        
        # 找到trackline的mask
        trackline_mask = None
        for i, (mask, box) in enumerate(zip(masks, boxes)):
            class_id = int(box[5])
            # 假设class_id=1是trackline
            if class_id == 1:
                # 调整mask大小到原图
                trackline_mask = cv2.resize(mask, (width, height))
                break
        
        # 判断转向
        direction = "STRAIGHT"
        if trackline_mask is not None:
            # 在多个采样线上提取轨迹中心点
            sample_points = []
            for sample_y in sample_lines:
                line_mask = trackline_mask[sample_y, :]
                line_positions = np.where(line_mask > 0.5)[0]
                if len(line_positions) > 0:
                    center_x = np.mean(line_positions)
                    sample_points.append((center_x, sample_y))
                    # 在图像上绘制采样点（仅最下方）
                    if sample_y == sample_lines[-1]:
                        cv2.circle(annotated_frame, (int(center_x), sample_y), 5, (255, 255, 0), -1)
            
            # 绘制采样线（仅最下方）
            cv2.line(annotated_frame, (0, sample_lines[-1]), (width, sample_lines[-1]), (0, 255, 255), 2)
            
            if len(sample_points) >= 1:
                # 使用最近处（最下方）的轨迹点进行判断
                near_point = sample_points[-1]  # 最近处
                trackline_x = near_point[0]
                
                # 将图像宽度分成12段
                segment_width = width / 12
                
                # 绘制12段区域的分隔线
                for i in range(13):
                    x = int(i * segment_width)
                    cv2.line(annotated_frame, (x, sample_lines[-1] - 10), (x, sample_lines[-1] + 10), (0, 255, 0), 2)
                
                # 标注左转、直行、右转区域
                cv2.putText(annotated_frame, "LEFT", (int(segment_width * 1.5), sample_lines[-1] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(annotated_frame, "STRAIGHT", (int(segment_width * 5.5), sample_lines[-1] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(annotated_frame, "RIGHT", (int(segment_width * 9.5), sample_lines[-1] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # 计算轨迹线所在的段数（0-11，共12段）
                segment_index = int(trackline_x / segment_width)
                # 确保segment_index在有效范围内
                segment_index = max(0, min(11, segment_index))
                
                # 优化识别效果：中间4段（4,5,6,7）强制直行
                # 段分布：0,1,2,3(左转) | 4,5,6,7(直行) | 8,9,10,11(右转)
                center_x = width / 2
                error = trackline_x - center_x
                
                if 4 <= segment_index <= 7:
                    # 轨迹在中间4段，强制直行，不使用PID控制
                    command = 90  # 强制90度直行
                    direction = "STRAIGHT"
                    pid_output = 0.0  # 不使用PID
                    # 重置PID状态，避免积分累积影响后续转向
                    pid.integral = 0
                    pid.prev_error = 0
                else:
                    # 轨迹不在中间区域，使用PID算法计算转向
                    # 根据轨迹线位置使用PID算法计算舵机角度
                    # 角度定义：0度（最右转）<---> 90度（直行）<---> 160度（最左转）
                    # error为负：轨迹在左边，需要左转（角度>90）
                    # error为正：轨迹在右边，需要右转（角度<90）
                    
                    # 计算PID输出
                    pid_output = pid.update(error)
                    
                    # 计算舵机角度：基准值90度 - PID输出
                    servo_angle = SERVO_CENTER - pid_output
                    
                    # 限制舵机角度在60-120度之间（右转60度，直行90度，左转120度）
                    servo_angle = max(60, min(120, servo_angle))
                    command = int(servo_angle)
                    
                    # 判断转向方向
                    if segment_index < 4:
                        direction = "LEFT"
                    else:  # segment_index > 7
                        direction = "RIGHT"
                
                # 发送舵机控制命令
                if ser:
                    ser.write(f"{command}\n".encode())
                
                print(f"{direction} - 角度: {command}°, 段: {segment_index}, Error: {error:.1f}, PID: {pid_output:.2f}")
                
                # 在图像上显示视频播放进度
                progress_percent = (current_frame / total_frames) * 100
                cv2.putText(annotated_frame, f"Frame: {current_frame}/{total_frames} ({progress_percent:.1f}%)", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # 在图像上显示当前方向和关键信息
                cv2.putText(annotated_frame, f"Direction: {direction} ({command}deg)", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(annotated_frame, f"Segment: {segment_index}/12", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Error: {error:.1f} PID: {pid_output:.2f}", (10, 115), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # 绘制中心线
                cv2.line(annotated_frame, (int(center_x), 0), (int(center_x), height), (255, 0, 255), 2)
    
    # 递增当前帧计数
    current_frame += 1
    
    # 计算并显示FPS（控制台输出）
    fps_frame_count += 1
    if fps_frame_count % 30 == 0:
        fps_end_time = time.time()
        fps = 30 / (fps_end_time - fps_start_time)
        fps_start_time = fps_end_time
        print(f"FPS: {fps:.2f}")
    
    # 计算实时显示FPS（每帧更新）
    display_fps_count += 1
    if display_fps_count >= 10:  # 每10帧更新一次显示FPS
        current_time = time.time()
        elapsed = current_time - display_fps_time
        if elapsed > 0:
            display_fps = display_fps_count / elapsed
        display_fps_time = current_time
        display_fps_count = 0
    
    # 在图像上显示FPS
    if display_fps > 0:
        cv2.putText(annotated_frame, f"FPS: {display_fps:.1f}", (width - 150, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # 显示带有标注的帧
    cv2.imshow("YOLO Inference", annotated_frame)

    # 如果按下 'q' 键，则退出循环
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("用户退出")
        break

# 统计并显示总体性能
total_time = time.time() - init_time
total_fps = fps_frame_count / total_time if total_time > 0 else 0
print(f"\n处理总帧数: {fps_frame_count}")
print(f"总处理时间: {total_time:.2f}秒")
print(f"平均帧率: {total_fps:.2f} FPS")

# 释放资源
cap.release()
cv2.destroyAllWindows()
inference_manager.release()

# 关闭串口
if ser:
    ser.close()