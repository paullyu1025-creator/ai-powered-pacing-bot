import cv2
import numpy as np
import time
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
from rknnlite.api import RKNNLite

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

# 初始化串口
try:
    import serial
    ser = serial.Serial('/dev/ttyUSB0', 9600, timeout=1)
    print("串口已打开")
except ImportError:
    print("警告：未安装pyserial模块，将在控制台输出")
    ser = None
except Exception as e:
    print(f"警告：无法打开串口 ({e})，将在控制台输出")
    ser = None

# 初始化PID控制器
pid = PIDController(kp=0.12, ki=0.008, kd=0.04)

# 舵机角度限制
SERVO_MIN = 60
SERVO_MAX = 120
SERVO_CENTER = 90

# ==================== RKNN Pool Executor ====================

def initRKNN(rknnModel, id=0):
    """初始化RKNN实例并绑定到指定NPU核心"""
    rknn_lite = RKNNLite()
    ret = rknn_lite.load_rknn(rknnModel)
    if ret != 0:
        print(f"加载RKNN模型失败: {rknnModel}")
        exit(ret)
    
    # 根据id绑定到不同的NPU核心
    if id == 0:
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
    elif id == 1:
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_1)
    elif id == 2:
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_2)
    else:
        ret = rknn_lite.init_runtime()
    
    if ret != 0:
        print(f"初始化RKNN运行时失败，core_id={id}")
        exit(ret)
    
    print(f"RKNN模型已加载到NPU Core {id}")
    return rknn_lite


def initRKNNs(rknnModel, TPEs=3):
    """初始化多个RKNN实例"""
    rknn_list = []
    for i in range(TPEs):
        rknn_list.append(initRKNN(rknnModel, i % 3))
    return rknn_list


class RKNNPoolExecutor:
    """RKNN线程池执行器"""
    def __init__(self, rknnModel, TPEs, func):
        self.TPEs = TPEs
        self.queue = Queue()
        self.rknnPool = initRKNNs(rknnModel, TPEs)
        self.pool = ThreadPoolExecutor(max_workers=TPEs)
        self.func = func
        self.num = 0
        print(f"RKNN线程池已初始化，使用 {TPEs} 个线程")
    
    def put(self, frame):
        """提交帧到线程池处理"""
        self.queue.put(self.pool.submit(
            self.func, 
            self.rknnPool[self.num % self.TPEs], 
            frame
        ))
        self.num += 1
    
    def get(self):
        """获取处理结果"""
        if self.queue.empty():
            return None, False
        fut = self.queue.get()
        return fut.result(), True
    
    def release(self):
        """释放资源"""
        self.pool.shutdown()
        for rknn_lite in self.rknnPool:
            rknn_lite.release()


# ==================== 图像预处理 ====================

def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    """等比例缩放并填充"""
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    
    dw /= 2
    dh /= 2
    
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right,
                            cv2.BORDER_CONSTANT, value=color)
    
    return im, ratio, (left, top)


# ==================== YOLO后处理函数 ====================

# 推理参数
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = 640

def filter_boxes(boxes, box_confidences, box_class_probs):
    """过滤置信度低的检测框"""
    box_confidences = box_confidences.reshape(-1)
    candidate, class_num = box_class_probs.shape
    
    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    
    _class_pos = np.where(class_max_score * box_confidences >= OBJ_THRESH)
    scores = (class_max_score * box_confidences)[_class_pos]
    
    boxes = boxes[_class_pos]
    classes = classes[_class_pos]
    
    return boxes, classes, scores


def nms_boxes(boxes, scores):
    """非极大值抑制"""
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    
    areas = w * h
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
        
        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1
        
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    
    keep = np.array(keep)
    return keep


def dfl(position):
    """Distribution Focal Loss解码"""
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w)
    
    # Softmax
    e_y = np.exp(y - np.max(y, axis=2, keepdims=True))
    y = e_y / np.sum(e_y, axis=2, keepdims=True)
    
    acc_metrix = np.arange(mc).reshape(1, 1, mc, 1, 1)
    y = (y * acc_metrix).sum(2)
    return y


def box_process(position):
    """处理边界框坐标"""
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([IMG_SIZE // grid_h, IMG_SIZE // grid_w]).reshape(1, 2, 1, 1)
    
    position = dfl(position)
    box_xy = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)
    
    return xyxy


def yolo11_combined_output_process(outputs):
    """
    处理YOLO11合并输出格式
    通常格式: [1, 116, 8400] 或类似
    其中116 = 4(box) + 2(classes) + 32(mask_coeff) + ...
    """
    output = outputs[0]  # [1, C, N]
    
    # 转置为 [N, C]
    if len(output.shape) == 3:
        output = output[0].T  # [8400, 116]
    elif len(output.shape) == 2:
        output = output.T
    
    # 提取各部分
    num_classes = 2  # objects, trackline
    boxes_raw = output[:, 0:4]  # [N, 4] - xywh或xyxy格式
    class_scores = output[:, 4:4+num_classes]  # [N, 2]
    
    # 检查是否有mask系数
    mask_coeffs = None
    if output.shape[1] > 4 + num_classes:
        mask_coeffs = output[:, 4+num_classes:]  # [N, 32]
    
    # 过滤低置信度
    max_scores = np.max(class_scores, axis=1)
    classes = np.argmax(class_scores, axis=1)
    
    mask = max_scores >= OBJ_THRESH
    boxes_raw = boxes_raw[mask]
    classes = classes[mask]
    scores = max_scores[mask]
    if mask_coeffs is not None:
        mask_coeffs = mask_coeffs[mask]
    
    if len(boxes_raw) == 0:
        return None, None, None, None
    
    # 转换box格式 (xywh -> xyxy)
    boxes = np.zeros_like(boxes_raw)
    boxes[:, 0] = boxes_raw[:, 0] - boxes_raw[:, 2] / 2  # x1
    boxes[:, 1] = boxes_raw[:, 1] - boxes_raw[:, 3] / 2  # y1
    boxes[:, 2] = boxes_raw[:, 0] + boxes_raw[:, 2] / 2  # x2
    boxes[:, 3] = boxes_raw[:, 1] + boxes_raw[:, 3] / 2  # y2
    
    # NMS
    nboxes, nclasses, nscores, nmask_coeffs = [], [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c_val = classes[inds]
        s = scores[inds]
        mc = mask_coeffs[inds] if mask_coeffs is not None else None
        
        keep = nms_boxes(b, s)
        
        if len(keep) != 0:
            nboxes.append(b[keep])
            nclasses.append(c_val[keep])
            nscores.append(s[keep])
            if mc is not None:
                nmask_coeffs.append(mc[keep])
    
    if len(nboxes) == 0:
        return None, None, None, None
    
    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)
    
    # 暂时不处理masks（如果需要，需要额外的mask原型输出）
    masks = None
    
    return boxes, classes, scores, masks


def yolo11_seg_post_process(outputs):
    """
    YOLO11-seg后处理
    outputs: RKNN推理输出
    """
    # 首次调用时打印输出形状用于调试
    if not hasattr(yolo11_seg_post_process, 'debug_printed'):
        print(f"\n=== RKNN输出调试信息 ===")
        print(f"输出数量: {len(outputs)}")
        for i, out in enumerate(outputs):
            print(f"Output[{i}] shape: {out.shape}, dtype: {out.dtype}")
        print("=" * 40 + "\n")
        yolo11_seg_post_process.debug_printed = True
    
    # YOLO11n-seg可能使用合并输出格式
    # 检查是否是单输出格式 [1, 116, 8400] (84+32=116: 4box+2class+32mask_coeff, 8400个anchor)
    if len(outputs) == 1:
        return yolo11_combined_output_process(outputs)
    
    # 检查第一个输出的维度
    if len(outputs) > 0:
        first_shape = outputs[0].shape
        if len(first_shape) == 3 and first_shape[1] > 50:
            # 合并输出格式
            return yolo11_combined_output_process(outputs)
    
    # 原多输出格式处理
    boxes, scores, classes_conf, mask_coeffs = [], [], [], []
    default_branch = 3
    pair_per_branch = 3  # box, class, mask_coeff
    
    # 处理3个检测头
    for i in range(default_branch):
        boxes.append(box_process(outputs[pair_per_branch * i]))
        classes_conf.append(outputs[pair_per_branch * i + 1])
        scores.append(np.ones_like(outputs[pair_per_branch * i + 1][:, :1, :, :], dtype=np.float32))
        mask_coeffs.append(outputs[pair_per_branch * i + 2])
    
    # mask原型（最后一个输出）
    mask_proto = outputs[-1] if len(outputs) == 10 else None
    
    def sp_flatten(_in):
        ch = _in.shape[1]
        _in = _in.transpose(0, 2, 3, 1)
        return _in.reshape(-1, ch)
    
    boxes = [sp_flatten(_v) for _v in boxes]
    classes_conf = [sp_flatten(_v) for _v in classes_conf]
    scores = [sp_flatten(_v) for _v in scores]
    mask_coeffs = [sp_flatten(_v) for _v in mask_coeffs]
    
    boxes = np.concatenate(boxes)
    classes_conf = np.concatenate(classes_conf)
    scores = np.concatenate(scores)
    mask_coeffs = np.concatenate(mask_coeffs)
    
    # 置信度过滤
    boxes, classes, scores = filter_boxes(boxes, scores, classes_conf)
    
    if len(boxes) == 0:
        return None, None, None, None
    
    # 保留mask系数
    box_indices = []
    for i in range(len(boxes)):
        box_indices.append(i)
    mask_coeffs = mask_coeffs[box_indices] if len(box_indices) > 0 else None
    
    # NMS
    nboxes, nclasses, nscores, nmask_coeffs = [], [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c_val = classes[inds]
        s = scores[inds]
        mc = mask_coeffs[inds] if mask_coeffs is not None else None
        
        keep = nms_boxes(b, s)
        
        if len(keep) != 0:
            nboxes.append(b[keep])
            nclasses.append(c_val[keep])
            nscores.append(s[keep])
            if mc is not None:
                nmask_coeffs.append(mc[keep])
    
    if len(nboxes) == 0:
        return None, None, None, None
    
    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)
    mask_coeffs = np.concatenate(nmask_coeffs) if len(nmask_coeffs) > 0 else None
    
    # 生成masks（如果有mask原型）
    masks = None
    if mask_proto is not None and mask_coeffs is not None:
        # mask_proto shape: [1, 32, 160, 160]
        # mask_coeffs shape: [N, 32]
        mask_proto = mask_proto[0]  # [32, 160, 160]
        masks = []
        for coeff in mask_coeffs:
            # 矩阵乘法: [32] @ [32, 160, 160] -> [160, 160]
            mask = np.tensordot(coeff, mask_proto, axes=([0], [0]))
            mask = 1 / (1 + np.exp(-mask))  # sigmoid
            masks.append(mask)
        masks = np.array(masks)  # [N, 160, 160]
    
    return boxes, classes, scores, masks


# ==================== 绘制和控制函数 ====================

def draw_detections(frame, boxes, classes, scores, masks, ratio, padding):
    """
    绘制检测结果并计算舵机控制角度
    """
    height, width = frame.shape[:2]
    
    # 绘制检测框和masks
    if boxes is not None and len(boxes) > 0:
        for i, (box, cls, score) in enumerate(zip(boxes, classes, scores)):
            x1, y1, x2, y2 = box
            # 坐标转换回原始图像
            x1 = int((x1 - padding[0]) / ratio[0])
            y1 = int((y1 - padding[1]) / ratio[1])
            x2 = int((x2 - padding[0]) / ratio[0])
            y2 = int((y2 - padding[1]) / ratio[1])
            
            # 绘制边界框
            color = (0, 255, 0) if cls == 1 else (255, 0, 0)  # trackline=绿色，其他=红色
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            label = f"Class {int(cls)}: {score:.2f}"
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # 绘制mask（如果存在）
            if masks is not None and i < len(masks):
                mask = masks[i]
                # 将mask缩放到原始图像尺寸
                mask_resized = cv2.resize(mask, (width, height))
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                
                # 创建彩色mask
                colored_mask = np.zeros_like(frame)
                colored_mask[:, :] = color
                
                # 叠加mask
                frame = np.where(mask_binary[:, :, None] == 1, 
                                cv2.addWeighted(frame, 0.7, colored_mask, 0.3, 0),
                                frame)
    
    # 绘制横线和分段（85%位置）
    line_y = int(height * 0.85)
    cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 0), 2)
    
    segment_width = width / 12
    for i in range(13):
        x = int(i * segment_width)
        cv2.line(frame, (x, line_y - 10), (x, line_y + 10), (0, 255, 0), 2)
    
    # 标注区域
    cv2.putText(frame, "LEFT", (int(segment_width * 1.5), line_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, "STRAIGHT", (int(segment_width * 5.5), line_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, "RIGHT", (int(segment_width * 9.5), line_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    command = 90
    direction = "STRAIGHT"
    error = 0.0
    pid_output = 0.0
    segment_index = 6
    
    # 检测轨迹线并控制
    if boxes is not None and len(boxes) > 0:
        cv2.putText(frame, f"Detected: {len(boxes)} objects", (10, 135),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 找到trackline（类别1）
        found_trackline = False
        for i, (box, cls) in enumerate(zip(boxes, classes)):
            if int(cls) == 1 and masks is not None and i < len(masks):
                found_trackline = True
                
                # 获取mask并缩放到原始尺寸
                mask = masks[i]
                trackline_mask = cv2.resize(mask, (width, height))
                
                # 在85%位置采样
                line_mask = trackline_mask[line_y, :]
                line_positions = np.where(line_mask > 0.5)[0]
                
                if len(line_positions) > 0:
                    # 计算轨迹中心
                    trackline_x = np.mean(line_positions)
                    
                    # 绘制中心点
                    cv2.circle(frame, (int(trackline_x), line_y), 5, (255, 255, 0), -1)
                    
                    # 计算所在段
                    segment_index = int(trackline_x / segment_width)
                    segment_index = max(0, min(11, segment_index))
                    
                    # 计算误差
                    center_x = width / 2
                    error = trackline_x - center_x
                    
                    # 判断是否在中间4段（直行区域）
                    if 4 <= segment_index <= 7:
                        # 直行
                        command = 90
                        direction = "STRAIGHT"
                        pid_output = 0.0
                        # 重置PID状态
                        pid.integral = 0
                        pid.prev_error = 0
                    else:
                        # 使用PID计算转向角度
                        pid_output = pid.update(error)
                        servo_angle = SERVO_CENTER - pid_output
                        servo_angle = max(SERVO_MIN, min(SERVO_MAX, servo_angle))
                        command = int(servo_angle)
                        
                        if segment_index < 4:
                            direction = "LEFT"
                        else:
                            direction = "RIGHT"
                    
                    # 绘制中心线
                    cv2.line(frame, (int(center_x), 0), (int(center_x), height), (255, 0, 255), 2)
                    
                    break
        
        # 如果没有找到trackline，显示提示
        if not found_trackline:
            cv2.putText(frame, "No trackline detected", (10, 160),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    else:
        # 没有检测到任何目标
        cv2.putText(frame, "No objects detected", (10, 135),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # 显示控制信息
    cv2.putText(frame, f"Direction: {direction} ({command}deg)", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(frame, f"Segment: {segment_index}/12", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Error: {error:.1f} PID: {pid_output:.2f}", (10, 85),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame, command, direction


def myFunc(rknn_lite, frame):
    """
    处理函数 - 由线程池调用，使用原生RKNN推理
    参数：
        rknn_lite: RKNN实例（已绑定到特定NPU核心）
        frame: 输入帧
    返回：
        处理后的帧
    """
    try:
        import threading
        thread_id = threading.current_thread().name
        
        # 预处理：BGR转RGB并letterbox
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized, ratio, padding = letterbox(img_rgb, new_shape=(IMG_SIZE, IMG_SIZE))
        img_expanded = np.expand_dims(img_resized, 0)
        
        # 原生RKNN推理（这里真正使用绑定的NPU核心）
        outputs = rknn_lite.inference(inputs=[img_expanded], data_format=['nhwc'])
        
        # 调试：打印输出形状（仅首次）
        if not hasattr(myFunc, 'shape_printed'):
            print(f"\n=== RKNN推理输出形状 ===")
            print(f"输出数量: {len(outputs)}")
            for i, out in enumerate(outputs):
                print(f"  Output[{i}]: shape={out.shape}, dtype={out.dtype}")
            print("=" * 50)
            myFunc.shape_printed = True
        
        # 手动后处理
        boxes, classes, scores, masks = yolo11_seg_post_process(outputs)
        
        # 绘制结果和控制
        result_frame, command, direction = draw_detections(
            frame.copy(), boxes, classes, scores, masks, ratio, padding
        )
        
        # 发送控制命令
        if ser:
            ser.write(f"{command}\n".encode())
        
        # 统计信息（每100帧打印一次）
        if not hasattr(myFunc, 'call_count'):
            myFunc.call_count = 0
            myFunc.detect_count = 0
        myFunc.call_count += 1
        if boxes is not None and len(boxes) > 0:
            myFunc.detect_count += 1
        
        if myFunc.call_count % 100 == 0:
            detect_rate = (myFunc.detect_count / myFunc.call_count) * 100
            print(f"[{thread_id}] 已处理: {myFunc.call_count} 帧, 检测率: {detect_rate:.1f}%, 方向: {direction}, 角度: {command}°")
        
        return result_frame
        
    except Exception as e:
        print(f"myFunc处理错误: {e}")
        import traceback
        traceback.print_exc()
        return frame.copy()


# ==================== 主程序 ====================

def main():
    # 配置
    video_path = "Video/29cdf2c474d67012b18cf98e4239670a.mp4"
    rknn_model = "v4n-best_rknn_model/v4n-best-rk3588.rknn"
    start_frame = 900
    thread_count = 3
    
    print("=" * 60)
    print("RKNN多线程视频处理系统")
    print("=" * 60)
    print(f"视频路径: {video_path}")
    print(f"RKNN模型: {rknn_model}")
    print(f"线程数量: {thread_count}")
    print(f"起始帧: {start_frame}")
    print("=" * 60)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    print(f"视频总帧数: {total_frames}")
    print(f"从第{start_frame}帧开始播放")
    
    # 初始化RKNN线程池
    pool = RKNNPoolExecutor(
        rknnModel=rknn_model,
        TPEs=thread_count,
        func=myFunc
    )
    
    # 初始化异步所需的帧（预填充队列）
    # 关键：预填充更多帧确保3个线程都有任务
    print("\n预填充队列...")
    init_frames = []
    prefill_count = thread_count * 2  # 填充6帧（每个线程2帧）
    for i in range(prefill_count):
        ret, frame = cap.read()
        if not ret:
            print("初始化帧时出错")
            cap.release()
            pool.release()
            exit(-1)
        init_frames.append(frame)
        print(f"预加载帧 {i+1}/{prefill_count}")
    
    # 将初始化帧放入池中
    for frame in init_frames:
        pool.put(frame)
    
    print(f"已预填充 {prefill_count} 帧到线程池")
    
    # 性能统计
    frames = 0
    prefill_count = thread_count * 2
    current_frame = start_frame + prefill_count
    init_time = time.time()
    loop_time = time.time()
    
    print("开始处理视频...\n")
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("视频读取完毕")
                break
            
            frames += 1
            current_frame += 1
            
            # 提交新帧到线程池（不阻塞）
            pool.put(frame)
            
            # 获取处理结果（可能会阻塞等待）
            processed_frame, flag = pool.get()
            if not flag:
                # 队列为空，继续提交更多帧
                continue
            
            # 显示进度和FPS
            height, width = processed_frame.shape[:2]
            progress = (current_frame / total_frames) * 100
            cv2.putText(processed_frame, f"Frame: {current_frame}/{total_frames} ({progress:.1f}%)",
                       (10, height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 显示结果
            try:
                cv2.imshow('RKNN Multi-Thread', processed_frame)
            except Exception as e:
                if not hasattr(main, 'display_error_shown'):
                    print(f"显示窗口错误: {e}")
                    main.display_error_shown = True
            
            # 检测按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n用户退出")
                break
            
            # 每30帧显示一次统计
            if frames % 30 == 0:
                fps = 30 / (time.time() - loop_time)
                print(f"30帧平均帧率: {fps:.2f} FPS, 当前帧: {current_frame}")
                loop_time = time.time()
    
    except KeyboardInterrupt:
        print("程序被用户中断")
    
    # 统计总体性能
    total_time = time.time() - init_time
    total_fps = frames / total_time if total_time > 0 else 0
    print(f"\n处理总帧数: {frames}")
    print(f"总处理时间: {total_time:.2f}秒")
    print(f"平均帧率: {total_fps:.2f} FPS")
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    pool.release()
    
    if ser:
        ser.close()
    
    print("程序结束")


if __name__ == "__main__":
    main()
