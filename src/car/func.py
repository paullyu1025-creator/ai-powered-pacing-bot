"""
图像处理和目标检测函数
采用参考项目的方式，所有处理逻辑在myFunc中完成

模型: YOLO11n-seg (Ultralytics YOLO11 nano 实例分割模型)
Classes: 0=objects, 1=trackline
Task: Segment (实例分割)
"""
import cv2
import numpy as np
import yaml
import time

# 全局参数
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = 640

# 全局配置
config = None
pid_controller = None
serial_port = None


class PIDController:
    """PID控制器"""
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
    
    def reset(self):
        self.integral = 0
        self.prev_error = 0


def load_config(config_path="config.yaml"):
    """加载配置文件"""
    global config, OBJ_THRESH, NMS_THRESH, IMG_SIZE
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
            OBJ_THRESH = config.get('obj_thresh', 0.25)
            NMS_THRESH = config.get('nms_thresh', 0.45)
            IMG_SIZE = config.get('img_size', 640)
            return config
    except Exception as e:
        print(f"Failed to load config file: {e}")
        return None


def init_serial(config):
    """初始化串口"""
    global serial_port
    try:
        import serial
        port = config.get('serial_port', '/dev/ttyUSB0')
        baudrate = config.get('serial_baudrate', 9600)
        print(f"Attempting to open serial port: {port} at {baudrate} baud")
        serial_port = serial.Serial(
            port,
            baudrate,
            timeout=1
        )
        print(f"Serial port opened successfully: {port}")
        return serial_port
    except ImportError:
        print("Warning: pyserial not installed, will output to console")
        return None
    except Exception as e:
        print(f"Warning: Cannot open serial port ({e}), will output to console")
        return None


def init_pid(config):
    """初始化PID控制器"""
    global pid_controller
    pid_controller = PIDController(
        kp=config.get('pid_kp', 0.12),
        ki=config.get('pid_ki', 0.008),
        kd=config.get('pid_kd', 0.04)
    )
    return pid_controller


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
    """处理YOLO11合并输出格式"""
    output = outputs[0]  # [1, 38, 8400]
    mask_proto = outputs[1] if len(outputs) > 1 else None  # [1, 32, 160, 160]
    
    if len(output.shape) == 3:
        output = output[0].T  # [8400, 38]
    elif len(output.shape) == 2:
        output = output.T
    
    num_classes = 2
    boxes_raw = output[:, 0:4]  # [8400, 4]
    class_scores = output[:, 4:4+num_classes]  # [8400, 2]
    
    mask_coeffs = None
    if output.shape[1] > 4 + num_classes:
        mask_coeffs = output[:, 4+num_classes:]  # [8400, 32]
    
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
    
    boxes = np.zeros_like(boxes_raw)
    boxes[:, 0] = boxes_raw[:, 0] - boxes_raw[:, 2] / 2
    boxes[:, 1] = boxes_raw[:, 1] - boxes_raw[:, 3] / 2
    boxes[:, 2] = boxes_raw[:, 0] + boxes_raw[:, 2] / 2
    boxes[:, 3] = boxes_raw[:, 1] + boxes_raw[:, 3] / 2
    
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
    
    # Process masks if mask proto and coefficients exist (优化版本)
    masks = None
    if mask_proto is not None and len(nmask_coeffs) > 0:
        mask_coeffs_final = np.concatenate(nmask_coeffs)  # [N, 32]
        mask_proto = mask_proto[0]  # [32, 160, 160]
        
        # 批量矩阵乘法：[N, 32] @ [32, 160*160] -> [N, 160*160]
        mask_proto_flat = mask_proto.reshape(32, -1)
        masks = np.matmul(mask_coeffs_final, mask_proto_flat)
        # Sigmoid activation (批量)
        masks = 1 / (1 + np.exp(-masks))
        masks = masks.reshape(-1, 160, 160)  # [N, 160, 160]
    
    return boxes, classes, scores, masks


def yolo11_seg_post_process(outputs):
    """YOLO11-seg后处理"""
    if not hasattr(yolo11_seg_post_process, 'inited'):
        yolo11_seg_post_process.inited = True
    
    # Check if it's combined format (YOLO11 typical output)
    if len(outputs) == 1:
        return yolo11_combined_output_process(outputs)
    
    if len(outputs) > 0:
        first_shape = outputs[0].shape
        # If 3D tensor with many channels, it's combined format
        if len(first_shape) == 3 and first_shape[1] > 50:
            return yolo11_combined_output_process(outputs)
        # If 3D tensor, likely combined
        if len(first_shape) == 3:
            return yolo11_combined_output_process(outputs)
    
    boxes, scores, classes_conf, mask_coeffs = [], [], [], []
    default_branch = 3
    pair_per_branch = 3
    
    for i in range(default_branch):
        boxes.append(box_process(outputs[pair_per_branch * i]))
        classes_conf.append(outputs[pair_per_branch * i + 1])
        scores.append(np.ones_like(outputs[pair_per_branch * i + 1][:, :1, :, :], dtype=np.float32))
        mask_coeffs.append(outputs[pair_per_branch * i + 2])
    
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
    
    boxes, classes, scores = filter_boxes(boxes, scores, classes_conf)
    
    if len(boxes) == 0:
        return None, None, None, None
    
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
    
    masks = None
    if mask_proto is not None and mask_coeffs is not None:
        mask_proto = mask_proto[0]
        masks = []
        for coeff in mask_coeffs:
            mask = np.tensordot(coeff, mask_proto, axes=([0], [0]))
            mask = 1 / (1 + np.exp(-mask))
            masks.append(mask)
        masks = np.array(masks)
    
    return boxes, classes, scores, masks


def myFunc(rknn_lite, IMG):
    """
    主处理函数 - 由线程池调用
    包含完整的推理、后处理、控制逻辑
    """
    global pid_controller, serial_port, config
    
    # 立即复制帧，避免多线程共享内存冲突
    IMG = IMG.copy()
    
    # Frame counter for debugging
    if not hasattr(myFunc, 'frame_count'):
        myFunc.frame_count = 0
    myFunc.frame_count += 1
    frames = myFunc.frame_count
    
    try:
        # 预处理
        IMG2 = cv2.cvtColor(IMG, cv2.COLOR_BGR2RGB)
        IMG2, ratio, padding = letterbox(IMG2, new_shape=(IMG_SIZE, IMG_SIZE))
        IMG2 = np.expand_dims(IMG2, 0)
        
        # RKNN推理
        outputs = rknn_lite.inference(inputs=[IMG2], data_format=['nhwc'])
        
        # 后处理
        boxes, classes, scores, masks = yolo11_seg_post_process(outputs)
        
        # 绘制和控制
        height, width = IMG.shape[:2]
        
        # 绘制控制线（最下方的横线）
        line_y = int(height * 0.85)
        cv2.line(IMG, (0, line_y), (width, line_y), (0, 255, 0), 2)
        
        # 绘制12分段竖线
        segment_width = width / 12
        for i in range(13):
            x = int(i * segment_width)
            cv2.line(IMG, (x, line_y - 10), (x, line_y + 10), (0, 255, 0), 2)
        
        # 绘制LEFT/STRAIGHT/RIGHT标签
        cv2.putText(IMG, "LEFT", (int(segment_width * 1.5), line_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(IMG, "STRAIGHT", (int(segment_width * 5.5), line_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(IMG, "RIGHT", (int(segment_width * 9.5), line_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        command = config.get('servo_center', 90)
        direction = "STRAIGHT"
        error = 0.0
        pid_output = 0.0
        segment_index = 6
        
        # 使用检测框与横线的交点判断轨迹
        if boxes is not None and len(boxes) > 0:
            # 找到与横线相交的trackline检测框
            best_box = None
            best_score = 0
            best_x1, best_x2 = 0, 0
            
            for i, (box, cls, score) in enumerate(zip(boxes, classes, scores)):
                if int(cls) == 1:  # trackline类
                    x1, y1, x2, y2 = box
                    x1 = int((x1 - padding[0]) / ratio[0])
                    y1 = int((y1 - padding[1]) / ratio[1])
                    x2 = int((x2 - padding[0]) / ratio[0])
                    y2 = int((y2 - padding[1]) / ratio[1])
                    
                    # 检查检测框是否与横线相交（line_y在y1和y2之间）
                    if y1 <= line_y <= y2:
                        if score > best_score:
                            best_score = score
                            best_box = (x1, y1, x2, y2)
                            best_x1, best_x2 = x1, x2
            
            # 如果找到与横线相交的检测框
            if best_box is not None:
                x1, y1, x2, y2 = best_box
                
                # 计算检测框在横线处的中心点
                trackline_x = (best_x1 + best_x2) / 2
                
                # 高亮显示选中的检测框
                cv2.rectangle(IMG, (x1, y1), (x2, y2), (255, 0, 255), 3)
                
                # 计算分段索引
                segment_index = int(trackline_x / segment_width)
                segment_index = max(0, min(11, segment_index))
                
                center_x = width / 2
                error = trackline_x - center_x
                
                # 分段控制策略：左4段(0-3)、中4段(4-7)、右4段(8-11)
                if 4 <= segment_index <= 7:
                    # 中间4段：直行
                    command = 90
                    direction = "STRAIGHT"
                    pid_output = 0.0
                    if pid_controller:
                        pid_controller.reset()
                elif segment_index < 4:
                    # 左4段：左转 (120-90度)
                    direction = "LEFT"
                    if pid_controller:
                        # 计算误差：左侧越远，误差越大（负值）
                        segment_center = (segment_index + 0.5) * segment_width
                        error = segment_center - center_x
                        pid_output = pid_controller.update(error)
                        # 基准90度，PID输出向左调整（增加角度）
                        servo_angle = 90 + abs(pid_output) * 0.3  # 缩放因子
                        servo_angle = max(90, min(120, servo_angle))
                        command = int(servo_angle)
                    else:
                        # 无PID时使用固定角度
                        command = 105
                else:
                    # 右4段：右转 (60-90度)
                    direction = "RIGHT"
                    if pid_controller:
                        # 计算误差：右侧越远，误差越大（正值）
                        segment_center = (segment_index + 0.5) * segment_width
                        error = segment_center - center_x
                        pid_output = pid_controller.update(error)
                        # 基准90度，PID输出向右调整（减少角度）
                        servo_angle = 90 - abs(pid_output) * 0.3  # 缩放因子
                        servo_angle = max(60, min(90, servo_angle))
                        command = int(servo_angle)
                    else:
                        # 无PID时使用固定角度
                        command = 75
        
        # 左上角：状态信息
        cv2.putText(IMG, f"{direction} ({command}deg) | Seg: {segment_index}/12", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # 发送串口命令（仅在命令变化时发送）
        if not hasattr(myFunc, 'last_command'):
            myFunc.last_command = None
        
        if serial_port:
            try:
                # 只有当指令改变时才发送
                if command != myFunc.last_command:
                    cmd_str = f"{command}\n"
                    serial_port.write(cmd_str.encode())
                    print(f"Sent: {command} | {direction} | Seg: {segment_index}")
                    myFunc.last_command = command
            except Exception as e:
                pass  # 忽略错误，不打印
        else:
            if command != myFunc.last_command:
                print(f"Console output: Direction={direction}, Angle={command}, Segment={segment_index}/12")
                myFunc.last_command = command
        
        # 返回副本，确保线程安全
        return IMG.copy()
        
    except Exception as e:
        print(f"myFunc processing error: {e}")
        import traceback
        traceback.print_exc()
        return IMG.copy()
