#!/usr/bin/env python3
"""
跑步姿态识别程序（优化版）
使用MediaPipe进行跑步姿态分析和识别
性能优化：跳帧处理、降低模型复杂度
"""

import cv2
import mediapipe as mp
import numpy as np
import time

class RunningPostureDetector:
    def __init__(self, source=3, skip_frames=0, model_complexity=0):
        """
        初始化跑步姿态检测器
        :param source: 视频源，可以是摄像头索引(int)或视频文件路径(str)
        :param skip_frames: 跳帧数，0=不跳帧，1=每隔1帧处理，2=每隔2帧处理
        :param model_complexity: 模型复杂度 0=最快 1=中等 2=最准确
        """
        # 初始化MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # 创建Pose对象（使用更快的配置）
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=model_complexity,
            enable_segmentation=False,
            smooth_landmarks=True
        )
        
        self.skip_frames = skip_frames
        self.frame_counter = 0
        
        # 初始化视频源
        self.source = source
        self.is_camera = isinstance(source, int)
        self.cap = cv2.VideoCapture(source)
        
        # 设置分辨率（仅对摄像头有效）
        if self.is_camera:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # 姿态状态
        self.posture_issues = []
        
    def calculate_angle(self, a, b, c):
        """
        计算三个点之间的角度
        :param a, b, c: 三个关键点坐标
        :return: 角度值
        """
        # 将点转换为numpy数组以便进行向量运算
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        # 使用反正切函数计算两条线段的角度
        # 从点b到点c的角度减去从点b到点a的角度
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
                  np.arctan2(a[1] - b[1], a[0] - b[0])
        # 将弧度转换为角度并取绝对值
        angle = np.abs(radians * 180.0 / np.pi)
        
        # 确保角度在0-180度范围内
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def calculate_distance(self, point1, point2):
        """
        计算两点之间的欧氏距离
        使用勾股定理: distance = sqrt((x2-x1)^2 + (y2-y1)^2)
        """
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def analyze_running_posture(self, landmarks, image_width, image_height):
        """
        分析跑步姿态
        检测14种常见的跑步姿态问题
        """
        # 清空之前的姿态问题列表
        self.posture_issues = []
        
        # 获取关键点坐标的辅助函数
        # MediaPipe返回的坐标是归一化的(0-1)，需要转换为实际像素坐标
        def get_coords(landmark):
            return [landmark.x * image_width, landmark.y * image_height]
        
        # 主要关键点
        nose = get_coords(landmarks[self.mp_pose.PoseLandmark.NOSE.value])
        left_shoulder = get_coords(landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value])
        right_shoulder = get_coords(landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value])
        left_elbow = get_coords(landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value])
        right_elbow = get_coords(landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value])
        left_wrist = get_coords(landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value])
        right_wrist = get_coords(landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value])
        left_hip = get_coords(landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value])
        right_hip = get_coords(landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value])
        left_knee = get_coords(landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value])
        right_knee = get_coords(landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value])
        left_ankle = get_coords(landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value])
        right_ankle = get_coords(landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value])
        left_heel = get_coords(landmarks[self.mp_pose.PoseLandmark.LEFT_HEEL.value])
        right_heel = get_coords(landmarks[self.mp_pose.PoseLandmark.RIGHT_HEEL.value])
        
        # 计算躯干中心点，用于姿态分析
        shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                          (left_shoulder[1] + right_shoulder[1]) / 2]
        hip_center = [(left_hip[0] + right_hip[0]) / 2,
                     (left_hip[1] + right_hip[1]) / 2]
        
        # 1. 检查头部位置 - 头部应该与肩膀保持垂直对齐
        if nose[0] > shoulder_center[0] + 30:
            self.posture_issues.append("1. Head too forward")
        elif nose[0] < shoulder_center[0] - 30:
            self.posture_issues.append("1. Head too backward")
        else:
            self.posture_issues.append("1. Head position OK")
        
        # 2. 检查躯干倾斜度 - 跑步时躯干应略微前倾但不宜过大
        # 计算肩膀中心到臀部中心的倾斜角度
        torso_angle = abs(np.arctan2(shoulder_center[0] - hip_center[0],
                                      shoulder_center[1] - hip_center[1]) * 180 / np.pi)
        if torso_angle > 15:  # 倾斜角度超过15度视为异常
            self.posture_issues.append(f"2. Torso tilt too large ({torso_angle:.1f}deg)")
        else:
            self.posture_issues.append(f"2. Torso posture OK")
        
        # 3. 检查肩膀平衡 - 两侧肩膀应该保持水平
        # 计算左右肩膀的高度差
        shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])
        if shoulder_diff > 20:  # 高度差超过20像素视为不平衡
            self.posture_issues.append("3. Shoulder imbalance")
        else:
            self.posture_issues.append("3. Shoulder balance OK")
        
        # 4. 检查手臂摆动角度 - 肘关节弯曲角度应在合理范围内
        # 计算肩-肘-腕三点形成的角度
        left_arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_arm_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
        avg_arm_angle = (left_arm_angle + right_arm_angle) / 2
        
        # 正常摆臂时肘关节应保持70-120度的弯曲
        if avg_arm_angle < 70 or avg_arm_angle > 120:
            self.posture_issues.append(f"4. Arm bend abnormal ({avg_arm_angle:.1f}deg)")
        else:
            self.posture_issues.append(f"4. Arm swing OK")
        
        # 5. 检查手臂摆动幅度 - 手臂应该有足够的前后摆动范围
        # 计算手腕相对于肩膀的垂直移动距离
        left_arm_swing = abs(left_wrist[1] - left_shoulder[1])
        right_arm_swing = abs(right_wrist[1] - right_shoulder[1])
        
        # 摆动幅度应大于50像素，否则说明摆臂不充分
        if left_arm_swing < 50 or right_arm_swing < 50:
            self.posture_issues.append("5. Arm swing insufficient")
        else:
            self.posture_issues.append("5. Arm swing OK")
        
        # 6. 检查髋部稳定性 - 髋部应保持水平稳定
        # 计算左右髋部的高度差
        hip_diff = abs(left_hip[1] - right_hip[1])
        if hip_diff > 25:  # 高度差超过25像素说明髋部不稳定
            self.posture_issues.append("6. Hip unstable")
        else:
            self.posture_issues.append("6. Hip stable OK")
        
        # 7. 检查膝盖抬高高度 - 膝盖抬起的高度应适中
        # 计算膝盖相对于髋部的垂直距离
        left_knee_lift = abs(left_knee[1] - left_hip[1])
        right_knee_lift = abs(right_knee[1] - right_hip[1])
        max_knee_lift = max(left_knee_lift, right_knee_lift)
        
        # 抬腿过低影响步频，过高则浪费能量
        if max_knee_lift < 80:
            self.posture_issues.append("7. Knee lift too low")
        elif max_knee_lift > 200:
            self.posture_issues.append("7. Knee lift too high")
        else:
            self.posture_issues.append("7. Knee lift OK")
        
        # 8. 检查膝关节角度 - 膝盖弯曲程度应适中
        # 计算髋-膝-踝三点形成的角度
        left_knee_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
        right_knee_angle = self.calculate_angle(right_hip, right_knee, right_ankle)
        min_knee_angle = min(left_knee_angle, right_knee_angle)
        
        # 膝盖过度弯曲(<90度)或过于僵直(>170度)都不利于跑步
        if min_knee_angle < 90:
            self.posture_issues.append(f"8. Knee over-bent ({min_knee_angle:.1f}deg)")
        elif min_knee_angle > 170:
            self.posture_issues.append(f"8. Knee too stiff ({min_knee_angle:.1f}deg)")
        else:
            self.posture_issues.append(f"8. Knee angle OK")
        
        # 9. 检查步幅长度 - 步幅应该适中
        # 计算两脚踝之间的直线距离
        stride_length = self.calculate_distance(left_ankle, right_ankle)
        if stride_length < 50:  # 步幅过小影响速度
            self.posture_issues.append("9. Stride too short")
        elif stride_length > 300:  # 步幅过大容易受伤
            self.posture_issues.append("9. Stride too long")
        else:
            self.posture_issues.append("9. Stride length OK")
        
        # 10. 检查脚掌落地位置 - 脚应该落在身体重心下方
        # 计算脚踝相对于髋部的水平偏移
        left_ankle_x = left_ankle[0] - left_hip[0]
        right_ankle_x = right_ankle[0] - right_hip[0]
        
        # 脚落地位置偏离身体中心线过远会增加冲击力
        if abs(left_ankle_x) > 100 or abs(right_ankle_x) > 100:
            self.posture_issues.append("10. Foot landing off")
        else:
            self.posture_issues.append("10. Foot landing OK")
        
        # 11. 检查身体重心位置 - 重心应保持稳定，避免上下颠簸
        # 使用髋部中心的垂直位置作为重心指标
        body_center_y = hip_center[1]
        if body_center_y < image_height * 0.3:  # 重心过高说明跳跃式跑步
            self.posture_issues.append("11. Center too high (bouncing)")
        elif body_center_y > image_height * 0.7:  # 重心过低影响效率
            self.posture_issues.append("11. Center too low")
        else:
            self.posture_issues.append("11. Center stable OK")
        
        # 12. 检查手臂是否跨越身体中线 - 手臂应沿身体两侧摆动
        # 使用髋部中心作为身体中线参考
        body_center_x = hip_center[0]
        left_wrist_cross = abs(left_wrist[0] - body_center_x) < 30
        right_wrist_cross = abs(right_wrist[0] - body_center_x) < 30
        
        # 手臂跨越中线会导致身体扭转，浪费能量
        if left_wrist_cross or right_wrist_cross:
            self.posture_issues.append("12. Arm crosses midline")
        else:
            self.posture_issues.append("12. Arm path OK")
        
        # 13. 检查脚后跟着地角度 - 避免脚后跟重击地面
        # 计算脚后跟和脚踝的高度差
        left_heel_angle = abs(left_heel[1] - left_ankle[1])
        right_heel_angle = abs(right_heel[1] - right_ankle[1])
        
        # 脚后跟高度差过大表示着地冲击力大，易造成运动损伤
        if left_heel_angle > 15 or right_heel_angle > 15:
            self.posture_issues.append("13. Heel strike too hard")
        else:
            self.posture_issues.append("13. Heel strike OK")
        
        # 14. 检查整体对称性 - 左右腿动作应该对称
        # 计算左右腿的膝关节角度
        left_leg_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
        right_leg_angle = self.calculate_angle(right_hip, right_knee, right_ankle)
        leg_symmetry = abs(left_leg_angle - right_leg_angle)
        
        # 左右腿角度差异过大说明动作不对称，可能存在损伤风险
        if leg_symmetry > 30:
            self.posture_issues.append("14. Leg motion asymmetric")
        else:
            self.posture_issues.append("14. Leg motion OK")
        
        return self.posture_issues
    
    def draw_posture_info(self, image, posture_issues):
        """
        在图像上绘制姿态分析信息
        """
        # 创建半透明的背景框，便于阅读文字
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (450, 30 + len(posture_issues) * 20), 
                     (0, 0, 0), -1)  # 绘制黑色矩形
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)  # 混合产生半透明效果
        
        # 绘制标题
        cv2.putText(image, "Running Posture Analysis", (20, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 绘制检测结果列表
        for i, issue in enumerate(posture_issues):
            # 正常状态用绿色，问题状态用橙色
            color = (0, 255, 0) if "OK" in issue else (0, 165, 255)
            cv2.putText(image, issue, (20, 48 + i * 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return image
    
    def run(self):
        """
        运行姿态检测主循环
        """
        if not self.cap.isOpened():
            print(f"ERROR: Cannot open video source: {self.source}")
            return
        
        source_info = f"/dev/video{self.source}" if self.is_camera else self.source
        print(f"Video source opened: {source_info}")
        print("Press 'q' to quit")
        print("Press 's' to save screenshot")
        if not self.is_camera:
            print("Press 'SPACE' to pause/resume")
        
        frame_count = 0
        process_count = 0
        fps = 0.0
        start_time = time.time()
        paused = False
        last_results = None
        
        try:
            while self.cap.isOpened():
                if not paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        if not self.is_camera:
                            print("Video ended")
                            break
                        else:
                            print("Cannot read frame")
                            break
                    
                    frame_count += 1
                    
                    # 跳帧处理：通过跳过部分帧来提高处理速度
                    # 例如skip_frames=1时，每隔1帧处理一次，即处理偶数帧
                    should_process = (self.frame_counter % (self.skip_frames + 1) == 0)
                    self.frame_counter += 1
                else:
                    should_process = False
                
                # 处理姿态检测
                if should_process:
                    # 转换颜色空间：OpenCV使用BGR，MediaPipe使用RGB
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image.flags.writeable = False  # 提高性能：标记图像为只读
                    
                    # 进行姿态检测：使用MediaPipe Pose模型
                    results = self.pose.process(image)
                    last_results = results  # 保存结果用于跳帧时复用
                    process_count += 1
                    
                    # 转回BGR用于显示
                    image.flags.writeable = True
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                else:
                    # 跳帧时使用上一帧的检测结果，避免重复计算
                    image = frame.copy()
                    results = last_results
                
                # 如果检测到姿态关键点
                if results and results.pose_landmarks:
                    # 绘制骨架：在图像上绘制人体关键点和连接线
                    self.mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        self.mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                    )
                    
                    # 分析跑步姿态：对检测到的关键点进行姿态分析
                    posture_issues = self.analyze_running_posture(
                        results.pose_landmarks.landmark,
                        image.shape[1],  # 图像宽度
                        image.shape[0]   # 图像高度
                    )
                    
                    # 绘制姿态信息：将分析结果显示在图像上
                    image = self.draw_posture_info(image, posture_issues)
                
                # 计算并显示FPS（每秒帧数）
                # 每30帧计算一次FPS，以平滑显示效果
                if not paused and frame_count % 30 == 0:
                    end_time = time.time()
                    fps = 30 / (end_time - start_time)  # FPS = 帧数 / 时间间隔
                    start_time = end_time
                    
                # 绘制FPS和性能信息
                info_y = 30
                cv2.putText(image, f"FPS: {fps:.1f}", (image.shape[1] - 150, info_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                if self.skip_frames > 0:
                    cv2.putText(image, f"Skip: {self.skip_frames}", (image.shape[1] - 150, info_y + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                
                # 显示视频源信息
                source_text = f"Camera: /dev/video{self.source}" if self.is_camera else f"Video"
                cv2.putText(image, source_text, 
                           (10, image.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # 显示处理进度
                if not self.is_camera:
                    progress = f"Frame: {frame_count}/{process_count}"
                    cv2.putText(image, progress,
                               (10, image.shape[0] - 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # 如果暂停，显示暂停标记
                if paused:
                    cv2.putText(image, "PAUSED", (image.shape[1]//2 - 80, image.shape[0]//2),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                
                # 显示图像
                cv2.imshow('Running Posture Detection', image)
                
                # 键盘控制（视频文件可以用更短的等待时间）
                wait_time = 1 if self.is_camera else max(1, int(1000/30))
                key = cv2.waitKey(wait_time) & 0xFF
                if key == ord('q'):
                    print("Exiting...")
                    break
                elif key == ord('s'):
                    filename = f"posture_capture_{int(time.time())}.jpg"
                    cv2.imwrite(filename, image)
                    print(f"Screenshot saved: {filename}")
                elif key == ord(' ') and not self.is_camera:  # 空格键暂停/继续（仅视频）
                    paused = not paused
                    print("Paused" if paused else "Resumed")
                    
        except KeyboardInterrupt:
            print("\nInterrupted")
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.pose.close()
            print(f"Resources released. Total frames: {frame_count}, Processed: {process_count}")

def main():
    """
    主函数：程序入口点
    解析命令行参数，初始化检测器并启动检测
    """
    import sys
    
    print("=" * 60)
    print("Running Posture Detection System (Optimized)")
    print("Real-time analysis using MediaPipe")
    print("=" * 60)
    print()
    
    # 检查命令行参数
    skip_frames = 0  # 默认不跳帧（处理所有帧）
    model_complexity = 0  # 默认使用最快模型（0=最快，1=中等，2=最准确）
    
    if len(sys.argv) > 1:
        # 使用命令行提供的视频文件
        video_path = sys.argv[1]
        print(f"Using video file: {video_path}")
        
        # 视频文件使用跳帧以提高速度
        skip_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        
        print(f"Performance: skip={skip_frames}, model={model_complexity}")
        detector = RunningPostureDetector(source=video_path, skip_frames=skip_frames, model_complexity=model_complexity)
    else:
        # 默认使用摄像头
        print("Using camera /dev/video3")
        detector = RunningPostureDetector(source=3, skip_frames=0, model_complexity=0)
    
    # 运行检测
    detector.run()

if __name__ == "__main__":
    main()
