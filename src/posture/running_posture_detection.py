#!/usr/bin/env python3
"""
跑步姿态识别程序
使用MediaPipe进行跑步姿态分析和识别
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
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
                  np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def calculate_distance(self, point1, point2):
        """
        计算两点之间的欧氏距离
        """
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def analyze_running_posture(self, landmarks, image_width, image_height):
        """
        分析跑步姿态
        检测14种常见的跑步姿态问题
        """
        self.posture_issues = []
        
        # 获取关键点坐标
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
        
        # 计算中心点
        shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                          (left_shoulder[1] + right_shoulder[1]) / 2]
        hip_center = [(left_hip[0] + right_hip[0]) / 2,
                     (left_hip[1] + right_hip[1]) / 2]
        
        # 1. Check head position
        if nose[0] > shoulder_center[0] + 30:
            self.posture_issues.append("1. Head too forward")
        elif nose[0] < shoulder_center[0] - 30:
            self.posture_issues.append("1. Head too backward")
        else:
            self.posture_issues.append("1. Head position OK")
        
        # 2. Check torso tilt
        torso_angle = abs(np.arctan2(shoulder_center[0] - hip_center[0],
                                      shoulder_center[1] - hip_center[1]) * 180 / np.pi)
        if torso_angle > 15:
            self.posture_issues.append(f"2. Torso tilt too large ({torso_angle:.1f}deg)")
        else:
            self.posture_issues.append(f"2. Torso posture OK")
        
        # 3. Check shoulder balance
        shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])
        if shoulder_diff > 20:
            self.posture_issues.append("3. Shoulder imbalance")
        else:
            self.posture_issues.append("3. Shoulder balance OK")
        
        # 4. Check arm swing angle
        left_arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_arm_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
        avg_arm_angle = (left_arm_angle + right_arm_angle) / 2
        
        if avg_arm_angle < 70 or avg_arm_angle > 120:
            self.posture_issues.append(f"4. Arm bend abnormal ({avg_arm_angle:.1f}deg)")
        else:
            self.posture_issues.append(f"4. Arm swing OK")
        
        # 5. Check arm swing range
        left_arm_swing = abs(left_wrist[1] - left_shoulder[1])
        right_arm_swing = abs(right_wrist[1] - right_shoulder[1])
        
        if left_arm_swing < 50 or right_arm_swing < 50:
            self.posture_issues.append("5. Arm swing insufficient")
        else:
            self.posture_issues.append("5. Arm swing OK")
        
        # 6. Check hip stability
        hip_diff = abs(left_hip[1] - right_hip[1])
        if hip_diff > 25:
            self.posture_issues.append("6. Hip unstable")
        else:
            self.posture_issues.append("6. Hip stable OK")
        
        # 7. Check knee lift height
        left_knee_lift = abs(left_knee[1] - left_hip[1])
        right_knee_lift = abs(right_knee[1] - right_hip[1])
        max_knee_lift = max(left_knee_lift, right_knee_lift)
        
        if max_knee_lift < 80:
            self.posture_issues.append("7. Knee lift too low")
        elif max_knee_lift > 200:
            self.posture_issues.append("7. Knee lift too high")
        else:
            self.posture_issues.append("7. Knee lift OK")
        
        # 8. Check knee angle
        left_knee_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
        right_knee_angle = self.calculate_angle(right_hip, right_knee, right_ankle)
        min_knee_angle = min(left_knee_angle, right_knee_angle)
        
        if min_knee_angle < 90:
            self.posture_issues.append(f"8. Knee over-bent ({min_knee_angle:.1f}deg)")
        elif min_knee_angle > 170:
            self.posture_issues.append(f"8. Knee too stiff ({min_knee_angle:.1f}deg)")
        else:
            self.posture_issues.append(f"8. Knee angle OK")
        
        # 9. Check stride length
        stride_length = self.calculate_distance(left_ankle, right_ankle)
        if stride_length < 50:
            self.posture_issues.append("9. Stride too short")
        elif stride_length > 300:
            self.posture_issues.append("9. Stride too long")
        else:
            self.posture_issues.append("9. Stride length OK")
        
        # 10. Check foot landing position
        left_ankle_x = left_ankle[0] - left_hip[0]
        right_ankle_x = right_ankle[0] - right_hip[0]
        
        if abs(left_ankle_x) > 100 or abs(right_ankle_x) > 100:
            self.posture_issues.append("10. Foot landing off")
        else:
            self.posture_issues.append("10. Foot landing OK")
        
        # 11. Check body center of gravity
        body_center_y = hip_center[1]
        if body_center_y < image_height * 0.3:
            self.posture_issues.append("11. Center too high (bouncing)")
        elif body_center_y > image_height * 0.7:
            self.posture_issues.append("11. Center too low")
        else:
            self.posture_issues.append("11. Center stable OK")
        
        # 12. Check arm crossing midline
        body_center_x = hip_center[0]
        left_wrist_cross = abs(left_wrist[0] - body_center_x) < 30
        right_wrist_cross = abs(right_wrist[0] - body_center_x) < 30
        
        if left_wrist_cross or right_wrist_cross:
            self.posture_issues.append("12. Arm crosses midline")
        else:
            self.posture_issues.append("12. Arm path OK")
        
        # 13. Check heel strike angle
        left_heel_angle = abs(left_heel[1] - left_ankle[1])
        right_heel_angle = abs(right_heel[1] - right_ankle[1])
        
        if left_heel_angle > 15 or right_heel_angle > 15:
            self.posture_issues.append("13. Heel strike too hard")
        else:
            self.posture_issues.append("13. Heel strike OK")
        
        # 14. Check overall symmetry
        left_leg_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
        right_leg_angle = self.calculate_angle(right_hip, right_knee, right_ankle)
        leg_symmetry = abs(left_leg_angle - right_leg_angle)
        
        if leg_symmetry > 30:
            self.posture_issues.append("14. Leg motion asymmetric")
        else:
            self.posture_issues.append("14. Leg motion OK")
        
        return self.posture_issues
    
    def draw_posture_info(self, image, posture_issues):
        """
        Draw posture information on the image
        """
        # Create semi-transparent background
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (450, 30 + len(posture_issues) * 20), 
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
        
        # Draw title
        cv2.putText(image, "Running Posture Analysis", (20, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw detection results
        for i, issue in enumerate(posture_issues):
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
        fps = 0.0
        start_time = time.time()
        paused = False
        
        try:
            while self.cap.isOpened():
                if not paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        if not self.is_camera:
                            print("Video ended or cannot read frame")
                            break
                        else:
                            print("Cannot read frame")
                            break
                # 转换颜色空间
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                
                # 进行姿态检测
                results = self.pose.process(image)
                
                # 转回BGR用于显示
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                
                # 如果检测到姿态
                if results.pose_landmarks:
                    # 绘制骨架
                    self.mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        self.mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                    )
                    
                    # 分析跑步姿态
                    posture_issues = self.analyze_running_posture(
                        results.pose_landmarks.landmark,
                        image.shape[1],
                        image.shape[0]
                    )
                    
                    # 绘制姿态信息
                    image = self.draw_posture_info(image, posture_issues)
                
                # 计算并显示FPS
                if not paused and frame_count % 30 == 0:
                    end_time = time.time()
                    fps = 30 / (end_time - start_time)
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
                    progress = f"Frame: {frame_count}"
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
            print("Resources released")

def main():
    """
    主函数
    """
    import sys
    
    print("=" * 60)
    print("Running Posture Detection System")
    print("Real-time analysis using MediaPipe")
    print("=" * 60)
    print()
    
    # 检查命令行参数
    skip_frames = 0  # 默认不跳帧
    model_complexity = 0  # 默认使用最快模型
    
    if len(sys.argv) > 1:
        # 使用命令行提供的视频文件
        video_path = sys.argv[1]
        print(f"Using video file: {video_path}")
        
        # 视频文件使用跳帧以提高速度
        skip_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        
        print(f"Performance settings: skip_frames={skip_frames}, model_complexity={model_complexity}")
        detector = RunningPostureDetector(source=video_path, skip_frames=skip_frames, model_complexity=model_complexity)
    else:
        # 默认使用摄像头
        print("Using camera /dev/video3")
        detector = RunningPostureDetector(source=3, skip_frames=0, model_complexity=0)
    
    # 运行检测
    detector.run()

if __name__ == "__main__":
    main()
