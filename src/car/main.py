"""
视频循迹小车主程序
基于RK3588 NPU多线程推理
参考架构：20250907-rk3588软弹枪项目
"""
import cv2
import time
from rknnpool import rknnPoolExecutor
from func import myFunc, load_config, init_serial, init_pid

# OpenCV性能优化
cv2.setUseOptimized(True)
cv2.setNumThreads(4)


def main():
    # 加载配置
    config = load_config("config.yaml")
    if config is None:
        print("Failed to load config file, exiting program")
        return
    
    # 初始化串口和PID
    init_serial(config)
    init_pid(config)
    
    # 从配置读取参数
    video_source = config.get('video_source')
    model_path = config.get('model_path')
    thread_count = config.get('thread_count', 3)
    start_frame = config.get('start_frame', 0)
    show_fps_interval = config.get('show_fps_interval', 30)
    # 不使用display_interval，确保逐帧流畅显示
    
    print("=" * 60)
    print("Video Trackline Car - RK3588 Multi-threaded Inference")
    print("=" * 60)
    print(f"Video Source: {video_source}")
    print(f"RKNN Model: {model_path}")
    print(f"Thread Count: {thread_count}")
    print("=" * 60)
    
    # 打开视频
    if isinstance(video_source, int) or (isinstance(video_source, str) and video_source.isdigit()):
        cap = cv2.VideoCapture(int(video_source))
    else:
        cap = cv2.VideoCapture(video_source)
    
    # 检查视频源是否打开
    if not cap.isOpened():
        print(f"Failed to open video source: {video_source}")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    print(f"Total frames: {total_frames}\n")
    
    # 初始化RKNN线程池
    pool = rknnPoolExecutor(
        rknnModel=model_path,
        TPEs=thread_count,
        func=myFunc)
    
    # 预填充线程池，让NPU开始工作
    # 缓冲大小等于线程数，确保管道满载但不过度缓冲
    buffer_size = thread_count
    print(f"Initializing buffer with {buffer_size} frames...")
    init_frames = []
    for i in range(buffer_size):
        ret, frame = cap.read()
        if not ret:
            print("Error initializing frames")
            cap.release()
            del pool
            return
        init_frames.append(frame)
    
    # 将初始化帧放入池中（复制避免共享）
    for frame in init_frames:
        pool.put(frame.copy())
    
    print(f"Buffer initialized, starting main loop...")
    
    frames, loopTime, initTime = 0, time.time(), time.time()
    fps = 0.0
    last_fps_time = time.time()
    
    try:
        while cap.isOpened():
            frames += 1
            
            # 读取新帧
            ret, frame = cap.read()
            if not ret:
                print("Video ended")
                break
            
            # 复制帧后提交到处理池（避免多线程共享内存）
            pool.put(frame.copy())
            
            # 阻塞等待处理结果（确保同步）
            processed_frame, flag = pool.get()
            if not flag:
                print("Failed to get processed frame")
                break
            
            # 计算实时帧率
            current_time = time.time()
            elapsed = current_time - last_fps_time
            if elapsed > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / elapsed)
            last_fps_time = current_time
            
            # 再次复制后显示，确保显示的帧完全独立
            display_frame = processed_frame.copy()
            
            # 在右上角添加实时FPS
            height, width = display_frame.shape[:2]
            fps_text = f"FPS: {fps:.1f}"
            text_size = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            fps_x = width - text_size[0] - 10
            cv2.putText(display_frame, fps_text, (fps_x, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Video Trackline', display_frame)
            
            # waitKey(1) 确保GUI刷新
            key = cv2.waitKey(1) & 0xFF
            
            # 退出键
            if key == ord('q'):
                print("User quit")
                break
            # 暂停/继续
            elif key == ord(' '):
                print("Paused. Press SPACE to continue...")
                while True:
                    if cv2.waitKey(100) & 0xFF == ord(' '):
                        break
            
            # 显示帧率统计
            if frames % show_fps_interval == 0:
                elapsed = time.time() - loopTime
                fps = show_fps_interval / elapsed
                queue_size = pool.queue.qsize()
                print(f"FPS: {fps:.2f} | Queue: {queue_size} | Frame: {frames}")
                loopTime = time.time()
    
    except KeyboardInterrupt:
        print("Program interrupted by user")
    
    # 释放资源
    total_fps = frames / (time.time() - initTime)
    print(f"\nTotal frames processed: {frames}")
    print(f"Overall average FPS: {total_fps:.2f} FPS")
    
    cap.release()
    cv2.destroyAllWindows()
    pool.release()
    
    print("Program finished")


if __name__ == "__main__":
    main()
