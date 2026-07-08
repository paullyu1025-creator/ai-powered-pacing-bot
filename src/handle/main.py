#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手柄控制单片机主程序
通过手柄按键控制单片机，发送串口指令
"""

import sys
import time
from serial_manager import SerialManager
from gamepad_controller import GamepadController
from config import BUTTON_COMMANDS, USB_SERIAL_CONFIG
from speed_display import SpeedDisplay


def select_serial_port(serial_manager, default_port="/dev/ttyUSB1"):
    """选择串口，默认使用USB1"""
    ports = serial_manager.list_ports()
    
    if not ports:
        print("未检测到可用串口！")
        return None
    
    print("\n检测到以下串口:")
    default_index = None
    for i, port in enumerate(ports, 1):
        is_default = " [默认]" if port['port'] == default_port else ""
        print(f"{i}. {port['port']} - {port['description']}{is_default}")
        if port['port'] == default_port:
            default_index = i
    
    # 提示用户选择
    if default_index:
        prompt = f"\n请选择串口编号 (直接回车使用默认串口 {default_port}, 输入 q 退出): "
    else:
        prompt = "\n请选择串口编号 (输入 q 退出): "
    
    while True:
        try:
            choice = input(prompt)
            
            # 直接回车使用默认串口
            if choice.strip() == "" and default_index:
                print(f"使用默认串口: {default_port}")
                return default_port
            
            if choice.lower() == 'q':
                return None
            
            choice = int(choice)
            if 1 <= choice <= len(ports):
                return ports[choice - 1]['port']
            else:
                print("无效的选择，请重试！")
        except ValueError:
            print("请输入有效的数字！")


def main():
    """主函数"""
    print("=" * 50)
    print("手柄控制单片机程序")
    print("=" * 50)
    
    # 启动GUI界面
    print("\n正在启动监控界面...")
    display = SpeedDisplay()
    display.start()
    display.set_status("初始化中...", '#F39C12')
    
    # 初始化串口管理器 - USB位置7-1.2用于速度控制
    serial_manager_speed = SerialManager()
    
    # 初始化串口管理器 - 用于角度控制
    serial_manager_angle = SerialManager()
    
    # 查找速度控制串口
    print("\n正在查找速度控制串口...")
    if USB_SERIAL_CONFIG.get('use_symbolic_links', True):
        # 优先使用固定符号链接
        speed_port = USB_SERIAL_CONFIG['speed_port']
        print(f"使用固定符号链接: {speed_port}")
        import os
        if not os.path.exists(speed_port):
            print(f"\n警告: 符号链接 {speed_port} 不存在")
            print("正在尝试使用USB物理位置查找...")
            speed_location = USB_SERIAL_CONFIG['speed_location']
            speed_port = serial_manager_speed.find_port_by_location(speed_location)
            if not speed_port:
                print(f"\n错误: 未找到USB位置 {speed_location} 的串口设备")
                print("\n解决方法:")
                print("  1. 安装udev规则: sudo bash install_udev_rules.sh")
                print("  2. 或检查设备连接: python3 check_serial.py")
                return
    else:
        # 使用USB物理位置查找
        speed_location = USB_SERIAL_CONFIG['speed_location']
        speed_port = serial_manager_speed.find_port_by_location(speed_location)
        if not speed_port:
            print(f"\n错误: 未找到USB位置 {speed_location} 的串口设备")
            print("提示: 请检查设备是否连接，或运行: python3 check_serial.py")
            return
    
    print(f"正在连接速度控制串口: {speed_port}")
    if not serial_manager_speed.connect(speed_port):
        print(f"无法连接到串口 {speed_port}")
        print("请检查串口权限是否正确")
        return
    
    print(f"✓ 成功连接到速度控制串口: {speed_port}")
    print(f"  波特率: {serial_manager_speed.baudrate}")
    
    # 查找角度控制串口
    print("\n正在查找角度控制串口...")
    if USB_SERIAL_CONFIG.get('use_symbolic_links', True):
        # 优先使用固定符号链接
        angle_port = USB_SERIAL_CONFIG['angle_port']
        print(f"使用固定符号链接: {angle_port}")
        import os
        if not os.path.exists(angle_port):
            print(f"\n警告: 符号链接 {angle_port} 不存在")
            print("正在尝试使用USB物理位置查找...")
            angle_location = USB_SERIAL_CONFIG['angle_location']
            angle_port = serial_manager_angle.find_port_by_location(angle_location)
            if not angle_port:
                print(f"\n错误: 未找到USB位置 {angle_location} 的串口设备")
                print("\n解决方法:")
                print("  1. 安装udev规则: sudo bash install_udev_rules.sh")
                print("  2. 或检查设备连接: python3 check_serial.py")
                serial_manager_speed.disconnect()
                return
    else:
        # 使用USB物理位置查找
        angle_location = USB_SERIAL_CONFIG['angle_location']
        angle_port = serial_manager_angle.find_port_by_location(angle_location)
        if not angle_port:
            print(f"\n错误: 未找到USB位置 {angle_location} 的串口设备")
            print("提示: 请检查设备是否连接，或运行: python3 check_serial.py")
            serial_manager_speed.disconnect()
            return
    
    print(f"正在连接角度控制串口: {angle_port}")
    if not serial_manager_angle.connect(angle_port):
        print(f"无法连接到串口 {angle_port}")
        print("请检查串口权限是否正确")
        serial_manager_speed.disconnect()
        return
    
    print(f"✓ 成功连接到角度控制串口: {angle_port}")
    print(f"  波特率: {serial_manager_angle.baudrate}")
    display.set_status(f"已连接 | 速度:{speed_port} | 角度:{angle_port}", '#2ECC71')
    
    # 初始化手柄控制器
    try:
        gamepad = GamepadController()
        print(f"\n检测到手柄: {gamepad.get_name()}")
        display.set_status(f"运行中 | 速度:{speed_port} | 角度:{angle_port}", '#2ECC71')
    except Exception as e:
        print(f"手柄初始化失败: {e}")
        serial_manager_speed.disconnect()
        serial_manager_angle.disconnect()
        return
    
    print("\n开始监听手柄输入...")
    print("按 Ctrl+C 退出程序")
    print("摇杆左右推动控制转动角度")
    print("-" * 50)
    
    # 初始化数字状态
    current_number = 0
    
    # 初始化角度状态
    current_angle = 0
    last_angle_sent = None  # 记录上次发送的角度，避免重复发送
    
    # 重连相关变量
    last_speed_check_time = time.time()
    last_angle_check_time = time.time()
    check_interval = 5.0  # 每5秒检查一次串口健康状态
    speed_reconnect_attempts = 0
    angle_reconnect_attempts = 0
    max_reconnect_attempts = 3  # 最大连续重连尝试次数
    
    # 缓冲区管理变量
    last_buffer_check_time = time.time()
    buffer_check_interval = 30.0  # 每30秒检查一次缓冲区
    
    try:
        while True:
            # 定期检查串口健康状态
            current_time = time.time()
            
            # 定期检查和清理缓冲区
            if current_time - last_buffer_check_time > buffer_check_interval:
                last_buffer_check_time = current_time
                serial_manager_speed.check_and_clear_buffers()
                serial_manager_angle.check_and_clear_buffers()
            
            # 检查速度控制串口
            if current_time - last_speed_check_time > check_interval:
                last_speed_check_time = current_time
                if not serial_manager_speed.is_alive():
                    print("\n⚠️ 检测到速度控制串口断开，尝试重连...")
                    display.set_status(f"重连中 | 速度:{speed_port}", '#F39C12')
                    
                    if serial_manager_speed.reconnect():
                        print(f"✓ 速度控制串口重连成功: {speed_port}")
                        speed_reconnect_attempts = 0
                        display.set_status(f"运行中 | 速度:{speed_port} | 角度:{angle_port}", '#2ECC71')
                    else:
                        speed_reconnect_attempts += 1
                        print(f"✗ 速度控制串口重连失败 (尝试 {speed_reconnect_attempts}/{max_reconnect_attempts})")
                        
                        if speed_reconnect_attempts >= max_reconnect_attempts:
                            print("速度控制串口多次重连失败，程序退出")
                            display.set_status("串口连接失败", '#E74C3C')
                            break
            
            # 检查角度控制串口
            if current_time - last_angle_check_time > check_interval:
                last_angle_check_time = current_time
                if not serial_manager_angle.is_alive():
                    print("\n⚠️ 检测到角度控制串口断开，尝试重连...")
                    display.set_status(f"重连中 | 角度:{angle_port}", '#F39C12')
                    
                    if serial_manager_angle.reconnect():
                        print(f"✓ 角度控制串口重连成功: {angle_port}")
                        angle_reconnect_attempts = 0
                        display.set_status(f"运行中 | 速度:{speed_port} | 角度:{angle_port}", '#2ECC71')
                    else:
                        angle_reconnect_attempts += 1
                        print(f"✗ 角度控制串口重连失败 (尝试 {angle_reconnect_attempts}/{max_reconnect_attempts})")
                        
                        if angle_reconnect_attempts >= max_reconnect_attempts:
                            print("角度控制串口多次重连失败，程序退出")
                            display.set_status("串口连接失败", '#E74C3C')
                            break
            
            # 获取手柄事件
            event = gamepad.get_event()
            
            if event:
                event_type = event['type']
                
                # 只处理按键按下事件
                if event_type == 'button':
                    button = event['button']
                    value = event['value']
                    
                    if value == 1:
                        command = None
                        
                        # 按钮B (ID=1): 发送0
                        if button == 1:
                            current_number = 0
                            command = str(current_number)
                            print(f"按键: B -> 重置为: {command}")
                        
                        # 按钮Y (ID=3): 发送1，再次按下加1
                        elif button == 3:
                            if current_number == 0:
                                current_number = 1
                            else:
                                current_number += 1
                            command = str(current_number)
                            print(f"按键: Y -> 递增为: {command}")
                        
                        # 按钮A (ID=0): 发送上次数字减1，最小为0
                        elif button == 0:
                            if current_number > 0:
                                current_number -= 1
                            command = str(current_number)
                            print(f"按键: A -> 递减为: {command}")
                        
                        # 其他按键
                        else:
                            if button in BUTTON_COMMANDS:
                                command = BUTTON_COMMANDS[button]
                                print(f"按键: {button} -> 发送指令: {command}")
                            else:
                                print(f"按键: {button} (未映射)")
                        
                        # 发送指令到单片机（速度控制，通过USB1）
                        if command:
                            if serial_manager_speed.send_command(command):
                                print(f"  ✓ 指令发送成功: {command}")
                                display.update_command(command)
                                # 更新界面显示发送的速度值
                                display.update_speed(current_number)
                                speed_reconnect_attempts = 0  # 重置重连计数器
                            else:
                                print("  ✗ 指令发送失败")
                                # 立即尝试重连
                                if not serial_manager_speed.is_alive():
                                    print("尝试重连速度控制串口...")
                                    serial_manager_speed.reconnect()
                
                # 处理摇杆事件（角度控制）
                elif event_type == 'axis':
                    axis = event['axis']
                    axis_value = event['value']
                    
                    # 处理左摇杆X轴（axis 0）或右摇杆X轴（axis 2）用于左右转动
                    # 这里使用左摇杆X轴，如需使用右摇杆请改为 axis == 2
                    if axis == 0:  # 左摇杆X轴
                        # 将摇杆值（-1.0到1.0）映射到角度（0到180度），90度为直行
                        # 摇杆向左（-1）：180度（最左转）
                        # 摇杆中间（0）：90度（直行）
                        # 摇杆向右（+1）：0度（最右转）
                        angle = int(90 - axis_value * 90)
                        
                        # 只有角度变化超过一定阈值才发送，避免频繁发送
                        if last_angle_sent is None or abs(angle - last_angle_sent) >= 1:
                            current_angle = angle
                            angle_command = str(angle)
                            
                            # 发送角度指令到USB0
                            if serial_manager_angle.send_command(angle_command):
                                print(f"摇杆: {axis_value:.2f} -> 角度: {angle}°")
                                display.add_data_log(f"角度: {angle}°")
                                last_angle_sent = angle
                                angle_reconnect_attempts = 0  # 重置重连计数器
                            else:
                                print(f"  ✗ 角度指令发送失败: {angle}°")
                                # 立即尝试重连
                                if not serial_manager_angle.is_alive():
                                    print("尝试重连角度控制串口...")
                                    serial_manager_angle.reconnect()
            
            # 读取速度控制串口（USB1）返回数据（十六进制格式）
            hex_packet = serial_manager_speed.read_hex_packet()
            if hex_packet:
                print(f"← [速度] 收到回复: {hex_packet['hex_str']}")
                print(f"   有效数据: {hex_packet['integers']}")
            
            # 读取速度控制串口文本格式数据并解析
            text_response = serial_manager_speed.read_response()
            if text_response:
                # 尝试解析为十六进制数据
                parsed = serial_manager_speed.parse_hex_text(text_response)
                if parsed and parsed['valid']:
                    data = parsed['data']
                    # 第一个数据字节表示速度
                    if len(data) > 0:
                        speed = data[0]  # 第一个字节作为速度值
                        print(f"← [速度] 收到文本回复: {text_response}")
                        print(f"   当前速度为：{speed} m/s")
                        
                        # 记录日志但不更新速度显示（速度显示由发送值控制）
                        display.add_data_log(f"速度反馈: {speed} m/s | 数据: {data}")
                        
                        if len(data) > 1:
                            print(f"   其他数据: {data[1:]}")
                else:
                    # 普通文本回复
                    print(f"← [速度] 收到文本回复: {text_response}")
                    display.add_data_log(f"文本: {text_response}")
            
            # 读取角度控制串口（USB0）返回数据
            angle_response = serial_manager_angle.read_response()
            if angle_response:
                print(f"← [角度] 收到回复: {angle_response}")
                display.add_data_log(f"角度反馈: {angle_response}")
            
            time.sleep(0.01)  # 小延迟，避免CPU占用过高
    
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    
    except Exception as e:
        print(f"\n发生错误: {e}")
    
    finally:
        # 清理资源
        print("\n正在关闭连接...")
        display.set_status("正在关闭...", '#E74C3C')
        
        # 清理手柄资源
        try:
            gamepad.close()
        except Exception as e:
            print(f"关闭手柄时出错: {e}")
        
        # 清理串口资源
        try:
            # 清空缓冲区后再断开
            serial_manager_speed.clear_buffers()
            serial_manager_speed.disconnect()
        except Exception as e:
            print(f"关闭速度串口时出错: {e}")
        
        try:
            serial_manager_angle.clear_buffers()
            serial_manager_angle.disconnect()
        except Exception as e:
            print(f"关闭角度串口时出错: {e}")
        
        # 清理GUI资源
        try:
            display.stop()
        except Exception as e:
            print(f"关闭GUI时出错: {e}")
        
        print("程序已退出，所有资源已释放")


if __name__ == "__main__":
    main()
