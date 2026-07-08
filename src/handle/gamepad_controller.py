#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手柄控制器模块
负责检测和处理手柄输入事件
"""

import pygame
import time


class GamepadController:
    """手柄控制器类"""
    
    def __init__(self, joystick_id=0):
        """
        初始化手柄控制器
        
        Args:
            joystick_id: 手柄ID，默认为0（第一个手柄）
        """
        # 初始化pygame
        pygame.init()
        pygame.joystick.init()
        
        # 检查是否有手柄连接
        if pygame.joystick.get_count() == 0:
            raise Exception("未检测到手柄，请连接手柄后重试")
        
        # 初始化指定的手柄
        self.joystick = pygame.joystick.Joystick(joystick_id)
        self.joystick.init()
        
        # 获取手柄信息
        self.name = self.joystick.get_name()
        self.num_buttons = self.joystick.get_numbuttons()
        self.num_axes = self.joystick.get_numaxes()
        self.num_hats = self.joystick.get_numhats()
        
        print(f"手柄初始化成功:")
        print(f"  名称: {self.name}")
        print(f"  按键数: {self.num_buttons}")
        print(f"  摇杆轴数: {self.num_axes}")
        print(f"  方向键数: {self.num_hats}")
        
        # 按键状态缓存
        self.button_states = [False] * self.num_buttons
        self.axis_values = [0.0] * self.num_axes
    
    def get_name(self):
        """获取手柄名称"""
        return self.name
    
    def get_event(self):
        """
        获取手柄事件
        
        Returns:
            dict: 事件字典，包含type、button/axis、value等信息
                  如果没有事件返回None
        """
        # 处理pygame事件队列（限制处理数量，避免队列堆积）
        event_count = 0
        max_events_per_call = 10  # 每次最多处理10个事件
        
        for event in pygame.event.get():
            event_count += 1
            if event_count > max_events_per_call:
                print(f"⚠️ 事件队列过多，跳过剩余事件")
                break
            # 按键按下事件
            if event.type == pygame.JOYBUTTONDOWN:
                return {
                    'type': 'button',
                    'button': event.button,
                    'value': 1,
                    'name': self._get_button_name(event.button)
                }
            
            # 按键释放事件
            elif event.type == pygame.JOYBUTTONUP:
                return {
                    'type': 'button',
                    'button': event.button,
                    'value': 0,
                    'name': self._get_button_name(event.button)
                }
            
            # 摇杆轴移动事件
            elif event.type == pygame.JOYAXISMOTION:
                # 过滤小幅度抖动（死区）
                if abs(event.value) > 0.1:
                    return {
                        'type': 'axis',
                        'axis': event.axis,
                        'value': event.value,
                        'name': self._get_axis_name(event.axis)
                    }
            
            # 方向键事件
            elif event.type == pygame.JOYHATMOTION:
                return {
                    'type': 'hat',
                    'hat': event.hat,
                    'value': event.value
                }
        
        return None
    
    def _get_button_name(self, button_id):
        """
        获取按键名称（通用映射）
        
        Args:
            button_id: 按键ID
        
        Returns:
            str: 按键名称
        """
        # 通用手柄按键映射（Xbox/PS4风格）
        button_names = {
            0: 'A/Cross',      # A/叉
            1: 'B/Circle',     # B/圈
            2: 'X/Square',     # X/方
            3: 'Y/Triangle',   # Y/三角
            4: 'LB/L1',        # 左肩键
            5: 'RB/R1',        # 右肩键
            6: 'Back/Select',  # 返回/选择
            7: 'Start',        # 开始
            8: 'L3',           # 左摇杆按下
            9: 'R3',           # 右摇杆按下
        }
        
        return button_names.get(button_id, f'Button_{button_id}')
    
    def _get_axis_name(self, axis_id):
        """
        获取摇杆轴名称
        
        Args:
            axis_id: 轴ID
        
        Returns:
            str: 轴名称
        """
        axis_names = {
            0: 'Left_X',      # 左摇杆X轴
            1: 'Left_Y',      # 左摇杆Y轴
            2: 'Right_X',     # 右摇杆X轴
            3: 'Right_Y',     # 右摇杆Y轴
            4: 'LT',          # 左扳机
            5: 'RT',          # 右扳机
        }
        
        return axis_names.get(axis_id, f'Axis_{axis_id}')
    
    def get_button_state(self, button_id):
        """
        获取指定按键的当前状态
        
        Args:
            button_id: 按键ID
        
        Returns:
            bool: 按下返回True，否则返回False
        """
        if 0 <= button_id < self.num_buttons:
            return self.joystick.get_button(button_id)
        return False
    
    def get_axis_value(self, axis_id):
        """
        获取指定摇杆轴的当前值
        
        Args:
            axis_id: 轴ID
        
        Returns:
            float: 轴值，范围 -1.0 到 1.0
        """
        if 0 <= axis_id < self.num_axes:
            return self.joystick.get_axis(axis_id)
        return 0.0
    
    def get_hat_value(self, hat_id=0):
        """
        获取方向键的当前值
        
        Args:
            hat_id: 方向键ID，默认为0
        
        Returns:
            tuple: (x, y) 值，范围 -1 到 1
        """
        if 0 <= hat_id < self.num_hats:
            return self.joystick.get_hat(hat_id)
        return (0, 0)
    
    def list_all_buttons(self):
        """列出所有按键及其当前状态"""
        print("\n当前按键状态:")
        for i in range(self.num_buttons):
            state = "按下" if self.get_button_state(i) else "释放"
            name = self._get_button_name(i)
            print(f"  按键 {i} ({name}): {state}")
    
    def list_all_axes(self):
        """列出所有摇杆轴及其当前值"""
        print("\n当前摇杆轴值:")
        for i in range(self.num_axes):
            value = self.get_axis_value(i)
            name = self._get_axis_name(i)
            print(f"  轴 {i} ({name}): {value:.3f}")
    
    def calibrate(self, duration=5):
        """
        校准手柄（检测所有按键和摇杆）
        
        Args:
            duration: 校准时间（秒）
        """
        print(f"\n开始校准手柄，请按下所有按键和移动所有摇杆...")
        print(f"校准将持续 {duration} 秒")
        
        start_time = time.time()
        detected_buttons = set()
        detected_axes = set()
        
        while time.time() - start_time < duration:
            event = self.get_event()
            if event:
                if event['type'] == 'button':
                    detected_buttons.add(event['button'])
                    print(f"检测到按键: {event['name']} (ID: {event['button']})")
                elif event['type'] == 'axis':
                    detected_axes.add(event['axis'])
                    print(f"检测到摇杆: {event['name']} (ID: {event['axis']}, 值: {event['value']:.3f})")
            
            time.sleep(0.01)
        
        print("\n校准完成!")
        print(f"检测到 {len(detected_buttons)} 个按键")
        print(f"检测到 {len(detected_axes)} 个摇杆轴")
    
    def close(self):
        """关闭手柄控制器，释放所有资源"""
        try:
            if self.joystick:
                self.joystick.quit()
            
            # 清空事件队列
            pygame.event.clear()
            
            # 退出pygame
            pygame.joystick.quit()
            pygame.quit()
            
            print("手柄控制器已关闭")
        except Exception as e:
            print(f"关闭手柄时出错: {e}")


# 测试代码
if __name__ == "__main__":
    try:
        gamepad = GamepadController()
        print("\n开始测试手柄，按 Ctrl+C 退出...")
        
        while True:
            event = gamepad.get_event()
            if event:
                print(event)
            time.sleep(0.01)
    
    except KeyboardInterrupt:
        print("\n测试结束")
    except Exception as e:
        print(f"错误: {e}")
    finally:
        if 'gamepad' in locals():
            gamepad.close()
