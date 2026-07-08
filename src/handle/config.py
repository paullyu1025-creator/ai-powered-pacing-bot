#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件
定义手柄按键到串口指令的映射关系
"""

# 串口配置
SERIAL_CONFIG = {
    'baudrate': 9600,      # 波特率
    'timeout': 1,          # 超时时间（秒）
}

# USB串口设备配置（使用固定符号链接，重启后不会改变）
# 首次使用需要运行: sudo bash install_udev_rules.sh
# 符号链接创建后，设备名称将固定为 /dev/ttyUSB_SPEED 和 /dev/ttyUSB_ANGLE
USB_SERIAL_CONFIG = {
    'speed_port': '/dev/ttyUSB_SPEED',  # 速度控制串口（固定符号链接）
    'angle_port': '/dev/ttyUSB_ANGLE',  # 角度控制串口（固定符号链接）
    'use_symbolic_links': True,         # 使用符号链接（推荐）
    # 备用配置：如果未安装udev规则，可以使用USB物理位置
    'speed_location': '6-1.2',          # 备用：速度控制串口的USB物理位置
    'angle_location': '6-1.1',          # 备用：角度控制串口的USB物理位置
}

# 手柄按键到指令的映射
# 键：手柄按键ID（数字）
# 值：要发送的串口指令（字符串）
# 注意：按键0(A)、1(B)、3(Y)已在main.py中实现特殊逻辑
BUTTON_COMMANDS = {
    # 主按键（A、B、Y键在main.py中特殊处理）
    # 0: A键 - 数字递减
    # 1: B键 - 重置为0
    2: 'BTN_X',           # X键/方键
    # 3: Y键 - 数字递增
    
    # 肩键和扳机键
    4: 'BTN_LB',          # 左肩键 LB/L1
    5: 'BTN_RB',          # 右肩键 RB/R1
    
    # 功能键
    6: 'BTN_SELECT',      # 返回/选择键
    7: 'BTN_START',       # 开始键
    
    # 摇杆按键
    8: 'BTN_L3',          # 左摇杆按下
    9: 'BTN_R3',          # 右摇杆按下
}

# 可以根据实际需求修改为其他指令格式
# 例如：
# BUTTON_COMMANDS = {
#     0: 'CMD:FORWARD',     # 前进
#     1: 'CMD:BACKWARD',    # 后退
#     2: 'CMD:LEFT',        # 左转
#     3: 'CMD:RIGHT',       # 右转
#     4: 'CMD:STOP',        # 停止
#     5: 'CMD:LIGHT_ON',    # 开灯
#     6: 'CMD:LIGHT_OFF',   # 关灯
#     7: 'CMD:HORN',        # 喇叭
# }

# 或者使用十六进制指令
# BUTTON_COMMANDS = {
#     0: '0x01',
#     1: '0x02',
#     2: '0x03',
#     3: '0x04',
#     4: '0x05',
#     5: '0x06',
# }

# 摇杆轴阈值配置
AXIS_CONFIG = {
    'deadzone': 0.1,      # 摇杆死区，避免抖动
    'threshold': 0.5,     # 摇杆触发阈值
}

# 摇杆轴到指令的映射（可选）
# 当摇杆值超过阈值时发送相应指令
AXIS_COMMANDS = {
    # 左摇杆X轴
    0: {
        'positive': 'AXIS_LX_RIGHT',  # 向右推
        'negative': 'AXIS_LX_LEFT',   # 向左推
    },
    # 左摇杆Y轴
    1: {
        'positive': 'AXIS_LY_DOWN',   # 向下推
        'negative': 'AXIS_LY_UP',     # 向上推
    },
    # 右摇杆X轴
    2: {
        'positive': 'AXIS_RX_RIGHT',
        'negative': 'AXIS_RX_LEFT',
    },
    # 右摇杆Y轴
    3: {
        'positive': 'AXIS_RY_DOWN',
        'negative': 'AXIS_RY_UP',
    },
}

# 调试模式
DEBUG = True

# 日志配置
LOG_CONFIG = {
    'enable': True,           # 是否启用日志
    'log_file': 'gamepad.log',  # 日志文件名
    'level': 'INFO',          # 日志级别: DEBUG, INFO, WARNING, ERROR
}
