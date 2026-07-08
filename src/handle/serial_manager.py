#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
串口管理模块
负责检测、连接和通信串口设备
"""

import serial
import serial.tools.list_ports
import time


class SerialManager:
    """串口管理类"""
    
    def __init__(self, baudrate=9600, timeout=1):
        """
        初始化串口管理器
        
        Args:
            baudrate: 波特率，默认9600
            timeout: 超时时间（秒），默认1秒
        """
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial_port = None
        self.is_connected = False
        self.port_name = None  # 记录当前连接的串口名称
        self.last_buffer_clear = time.time()  # 上次清理缓冲区的时间
        self.buffer_clear_interval = 30.0  # 缓冲区清理间隔（秒）
    
    def list_ports(self):
        """
        列出所有可用的串口
        
        Returns:
            list: 串口信息列表，每项包含port、description、hwid、location
        """
        ports = serial.tools.list_ports.comports()
        port_list = []
        
        for port in ports:
            port_info = {
                'port': port.device,
                'description': port.description,
                'hwid': port.hwid,
                'location': port.location if hasattr(port, 'location') else None,
                'vid': port.vid,
                'pid': port.pid
            }
            port_list.append(port_info)
        
        return port_list
    
    def find_port_by_location(self, location):
        """
        通过USB物理位置查找串口（位置固定，不会因重启改变）
        
        Args:
            location: USB位置，如 '7-1.1' 或 '7-1.2'
        
        Returns:
            str: 串口设备路径，如 '/dev/ttyUSB0'，未找到返回None
        """
        ports = serial.tools.list_ports.comports()
        for port in ports:
            if hasattr(port, 'location') and port.location == location:
                print(f"找到串口: {port.device} (位置: {location})")
                return port.device
        print(f"警告: 未找到位置为 {location} 的串口")
        return None
    
    def find_port_by_vid_pid_index(self, vid, pid, index=0):
        """
        通过VID:PID查找串口，支持多个相同设备时指定索引
        
        Args:
            vid: Vendor ID (十进制)
            pid: Product ID (十进制)
            index: 设备索引（当有多个相同VID:PID设备时）
        
        Returns:
            str: 串口设备路径，未找到返回None
        """
        ports = serial.tools.list_ports.comports()
        matched_ports = []
        
        for port in ports:
            if port.vid == vid and port.pid == pid:
                matched_ports.append(port)
        
        if index < len(matched_ports):
            port = matched_ports[index]
            print(f"找到串口: {port.device} (VID:PID={vid:04X}:{pid:04X}, 索引={index})")
            return port.device
        
        print(f"警告: 未找到 VID:PID={vid:04X}:{pid:04X} 索引={index} 的串口")
        return None
    
    def connect(self, port, baudrate=None):
        """
        连接到指定串口
        
        Args:
            port: 串口名称，如 '/dev/ttyUSB0' 或 'COM3'
            baudrate: 波特率，如果为None则使用初始化时的值
        
        Returns:
            bool: 连接成功返回True，否则返回False
        """
        if self.is_connected:
            print("已经连接到串口，请先断开连接")
            return False
        
        if baudrate:
            self.baudrate = baudrate
        
        try:
            self.serial_port = serial.Serial(
                port=port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE
            )
            
            # 等待串口稳定
            time.sleep(0.5)
            
            # 清空缓冲区
            self.serial_port.reset_input_buffer()
            self.serial_port.reset_output_buffer()
            
            self.is_connected = True
            self.port_name = port  # 记录串口名称
            return True
        
        except serial.SerialException as e:
            print(f"串口连接失败: {e}")
            return False
        except Exception as e:
            print(f"发生错误: {e}")
            return False
    
    def disconnect(self):
        """断开串口连接"""
        if self.serial_port and self.is_connected:
            try:
                self.serial_port.close()
                self.is_connected = False
                self.port_name = None
                print("串口已断开")
            except Exception as e:
                print(f"断开串口时出错: {e}")
                self.is_connected = False
                self.port_name = None
    
    def is_alive(self):
        """检查串口连接是否仍然有效"""
        if not self.is_connected or not self.serial_port:
            return False
        
        try:
            # 检查串口是否打开
            if not self.serial_port.is_open:
                self.is_connected = False
                return False
            
            # 尝试读取状态（不会阻塞）
            _ = self.serial_port.in_waiting
            return True
        except (OSError, serial.SerialException) as e:
            print(f"串口连接异常: {e}")
            self.is_connected = False
            return False
    
    def reconnect(self):
        """重新连接到上次使用的串口"""
        if not self.port_name:
            print("无法重连：没有记录的串口名称")
            return False
        
        print(f"正在尝试重连到 {self.port_name}...")
        
        # 先断开当前连接
        if self.serial_port:
            try:
                self.serial_port.close()
            except:
                pass
        
        self.is_connected = False
        
        # 等待一小段时间
        time.sleep(0.5)
        
        # 尝试重新连接
        return self.connect(self.port_name)
    
    def clear_buffers(self):
        """清空串口缓冲区，防止数据积累"""
        if not self.is_connected or not self.serial_port:
            return False
        
        try:
            # 检查缓冲区大小
            waiting_bytes = self.serial_port.in_waiting
            if waiting_bytes > 0:
                print(f"清理输入缓冲区: {waiting_bytes} 字节")
            
            self.serial_port.reset_input_buffer()
            self.serial_port.reset_output_buffer()
            self.last_buffer_clear = time.time()
            return True
        except (OSError, serial.SerialException) as e:
            print(f"清理缓冲区失败: {e}")
            self.is_connected = False
            return False
    
    def check_and_clear_buffers(self):
        """检查并在需要时清理缓冲区"""
        current_time = time.time()
        
        # 定期清理
        if current_time - self.last_buffer_clear > self.buffer_clear_interval:
            self.clear_buffers()
        
        # 检查缓冲区是否过大（超过1KB）
        if self.is_connected and self.serial_port:
            try:
                waiting_bytes = self.serial_port.in_waiting
                if waiting_bytes > 1024:
                    print(f"⚠️ 缓冲区过大 ({waiting_bytes} 字节)，强制清理")
                    self.clear_buffers()
            except:
                pass
    
    def send_command(self, command):
        """
        发送指令到串口
        
        Args:
            command: 要发送的指令（字符串）
        
        Returns:
            bool: 发送成功返回True，否则返回False
        """
        if not self.is_connected:
            print("未连接到串口")
            return False
        
        try:
            # 如果指令不以换行符结尾，添加换行符
            if not command.endswith('\n'):
                command += '\n'
            
            # 将字符串编码为字节并发送
            self.serial_port.write(command.encode('utf-8'))
            self.serial_port.flush()  # 确保数据发送完成
            return True
        
        except (OSError, serial.SerialException) as e:
            print(f"发送指令失败（串口可能已断开）: {e}")
            self.is_connected = False
            return False
        except Exception as e:
            print(f"发送指令失败: {e}")
            return False
    
    def send_bytes(self, data):
        """
        发送字节数据到串口
        
        Args:
            data: 要发送的字节数据
        
        Returns:
            bool: 发送成功返回True，否则返回False
        """
        if not self.is_connected:
            print("未连接到串口")
            return False
        
        try:
            self.serial_port.write(data)
            self.serial_port.flush()
            return True
        
        except Exception as e:
            print(f"发送数据失败: {e}")
            return False
    
    def read_response(self, timeout=None):
        """
        读取串口返回的数据
        
        Args:
            timeout: 读取超时时间，None表示使用默认超时
        
        Returns:
            str: 读取到的数据（字符串），如果没有数据返回空字符串
        """
        if not self.is_connected:
            return ""
        
        try:
            if self.serial_port.in_waiting > 0:
                data = self.serial_port.readline()
                return data.decode('utf-8', errors='ignore').strip()
        except (OSError, serial.SerialException) as e:
            print(f"读取数据失败（串口可能已断开）: {e}")
            self.is_connected = False
        except Exception as e:
            print(f"读取数据失败: {e}")
        
        return ""
    
    def read_hex_packet(self):
        """
        读取十六进制数据包，格式：0x53 0x59 xx xx xx xx xx 0x61
        
        Returns:
            dict: 解析后的数据，包含'raw'（原始字节）、'data'（有效数据字节）、'integers'（转换为整数的列表）
                  如果没有完整数据包返回None
        """
        if not self.is_connected:
            return None
        
        try:
            # 检查缓冲区大小，防止溢出
            waiting_bytes = self.serial_port.in_waiting
            if waiting_bytes > 1024:
                print(f"⚠️ 缓冲区溢出风险 ({waiting_bytes} 字节)，清理缓冲区")
                self.clear_buffers()
                return None
            
            # 检查是否有足够的数据（至少8字节：起始2+数据5+结束1）
            if waiting_bytes >= 8:
                # 读取一个字节查找起始标识 0x53
                byte1 = self.serial_port.read(1)
                if len(byte1) > 0 and byte1[0] == 0x53:
                    # 读取第二个字节检查是否为 0x59
                    byte2 = self.serial_port.read(1)
                    if len(byte2) > 0 and byte2[0] == 0x59:
                        # 读取中间的数据（假设固定5个字节）和结束标识
                        remaining = self.serial_port.read(6)  # 5个数据字节 + 1个结束字节
                        
                        if len(remaining) >= 6 and remaining[-1] == 0x61:
                            # 提取有效数据（去掉结束标识）
                            data_bytes = remaining[:-1]
                            
                            # 转换为整数列表
                            integers = [int(b) for b in data_bytes]
                            
                            # 构建完整数据包
                            full_packet = byte1 + byte2 + remaining
                            
                            return {
                                'raw': full_packet,
                                'data': data_bytes,
                                'integers': integers,
                                'hex_str': ' '.join([f'0x{b:02X}' for b in full_packet])
                            }
        except (OSError, serial.SerialException) as e:
            print(f"读取十六进制数据包失败（串口可能已断开）: {e}")
            self.is_connected = False
        except Exception as e:
            print(f"读取十六进制数据包失败: {e}")
        
        return None
    
    def parse_hex_text(self, text):
        """
        解析文本格式的十六进制数据，格式如: "x53 0x59 0x00 0x00 0x00 0x00 0x00 0x61"
        
        Args:
            text: 文本格式的十六进制字符串
        
        Returns:
            dict: 解析后的数据，包含'data'（有效数据整数列表）、'valid'（是否有效）
                  如果解析失败返回None
        """
        try:
            # 移除多余的空格并分割
            parts = text.strip().split()
            
            if len(parts) < 8:
                return None
            
            # 转换为整数列表（处理 "x53" 和 "0x53" 两种格式）
            hex_values = []
            for part in parts:
                part = part.strip()
                # 处理 "x53" 格式（缺少前导0）
                if part.startswith('x') and not part.startswith('0x'):
                    part = '0' + part
                # 转换十六进制
                if part.startswith('0x') or part.startswith('0X'):
                    hex_values.append(int(part, 16))
            
            # 验证数据包格式：0x53 0x59 ... 0x61
            if len(hex_values) >= 8:
                if hex_values[0] == 0x53 and hex_values[1] == 0x59 and hex_values[-1] == 0x61:
                    # 提取中间的数据（索引2到-1之前）
                    data_values = hex_values[2:-1]
                    
                    return {
                        'valid': True,
                        'data': data_values,
                        'raw': hex_values
                    }
            
            return None
        
        except Exception as e:
            print(f"解析十六进制文本失败: {e}")
            return None
    
    def read_bytes(self, size=1):
        """
        读取指定字节数的数据
        
        Args:
            size: 要读取的字节数
        
        Returns:
            bytes: 读取到的字节数据
        """
        if not self.is_connected:
            return b""
        
        try:
            if self.serial_port.in_waiting >= size:
                return self.serial_port.read(size)
        except Exception as e:
            print(f"读取数据失败: {e}")
        
        return b""
    
    def available(self):
        """
        获取接收缓冲区中的字节数
        
        Returns:
            int: 可读取的字节数
        """
        if self.is_connected:
            return self.serial_port.in_waiting
        return 0
    
    def set_baudrate(self, baudrate):
        """
        设置波特率（需要重新连接）
        
        Args:
            baudrate: 新的波特率
        """
        self.baudrate = baudrate
        if self.is_connected:
            print("波特率已更新，需要重新连接串口才能生效")
