#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
速度显示界面模块
使用tkinter创建图形界面显示当前速度
"""

import tkinter as tk
from tkinter import ttk
import threading
import time


class SpeedDisplay:
    """速度显示界面类"""
    
    def __init__(self, title="手柄控制监控"):
        """
        初始化速度显示界面
        
        Args:
            title: 窗口标题
        """
        self.root = None
        self.speed_label = None
        self.status_label = None
        self.command_label = None
        self.data_text = None
        
        self.current_speed = 0
        self.current_command = "无"
        self.is_running = False
        self.thread = None
        
        self.title = title
    
    def create_window(self):
        """创建GUI窗口"""
        self.root = tk.Tk()
        self.root.title(self.title)
        
        # 获取屏幕分辨率
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        
        # 计算窗口大小（屏幕的四分之一）
        window_width = screen_width // 2
        window_height = screen_height // 2
        
        # 设置窗口位置（左上角）
        x_position = 0
        y_position = 0
        
        # 设置窗口大小和位置
        self.root.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")
        self.root.resizable(False, False)
        
        # 设置窗口背景颜色
        self.root.configure(bg='#2C3E50')
        
        # 标题
        title_label = tk.Label(
            self.root,
            text="手柄控制监控面板",
            font=("Arial", 24, "bold"),
            bg='#2C3E50',
            fg='#ECF0F1'
        )
        title_label.pack(pady=20)
        
        # 速度显示区域
        speed_frame = tk.Frame(self.root, bg='#34495E', relief=tk.RAISED, borderwidth=2)
        speed_frame.pack(pady=10, padx=20, fill=tk.BOTH)
        
        speed_title = tk.Label(
            speed_frame,
            text="当前速度",
            font=("Arial", 14),
            bg='#34495E',
            fg='#BDC3C7'
        )
        speed_title.pack(pady=5)
        
        self.speed_label = tk.Label(
            speed_frame,
            text="0 m/s",
            font=("Arial", 48, "bold"),
            bg='#34495E',
            fg='#2ECC71'
        )
        self.speed_label.pack(pady=10)
        
        # 指令显示区域
        command_frame = tk.Frame(self.root, bg='#34495E', relief=tk.RAISED, borderwidth=2)
        command_frame.pack(pady=10, padx=20, fill=tk.BOTH)
        
        command_title = tk.Label(
            command_frame,
            text="最后发送指令",
            font=("Arial", 12),
            bg='#34495E',
            fg='#BDC3C7'
        )
        command_title.pack(pady=5)
        
        self.command_label = tk.Label(
            command_frame,
            text="无",
            font=("Arial", 18, "bold"),
            bg='#34495E',
            fg='#3498DB'
        )
        self.command_label.pack(pady=5)
        
        # 状态显示区域
        status_frame = tk.Frame(self.root, bg='#34495E', relief=tk.RAISED, borderwidth=2)
        status_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        status_title = tk.Label(
            status_frame,
            text="接收数据",
            font=("Arial", 12),
            bg='#34495E',
            fg='#BDC3C7'
        )
        status_title.pack(pady=5)
        
        # 使用Text组件显示接收到的数据
        self.data_text = tk.Text(
            status_frame,
            height=5,
            font=("Courier", 10),
            bg='#1C2833',
            fg='#E74C3C',
            wrap=tk.WORD
        )
        self.data_text.pack(pady=5, padx=10, fill=tk.BOTH, expand=True)
        
        # 底部状态栏
        self.status_label = tk.Label(
            self.root,
            text="● 运行中",
            font=("Arial", 10),
            bg='#2C3E50',
            fg='#2ECC71'
        )
        self.status_label.pack(side=tk.BOTTOM, pady=5)
        
        # 绑定关闭事件
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def update_speed(self, speed):
        """
        更新速度显示
        
        Args:
            speed: 速度值（整数或浮点数）
        """
        self.current_speed = speed
        if self.speed_label:
            self.speed_label.config(text=f"{speed} m/s")
            
            # 根据速度改变颜色
            if speed == 0:
                self.speed_label.config(fg='#95A5A6')  # 灰色
            elif speed < 10:
                self.speed_label.config(fg='#2ECC71')  # 绿色
            elif speed < 20:
                self.speed_label.config(fg='#F39C12')  # 橙色
            else:
                self.speed_label.config(fg='#E74C3C')  # 红色
    
    def update_command(self, command):
        """
        更新指令显示
        
        Args:
            command: 指令字符串
        """
        self.current_command = command
        if self.command_label:
            self.command_label.config(text=str(command))
    
    def add_data_log(self, data):
        """
        添加接收数据日志
        
        Args:
            data: 要显示的数据字符串
        """
        if self.data_text:
            try:
                self.data_text.insert(tk.END, f"{data}\n")
                self.data_text.see(tk.END)  # 自动滚动到最后
                
                # 限制显示行数，避免内存占用过多
                lines = int(self.data_text.index('end-1c').split('.')[0])
                if lines > 100:
                    # 删除前10行而不是前1行，提高效率
                    self.data_text.delete('1.0', '11.0')
            except tk.TclError:
                # 窗口已关闭，忽略错误
                pass
    
    def clear_data_log(self):
        """清空数据日志"""
        if self.data_text:
            self.data_text.delete('1.0', tk.END)
    
    def set_status(self, status, color='#2ECC71'):
        """
        设置状态栏文本
        
        Args:
            status: 状态文本
            color: 文本颜色
        """
        if self.status_label:
            self.status_label.config(text=f"● {status}", fg=color)
    
    def run(self):
        """在单独的线程中运行GUI"""
        self.is_running = True
        self.create_window()
        self.root.mainloop()
    
    def start(self):
        """启动GUI线程"""
        if not self.is_running:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
            # 等待窗口创建完成
            time.sleep(0.5)
    
    def on_closing(self):
        """窗口关闭事件处理"""
        self.is_running = False
        if self.root:
            self.root.quit()
            self.root.destroy()
    
    def stop(self):
        """停止GUI，释放所有资源"""
        self.is_running = False
        if self.root:
            try:
                # 清空数据
                if self.data_text:
                    self.data_text.delete('1.0', tk.END)
                
                # 销毁窗口
                self.root.quit()
                self.root.destroy()
                self.root = None
            except:
                pass
        
        # 等待线程结束
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)


# 测试代码
if __name__ == "__main__":
    display = SpeedDisplay()
    display.start()
    
    # 模拟速度变化
    try:
        for i in range(30):
            display.update_speed(i)
            display.update_command(f"CMD_{i}")
            display.add_data_log(f"Test data {i}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("测试结束")
    finally:
        display.stop()
