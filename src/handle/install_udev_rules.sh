#!/bin/bash
# 串口设备固定符号链接安装脚本

echo "======================================"
echo "安装串口设备固定符号链接"
echo "======================================"
echo ""

# 检查是否以root权限运行
if [ "$EUID" -ne 0 ]; then 
    echo "错误: 请使用 sudo 运行此脚本"
    echo "使用方法: sudo bash install_udev_rules.sh"
    exit 1
fi

# 复制udev规则文件
echo "1. 复制udev规则文件..."
cp 99-custom-serial.rules /etc/udev/rules.d/
echo "   ✓ 已复制到 /etc/udev/rules.d/"

# 重新加载udev规则
echo ""
echo "2. 重新加载udev规则..."
udevadm control --reload-rules
udevadm trigger
echo "   ✓ udev规则已重新加载"

# 等待一下让udev创建符号链接
sleep 2

# 验证符号链接
echo ""
echo "3. 验证符号链接..."
if [ -e /dev/ttyUSB_SPEED ]; then
    SPEED_TARGET=$(readlink -f /dev/ttyUSB_SPEED)
    echo "   ✓ /dev/ttyUSB_SPEED -> $SPEED_TARGET"
else
    echo "   ✗ /dev/ttyUSB_SPEED 不存在"
fi

if [ -e /dev/ttyUSB_ANGLE ]; then
    ANGLE_TARGET=$(readlink -f /dev/ttyUSB_ANGLE)
    echo "   ✓ /dev/ttyUSB_ANGLE -> $ANGLE_TARGET"
else
    echo "   ✗ /dev/ttyUSB_ANGLE 不存在"
fi

echo ""
echo "======================================"
echo "安装完成！"
echo "======================================"
echo ""
echo "现在可以使用固定的设备名称："
echo "  速度控制: /dev/ttyUSB_SPEED"
echo "  角度控制: /dev/ttyUSB_ANGLE"
echo ""
echo "这些符号链接在重启后仍然有效，不会改变。"
echo ""
