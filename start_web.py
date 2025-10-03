#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电商客服RAG系统Web界面启动脚本
"""

import os
import sys
import subprocess
import time

def check_dependencies():
    """检查依赖包"""
    print("检查依赖包...")
    
    required_packages = [
        'flask',
        'torch',
        'modelscope',
        'transformers'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  {package} - 已安装")
        except ImportError:
            print(f"  {package} - 未安装")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirement.txt")
        return False
    
    return True

def check_data_files():
    """检查数据文件"""
    print("\n检查数据文件...")
    
    required_files = [
        'dataset/ecommerce_knowledge.json',
        'dataset/user_profiles.json'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"  {file_path} - 存在")
        else:
            print(f"  {file_path} - 不存在")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n缺少数据文件: {', '.join(missing_files)}")
        print("请确保数据文件存在")
        return False
    
    return True

def check_models():
    """检查模型文件"""
    print("\n检查模型文件...")
    
    # 检查是否有模型缓存目录
    model_dirs = [
        'models/BAAI/bge-large-zh',
        'models/openai-mirror/clip-vit-base-patch32'
    ]
    
    missing_models = []
    
    for model_dir in model_dirs:
        if os.path.exists(model_dir):
            print(f"  {model_dir} - 已下载")
        else:
            print(f"  {model_dir} - 未下载")
            missing_models.append(model_dir)
    
    if missing_models:
        print(f"\n缺少模型文件，首次运行将自动下载")
        print("请确保网络连接正常")
    
    return True

def start_web_server():
    """启动Web服务器"""
    print("\n启动Web服务器...")
    
    try:
        # 导入并启动Flask应用
        from app import app, init_rag_system
        
        if init_rag_system():
            print("RAG系统初始化成功！")
            print("\n" + "="*60)
            print("Web界面启动成功！")
            print("="*60)
            print("请在浏览器中访问: http://localhost:5000")
            print("按 Ctrl+C 停止服务器")
            print("="*60)
            
            # 启动Flask应用
            app.run(host='0.0.0.0', port=5000, debug=False)
        else:
            print("RAG系统初始化失败，请检查错误信息")
            return False
            
    except KeyboardInterrupt:
        print("\n\n服务器已停止")
        return True
    except Exception as e:
        print(f"启动服务器时出错: {e}")
        return False

def main():
    """主函数"""
    print("电商客服RAG系统Web界面启动器")
    print("="*60)
    
    # 检查依赖
    if not check_dependencies():
        return
    
    # 检查数据文件
    if not check_data_files():
        return
    
    # 检查模型
    check_models()
    
    # 启动Web服务器
    start_web_server()

if __name__ == "__main__":
    main() 