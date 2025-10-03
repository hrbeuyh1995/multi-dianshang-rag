#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型下载脚本
手动下载系统所需的预训练模型
"""

import os
import torch
from modelscope import AutoModel, AutoConfig, AutoModelForCausalLM, AutoTokenizer, CLIPModel, CLIPProcessor


def download_bge_model():
    """下载BGE中文嵌入模型"""
    print("=" * 50)
    print("下载BGE中文嵌入模型")
    print("=" * 50)
    
    # 设置ModelScope缓存目录
    os.environ['MODELSCOPE_CACHE'] = os.getcwd()
    
    model_name = "BAAI/bge-large-zh"
    
    try:
        print(f"正在下载模型: {model_name}")
        print("下载位置: models/bge-large-zh/")
        
        # 下载模型
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        
        # 下载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None
        )
        
        print("BGE模型下载完成")
        print(f"模型大小: {model.config.hidden_size} 维")
        
    except Exception as e:
        print(f"BGE模型下载失败: {e}")
        return False
    
    return True


def download_clip_model():
    """下载CLIP多模态模型"""
    print("\n" + "=" * 50)
    print("下载CLIP多模态模型")
    print("=" * 50)
    
    # 设置ModelScope缓存目录
    os.environ['MODELSCOPE_CACHE'] = os.getcwd()
    
    model_name = "openai-mirror/clip-vit-base-patch32"
    
    try:
        print(f"正在下载模型: {model_name}")
        print("下载位置: models/clip-vit-base-patch32/")
        
        # 下载模型
        model = CLIPModel.from_pretrained(
            model_name,
            cache_dir=None,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        
        # 下载processor
        processor = CLIPProcessor.from_pretrained(
            model_name,
            cache_dir=None
        )
        
        print("CLIP模型下载完成")
        print(f"图像编码器: {model.config.vision_config.hidden_size} 维")
        print(f"文本编码器: {model.config.text_config.hidden_size} 维")
        
    except Exception as e:
        print(f"CLIP模型下载失败: {e}")
        return False
    
    return True


def download_qwen_model():
    """下载Qwen2.5-7B-Instruct模型（可选）"""
    print("\n" + "=" * 50)
    print("下载Qwen2.5-7B-Instruct模型（可选）")
    print("=" * 50)
    
    # 设置ModelScope缓存目录
    os.environ['MODELSCOPE_CACHE'] = os.getcwd()
    
    model_name = "qwen/Qwen2.5-7B-Instruct"
    
    try:
        print(f"正在下载模型: {model_name}")
        print("下载位置: models/qwen/Qwen2.5-7B-Instruct/")
        print("注意：此模型约14GB，下载时间较长")
        
        # 下载配置
        config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None
        )
        
        # 下载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None
        )
        
        # 下载模型（仅下载配置，不加载到内存）
        print("正在下载模型文件...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            config=config,
            trust_remote_code=True,
            cache_dir=None,
            torch_dtype=torch.float16,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        print("Qwen模型下载完成")
        print(f"模型参数: {model.config.num_parameters:,} 个")
        
    except Exception as e:
        print(f"Qwen模型下载失败: {e}")
        print("提示：如果内存不足，可以跳过此模型，使用模拟演示")
        return False
    
    return True


def check_disk_space():
    """检查磁盘空间"""
    print("=" * 50)
    print("磁盘空间检查")
    print("=" * 50)
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        
        # 转换为GB
        total_gb = total // (1024**3)
        used_gb = used // (1024**3)
        free_gb = free // (1024**3)
        
        print(f"总空间: {total_gb} GB")
        print(f"已使用: {used_gb} GB")
        print(f"可用空间: {free_gb} GB")
        
        # 估算所需空间
        required_gb = 2  # BGE + CLIP
        if free_gb < required_gb:
            print(f"警告：可用空间不足 {required_gb} GB")
            return False
        else:
            print("磁盘空间充足")
            return True
            
    except Exception as e:
        print(f"无法检查磁盘空间: {e}")
        return True  # 假设空间充足


def main():
    """主函数"""
    print("电商客服RAG系统 - 模型下载工具")
    print("=" * 60)
    
    # 检查磁盘空间
    if not check_disk_space():
        print("\n请清理磁盘空间后重试")
        return
    
    # 创建models目录
    os.makedirs("models", exist_ok=True)
    
    # 下载模型
    success_count = 0
    
    # 下载BGE模型
    if download_bge_model():
        success_count += 1
    
    # 下载CLIP模型
    if download_clip_model():
        success_count += 1
    
    # 询问是否下载Qwen模型
    print("\n" + "=" * 60)
    print("是否下载Qwen2.5-7B-Instruct模型？")
    print("注意：此模型约14GB，仅用于完整演示")
    print("如果仅运行模拟演示，可以跳过此模型")
    
    try:
        choice = input("是否下载？(y/N): ").strip().lower()
        if choice in ['y', 'yes']:
            if download_qwen_model():
                success_count += 1
        else:
            print("跳过Qwen模型下载")
    except KeyboardInterrupt:
        print("\n用户取消下载")
    
    # 总结
    print("\n" + "=" * 60)
    print("下载总结")
    print("=" * 60)
    
    if success_count >= 2:
        print("核心模型下载完成！")
        print("\n可以运行以下命令：")
        print("python demo_simulation.py  # 模拟演示")
        
        if success_count >= 3:
            print("python ecommerce_rag_demo.py  # 完整演示")
    else:
        print("部分模型下载失败")
        print("请检查网络连接后重试")
    
    print("\n模型文件位置: models/")
    print("=" * 60)


if __name__ == "__main__":
    main() 