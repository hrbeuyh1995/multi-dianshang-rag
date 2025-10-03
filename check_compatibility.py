#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
兼容性检查脚本
验证torch版本和CLIP模型兼容性
"""

import sys
import torch
from modelscope import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor


def check_torch_version():
    """检查torch版本"""
    print("=" * 50)
    print("PyTorch版本检查")
    print("=" * 50)
    
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"当前GPU: {torch.cuda.get_device_name()}")
    
    # 检查版本兼容性
    torch_version = torch.__version__.split('.')
    major_version = int(torch_version[0])
    minor_version = int(torch_version[1])
    
    if major_version >= 2:
        print("PyTorch 2.0+ 版本兼容")
    else:
        print("需要PyTorch 2.0+ 版本")
        return False
    
    return True


def check_transformers():
    """检查transformers库"""
    print("\n" + "=" * 50)
    print("Transformers库检查")
    print("=" * 50)
    
    try:
        import transformers
        print(f"Transformers版本: {transformers.__version__}")
        print("Transformers库正常")
        return True
    except ImportError:
        print("Transformers库未安装")
        return False


def test_clip_model():
    """测试CLIP模型加载"""
    print("\n" + "=" * 50)
    print("CLIP模型测试")
    print("=" * 50)
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {device}")
        
        # 设置ModelScope缓存目录
        os.environ['MODELSCOPE_CACHE'] = os.getcwd()
        
        # 测试CLIP模型加载
        print("正在加载CLIP模型...")
        model_name = "openai-mirror/clip-vit-base-patch32"
        
        # 使用torch_dtype参数，兼容torch 2.0+
        model = CLIPModel.from_pretrained(
            model_name, 
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            cache_dir=None
        ).to(device)
        
        processor = CLIPProcessor.from_pretrained(model_name, cache_dir=None)
        
        print("CLIP模型加载成功")
        
        # 测试文本编码
        print("测试文本编码...")
        text = ["a photo of a cat", "a photo of a dog"]
        inputs = processor(text=text, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)
            print(f"文本特征形状: {text_features.shape}")
        
        print("文本编码测试通过")
        
        return True
        
    except Exception as e:
        print(f"CLIP模型测试失败: {e}")
        return False


def test_bge_model():
    """测试BGE模型加载"""
    print("\n" + "=" * 50)
    print("BGE模型测试")
    print("=" * 50)
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {device}")
        
        # 设置ModelScope缓存目录
        os.environ['MODELSCOPE_CACHE'] = os.getcwd()
        
        # 测试BGE模型加载
        print("正在加载BGE模型...")
        model_name = "BAAI/bge-large-zh"
        
        model = AutoModel.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            cache_dir=None
        ).to(device)
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True,
            cache_dir=None
        )
        
        print("BGE模型加载成功")
        
        # 测试文本编码
        print("测试文本编码...")
        text = "这是一个测试句子"
        inputs = tokenizer([text], padding=True, truncation=True, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = outputs[0][:, 0]  # 使用[CLS] token
            print(f"文本特征形状: {embeddings.shape}")
        
        print("BGE文本编码测试通过")
        
        return True
        
    except Exception as e:
        print(f"BGE模型测试失败: {e}")
        return False


def check_dependencies():
    """检查其他依赖"""
    print("\n" + "=" * 50)
    print("其他依赖检查")
    print("=" * 50)
    
    dependencies = [
        ("jieba", "jieba"),
        ("rank_bm25", "rank-bm25"),
        ("faiss", "faiss-cpu"),
        ("langchain", "langchain"),
        ("PIL", "Pillow"),
        ("numpy", "numpy"),
        ("pandas", "pandas")
    ]
    
    all_good = True
    
    for module_name, package_name in dependencies:
        try:
            __import__(module_name)
            print(f"{package_name} 已安装")
        except ImportError:
            print(f"{package_name} 未安装")
            all_good = False
    
    return all_good


def main():
    """主函数"""
    print("电商客服RAG系统兼容性检查")
    print("=" * 60)
    
    # 检查各项兼容性
    torch_ok = check_torch_version()
    transformers_ok = check_transformers()
    clip_ok = test_clip_model()
    bge_ok = test_bge_model()
    deps_ok = check_dependencies()
    
    # 总结
    print("\n" + "=" * 60)
    print("兼容性检查总结")
    print("=" * 60)
    
    if all([torch_ok, transformers_ok, clip_ok, bge_ok, deps_ok]):
        print("所有检查通过！系统可以正常运行。")
        print("\n建议运行:")
        print("python demo_simulation.py  # 模拟演示")
        print("python ecommerce_rag_demo.py  # 完整演示")
    else:
        print("部分检查未通过，请解决以下问题：")
        
        if not torch_ok:
            print("- 升级PyTorch到2.0+版本")
        if not transformers_ok:
            print("- 安装transformers库")
        if not clip_ok:
            print("- 检查CLIP模型下载或网络连接")
        if not bge_ok:
            print("- 检查BGE模型下载或网络连接")
        if not deps_ok:
            print("- 安装缺失的依赖包")
        
        print("\n安装命令:")
        print("pip install -r requirement.txt")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main() 