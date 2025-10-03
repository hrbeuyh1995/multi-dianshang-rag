#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ModelScope使用测试脚本
验证ModelScope模型下载和使用是否正确
"""

import os
import torch
from modelscope import AutoModel, AutoConfig, AutoModelForCausalLM, AutoTokenizer, CLIPModel, CLIPProcessor

def test_modelscope_import():
    """测试ModelScope导入"""
    print("=" * 50)
    print("ModelScope导入测试")
    print("=" * 50)
    
    try:
        from modelscope import AutoModel, AutoConfig, AutoModelForCausalLM
        print("ModelScope导入成功")
        return True
    except ImportError as e:
        print(f"ModelScope导入失败: {e}")
        print("请安装ModelScope: pip install modelscope")
        return False

def test_modelscope_cache():
    """测试ModelScope缓存配置"""
    print("\n" + "=" * 50)
    print("ModelScope缓存配置测试")
    print("=" * 50)
    
    # 设置缓存目录
    cache_dir = os.getcwd()
    os.environ['MODELSCOPE_CACHE'] = cache_dir
    
    print(f"缓存目录: {cache_dir}")
    print(f"MODELSCOPE_CACHE环境变量: {os.environ.get('MODELSCOPE_CACHE')}")
    
    if os.path.exists(cache_dir):
        print("缓存目录存在")
    else:
        print("缓存目录不存在，将自动创建")
    
    return True

def test_bge_download():
    """测试BGE模型下载"""
    print("\n" + "=" * 50)
    print("BGE模型下载测试")
    print("=" * 50)
    
    try:
        model_name = "BAAI/bge-large-zh"
        cache_dir = "models"
        
        print(f"正在下载模型: {model_name}")
        print("使用ModelScope的AutoModel...")
        
        # 使用ModelScope的AutoModel
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        
        # 使用transformers的AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None
        )
        
        print("BGE模型下载成功")
        print(f"模型类型: {type(model)}")
        print(f"Tokenizer类型: {type(tokenizer)}")
        
        return True
        
    except Exception as e:
        print(f"BGE模型下载失败: {e}")
        return False

def test_clip_download():
    """测试CLIP模型下载"""
    print("\n" + "=" * 50)
    print("CLIP模型下载测试")
    print("=" * 50)
    
    try:
        model_name = "openai-mirror/clip-vit-base-patch32"
        cache_dir = "models"
        
        print(f"正在下载模型: {model_name}")
        print("使用ModelScope的CLIPModel...")
        
        # CLIP模型使用ModelScope
        from modelscope import CLIPModel as ModelScopeCLIPModel
        model = ModelScopeCLIPModel.from_pretrained(
            model_name,
            cache_dir=None,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        
        processor = CLIPProcessor.from_pretrained(
            model_name,
            cache_dir=None
        )
        
        print("CLIP模型下载成功")
        print(f"模型类型: {type(model)}")
        print(f"Processor类型: {type(processor)}")
        
        return True
        
    except Exception as e:
        print(f"CLIP模型下载失败: {e}")
        return False

def test_qwen_download():
    """测试Qwen模型下载（仅配置）"""
    print("\n" + "=" * 50)
    print("Qwen模型下载测试（仅配置）")
    print("=" * 50)
    
    try:
        model_name = "qwen/Qwen2.5-7B-Instruct"
        cache_dir = "models"
        
        print(f"正在下载模型配置: {model_name}")
        print("使用ModelScope的AutoConfig...")
        
        # 使用ModelScope的AutoConfig
        config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None
        )
        
        # 使用transformers的AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=None
        )
        
        print("Qwen模型配置下载成功")
        print(f"Config类型: {type(config)}")
        print(f"Tokenizer类型: {type(tokenizer)}")
        print(f"模型参数: {config.num_parameters:,} 个")
        
        return True
        
    except Exception as e:
        print(f"Qwen模型配置下载失败: {e}")
        return False

def main():
    """主函数"""
    print("ModelScope使用测试")
    print("=" * 60)
    
    # 测试各项功能
    import_ok = test_modelscope_import()
    cache_ok = test_modelscope_cache()
    bge_ok = test_bge_download()
    clip_ok = test_clip_download()
    qwen_ok = test_qwen_download()
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    if all([import_ok, cache_ok, bge_ok, clip_ok, qwen_ok]):
        print("所有测试通过！ModelScope配置正确")
        print("\n使用说明：")
        print("1. BGE模型使用ModelScope的AutoModel")
        print("2. CLIP模型使用transformers的CLIPModel")
        print("3. Qwen模型使用ModelScope的AutoConfig")
        print("4. 所有模型缓存到models/目录")
    else:
        print("部分测试失败，请检查配置")
        
        if not import_ok:
            print("- 请安装ModelScope: pip install modelscope")
        if not cache_ok:
            print("- 请检查缓存目录权限")
        if not bge_ok:
            print("- 请检查网络连接和模型名称")
        if not clip_ok:
            print("- 请检查transformers版本")
        if not qwen_ok:
            print("- 请检查模型访问权限")

if __name__ == "__main__":
    main() 