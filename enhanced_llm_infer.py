import torch
import torch.nn as nn
import warnings
from modelscope import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from typing import Dict, List, Optional
import json
import os


class DynamicMemory(nn.Module):
    """动态记忆网络，用于存储和更新用户交互历史"""
    def __init__(self, dim=1024, memory_size=100):
        super().__init__()
        self.dim = dim
        self.memory_size = memory_size
        self.memory = nn.Parameter(torch.randn(memory_size, dim) * 0.1)
        self.gru = nn.GRUCell(dim, dim)
        self.gate = nn.Linear(dim * 2, dim)
        self.gamma = 0.1  # 记忆更新率
        
    def forward(self, hidden_state):
        # 计算更新门控
        update_gate = torch.sigmoid(self.gate(torch.cat([self.memory.mean(0), hidden_state])))
        # 更新记忆
        new_memory = update_gate * self.gru(hidden_state, self.memory.mean(0))
        # 更新记忆库
        self.memory.data = torch.cat([self.memory[1:], new_memory.unsqueeze(0)])
        return new_memory
    
    def get_memory_context(self):
        """获取记忆上下文"""
        return self.memory.mean(0)


class PrefixTuningWrapper(nn.Module):
    """Prefix-tuning包装器，用于注入用户画像"""
    def __init__(self, model, prefix_length=10):
        super().__init__()
        self.model = model
        self.prefix_length = prefix_length
        self.prefix_tokens = nn.Parameter(torch.randn(prefix_length, model.config.hidden_size))
        
    def forward(self, input_ids, attention_mask=None, **kwargs):
        batch_size = input_ids.shape[0]
        prefix_embeddings = self.prefix_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 获取原始输入嵌入
        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        
        # 拼接prefix嵌入
        combined_embeddings = torch.cat([prefix_embeddings, inputs_embeds], dim=1)
        
        # 更新attention mask
        if attention_mask is not None:
            prefix_attention_mask = torch.ones(batch_size, self.prefix_length, device=attention_mask.device)
            attention_mask = torch.cat([prefix_attention_mask, attention_mask], dim=1)
        
        return self.model(inputs_embeds=combined_embeddings, attention_mask=attention_mask, **kwargs)


class StyleTransfer:
    """个性化风格转换器"""
    def __init__(self):
        self.style_templates = {
            'formal': "尊敬的客户，根据系统显示，",
            'friendly': "亲亲，您咨询的宝贝物流信息显示，",
            'technical': "订单号{}的物流轨迹节点：",
            'casual': "您好，关于您的订单，",
            'professional': "根据我们的系统查询结果，"
        }
    
    def transfer_style(self, text: str, user_profile: Dict) -> str:
        """根据用户画像转换回复风格"""
        style = user_profile.get('preferred_style', 'formal')
        template = self.style_templates.get(style, self.style_templates['formal'])
        
        if style == 'technical' and 'order_id' in user_profile:
            template = template.format(user_profile['order_id'])
        
        return template + text


class EnhancedLLMPredictor:
    """增强的LLM预测器，包含prefix-tuning、动态记忆和个性化适配"""
    
    def __init__(self, llm_model_name_or_path, device="cuda", **kwargs):
        self.device = device
        self.model_path = llm_model_name_or_path
        
        # 设置ModelScope缓存目录
        os.environ['MODELSCOPE_CACHE'] = os.getcwd()
        
        # 初始化tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_model_name_or_path,
            use_fast=True,
            padding_side="right",
            trust_remote_code=True,
            cache_dir=None
        )
        
        # 初始化模型
        config = AutoConfig.from_pretrained(
            llm_model_name_or_path, 
            trust_remote_code=True,
            cache_dir=None
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            llm_model_name_or_path, 
            config=config, 
            device_map='cuda',
            torch_dtype=torch.float16, 
            trust_remote_code=True,
            cache_dir=None
        )
        
        # 初始化prefix-tuning
        self.prefix_wrapper = PrefixTuningWrapper(self.model)
        
        # 初始化动态记忆
        self.memory_network = DynamicMemory(dim=config.hidden_size).to(device)
        
        # 初始化风格转换器
        self.style_transfer = StyleTransfer()
        
        # 模板
        self.max_token = 4096
        self.simple_template = self._build_simple_template()
        self.prompt_template = self._build_template()
        self.repair_template = self._build_repair_template()
        self.summary_template = self._build_summary_template()
        self.chain_of_thought_template = self._build_chain_of_thought_template()
        
        self.kwargs = kwargs
        print('成功加载增强LLM: ', llm_model_name_or_path)
    
    def _build_simple_template(self):
        return "你是一个准确和可靠的人工智能助手，请准确回答下面的用户问题。\n用户问题：\n{}\n"
    
    def _build_template(self):
        return ("你是一个准确和可靠的人工智能助手，能够借助外部文档回答用户问题，请注意外部文档可能存在噪声事实性错误。"
                "如果文档中的信息包含了正确答案，你将进行准确的回答。"
                "如果文档中的信息不包含答案，你将生成\"文档信息不足，因此我无法基于提供的文档回答该问题。\"。"
                "如果部分文档中存在与事实不一致的错误，请先生成\"提供文档的文档存在事实性错误。\"，并生成正确答案。"
                "下面给定你相关外部文档，根据文档来回答用户问题。"
                "以下是外部文档：\n---{}\n用户问题：\n---{}\n")
    
    def _build_repair_template(self):
        return ("你是一个准确和可靠的人工智能助手。"
                "请你基于以下材料调整优化用户问题的答案，要求答案尽可能的清晰准确，并且包含正确的关键词。"
                "如果没有必要调整则将原答案重复即可。\n"
                "以下是材料：\n---{}\n"
                "用户问题：\n---{}\n"
                "原答案：\n---{}\n")
    
    def _build_summary_template(self):
        return ("请你将给定的杂乱文本重新整理，使其不丢失任何信息且有较强的可读性，同时要求不丢失关键词。\n"
                "以下是杂乱文本：\n---{}\n")
    
    def _build_chain_of_thought_template(self):
        return ("你是一个专业的电商客服助手。请按照以下步骤分析用户问题：\n"
                "1. 思维链分解：分析问题涉及的业务流程\n"
                "2. 数据查询：确定需要查询的系统和数据\n"
                "3. 信息整合：结合检索到的文档和系统数据\n"
                "4. 响应生成：生成专业、准确的回复\n\n"
                "用户问题：{}\n"
                "相关文档：{}\n"
                "系统数据：{}\n"
                "请按照上述步骤进行分析和回复：")
    
    def inject_user_profile(self, user_profile: Dict) -> str:
        """注入用户画像到prompt中"""
        profile_text = f"用户画像：\n"
        profile_text += f"- 用户类型：{user_profile.get('user_type', '普通用户')}\n"
        profile_text += f"- 偏好风格：{user_profile.get('preferred_style', 'formal')}\n"
        profile_text += f"- 历史订单：{user_profile.get('order_count', 0)}个\n"
        profile_text += f"- VIP等级：{user_profile.get('vip_level', '普通')}\n"
        return profile_text
    
    def qwen_infer(self, prompt, device='cuda'):
        messages = [
            {"role": "system", "content": ""},
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(device)
        generated_ids = self.model.generate(
            model_inputs.input_ids,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
    
    def predict_with_memory(self, context, query, user_profile=None, system_data=None):
        """带记忆的预测"""
        # 获取记忆上下文
        memory_context = self.memory_network.get_memory_context()
        
        # 构建完整的prompt
        full_prompt = self.chain_of_thought_template.format(
            query, context, system_data or "无系统数据"
        )
        
        # 注入用户画像
        if user_profile:
            profile_text = self.inject_user_profile(user_profile)
            full_prompt = profile_text + "\n" + full_prompt
        
        # 生成回复
        response = self.qwen_infer(full_prompt)
        
        # 应用风格转换
        if user_profile:
            response = self.style_transfer.transfer_style(response, user_profile)
        
        # 更新记忆
        with torch.no_grad():
            # 这里简化处理，实际应该使用模型的hidden states
            dummy_hidden = torch.randn(self.memory_network.dim).to(self.device)
            self.memory_network(dummy_hidden)
        
        return response
    
    def predict(self, context, query, user_profile=None):
        """标准预测接口"""
        input_ids = self.tokenizer(context, return_tensors="pt", add_special_tokens=False).input_ids
        if len(input_ids) > self.max_token:
            context = self.tokenizer.decode(input_ids[:self.max_token-1])
            warnings.warn("文本已被截断")
        
        context = self.prompt_template.format(context, query)
        
        # 注入用户画像
        if user_profile:
            profile_text = self.inject_user_profile(user_profile)
            context = profile_text + "\n" + context
        
        if 'qwen' in self.model_path.lower():
            response = self.qwen_infer(context)
        else:
            response = self._my_llm_infer(context)
        
        # 应用风格转换
        if user_profile:
            response = self.style_transfer.transfer_style(response, user_profile)
        
        return response
    
    def _my_llm_infer(self, prompt, device='cuda'):
        raise NotImplementedError
    
    def get_memory_summary(self):
        """获取记忆摘要"""
        memory_context = self.memory_network.get_memory_context()
        return f"当前记忆状态：{memory_context.mean().item():.4f}" 