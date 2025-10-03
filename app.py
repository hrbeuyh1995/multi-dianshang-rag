#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电商客服RAG系统Web界面
提供Flask后端API和前端界面
"""

import json
import os
import torch
from flask import Flask, render_template, request, jsonify
from typing import Dict, List, Optional
from enhanced_llm_infer import EnhancedLLMPredictor
from multimodal_retriever import MultimodalEmbedding, ProductDocument, MultimodalRetriever, OrderSystemSimulator

app = Flask(__name__)

class WebRAGSystem:
    """Web版电商客服RAG系统"""
    
    def __init__(self, llm_model_path: str, device: str = "cuda"):
        self.device = device
        
        # 初始化增强LLM
        print("正在加载增强LLM...")
        self.llm = EnhancedLLMPredictor(llm_model_path, device=device)
        
        # 初始化多模态检索器
        print("正在加载多模态检索器...")
        self.embedding_model = MultimodalEmbedding(device=device)
        self.retriever = MultimodalRetriever(self.embedding_model, device=device)
        
        # 初始化订单系统模拟器
        self.order_system = OrderSystemSimulator()
        
        # 加载知识库数据
        self.load_knowledge_base()
        
        # 加载用户画像
        self.load_user_profiles()
        
        print("Web版电商客服RAG系统初始化完成！")
    
    def load_knowledge_base(self):
        """加载知识库数据"""
        print("正在加载知识库...")
        
        # 加载电商知识库
        knowledge_path = "dataset/ecommerce_knowledge.json"
        if os.path.exists(knowledge_path):
            with open(knowledge_path, 'r', encoding='utf-8') as f:
                knowledge_data = json.load(f)
            
            # 创建文档
            documents = []
            
            # 添加政策文档
            for policy in knowledge_data.get('policies', []):
                doc = ProductDocument(
                    product_id=policy['id'],
                    title=policy['title'],
                    description=policy['content'],
                    category=policy['category'],
                    attributes={'keywords': ', '.join(policy['keywords'])}
                )
                documents.append(doc)
            
            # 添加FAQ文档
            for faq in knowledge_data.get('faq', []):
                doc = ProductDocument(
                    product_id=faq['id'],
                    title=faq['question'],
                    description=faq['answer'],
                    category=faq['category'],
                    attributes={'keywords': ', '.join(faq['keywords'])}
                )
                documents.append(doc)
            
            # 添加商品文档
            for product in knowledge_data.get('products', []):
                doc = ProductDocument(
                    product_id=product['product_id'],
                    title=product['title'],
                    description=product['description'],
                    category=product['category'],
                    price=product['price'],
                    attributes=product['attributes']
                )
                documents.append(doc)
            
            # 添加到检索器
            self.retriever.add_documents(documents)
            print(f"成功加载 {len(documents)} 个知识库文档")
        else:
            print("警告：知识库文件不存在")
    
    def load_user_profiles(self):
        """加载用户画像"""
        print("正在加载用户画像...")
        
        profiles_path = "dataset/user_profiles.json"
        if os.path.exists(profiles_path):
            with open(profiles_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.user_profiles = {profile['user_id']: profile for profile in data['user_profiles']}
            print(f"成功加载 {len(self.user_profiles)} 个用户画像")
        else:
            print("警告：用户画像文件不存在")
            self.user_profiles = {}
    
    def get_user_profile(self, user_id: str) -> Optional[Dict]:
        """获取用户画像"""
        return self.user_profiles.get(user_id)
    
    def process_query(self, user_query: str, user_id: str = "user123") -> Dict:
        """处理用户查询"""
        print(f"处理用户查询: {user_query}")
        
        # 获取用户画像
        user_profile = self.get_user_profile(user_id)
        
        # 1. 思维链分解
        analysis_steps = self.analyze_query(user_query)
        
        # 2. 系统数据查询
        system_data = self.query_system_data(user_query, user_profile)
        
        # 3. RAG检索
        retrieved_docs = self.retrieve_relevant_docs(user_query)
        
        # 4. 响应生成
        response = self.generate_response(user_query, retrieved_docs, system_data, user_profile)
        
        # 5. 记忆更新
        memory_summary = self.llm.get_memory_summary()
        
        return {
            "user_query": user_query,
            "user_profile": user_profile,
            "analysis_steps": analysis_steps,
            "system_data": system_data,
            "retrieved_docs": [doc['document'].to_dict() for doc in retrieved_docs],
            "response": response,
            "memory_summary": memory_summary
        }
    
    def analyze_query(self, query: str) -> List[str]:
        """分析查询，确定处理步骤"""
        keywords = {
            "订单": ["订单", "购买", "买"],
            "物流": ["物流", "快递", "发货", "收到", "收到"],
            "缺货": ["缺货", "没货", "库存"],
            "分单": ["分单", "部分", "只收到"]
        }
        
        steps = []
        query_lower = query.lower()
        
        for category, words in keywords.items():
            if any(word in query_lower for word in words):
                steps.append(f"查询{category}信息")
        
        if not steps:
            steps = ["通用查询处理"]
        
        return steps
    
    def query_system_data(self, query: str, user_profile: Optional[Dict]) -> str:
        """查询系统数据"""
        system_data = []
        
        if user_profile and 'order_id' in user_profile:
            order_id = user_profile['order_id']
            
            # 查询订单状态
            order_status = self.order_system.query_order_status(order_id)
            if 'error' not in order_status:
                system_data.append(f"订单状态: {self.order_system.get_order_summary(order_id)}")
            
            # 查询物流信息
            for item in order_status.get('items', []):
                if 'tracking_number' in item:
                    logistics_info = self.order_system.query_logistics(item['tracking_number'])
                    if 'error' not in logistics_info:
                        system_data.append(f"物流信息: {logistics_info}")
            
            # 查询库存信息
            for item in order_status.get('items', []):
                if 'product_id' in item:
                    inventory_info = self.order_system.check_inventory(item['product_id'])
                    if 'error' not in inventory_info:
                        system_data.append(f"库存信息: {inventory_info}")
        
        return "\n".join(system_data) if system_data else "无系统数据"
    
    def retrieve_relevant_docs(self, query: str) -> List[Dict]:
        """检索相关文档"""
        results = self.retriever.search(query, k=5, method="hybrid")
        return results
    
    def generate_response(self, query: str, retrieved_docs: List[Dict], 
                         system_data: str, user_profile: Optional[Dict]) -> str:
        """生成响应"""
        context_parts = []
        
        for doc_result in retrieved_docs:
            doc = doc_result['document']
            context_parts.append(f"文档标题: {doc.title}")
            context_parts.append(f"文档内容: {doc.description}")
            context_parts.append(f"相关度: {doc_result['score']:.3f}")
            context_parts.append("---")
        
        context = "\n".join(context_parts)
        
        # 构建格式化的提示词
        format_prompt = """
请生成一个格式化的客服回复，要求：
1. 使用清晰的段落结构
2. 重要信息用**加粗**标记
3. 使用项目符号列表展示关键信息
4. 保持专业、友好的语调
5. 不要显示分析步骤，直接给出用户需要的答案

用户问题：{query}
相关文档：{context}
系统数据：{system_data}

请生成格式化的回复：
"""
        
        formatted_context = format_prompt.format(
            query=query,
            context=context,
            system_data=system_data
        )
        
        response = self.llm.predict_with_memory(
            context=formatted_context,
            query=query,
            user_profile=user_profile,
            system_data=system_data
        )
        
        return response

# 全局RAG系统实例
rag_system = None

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/api/query', methods=['POST'])
def query():
    """处理查询API"""
    try:
        data = request.get_json()
        user_query = data.get('query', '')
        user_id = data.get('user_id', 'user123')
        
        if not user_query:
            return jsonify({'error': '查询内容不能为空'}), 400
        
        # 处理查询
        result = rag_system.process_query(user_query, user_id)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'处理查询时出错: {str(e)}'}), 500

@app.route('/api/user_profiles')
def get_user_profiles():
    """获取用户画像列表"""
    try:
        profiles = list(rag_system.user_profiles.values())
        return jsonify({'profiles': profiles})
    except Exception as e:
        return jsonify({'error': f'获取用户画像失败: {str(e)}'}), 500

@app.route('/api/status')
def status():
    """系统状态检查"""
    try:
        return jsonify({
            'status': 'running',
            'device': rag_system.device,
            'user_count': len(rag_system.user_profiles),
            'memory_summary': rag_system.llm.get_memory_summary()
        })
    except Exception as e:
        return jsonify({'error': f'状态检查失败: {str(e)}'}), 500

def init_rag_system():
    """初始化RAG系统"""
    global rag_system
    
    # 检查CUDA可用性
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 模型路径
    llm_model_path = "qwen/Qwen2.5-7B-Instruct"
    
    try:
        rag_system = WebRAGSystem(llm_model_path, device=device)
        return True
    except Exception as e:
        print(f"RAG系统初始化失败: {e}")
        return False

if __name__ == '__main__':
    # 初始化RAG系统
    if init_rag_system():
        print("启动Web服务器...")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("RAG系统初始化失败，无法启动Web服务器") 