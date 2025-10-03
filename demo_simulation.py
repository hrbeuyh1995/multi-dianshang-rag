#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电商客服RAG系统模拟演示
展示系统功能而不需要实际加载模型
"""

import json
import os
from typing import Dict, List, Optional


class MockLLMPredictor:
    """模拟LLM预测器"""
    
    def __init__(self):
        self.memory_state = 0.5
        
    def predict_with_memory(self, context, query, user_profile=None, system_data=None):
        """模拟带记忆的预测"""
        # 模拟不同风格的回复
        style_responses = {
            'friendly': "亲亲，您咨询的宝贝物流信息显示，您的衣服订单（NO.20240520）因尺码缺货暂未发出，预计3天内补发。已为您优先寄出鞋子，请留意物流更新哦～",
            'formal': "尊敬的客户，根据系统显示，您的衣服订单（NO.20240520）因尺码缺货暂未发出，预计3天内补发。已为您优先寄出鞋子，请留意物流更新。",
            'technical': "订单号20240520的物流轨迹节点：衣服商品（clothes001）状态：缺货，预计补发时间：3天内；鞋子商品（shoes001）状态：已发货，物流单号：SF1234567890。",
            'casual': "您好，关于您的订单，衣服暂时缺货，3天内会补发，鞋子已经发出去了，请关注物流信息。"
        }
        
        style = user_profile.get('preferred_style', 'formal') if user_profile else 'formal'
        return style_responses.get(style, style_responses['formal'])
    
    def get_memory_summary(self):
        """获取记忆摘要"""
        self.memory_state += 0.1
        return f"当前记忆状态：{self.memory_state:.4f}"


class MockMultimodalRetriever:
    """模拟多模态检索器"""
    
    def __init__(self):
        self.documents = []
        self.load_mock_documents()
    
    def load_mock_documents(self):
        """加载模拟文档"""
        mock_docs = [
            {
                "product_id": "policy_001",
                "title": "分单发货政策",
                "description": "当订单中包含多个商品时，如果部分商品缺货或需要从不同仓库发货，我们会进行分单发货。已发货的商品会优先寄出，缺货商品会在有库存后立即补发。",
                "category": "发货政策",
                "score": 0.95
            },
            {
                "product_id": "faq_001", 
                "title": "为什么我的订单只收到部分商品？",
                "description": "这通常是因为订单中的部分商品缺货，我们采用了分单发货的方式。已发货的商品会优先寄出，缺货商品会在有库存后立即补发。",
                "category": "发货问题",
                "score": 0.92
            },
            {
                "product_id": "policy_002",
                "title": "缺货商品处理流程", 
                "description": "当商品缺货时，系统会自动标记为缺货状态。我们会优先为有库存的商品发货，缺货商品会在3-7个工作日内补发。",
                "category": "缺货处理",
                "score": 0.88
            }
        ]
        
        for doc in mock_docs:
            self.documents.append({
                "document": MockDocument(doc),
                "score": doc["score"],
                "method": "hybrid"
            })
    
    def search(self, query, k=5, method="hybrid"):
        """模拟检索"""
        return self.documents[:k]


class MockDocument:
    """模拟文档类"""
    
    def __init__(self, data):
        self.product_id = data["product_id"]
        self.title = data["title"]
        self.description = data["description"]
        self.category = data["category"]
    
    def to_dict(self):
        return {
            "product_id": self.product_id,
            "title": self.title,
            "description": self.description,
            "category": self.category
        }


class MockOrderSystem:
    """模拟订单系统"""
    
    def __init__(self):
        self.orders = {
            "20240520": {
                "order_id": "20240520",
                "user_id": "user123",
                "items": [
                    {"product_id": "clothes001", "name": "时尚连衣裙", "status": "缺货", "expected_delivery": "3天内补发"},
                    {"product_id": "shoes001", "name": "运动鞋", "status": "已发货", "tracking_number": "SF1234567890"}
                ],
                "total_amount": 299.0,
                "order_date": "2024-05-20"
            }
        }
    
    def get_order_summary(self, order_id):
        """获取订单摘要"""
        order = self.orders.get(order_id)
        if not order:
            return "订单不存在"
        
        summary = f"订单号：{order_id}\n"
        summary += f"订单日期：{order['order_date']}\n"
        summary += f"总金额：{order['total_amount']}元\n\n"
        summary += "商品状态：\n"
        
        for item in order['items']:
            summary += f"- {item['name']}：{item['status']}\n"
            if item['status'] == '已发货' and 'tracking_number' in item:
                summary += f"  物流单号：{item['tracking_number']}\n"
            elif item['status'] == '缺货' and 'expected_delivery' in item:
                summary += f"  预计补发：{item['expected_delivery']}\n"
        
        return summary


class EcommerceRAGDemo:
    """电商RAG系统演示"""
    
    def __init__(self):
        # 初始化模拟组件
        self.llm = MockLLMPredictor()
        self.retriever = MockMultimodalRetriever()
        self.order_system = MockOrderSystem()
        
        # 加载用户画像
        self.load_user_profiles()
        
        print("电商客服RAG系统模拟演示初始化完成！")
    
    def load_user_profiles(self):
        """加载用户画像"""
        profiles_path = "dataset/user_profiles.json"
        if os.path.exists(profiles_path):
            with open(profiles_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.user_profiles = {profile['user_id']: profile for profile in data['user_profiles']}
        else:
            # 创建默认用户画像
            self.user_profiles = {
                "user123": {
                    "user_id": "user123",
                    "user_type": "VIP客户",
                    "preferred_style": "friendly",
                    "order_count": 15,
                    "vip_level": "黄金",
                    "order_id": "20240520"
                },
                "user456": {
                    "user_id": "user456", 
                    "user_type": "新客户",
                    "preferred_style": "formal",
                    "order_count": 2,
                    "vip_level": "普通",
                    "order_id": "20240521"
                },
                "user789": {
                    "user_id": "user789",
                    "user_type": "技术客户", 
                    "preferred_style": "technical",
                    "order_count": 8,
                    "vip_level": "白银",
                    "order_id": "20240522"
                },
                "user101": {
                    "user_id": "user101",
                    "user_type": "普通客户",
                    "preferred_style": "casual", 
                    "order_count": 5,
                    "vip_level": "普通",
                    "order_id": "20240523"
                }
            }
    
    def process_query(self, user_query: str, user_id: str = "user123") -> Dict:
        """处理用户查询"""
        print(f"\n=== 处理用户查询 ===")
        print(f"用户ID: {user_id}")
        print(f"查询: {user_query}")
        
        # 获取用户画像
        user_profile = self.user_profiles.get(user_id)
        if user_profile:
            print(f"用户画像: {user_profile['user_type']} - {user_profile['preferred_style']}")
        
        # 1. 思维链分解
        print("\n1. 思维链分解...")
        analysis_steps = ["查询订单信息", "查询物流信息", "检查库存状态"]
        print(f"分析步骤: {analysis_steps}")
        
        # 2. 系统数据查询
        print("\n2. 系统数据查询...")
        if user_profile and 'order_id' in user_profile:
            system_data = self.order_system.get_order_summary(user_profile['order_id'])
        else:
            system_data = "无系统数据"
        print(f"系统数据: {system_data}")
        
        # 3. RAG检索
        print("\n3. RAG检索...")
        retrieved_docs = self.retriever.search(user_query)
        print(f"检索到 {len(retrieved_docs)} 个相关文档")
        
        for i, doc_result in enumerate(retrieved_docs[:3]):
            doc = doc_result['document']
            print(f"  文档{i+1}: {doc.title} (相关度: {doc_result['score']:.3f})")
        
        # 4. 响应生成
        print("\n4. 响应生成...")
        response = self.llm.predict_with_memory(
            context="模拟上下文",
            query=user_query,
            user_profile=user_profile,
            system_data=system_data
        )
        
        # 5. 记忆更新
        print("\n5. 记忆更新...")
        memory_summary = self.llm.get_memory_summary()
        print(f"记忆状态: {memory_summary}")
        
        return {
            "user_query": user_query,
            "user_profile": user_profile,
            "analysis_steps": analysis_steps,
            "system_data": system_data,
            "retrieved_docs": [doc['document'].to_dict() for doc in retrieved_docs],
            "response": response,
            "memory_summary": memory_summary
        }
    
    def demo_scenario(self):
        """演示案例场景"""
        print("=" * 60)
        print("电商客服RAG系统模拟演示")
        print("=" * 60)
        print("\n案例场景：用户咨询\"我同时买的衣服和鞋子为什么只收到鞋子？\"")
        print("\n技术特性：")
        print("1. Prefix-tuning控制用户画像注入")
        print("2. 多模态RAG技术（文本+图像检索）")
        print("3. 动态记忆网络")
        print("4. 个性化适配层（正式/友好/技术等风格）")
        print("\n" + "=" * 60)
        
        # 演示不同用户风格的回复
        user_styles = [
            ("user123", "friendly", "VIP客户"),
            ("user456", "formal", "新客户"),
            ("user789", "technical", "技术客户"),
            ("user101", "casual", "普通客户")
        ]
        
        for user_id, style, user_type in user_styles:
            print(f"\n--- {user_type} ({style}风格) ---")
            result = self.process_query(
                "我同时买的衣服和鞋子为什么只收到鞋子？", 
                user_id
            )
            
            print(f"\n回复: {result['response']}")
            print(f"记忆状态: {result['memory_summary']}")
        
        print("\n" + "=" * 60)
        print("模拟演示完成！")
        print("\n关于商品图片：")
        print("您可以在 dataset/images/ 目录下放置商品图片，支持以下格式：")
        print("- 时尚连衣裙图片: clothes001.jpg")
        print("- 运动鞋图片: shoes001.jpg")
        print("- 其他商品图片: product_xxx.jpg")
        print("\n图片路径示例：")
        print("dataset/images/clothes001.jpg")
        print("dataset/images/shoes001.jpg")
        
        print("\n技术实现说明：")
        print("1. Prefix-tuning: 在EnhancedLLMPredictor中实现，通过PrefixTuningWrapper注入用户画像")
        print("2. 多模态RAG: 在MultimodalRetriever中实现，支持文本和图像检索")
        print("3. 动态记忆: 在DynamicMemory中实现，使用GRU更新记忆状态")
        print("4. 个性化适配: 在StyleTransfer中实现，支持多种回复风格")


def main():
    """主函数"""
    try:
        # 初始化演示系统
        demo = EcommerceRAGDemo()
        
        # 运行演示
        demo.demo_scenario()
        
    except Exception as e:
        print(f"演示运行出错: {e}")


if __name__ == "__main__":
    main() 