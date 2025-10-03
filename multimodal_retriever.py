import torch
import torch.nn as nn
from modelscope import AutoTokenizer, AutoModel, CLIPProcessor, CLIPModel
from PIL import Image
import os
import json
from typing import List, Dict, Tuple, Optional
import numpy as np
from langchain.schema import Document
from langchain.schema.embeddings import Embeddings
from langchain.vectorstores import FAISS
import jieba
from rank_bm25 import BM25Okapi


class MultimodalEmbedding(Embeddings):
    """多模态嵌入模型，支持文本和图像"""
    
    def __init__(self, text_model_name="BAAI/bge-large-zh", 
                 image_model_name="openai-mirror/clip-vit-base-patch32",
                 device="cuda"):
        super().__init__()
        self.device = device
        
        # 设置ModelScope缓存目录
        os.environ['MODELSCOPE_CACHE'] = os.getcwd()
        
        # 文本嵌入模型
        self.text_model = AutoModel.from_pretrained(
            text_model_name, 
            trust_remote_code=True,
            cache_dir=None
        ).half().to(device)
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            text_model_name, 
            trust_remote_code=True,
            cache_dir=None
        )
        
        # 图像嵌入模型 - 使用transformers内置的CLIP，兼容torch 2.0+
        self.image_model = CLIPModel.from_pretrained(
            image_model_name, 
            torch_dtype=torch.float16,
            cache_dir=None
        ).to(device)
        self.image_processor = CLIPProcessor.from_pretrained(
            image_model_name,
            cache_dir=None
        )
        
        # 默认查询指令
        self.DEFAULT_QUERY_BGE_INSTRUCTION_ZH = "为这个句子生成表示以用于检索相关文章："
        
        print("成功加载多模态嵌入模型")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """为FAISS兼容性提供的文档嵌入方法"""
        return self.embed_text(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """为FAISS兼容性提供的查询嵌入方法"""
        embeddings = self.embed_text([text])
        return embeddings[0] if embeddings else []
    
    def embed_text(self, texts: List[str]) -> List[List[float]]:
        """文本嵌入"""
        if isinstance(texts, str):
            texts = [texts]
        
        texts = [t.replace("\n", " ") for t in texts]
        sentence_embeddings = []
        
        for text in texts:
            encoded_input = self.text_tokenizer([self.DEFAULT_QUERY_BGE_INSTRUCTION_ZH + text], 
                                               padding=True, truncation=True, 
                                               return_tensors='pt').to(self.device)
            
            with torch.no_grad():
                model_output = self.text_model(**encoded_input)
                batch_embeddings = model_output[0][:, 0]
                batch_embeddings = torch.nn.functional.normalize(batch_embeddings, p=2, dim=1)
                sentence_embeddings.append(batch_embeddings[0].tolist())
        
        return sentence_embeddings
    
    def embed_image(self, image_paths: List[str]) -> List[List[float]]:
        """图像嵌入"""
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        
        image_embeddings = []
        
        for image_path in image_paths:
            if not os.path.exists(image_path):
                print(f"警告：图像文件不存在 {image_path}")
                continue
                
            try:
                image = Image.open(image_path).convert('RGB')
                inputs = self.image_processor(images=image, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    # 使用transformers内置的CLIP模型，兼容torch 2.0+
                    image_features = self.image_model.get_image_features(**inputs)
                    image_features = torch.nn.functional.normalize(image_features, p=2, dim=1)
                    image_embeddings.append(image_features[0].cpu().numpy().tolist())
                    
            except Exception as e:
                print(f"处理图像时出错 {image_path}: {e}")
                continue
        
        return image_embeddings


class ProductDocument:
    """商品文档类，包含文本描述和图像"""
    
    def __init__(self, product_id: str, title: str, description: str, 
                 image_path: Optional[str] = None, category: str = "", 
                 price: float = 0.0, attributes: Dict = None):
        self.product_id = product_id
        self.title = title
        self.description = description
        self.image_path = image_path
        self.category = category
        self.price = price
        self.attributes = attributes or {}
        
        # 构建完整文本描述
        self.full_text = self._build_full_text()
    
    def _build_full_text(self) -> str:
        """构建完整的文本描述"""
        text_parts = [self.title, self.description, self.category]
        
        if self.attributes:
            for key, value in self.attributes.items():
                text_parts.append(f"{key}: {value}")
        
        return " ".join(text_parts)
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            "product_id": self.product_id,
            "title": self.title,
            "description": self.description,
            "image_path": self.image_path,
            "category": self.category,
            "price": self.price,
            "attributes": self.attributes,
            "full_text": self.full_text
        }


class MultimodalRetriever:
    """多模态检索器"""
    
    def __init__(self, embedding_model: MultimodalEmbedding, device="cuda"):
        self.embedding_model = embedding_model
        self.device = device
        self.documents = []
        self.text_documents = []
        self.image_documents = []
        
        # 文本检索组件
        self.bm25 = None
        self.text_vectorstore = None
        
        # 图像检索组件
        self.image_embeddings = []
        self.image_paths = []
        
    def add_documents(self, documents: List[ProductDocument]):
        """添加文档到检索器"""
        self.documents.extend(documents)
        
        # 分离文本和图像文档
        for doc in documents:
            self.text_documents.append(doc.full_text)
            
            if doc.image_path and os.path.exists(doc.image_path):
                self.image_documents.append(doc)
                self.image_paths.append(doc.image_path)
        
        # 初始化文本检索
        if self.text_documents:
            # BM25
            tokenized_documents = [jieba.lcut(doc) for doc in self.text_documents]
            self.bm25 = BM25Okapi(tokenized_documents)
            
            # 向量检索 - 直接使用嵌入模型
            langchain_docs = [Document(page_content=t) for t in self.text_documents]
            self.text_vectorstore = FAISS.from_documents(langchain_docs, self.embedding_model)
        
        # 初始化图像检索
        if self.image_paths:
            self.image_embeddings = self.embedding_model.embed_image(self.image_paths)
    
    def text_retrieval(self, query: str, k: int = 5, method: str = "hybrid") -> List[Dict]:
        """文本检索"""
        results = []
        
        if method == "bm25" or method == "hybrid":
            # BM25检索
            query_tokens = jieba.lcut(query)
            bm25_scores = self.bm25.get_scores(query_tokens)
            bm25_indices = np.argsort(bm25_scores)[::-1][:k]
            
            for idx in bm25_indices:
                results.append({
                    "document": self.documents[idx],
                    "score": bm25_scores[idx],
                    "method": "bm25"
                })
        
        if method == "vector" or method == "hybrid":
            # 向量检索
            query_embedding = self.embedding_model.embed_text(query)
            vector_docs = self.text_vectorstore.similarity_search_with_score(query, k=k)
            
            for doc, score in vector_docs:
                # 找到对应的文档索引
                for i, text_doc in enumerate(self.text_documents):
                    if text_doc == doc.page_content:
                        results.append({
                            "document": self.documents[i],
                            "score": score,
                            "method": "vector"
                        })
                        break
        
        # 去重并排序
        unique_results = []
        seen_ids = set()
        for result in results:
            doc_id = result["document"].product_id
            if doc_id not in seen_ids:
                unique_results.append(result)
                seen_ids.add(doc_id)
        
        # 按分数排序
        unique_results.sort(key=lambda x: x["score"], reverse=True)
        return unique_results[:k]
    
    def image_retrieval(self, query: str, k: int = 5) -> List[Dict]:
        """图像检索"""
        if not self.image_embeddings:
            return []
        
        # 将查询转换为文本嵌入
        query_embedding = self.embedding_model.embed_text(query)
        query_vector = torch.tensor(query_embedding[0], dtype=torch.float32).to(self.device)
        
        # 计算相似度
        similarities = []
        for i, img_embedding in enumerate(self.image_embeddings):
            img_vector = torch.tensor(img_embedding, dtype=torch.float32).to(self.device)
            similarity = torch.cosine_similarity(query_vector.unsqueeze(0), 
                                               img_vector.unsqueeze(0)).item()
            similarities.append((i, similarity))
        
        # 排序并返回结果
        similarities.sort(key=lambda x: x[1], reverse=True)
        results = []
        
        for idx, score in similarities[:k]:
            results.append({
                "document": self.image_documents[idx],
                "score": score,
                "method": "image"
            })
        
        return results
    
    def hybrid_retrieval(self, query: str, k: int = 5) -> List[Dict]:
        """混合检索"""
        # 文本检索
        text_results = self.text_retrieval(query, k=k, method="hybrid")
        
        # 图像检索
        image_results = self.image_retrieval(query, k=k)
        
        # 合并结果
        all_results = text_results + image_results
        
        # 去重并排序
        unique_results = []
        seen_ids = set()
        for result in all_results:
            doc_id = result["document"].product_id
            if doc_id not in seen_ids:
                unique_results.append(result)
                seen_ids.add(doc_id)
        
        # 按分数排序
        unique_results.sort(key=lambda x: x["score"], reverse=True)
        return unique_results[:k]
    
    def search(self, query: str, k: int = 5, method: str = "hybrid") -> List[Dict]:
        """统一检索接口"""
        if method == "text":
            return self.text_retrieval(query, k)
        elif method == "image":
            return self.image_retrieval(query, k)
        else:
            return self.hybrid_retrieval(query, k)


class OrderSystemSimulator:
    """订单系统模拟器，用于模拟API调用"""
    
    def __init__(self):
        # 模拟订单数据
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
        
        # 模拟物流数据
        self.logistics = {
            "SF1234567890": {
                "tracking_number": "SF1234567890",
                "status": "运输中",
                "current_location": "上海分拣中心",
                "estimated_delivery": "2024-05-22"
            }
        }
        
        # 模拟库存数据
        self.inventory = {
            "clothes001": {"stock": 0, "status": "缺货"},
            "shoes001": {"stock": 50, "status": "充足"}
        }
    
    def query_order_status(self, order_id: str) -> Dict:
        """查询订单状态"""
        return self.orders.get(order_id, {"error": "订单不存在"})
    
    def query_logistics(self, tracking_number: str) -> Dict:
        """查询物流信息"""
        return self.logistics.get(tracking_number, {"error": "物流信息不存在"})
    
    def check_inventory(self, product_id: str) -> Dict:
        """检查库存状态"""
        return self.inventory.get(product_id, {"error": "商品不存在"})
    
    def get_order_summary(self, order_id: str) -> str:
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