# 电商客服RAG系统

基于Qwen模型的智能电商客服系统，集成多模态RAG、动态记忆网络、个性化适配等先进技术。

**注意**: 首次运行会自动下载模型到`models`目录，请确保网络环境！！

## 核心技术点

- **Prefix-tuning**: 用户画像注入控制
- **多模态RAG**: 文本+商品图片识别检索
- **动态记忆网络**: GRU更新机制
- **个性化适配层**: 多种客服语气风格（正式/友好/技术/随意）
- **系统集成**: 订单系统模拟

## 安装运行

### 环境准备
```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows
.\venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 安装依赖
pip install -r requirement.txt
```

### 模型下载
系统使用ModelScope从阿里云下载模型到`models/`目录：

```bash
# 首次运行会自动下载模型到models目录
# 或手动运行模型下载脚本
python download_models.py
```

**ModelScope配置说明**：
- 系统已配置使用ModelScope的`AutoModel`、`AutoConfig`等类
- 设置`MODELSCOPE_CACHE`环境变量为项目根目录，模型直接下载到根目录
- 支持离线缓存，首次下载后后续使用本地模型

### 运行演示
```bash
# 基础RAG演示（使用原始数据集），包括了retrieval和rerank等核心模块
python run.py

# 电商客服RAG系统演示
python ecommerce_rag_demo.py

# 模拟演示（展示所有功能）
python demo_simulation.py

# Web界面演示（推荐）
python start_web.py
```

## 项目结构

```
rag/
├── 核心代码
│   ├── run.py                    # 基础RAG主入口
│   ├── ecommerce_rag_demo.py     # 电商客服RAG系统
│   ├── demo_simulation.py        # 模拟演示脚本
│   ├── app.py                    # Web界面后端API
│   ├── start_web.py              # Web界面启动脚本
│   ├── llm_infer.py              # 增强LLM推理器
│   ├── multimodal_retriever.py   # 多模态检索器
│   ├── retriever.py              # 原始检索器
│   ├── reranker.py               # 重排器
│   └── read_corpus.py            # 语料库读取
├── 数据集
│   ├── 电商.txt                  # 原始电商知识库
│   ├── 测试问题.json             # 测试问题集
│   ├── ecommerce_knowledge.json  # 电商知识库（结构化）
│   ├── user_profiles.json        # 用户画像数据
│   └── images/                   # 商品图片目录
│       ├── clothes001.jpg        # 时尚连衣裙图片
│       └── shoes001.jpg          # 运动鞋图片
├── 模型缓存
│   └── 根目录/                   # 模型缓存目录（直接下载到项目根目录）
├── 配置文件
│   ├── requirement.txt           # 依赖包列表
│   └── download_models.py        # 模型下载脚本
├── Web界面
│   └── templates/
│       └── index.html            # 前端界面
└── 文档
    ├── README.md                 # 项目说明
    └── CHANGELOG.md              # 更新日志
```

## 核心功能

### 1. 多模态检索
- **文本检索**: BM25 + 向量检索混合
- **图像检索**: CLIP模型商品图片识别
- **混合检索**: 文本+图像联合检索

### 2. 个性化客服
- **VIP客户**: friendly风格，亲切友好
- **新客户**: formal风格，正式礼貌
- **技术客户**: technical风格，专业简洁
- **普通客户**: casual风格，自然随意

### 3. 动态记忆
- **GRU记忆网络**: 会话状态持续更新
- **上下文记忆**: 多轮对话状态保持
- **个性化记忆**: 用户偏好记忆

### 4. 系统集成
- **订单查询**: 实时订单状态查询
- **物流跟踪**: 快递物流信息查询
- **库存检查**: 商品库存状态查询

## 配置说明

### 模型配置
- **LLM模型**: qwen/Qwen2.5-7B-Instruct (ModelScope)
- **文本嵌入**: BAAI/bge-large-zh (ModelScope)
- **图像嵌入**: openai/clip-vit-base-patch32
- **重排模型**: BAAI/bge-reranker-large

### 用户画像配置
```json
{
  "user_profiles": [
    {
      "user_id": "user123",
      "user_type": "VIP客户",
      "preferred_style": "friendly",
      "order_id": "20240520"
    }
  ]
}
```

### 知识库配置
支持结构化JSON格式，包含：
- 政策文档
- FAQ问答
- 商品信息
- 图片路径

## Web界面使用

### 启动Web界面
```bash
python start_web.py
```

启动后，在浏览器中访问 `http://localhost:5000` 即可使用Web界面。

### 功能特性
- **实时聊天界面**: 支持用户输入问题并实时显示回复
- **格式化输出**: 自动格式化AI回复，支持加粗、列表、段落等样式
- **用户类型选择**: 可选择不同用户类型（VIP、新客户、技术客户、普通客户）
- **系统状态监控**: 实时显示系统运行状态、设备信息、用户数量等
- **处理详情展示**: 可查看RAG系统的详细处理过程
- **示例问题**: 提供常见问题示例，点击即可快速提问
- **响应式设计**: 支持桌面和移动设备访问

### 界面说明
1. **左侧边栏**: 用户选择、系统状态、示例问题
2. **主聊天区域**: 用户与AI助手的对话界面
3. **详情面板**: 点击"显示/隐藏详情"可查看处理过程

## 自定义扩展

### 1. 添加新用户画像
在`dataset/user_profiles.json`中添加新的用户配置

### 2. 扩展知识库
在`dataset/ecommerce_knowledge.json`中添加新的知识条目

### 3. 添加商品图片
将图片放入`dataset/images/`目录，并在知识库中指定路径

### 4. 自定义客服风格
在`llm_infer.py`的`StyleTransfer`类中添加新的风格模板

### 5. 自定义Web界面
修改`templates/index.html`文件来自定义前端界面样式和功能

## 故障排除

### 常见问题
1. **模型下载失败**: 检查网络连接，或手动运行`download_models.py`
2. **CUDA内存不足**: 在代码中设置`device="cpu"`
3. **图片加载失败**: 检查图片路径和格式（支持jpg/png）

### 兼容性说明
- **PyTorch**: 支持2.0+版本
- **CUDA**: 支持CUDA 11.8+
- **Python**: 支持3.8+

---

## 技术实现细节

### 1. Prefix-tuning控制用户画像注入
- **实现位置**: `llm_infer.py` 中的 `PrefixTuningWrapper` 类
- **功能**: 通过prefix-tuning技术将用户画像信息注入到模型输入中
- **核心代码**:
```python
class PrefixTuningWrapper(nn.Module):
    def __init__(self, model, prefix_length=10):
        self.prefix_tokens = nn.Parameter(torch.randn(prefix_length, model.config.hidden_size))
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        # 拼接prefix嵌入和原始输入嵌入
        prefix_embeddings = self.prefix_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        combined_embeddings = torch.cat([prefix_embeddings, inputs_embeds], dim=1)
```

### 2. 多模态RAG技术
- **实现位置**: `multimodal_retriever.py`
- **功能**: 支持文本和图像的多模态检索
- **核心组件**:
  - `MultimodalEmbedding`: 文本和图像嵌入模型
  - `ProductDocument`: 商品文档类，包含文本描述和图像路径
  - `MultimodalRetriever`: 混合检索器，支持BM25、向量检索和图像检索
- **兼容性**: 使用transformers内置的CLIP模型，兼容PyTorch 2.0+

#### 商品图片支持
- **图片目录**: `dataset/images/`
- **推荐命名**: `{product_id}.{extension}` (如: `clothes001.jpg`)
- **支持格式**: JPG, PNG, WebP
- **使用示例**:
```python
doc = ProductDocument(
    product_id="clothes001",
    title="时尚连衣裙",
    description="2024春季新款时尚连衣裙",
    image_path="dataset/images/clothes001.jpg"  # 指定图片路径
)
```

### 3. 动态记忆网络
- **实现位置**: `llm_infer.py` 中的 `DynamicMemory` 类
- **功能**: 存储和更新用户交互历史
- **核心公式**: `m_{t+1} = LayerNorm(m_t + γ · GRU(h_t))`
- **核心代码**:
```python
class DynamicMemory(nn.Module):
    def __init__(self, dim=1024, memory_size=100):
        self.memory = nn.Parameter(torch.randn(memory_size, dim) * 0.1)
        self.gru = nn.GRUCell(dim, dim)
        self.gate = nn.Linear(dim * 2, dim)
    
    def forward(self, hidden_state):
        update_gate = torch.sigmoid(self.gate(torch.cat([self.memory.mean(0), hidden_state])))
        new_memory = update_gate * self.gru(hidden_state, self.memory.mean(0))
        return new_memory
```

### 4. 个性化适配层
- **实现位置**: `llm_infer.py` 中的 `StyleTransfer` 类
- **功能**: 根据用户需求调整客服语气
- **支持风格**:
  - `formal`: 正式专业
  - `friendly`: 亲切友好
  - `technical`: 技术详细
  - `casual`: 轻松随意
  - `professional`: 专业商务

#### 风格转换示例
```python
style_transfer = {
    'formal': "尊敬的客户，根据系统显示，",
    'friendly': "亲亲，您咨询的宝贝物流信息显示，",
    'technical': "订单号{}的物流轨迹节点：",
    'casual': "您好，关于您的订单，",
    'professional': "根据我们的系统查询结果，"
}
```

## 🏗️ 系统架构

```
电商客服RAG系统
├── 增强LLM推理器 (EnhancedLLMPredictor)
│   ├── Prefix-tuning包装器
│   ├── 动态记忆网络
│   └── 个性化风格转换器
├── 多模态检索器 (MultimodalRetriever)
│   ├── 文本嵌入模型 (BGE)
│   ├── 图像嵌入模型 (CLIP)
│   └── 混合检索策略
├── 订单系统模拟器 (OrderSystemSimulator)
│   ├── 订单状态查询
│   ├── 物流信息查询
│   └── 库存状态查询
└── 知识库数据
    ├── 政策文档
    ├── FAQ文档
    └── 商品信息
```

## 案例实现流程

### 用户查询: "我同时买的衣服和鞋子为什么只收到鞋子？"

#### 1. 思维链分解
- 分析查询涉及的业务流程
- 确定需要查询的系统和数据
- 生成处理步骤: ["查询订单信息", "查询物流信息", "检查库存状态"]

#### 2. 系统数据查询
- 调用订单状态查询API（衣服订单）
- 调用物流信息验证API
- 检查库存系统状态

#### 3. RAG增强
```python
retrieved_docs = hybrid_retriever.search("分单发货政策")
# 检索到相关文档:
# - 分单发货政策 (相关度: 0.950)
# - 为什么我的订单只收到部分商品？ (相关度: 0.920)
# - 缺货商品处理流程 (相关度: 0.880)
```

#### 4. 响应生成
根据不同用户风格生成个性化回复：

**VIP客户 (friendly风格)**:
> "亲亲，您咨询的宝贝物流信息显示，您的衣服订单（NO.20240520）因尺码缺货暂未发出，预计3天内补发。已为您优先寄出鞋子，请留意物流更新哦～"

**新客户 (formal风格)**:
> "尊敬的客户，根据系统显示，您的衣服订单（NO.20240520）因尺码缺货暂未发出，预计3天内补发。已为您优先寄出鞋子，请留意物流更新。"

**技术客户 (technical风格)**:
> "订单号20240520的物流轨迹节点：衣服商品（clothes001）状态：缺货，预计补发时间：3天内；鞋子商品（shoes001）状态：已发货，物流单号：SF1234567890。"

**普通客户 (casual风格)**:
> "您好，关于您的订单，衣服暂时缺货，3天内会补发，鞋子已经发出去了，请关注物流信息。"

## 扩展功能

### 1. 添加新的回复风格
在 `StyleTransfer` 类中添加新的风格模板：
```python
self.style_templates['new_style'] = "新的风格模板："
```

### 2. 添加新的检索方法
在 `MultimodalRetriever` 类中实现新的检索策略：
```python
def new_retrieval_method(self, query, k=5):
    # 实现新的检索逻辑
    pass
```

### 3. 扩展知识库
在 `dataset/ecommerce_knowledge.json` 中添加新的文档：
```json
{
  "id": "new_policy",
  "title": "新政策标题",
  "content": "政策内容",
  "category": "政策分类",
  "keywords": ["关键词1", "关键词2"]
}
```


