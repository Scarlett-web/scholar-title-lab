# 文献与方法选择

**CiteSeer 数据清洗。** Wang、Zhang、Li 等从约 193 万条 CiteSeer 记录抽取 1,000 条，人工发现 439 个错误标题。论文结合本地 DBLP 和在线学术数据库进行记录链接，从外部参照修复元数据。作者报告两阶段合计纠正 211/439 条。论文的 corrected coverage、匹配的 F1 和本实验的错误检测 F1 分母不同；课程工作簿也应单独清点。本文只给模型看抽取文本。一个语法完整的标题若来自另一篇论文，仅靠文本无法确认归属。教师提供的原文见 Wang 等，WISE 2016（教师提供的本地材料）。

**词项统计与线性决策。** 多项式 NB 估计两个类别中词项的平滑条件概率，预测时对非零特征累加对数证据。字符 n-gram 能编码词尾、标点、部分拼写和空白；词 n-gram 保留短语。保持相同的词 TF-IDF 输入比较 M2 与 M5，可以判断更换判别器带来的变化。LinearSVC 直接学习到有符号间隔，适合高维稀疏输入。工具文档见 [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html)。

**静态词向量。** Rong 的教程从 CBOW 和 Skip-gram 的条件预测推导梯度。前者用上下文预测中心词，后者用中心词预测邻近词。负采样让观察到的词对与少量噪声词对竞争，避免每次更新整个输出词表。M6–M8 用训练标题学习 Skip-gram，并把可变长度词序列池化为固定向量。训练不含分类标签，验证集词和测试集词均不更新向量。只有加入单独格式特征后，模型才显式保留大小写及文本形态。教师原文及实现说明见 [Rong，arXiv](https://arxiv.org/abs/1411.2738) · [Gensim Word2Vec](https://radimrehurek.com/gensim/models/word2vec.html)。

**通用与领域预训练。** Devlin 等的 BERT 用双向 Transformer 学习上下文表示，通过掩码语言建模和下一句预测预训练。BERT Base 有 12 个编码块，每层 768 维。冻结后 CLS 和非特殊 token 均值提供两个无需更新编码器的读出方式；微调时监督梯度经过各编码块。Beltagy 等的 SciBERT 使用来自 Semantic Scholar 的 114 万篇全文，约 82% 生物医学、18% 计算机科学，约 31.7 亿 token。论文报告科学与通用 WordPiece 词表仅约 42% 重合。因此 BERT/SciBERT 差异可能涉及语料、词表及预训练过程。预训练工作报告的其他任务收益不直接预测课程测试的结果。[Devlin 等，NAACL 2019](https://aclanthology.org/N19-1423/) · [Beltagy 等，EMNLP 2019](https://aclanthology.org/D19-1371/)。

**官方发布物。** 两个下载源、提交号、文件 SHA-256 或 Git blob 摘要见 configs/*-revision.json。BERT 使用 safetensors。SciBERT 的指定发布版本提供 PyTorch .bin，通过官方 LFS SHA-256 核对，Transformers 在本地以 weights-only 模式载入。hidden_states 第 0 项是嵌入输出，第 1 至 12 项分别对应编码块。分词、训练和预测均能在本地完成。[BERT 模型卡](https://huggingface.co/google-bert/bert-base-uncased) · [SciBERT 模型卡](https://huggingface.co/allenai/scibert_scivocab_uncased) · [Transformers BERT 文档](https://huggingface.co/docs/transformers/model_doc/bert)。

**可视化。** van der Maaten 与 Hinton 将高维局部相似度转换为概率，用低维 Student-t 核产生的分布近似这些关系，并最小化 KL 散度。重尾核缓解低维空间的拥挤问题。Perplexity 调节有效邻域规模。为避免采样混淆，比较模型时固定标题 ID；为控制内存和计算成本，在真正分类输入上先做 SVD 或 PCA。图上的颜色用于读图，坐标拟合不使用标签。独立投影间的簇距离与面积无法量化分类改进。[t-SNE 论文，JMLR](https://www.jmlr.org/papers/v9/vandermaaten08a.html)。
