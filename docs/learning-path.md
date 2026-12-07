# RAG 学习路线

按摄取、检索、融合、重排和评估的顺序，观察每一步的输入与输出，再通过控制变量实验比较模型和策略。

## 1. 摄取与切分

从 [ingestion.py](../src/rag_learning/ingestion.py) 了解解析器如何把不同文件格式统一成文本页，再看 [chunking.py](../src/rag_learning/chunking.py) 如何把段落合并为有重叠的文本块。比较 `CHUNK_SIZE` 与 `CHUNK_OVERLAP` 对来源上下文和索引规模的影响。PDF 保留原始页码；DOCX 不提供可靠页码，来源按文件名定位。

在工作台左侧“切分实验”中，选择段落感知、固定长度或 Markdown 标题策略，调整片段长度与重叠后选择同一份文件比较预览。预览不写入知识库，也不改变上传时的索引切分配置；Markdown 标题策略的重叠只发生在同一节内。

文件列表中的勾选框可以限定下一次提问使用的资料。先只选一份文件，再选多份，观察两路召回和最终引用的变化；“使用全部资料”恢复全库范围。勾选不重建索引，BM25 继续使用全库词频统计，所选范围会记录在回答中。

预览结果显示实际采用的策略、长度和重叠参数。修改参数或开始下一次预览会清除旧结果，避免把旧参数的输出当成新结果；预览失败后需修正文件或服务再重新选择。

## 2. 词法检索：BM25

[retrieval.py](../src/rag_learning/retrieval.py) 的 `BM25Retriever` 为每个文本块分词并建立 BM25 索引。分词使用 jieba；BM25 得分适合查看关键词命中，但不等同于语义相似度。可以用同义改写问题观察词面检索对不同表述的表现。

## 3. 语义检索：向量

[providers.py](../src/rag_learning/providers.py) 的 embedding 适配器把文本转换成向量；[storage.py](../src/rag_learning/storage.py) 把向量交给 Chroma，以 cosine distance 返回候选。SQLite 保存原文和稳定 chunk ID，便于恢复 BM25、显示来源和排查结果。

更改 embedding 模型会改变向量空间。服务通过提供方、地址和模型的配置指纹识别变化，并要求重建索引，避免把新查询向量与旧文档向量混用。模型切换方法见 [模型连接配置](model-configuration.md)。

## 4. 排名融合：RRF

`reciprocal_rank_fusion` 按 BM25 和向量检索的名次融合排名，默认常数为 60。查询设置 `include_debug=true`，检查结果中 BM25 排名、向量排名和 RRF 分数；在评估报告中比较各路候选与融合结果。

## 5. 重排与回答

重排器读取“问题 + 候选文本”并产生可比较分数，将融合后的候选重新排序。支持 CrossEncoder、Cohere API，也可通过 `none` 保留 RRF 排序。排名完成后，系统补充邻接上下文、合并重复引用，再将带文件名与 PDF 页码的证据交给生成模型。来源文本随回答返回，方便人工核对。

比较开启与关闭重排时的候选顺序、引用内容和耗时。模型调用失败或返回无效分数时，接口会返回错误，处理方法见 [故障排查](troubleshooting.md)。

### 连续追问实验

先提问“RAG 的两个阶段是什么？”，再问“展开第二点”。在该轮检索链路中查看“本次检索问题”，比较原问题与模型补全的问题，以及后续候选和引用的变化。切换资料范围或新建对话后，用写明主题的完整问题进行对照。

追问由 [conversation.py](../src/rag_learning/conversation.py) 定义历史预算与改写提示，[service.py](../src/rag_learning/service.py) 串联问题改写、检索与生成。历史用于理解指代，事实依据仍来自本轮检索；参数与操作见[连续问答与会话](conversation.md)。

## 6. 离线评估

运行 `python scripts/evaluate.py --lexical-only --output evaluation-report.json`，无需模型服务即可评估 BM25。默认数据集是 `data/evaluation/v1` 的 6 篇资料与 35 个问题；脚本校验每条证据能否在当前切分结果中定位，并输出数据集版本和内容指纹。去掉 `--lexical-only` 可比较 BM25、向量检索、RRF 和已启用的重排器，需要 embedding 服务，但不需要回答生成服务。未启用的重排在报告中标记为 `skipped`。

Precision@k 看前 k 条中相关片段的占比；Recall@k 看全部标注相关片段被找回的比例；nDCG@k 兼顾多个相关片段及其排序；Hit Rate@k 看是否命中，MRR 看首个正确结果的位置。29 个可回答问题参与汇总，6 个无答案问题单独计数，不参与这些指标均值；这些指标也不衡量回答层面的拒答能力。

使用 `--chunk-size`、`--chunk-overlap`、`--chunk-strategy`、`--candidates`、`--k`、`--rrf-k` 比较实验条件，或用 `--dataset` 指定另一份清单。每次只改一个参数，并保留 `--output` 的 JSON 报告；报告记录逐题排名、汇总指标和复现条件。默认 250/40 段落切分产生 26 块，已保存的[离线基线](evaluation-baseline.json)为 BM25 P@3=0.379、R@3=0.983、nDCG@3=0.984、Hit@3=1.000、MRR=1.000。合成教学集上的结果用于工程回归，不代表通用性能。

查询开启 `include_debug` 后，`timings_ms` 返回 BM25、向量（包含问题 embedding）、RRF、重排、生成及总耗时；执行追问改写时还包含 `query_rewrite`。`candidate_counts` 返回每一步候选数和最终引用数。可用工作台右侧统计面板定位主要耗时环节。离线检索评估使用数据集中的独立问题，不评估连续问答的改写或回答质量。

修改分词、排序或融合代码后，用 `--baseline docs/evaluation-baseline.json` 检查评估结果是否退步。保留 `--output` 当前报告及 `--comparison-output` 差异报告，按 `query_regressions` 中的问题 ID 查看前后排名。仅在数据集与实验条件兼容时比较，具体操作见 [检索评估与回归检查](evaluation-regression.md)。

## 进一步实验

- 改变切分大小，观察命中率与上下文长度。
- 对比 BM25、向量、RRF 和重排的评估结果。
- 加入更困难的问法、近似文档和无答案问题。
- 记录延迟与 token 用量，并比较本地和云端模型的成本。
- 尝试调整 `RETRIEVAL_CANDIDATES` 与 `DEFAULT_TOP_K`，每次只改变一个参数。
