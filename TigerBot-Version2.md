我们满怀诚意地发布[TigerBot V2](https://github.com/TigerResearch/TigerBot)，本文介绍此次发布的具体内容和训练过程中的一些科学和工程的探索结果，分享给一直支持我们的大模型开发者们。

### TigerBot V2发布包括
#### 1.  tigerbot-7b-base-v2 （基座模型）
在1.5TB多语言数据上充分训练，千卡耗时一个月，投入算力成本约300万，在OpenAI采用的公开NLP 7项任务评测中，超过同等LLaMA、Bloom等主流开源模型达15%-30%。我们相信base-v2是业内同等大小模型里能力最强的base model之一，适合各领域开发者以此为基础继续预训练或者监督微调。

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/b50e9649-d2f2-4059-9acd-3f6828a9efda)                                
<p align="center" width="100%">
图1: tigerbot-7b-base-v2在public NLP 7 tasks evaluation performance
</p>

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/2342e5c0-23be-4c69-ab6b-fcb404cb4bb2)
<p align="center" width="100%">
图2: tigerbot-7b-base-v2预训练数据分布
</p>

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/272645e8-ff0d-4a19-a9c7-591421acc184)
<p align="center" width="100%">
图3: tigerbot-7b-base-v2预训练loss收敛曲线
</p>

#### 2. tigerbot-7b-sft-v2 （chat模型）
使用tigerbot-7b-base-v2 经过有监督微调的chat model，在2000万（20G） 高质量清洗和配比的微调指令数据集上充分训练，在9项公开语料next-token prediction accuracy测评上优于 tigerbot-7b-sft-v1版本9.3%，loss drop by 35%。我们相信tigerbot-7b-sft-v2是业内同等大小模型里能力最强的chat model之一，适合各领域应用开发者以此为基础开发问答、摘要、生成等任务的应用。
![image](https://github.com/TigerResearch/TigerBot/assets/12438610/324a5d82-b1bd-4004-8232-1eb27e5e8436)
<p align="center" width="100%">
图4: tigerbot-7b-sft-v2在public NLP 9 tasks evaluation performance
</p>

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/891cfcce-7a26-4b4d-a5d1-12f17d448668)
<p align="center" width="100%">
图5：tigerbot-7b-sft-v2训练数据分布
</p>

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/2e47a273-27b6-4171-92e9-d889c5f16b9a)
<p align="center" width="100%">
图6: tigerbot-7b-sft-v2训练loss收敛曲线
</p>

tigerbot-7b-sft-v2的chat样例如下所示：
![image](https://github.com/TigerResearch/TigerBot/assets/12438610/d2528cd0-d273-473f-9d1e-89138171e1d9)

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/585adacb-2b0a-4cfb-b2fb-3a01f7631fc7)

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/1f2e0222-ed35-4c25-a147-939828348294)
<p align="center" width="100%">
图7: TigerBot chat展示
</p>

#### 3. 产品升级
在产品方面，TigerBot开启搜索模式和流式生成，我们结合互联网搜索和工具（如天气，股价，计算器等），打开了LLM+Search的应用场景，适合有实时信息查询需求的应用。同时开放的chat-api也支持搜索和流式模式的开关，如下图所示。
![image](https://github.com/TigerResearch/TigerBot/assets/12438610/8ad716ea-2427-4796-a6a2-c7cd97b8335b)
<p align="center" width="100%">
图8: TigerBot搜索模式页面示例
</p>

#### TigerBot-API升级
[TigerBot-API](https://tigerbot.com/api-reference/chat)全面升级，我们开放出LLM应用开发常用的工具，通过简单的API调用即可快速实现相关应用。API包括LLM下的chat, plugin, finetune, Text下的embedding, summarization, pdf2text, Visio下的text2image。API使用示例如下展示：
![image](https://github.com/TigerResearch/TigerBot/assets/12438610/f52d1f87-94e6-4a89-a17c-4245fda72415)

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/7c8b9c92-29f1-4dc4-9ea0-d8bcc1149ed9)

![image](https://github.com/TigerResearch/TigerBot/assets/12438610/8d2bdc85-8837-4088-8b36-745d0bbb8684)
<p align="center" width="100%">
图9: API示例展示
</p>

### TigerBot V2训练中的科学与工程探索
#### 1. data quality or data volume ?
数据的质量比数据的数量更重要，尤其是中文网络数据，tigerbot模型是在v1基础上继续预训练，我们实验发现，模型本身有很强的学习和记忆能力，少到数十条低质量的数据就会让模型学到，导致不理想的回答风格。这里的低质量数据包括：网络口语词，社区论坛等的jargon, 敏感和有害的内容（harmness），广告类，格式不好的内容。我们通过规则和模型过滤掉～10%的低质量数据。其中敏感、涉黄、不符合主流价值观的内容，我们用三个SOTA内容审核模型ensemble来过滤。

我们采用以下步骤和算法清洗数据，以在O(n^2)的复杂度下获得高质量数据：

（1）先用规则去掉杂乱数据，例如instruction全是标点符号或者数字的，

（2）然后使用exact string match去重，

（3）再用sequence simhash + longest common substring去重，

（4）去重后利用SOTA审核模型去掉谩骂色情涉政的数据。

#### 2. more epoch or more data ?
在高质量数据的基础上，模型的学习能力使得1-2epoch就能概率上学到数据中的知识和指令，所以我们把有限的算力让模型去学习更多更丰富的知识和任务类型。我们大部分实验中，模型的training loss在一个epoch后就收敛到最终的水平，eval loss会在2-3个epoch后增长即overfitting。这个观察也在bloom最初的预训练中得到印证，bigscience团队也是预训练了一个epoch后拿到模型。

#### 3. eval loss or more data ?
在public NLP data上的自动评测是快速实验的基础，但自动评测多数是contextual QA task，即有上下文的情况下，评测模型的总结抽取等能力，和最终用户体感是有差异的。所以我们首先在7项（预训练）和9项（监督微调）的public NLP benchmark上自动评测，以保证模型的综合能力（知识深度），然后从自动评测最高的三个模型中选择看过最多训练数据的模型（知识广度）。

#### 4. important hyperparameters
我们大量实验发现重要的训练参数包括：learning rate (LR), (global) batch size, adam regularizers (alpha, beta)。最优的参数没有理论结果，也是数据和基座模型的函数。我们先用较小的training/eval dataset上（e.g., 1% random sample），快速geometric search找到超参的范围；然后在全集training/eval dataset上geometric search到最佳超参。百亿量级的模型的监督微调在综合任务数据集上的best-practice global batch是512-2048，LR是1e-5 - 2e-5，warmup fixed LR；而千亿参数模型训练在2epoch之后会有loss explosion现象，所以我们配合adam regularizer (beta2=0.95), 和warmup cosine LR schedule。

#### 5. self-evoluation
我们在预训练数据中混合入10%的监督微调数据（a random sample of sft data），用非监督的格式。背后的直觉是预训练让模型专注基础知识p(t_n | t_n-1…)，监督学习让模型专注指令完成p(response | instruction)。在sft的训练过程中，大部分的gradient会指向完成指令的方向，因为数据中的基础知识已经在预训练中学习过。这就是我们让模型自我进化的思想（self-evoluation），这和人类循序渐进的学习知识一个原理；比如，NLP的学生总是先学好各种概率分布，然后再学习在各种任务数据中的应用，打好基础，事半功倍。

#### 6. generation configs
在测评和上线模型的过程中，我们发现是否使用解码cache (config.json, generation_config.json in model checkpoint folder) 对生成结果的一致性和性能有影响（输入输出token数分别为1024和100的情况下，使用cache的模型qps值约是不使用的7.7倍）。我们的模型基于decoder架构，可以缓存生成过程中每个attention计算使用的key/value投影结果，只增量计算每个新token与历史token的attention，从而将生成每个token时的softmax计算复杂度由O(n*n)降低为O(n*1)。但是否使用cache，会导致是否有额外的mask value参与softmax计算，因此在不同的硬件环境和不同计算精度下，cache可能会导致生成结果的微小差异。我们在自动评测中确定use_cache=true or false，测评结果一致，因此chat web和api都设置为use_cache=true，以保证响应最快的用户体验。
![image](https://github.com/TigerResearch/TigerBot/assets/12438610/f73aef33-578e-4739-ace8-955cbeeccb09)
<p align="center" width="100%">
图10: use_cache vs. response time
</p>


                                                  