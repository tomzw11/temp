# 1. 前言

此文档描述基于MindSpore AI框架，使用vLLM-MindSpore做推理服务化部署的实践指导。 

# 2. 准备工作

从HuggingFace上下载[模型相关文件](https://huggingface.co/models)。

以qwen2.5-7b-instruct为例，需要下载如下文件：

```text
config.json
generation_config.json
merges.txt
model-00001-of-00004.safetensors
model-00002-of-00004.safetensors
model-00003-of-00004.safetensors
model-00004-of-00004.safetensors
model.safetensors.index.json
tokenizer.json
tokenizer_config.json
vocab.json
```

其中，权重文件(safetensors)和权重映射表(model.safetensors.index.json)也可以使用MindSpore训练后，且经过[权重转换](../convert_weight/README.md)后的的文件。

模型配置文件：predict.yaml，将该文件放到上述文件同一级目录，且该目录只能有一个yaml文件。Qwen2.5不同规格的yaml文件已配置到[cmb/configs](../configs/qwen2_5/)中。

# 3. 启动服务化任务

以qwen7b-2.5-instruct在单机8卡上启动服务化任务为例，使用如下命令启动：

```bash
python run_vllm.py \
--config_dir /path/qwen2_5_7b_instruct/ \
--load_checkpoint /path/hf_weights/ \
--model_parallel_size=4 \
--max_seq_len=32768
```

参数说明：

```text
--config_dir: 第2节中所需文件的目录
--load_checkpoint 权重文件所在路径（可选，如果没有配置，则使用config_dir目录下的权重文件）
--model_parallel_size: 模型并行大小（可选）
--max_seq_len: 模型的最大生成长度，包含prompt长度和generated长度（可选）
--max_num_seqs: 一次推理最多能处理的sequences数量（可选）
--max_num_batched_tokens: 一次推理最多能处理的tokens数量（可选）
```

# 4. 实验

服务启动成功后会有如下日志：

![img.png](../docs/images/vllm_start.png)

启动成功后，可以使用[评测脚本](../eval)执行推理。或使用curl请求执行推理，请求命令如下：

```bash
curl http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" -d '{
"model": "/tmp/configs/",
"prompt": "<|im_start|>user\n请介绍一下招行<|im_end|>\n<|im_start|>assistant\n",
"max_tokens": 100,
"temperature": 1.0,
"top_p": 0.9,
"top_k": 20,
"repetition_penalty":1.05
}'
```
