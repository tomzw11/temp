# easy-llm 优化报告

---

## 1. 权重加载合并（推理侧自研补丁）

### 1.1 涉及文件

| 文件 | 作用 |
|---|---|
| `patch/vllm_mindspore.patch` | 全部改动（245 行） |
| vllm-mindspore `@ecf6bcb9` 的 `model_executor/models/mf_models/qwen2_infer_parallelism.py` | 被修改的目标文件 |
| vllm-mindspore 的 `qwen2.py`（`load_weights`）与 `model_parallelism.py`（`get_safetensor_from_file`） | 调用方与底层读取（未改） |

### 1.2 原版加载流程（stock vllm-mindspore）

加载发生在模型初始化 `load_weights()` → `Qwen2InferParallelism.infer_convert_and_parallelism()`：

- 外层 `infer_convert_outer_weight`：`embed_tokens / norm / lm_head` 构造局部 `parameter_dict`，调用 1 次 `ms.load_param_into_net`；
- 对每层 `layer_id`：
  - `infer_process_attention_weight`：q/k/v/o（Qwen2 含 bias）→ 局部 dict → 调用 1 次；
  - `infer_process_dense_ffn_weight`：gate/up/down → 局部 dict → 调用 1 次；
  - `infer_process_norm_weight`：input/post attention layernorm → 局部 dict → 调用 1 次。

即**每个模块各自调用一次**。对 80 层模型是 `1 + 80 × 3 = 241` 次。每次 `load_param_into_net` 都要遍历整个网络参数表（`network.parameters_and_names()` 递归全部 Cell）做名称匹配、shape/dtype 校验与 `set_data`，复杂度是 O(层数 × 全网参数数) 的重复扫描。

### 1.3 补丁改动（`patch/vllm_mindspore.patch`）

- `__init__` 新增 `self.parameter_dict = dict()`（L7–L9）；
- 各函数内局部 `parameter_dict = {}` 全部改为写入 `self.parameter_dict`（L13–L39、L60–L80、L87–L194、L213–L230）；
- 删除各模块内的 `ms.load_param_into_net(self.network, parameter_dict)`（L42、L82、L196、L234）；
- 遍历完所有层后，在 `infer_convert_and_parallelism` 末尾**统一加载一次**并打印未命中参数（L243–L244）：

  ```python
  param_not_load, ckpt_not_load = ms.load_param_into_net(self.network, self.parameter_dict)
  print(f'param_not_load:\n{param_not_load}', flush=True)
  print(f'ckpt_not_load:\n{ckpt_not_load}', flush=True)
  ```

- 同文件顺带完成 Qwen3 兼容（因统一入口必须一次性对齐全部参数名）：
  - `convert_weight_name` 增加 `.self_attn.q_norm. → .attention.q_norm.`、`k_norm` 映射（L51 附近）；
  - `qkv_has_bias=true` 时才读取/注册 q/k/v bias（L99、L118、L137、L177–L184），Qwen3 无 bias 不再报错；`qkv_concat` 分支同样受该开关保护；
  - 加载 `q_norm.weight / k_norm.weight`（L198–L208）。

### 1.4 加载规模与剩余开销

- 以 80 层模型（如 Qwen2.5-72B，或按同体量外推的 Qwen3-72B）计：每层 11 个参数张量（wq、wk、wv、wo、q_norm、k_norm、w1、w2、w3、attention_norm、ffn_norm），加外层 3 个共 **883 个**；`load_param_into_net` 由 **241 次降为 1 次**，参数名匹配累计遍历由 241×883 ≈ 21.3 万次降为 883 次。
- 补丁未解决的剩余开销：`model_parallelism.py` 的 `get_safetensor_from_file` 每取一个张量就 `safe_open` 一次文件（80 层模型约 883 次打开），可改为按分片打开一次。
- 隐患：`self.parameter_dict` 加载后未清空，仍持有全部入参 `Parameter` 引用，可能额外保留一份权重级内存/显存；建议加载后 `self.parameter_dict.clear()`。

---

## 2. Qwen3 架构适配

### 2.1 涉及文件

| 文件 | 改动内容 |
|---|---|
| `patch/mindformers.patch` | 训练与推理前向、配置、权重名映射 |
| `patch/vllm_mindspore.patch` | vLLM 推理加载 |
| `patch/mindrlhf.patch` | GRPO 权重衰减过滤 |
| `convert_weight/convert_hf_to_ms.py`、`convert_ms_to_hf.py` | q/k norm 名称映射与 LoRA 转换 |
| `configs/qwen3/*/{pretrain,finetune,predict}.yaml` | Qwen3 配置模板 |

### 2.2 适配点

1. **`head_dim` 解耦**：`LlamaConfig` 增加 `head_dim=128`、`is_qwen3` 开关，非 Qwen3 时置 `None`（`llama_config.py`）；`LlamaModel`、`LLamaAttention`、实验推理 `ParallelAttention` / `ParallelTransformer` 统一改为 `head_dim = config.head_dim if config.head_dim is not None else hidden_size // n_head`，QKV 投影输出维度改为 `num_heads * head_dim`（`q_dim`）。Qwen3-32B 的 `hidden=5120, heads=64` 但 `head_dim=128`，`q_dim=8192 ≠ 5120`，必须解耦。
2. **per-head `q_norm` / `k_norm`**：在 attention 内对 reshape 到 `(bs, seq, heads, head_dim)` 的 q/k 做 `LlamaRMSNorm(dim=head_dim)`（训练路径）与 `RMSNorm`（实验推理路径）；训练 `LLamaAttention` 支持 `rmsnorm_fused_kernel=True` 走融合 RMSNorm kernel（`llama_transformer.py`）。
3. **无 qkv bias 支持**：`has_bias=qkv_has_bias` 透传；vLLM 加载侧按开关跳过 bias 读取。
4. **权重名称映射**：`LlamaForCausalLM` 增加 `.self_attn.q_norm. → .attention.q_norm.`、`k_norm` 替换（`llama.py`）；转换脚本沿用同一 `name_replace`。
5. **LoRA/PET 名称映射透传**：`LoraModel.obtain_name_map` / `PetModel.obtain_name_map` 委托给底层模型（`mindformers.patch` L354、L367），保证 LoRA checkpoint 在 Qwen3 上可加载。
6. **RLHF weight decay 过滤**：`mindrlhf/utils/configs.py` 的 `decay_filter` 追加 `"q_norm" not in name and "k_norm" not in name`，避免 1D norm 参数被衰减。

---

## 3. 训练开箱配置优化

### 3.1 编译期配置（Cell 复用 + 懒内联 + O1）

| 文件 | 关键内容 |
|---|---|
| `train/run_train.py` | L226–L233 通过 `msrun_cmd` 导出编译环境变量 |
| `rlhf/run_rlhf.py` | L198–L199 同样注入 |
| `configs/qwen2_5/72b/pretrain.yaml` | L204 `jit_level: "O1"`；L198 `max_device_memory: "58GB"`；L202 `memory_optimize_level: "O0"` |

- 启动器固定注入 `ENABLE_CELL_REUSE=1`、`ENABLE_LAZY_INLINE=1`；当梯度累积步数 >1 时再追加 `ENABLE_LAZY_INLINE_NO_PIPELINE=1`（`run_train.py` L226–L232）。
- 配置统一 `jit_config.jit_level: O1`（图编译/执行优化等级）。
- 对多层同构 Transformer：Cell 复用时同类 Cell 只编译一份，图规模不随层数线性膨胀；懒内联进一步压缩图规模。属于开启框架已有能力，非补丁自研。

### 3.2 选择性重计算 + 分 Stage 通信重计算（72B 专属）

**涉及文件**：`configs/qwen2_5/72b/pretrain.yaml`（L100–L113）、`configs/qwen2_5/72b/finetune.yaml`（同套配置）。

```yaml
recompute_config:
  recompute: False                  # 不做整层全重算
  select_recompute:
    'feed_forward\.mul': True
    'feed_forward\.activate\.silu': True
    'feed_forward\.reshape': True
    'feed_forward\.w2\.reshape': True
  select_comm_recompute:
    '.*\.norm':                   [ 6, 2, 1, 0, 0, 0, 0, 0 ]
    '.*\.w_qkv\.reshape':         [ 6, 2, 1, 0, 0, 0, 0, 0 ]
    '.*\.w_gate_hidden\.reshape': [ 6, 2, 1, 0, 0, 0, 0, 0 ]
```

- 只重算 FFN 中 4 个中间结果算子，其余激活保留；
- 通信重算只对 pipeline 前 3 个 stage 设系数 `[6,2,1,…]`——72B `micro_batch_num=32` 时 stage 0 同时挂着最多 32 个在途 micro-batch 的激活与通信缓冲，是显存峰值所在，只削这一段；
- 其他模型（0.5B–32B、Qwen3 全系）均为 `recompute: False` + `select_recompute: False`。

### 3.3 5D 并行配方与流水线配置

**涉及文件**：`configs/qwen2_5/{0_5b,1_5b,3b,7b,14b,32b,72b}/pretrain.yaml`、`configs/qwen3/{0_6b,1_7b,4b,8b,14b,32b}/pretrain.yaml`（代表：`configs/qwen3/32b/pretrain.yaml` L112–L131）。

| 模型 | DP×TP×PP（卡数） | `micro_batch_num` | `gradient_aggregation_group` |
|---|---|---|---|
| Qwen2.5-0.5B / 1.5B | 8×1×1（8） | 1 | 4 |
| Qwen3-0.6B / 1.7B | 8×1×1（8） | 1 | 4 |
| Qwen2.5-3B / Qwen3-4B | 8×1×1（8） | 4 | 4 |
| Qwen2.5-7B | 1×2×4（8） | 64 | 4 |
| Qwen3-8B | 1×2×4（8） | 64 | 4 |
| Qwen2.5-14B / Qwen3-14B | 2×2×4（16） | 64 | 4 |
| Qwen2.5-32B / Qwen3-32B | 2×8×2（32） | 32 | 8 |
| Qwen2.5-72B | 1×8×8（64） | 32 | 4 |

配置要点：

- **PP 气泡与 `micro_batch_num`**：按 `bubble = (p-1)/(m+p-1)` 关系调大 `micro_batch_num`（相对默认 m=p），压低流水线气泡；72B 因显存约束取 m=32。
- **序列并行**：全模型 `use_seq_parallel=True`（norm/dropout/残差等沿序列维切到 TP 组）；72B 额外 `seq_split_num=8`、`seq_length=32768`。
- **`vocab_emb_dp=False`**：词表权重走 TP 切分而非 DP 复制，避免 DP 侧词表副本与梯度 allreduce。
- **ZeRO-1**：`enable_parallel_optimizer=True`（`parallel_optimizer_threshold: 64`），32B/14B 另设 `optimizer_shard=True`，优化器状态按 DP 维切分；dp1 配置（7B、72B）不产生切分。
- **`gradient_aggregation_group=4/8`**：梯度 allreduce 分组合并，减少通信次数与等待。

### 3.4 长序列与算子计算配置

**涉及文件**：`configs/qwen2_5/72b/pretrain.yaml`（L133、L150、L155、L198、L206）、`configs/qwen2_5/32b/{pretrain,finetune}.yaml`、`configs/qwen3/32b/{pretrain,finetune}.yaml`。

- **FlashAttention**（全模型 `use_flash_attention=True`）：attention 显存从 O(S²) 降到 O(S) 并融合算子；32K 序列下不物化 S×S 分数矩阵，是长序列可训的前提。
- **bf16 LayerNorm**（仅 72B pretrain `layernorm_compute_type: "bfloat16"`）：去掉 fp32 cast、norm 带宽减半；其他模型与微调保持 `float32`（两阶段精度口径不同）。
- **`compute_in_2d=True`**（32B 训练/微调）：线性层 2D 计算减少 reshape/布局转换。
- **精度与显存约束**：`precision_mode=must_keep_origin_dtype`、`param_init_type=float32`、`softmax_compute_type=float32`、`rotary_dtype=float32`；`max_device_memory=58GB`（64GB HBM 留 6GB 给通信/KV 缓冲）、`memory_optimize_level=O0`。

---

## 4. vLLM 推理部署优化

### 4.1 涉及文件

| 文件 | 关键内容 |
|---|---|
| `predict/run_vllm.py` | 部署编排脚本 |
| `patch/vllm_mindspore.patch` | 权重加载合并 + Qwen3 兼容（见第 1 节） |
| `configs/*/predict.yaml`（代表：`configs/qwen2_5/72b/predict.yaml`） | 推理配置 |

### 4.2 优化点

1. **推理配置自动生成**（`run_vllm.py` L66–L113）：保留 `output_dir/model/processor`，强制 `use_past=True`、`qkv_concat=False`（默认）、`parallel_config` 只保留 TP（`pipeline_stage=1`）；从 HF `generation_config.json` 回填 `do_sample/eos/bos/pad/repetition_penalty/temperature/top_k/top_p`；改写 `config.json` 的 `architectures/model_type` 以走 Qwen2 推理入口。
2. **动态 shape**：`predict.yaml` 中 `is_dynamic: True`、`use_past: True`（72B predict L30、L43），一套编译图服务所有 (batch, seq) 组合，避免按 shape 反复重编译。
3. **PagedAttention 配置**：`block_size: 32`、`num_blocks: 1024`（L32–L33），KV 容量 = 32×1024 = **32,768 tokens**（等价 1 路 32K 或 32 路 1K；高并发需调大 `num_blocks`）。
4. **权重零拷贝**：默认 `soft_link_safetensors`（L219–L230，基于 `mindformers.tools.ckpt_transform.utils.make_soft_link`）软链权重，避免复制；`--trans_ms_to_hf` 时才用 `unified_safetensors` 合并分布式权重并补 `manifests`（L191–L217）。
5. **自动索引**：缺失 `model.safetensors.index.json` 时自动扫描生成（L232–L263），解决 HF 分片权重缺索引无法加载的问题。
6. **服务启动**（L311–L318）：`python3 -m vllm_mindspore.entrypoints vllm.entrypoints.openai.api_server`，透传 `--tensor_parallel_size / --block_size / --max_model_len / --max_num_seqs`。

---

## 5. 数据预处理流水线

### 5.1 涉及文件

| 文件 | 作用 |
|---|---|
| `dataset_process/wiki_jsonl_to_mindrecord.py` | 预训练数据 → MindRecord |
| `dataset_process/sharegpt_jsonl_to_mindrecord.py` | SFT 数据 → MindRecord（ChatML、loss mask） |
| `dataset_process/alpaca_to_sharegpt_jsonl.py` | Alpaca → ShareGPT 格式转换 |
| `dataset_process/rlhf_data.py` | GRPO prompt/response 数据构造 |

### 5.2 优化点

1. **预训练连续 token packing**（`wiki_jsonl_to_mindrecord.py`）：
   - `load_dataset("json")` 读 jsonl；`datasets.map(..., batched=True, num_proc=64)` 多进程分词（L70–L73）；
   - `process_func_tokenized` 把整批文本 token 流拼接后按 `chunks(content, seq_length)` 切块，**只保留长度等于 `seq_length` 的块，尾块丢弃**（L33–L55）→ 零 padding；
   - 转 pandas 后每 10000 条一批 `write_raw_data`（L92），包装函数默认 `num_proc=100`（L57–L58）。
2. **SFT 处理**（`sharegpt_jsonl_to_mindrecord.py`）：
   - `add_single_message` 按 Qwen ChatML `<|im_start|>role\ncontent<|im_end|>\n` 拼接，仅 assistant 段 `loss_mask=1`（L132–L140）；
   - `targets = loss_mask * text + (1 - loss_mask) * (-100)`（L48–L50）；
   - 超长截断 `seq_length`，整条被掩掉则丢弃（too_long）（L51–L58）；
   - `pad_batch` **左 pad** 到 `seq_length + 1`（`tokens` 用 pad_id，`targets` 用 -100，`loss_masks` 用 0）（L40–L46）；
   - 多进程 `num_proc=64`（L193）；
   - 注：`_pack_samples` 写了拼接逻辑，但主流程逐条组 `items=[item]` 写入，实际是**逐样本 padding**，不是跨样本 packing（短样本存在填充浪费，是后续可优化点）。
3. **RLHF 数据**（`rlhf_data.py`）：
   - 按数据集类型拆分 prompt/response（gsm8k 取 `#### ` 后答案、openR1math 取 `answer`、其他通用模板）（L35–L53）；
   - prompt 截断/pad 到 `max_prompt_length`，response 截断/pad 到 `seq_length`；
   - `loss_mask[:prompt_len] = 0`（L92），输出 `prompt_ids / pretrain_ids / loss_mask`（L120–L122）供 GRPO rollout（定长 pad 便于批处理，同样有填充开销）。

---

## 6. 训练运维与离线工具链

### 6.1 涉及文件总览

| 文件 | 关键内容 |
|---|---|
| `patch/mindformers.patch` → `run_mindformer.py` | 自动续训/清理/参数启停 |
| `patch/mindformers.patch` → `callback.py`、`tools/utils.py`、`build_context.py` | ckpt 保存去重、日志/plog 路径、去 CPU 绑核 |
| `train/run_train.py` | msrun 封装、索引自动生成、日志监控 |
| `train/dry_run.sh`、`train/merge_strategy.py` | CPU 模拟产策略、策略合并 |
| `rlhf/run_rlhf.py` | GRPO 启动封装 |
| `convert_weight/convert_hf_to_ms.py`、`convert_ms_to_hf.py` | 权重转换/合并/LoRA merge |
| `dockerfiles/dockerfile_unified` | 环境固定与补丁应用 |

### 6.2 断点续训与 Checkpoint 治理

- **自动续训**：`run_mindformer.py`（L460–L509）启动时扫描 `LOCAL_DEFAULT_PATH/checkpoint`，按目录结构识别完整分片（存在 `rank_*/safetensors` 与索引）；存在则 `resume_training=True`、`auto_trans_ckpt=False`、`load_checkpoint` 指向该目录；不完整则 `shutil.rmtree` 后从头训；新增 `--seq_length` 必填校验与 `--enable_tensorboard` 开关。
- **默认关闭 monitor dump**：`monitor_config.monitor_on=False`、`print_struct=False`，tensorboard 按开关启用，避免 profiling/dump 开销与磁盘占用。
- **LoRA 保存去重**：`callback.py` 的 `_check_if_skip_trainable_params`（L17–L30）在 GRAPH 模式 + 半自动/自动并行下跳过 `not value.sliced`（未切分即各 rank 重复的参数）、`value.has_init`、`is_pipeline_shared_param` 的参数；调用点在 `save_checkpoint_network` 的 `save_trainable_params=True`（只保存可训练参数/LoRA）分支（L36–L48），不改变全量权重保存逻辑。
- **ckpt 格式与策略**：`load_ckpt_format: safetensors`；`checkpoint_format: safetensors`、`save_checkpoint_steps: 5000`、`keep_checkpoint_max: 1`、`async_save: False`、`remove_redundancy: True`。
- **日志路径解耦**：`PLOG_PATH`/`LOG_DEFAULT_PATH` 改到 `LOCAL_DEFAULT_PATH` 下（数据盘），避免写满容器系统盘 `/root/ascend/log`；`check_in_modelarts()` 直接 `return False`，绕开 MA 环境路径探测。
- **去 CPU 绑核**：注释 `build_context.py` 的 `set_cpu_affinity(rank_id, device_num)`（L56），避免容器环境下固定绑核与数据加载/系统进程争核。

### 6.3 msrun 封装与集群适配（`train/run_train.py`、`rlhf/run_rlhf.py`）

- 从 `VC_WORKER_HOSTS` 解析 master IP（L174–L175）；`HCCL_IF_BASE_PORT` 随机端口（L228）；`unset RANK_TABLE_FILE`（L233）；`bind_core` 按 worker 数动态开关（L173、L204–L207）；`--cluster_time_out=600`；日志放 `LOCAL_DEFAULT_PATH/msrun_log`（L240）。
- 后台轮询 `worker_*.log`，匹配 `Training Over`（L83、L254+）即判定成功退出，解决 ModelArts 训练完挂起。
- 自动补 `model.safetensors.index.json`（L162、L214）。
- `rlhf/run_rlhf.py`：自动注入 `MINDFORMERS_MODEL_CONFIG`（generate 配置，L194）、`PYTHONPATH`（msadapter/mindtorch、mindrlhf、mindformers，L195–L197）、`ENABLE_CELL_REUSE/ENABLE_LAZY_INLINE`（L198–L199）、随机 HCCL 端口、`--master_addr`；把 `save_strategy_dir` 写回 `grpo_config.yaml`（L188，注意会原地改写配置文件）；监控日志退出（L223）。

### 6.4 策略 dryrun 与合并

- `train/dry_run.sh`：`MS_SIMULATION_LEVEL=1`，循环 `RANK_SIZE` 设 `DEVICE_ID/RANK_ID`，传 `--only_save_strategy True`、`auto_trans_ckpt False`，在无 NPU 环境产出各 rank 切分策略并可查看内存估算日志。
- `train/merge_strategy.py`：`ms.parallel.merge_pipeline_strategys`，给无共享存储集群离线合并策略。

### 6.5 权重转换与 LoRA 合并

- `convert_hf_to_ms.py`：按分片 `safetensors.torch.load_file` 读入、`name_replace` 映射（含 q/k norm、LoRA 前缀）、`ms.save_checkpoint(..., format="safetensors")`；`--is_lora` 时 `convert_lora_to_ms` 并把 `adapter_config.json` 的 `target_modules` 改为 MindFormers 名、`r` 按 `align_rank` 对齐到 16 的倍数（Atlas 300V Pro 要求）（L108–L189）。
- `convert_ms_to_hf.py`：`ms.set_device("CPU")`；分布式目录 `merge_pipeline_strategys` 后 `unified_safetensors(..., max_process_num=64)`，失败回退 `merge_with_redundancy=True`（L131–L133）；LoRA `W' = W + (lora_b @ lora_a) × lora_scaling`（默认 `lora_alpha/lora_rank`，L148–L180）；`safetensors.torch.save_file` + 写带 `total_size` 的 `model.safetensors.index.json`（L202、L210）。

### 6.6 环境固定（`dockerfiles/dockerfile_unified`）

- Python 3.10.14、CANN 8.1.RC1 + 910b kernels、MindSpore 2.6.0 wheel、vllm 0.6.6.post1（`VLLM_TARGET_DEVICE=empty` 安装）；
- vllm-mindspore `@ecf6bcb9` / mindformers / mindrlhf / msadapter / benchmark 固定 commit 并应用三个 patch；
- `patch/image_transforms.py` 相对 transformers v4.46.3 仅把 torchvision 调用强制切到 v1 接口，规避 v2 不兼容。

---

## 附录：核心源码文件清单

| 文件 | 归属技术点 |
|---|---|
| `patch/vllm_mindspore.patch` | 权重加载合并、Qwen3 推理兼容、vLLM 部署 |
| `patch/mindformers.patch` | Qwen3 训练/推理适配、续训/ckpt/日志/绑核 |
| `patch/mindrlhf.patch` | RLHF 权重衰减过滤 |
| `configs/qwen2_5/72b/pretrain.yaml` | 编译 O1、选择性重计算、5D 并行、长序列/算子、ckpt |
| `configs/qwen3/32b/pretrain.yaml`、`configs/qwen2_5/32b/pretrain.yaml` | 并行与 ZeRO-1、compute_in_2d、Qwen3 配置 |
| `configs/qwen2_5/72b/predict.yaml` | vLLM 推理配置（dynamic shape/blocks） |
| `train/run_train.py`、`train/dry_run.sh`、`train/merge_strategy.py` | 编译环境变量、启动封装、运维工具链 |
| `predict/run_vllm.py` | vLLM 部署编排 |
| `dataset_process/wiki_jsonl_to_mindrecord.py`、`sharegpt_jsonl_to_mindrecord.py`、`rlhf_data.py` | 数据预处理 |
| `convert_weight/convert_hf_to_ms.py`、`convert_ms_to_hf.py` | Qwen3/LoRA 名称映射、权重转换与合并 |
| `dockerfiles/dockerfile_unified` | 环境固定 |
