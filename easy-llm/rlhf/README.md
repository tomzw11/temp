# 1. 前言

此文档描述基于MindSpore AI框架，MindFormers加速套件和MindRLHF做强化训练的实践指导。 

# 2. 训练前准备工作

## 2.1. 下载模型相关文件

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

## 2.2. 数据准备

MindSpore AI框架训练当前版本需要将数据转换为mindrecord格式。具体处理方式参照[数据处理](../dataset_process)。

# 3. 启动训练

以qwen7b-2.5-instruct在单机8卡上训练为例，使用如下命令启动：

```bash
python run_rlhf.py \
--config "/home/ma-user/cmb/mindrlhf/examples/grpo/qwen_grpo_tutorial/grpo_config.yaml" \
--dataset_file "/path/gsm8k_train.mindrecord" \
--tokenizer_dir "/path/" \
--actor_checkpoint_path "/path/hf_weights/" \
--ref_checkpoint_path "/path/hf_weights/" \
--generate_checkpoint_path "/path/hf_weights/" \
--verifier_function "qwen_accuracy_reward,format_reward" \
--verifier_weight "1.0,1.0" \
--save_checkpoint_dir "/path/ms_weights/"
```

参数说明：

```text
--config: grpo训练使用的配置文件路径
--dataset_file: 训练数据路径
--tokenizer_dir: tokenizer所需的文件所在目录
--actor_checkpoint_path: actor模型的权重目录
--ref_checkpoint_path: reference模型的权重目录
--generate_checkpoint_path: generate模型的权重目录
--verifier_function: 奖励函数。若传入多个奖励函数，则使用`,`分割
--verifier_weight: 奖励分数在总分中的权重系数。若传入多个权重系数，使用`,`分割
--save_checkpoint_dir: 训练的权重保存目录
```

yaml配置的关键参数：

```yaml
rl_config:
  epochs: 10  # 训练的epoch数
  seq_length: 8192  # 模型最大可以处理长度
  num_generations: 8  # 推理模型在每一步中为每个问题生成多少个回答
  num_rollouts: 4  # 推理模型在训练之前会反复进行多少轮


actor_config:
  parallel_config:  # actor模型的并行配置
    data_parallel: 1
    model_parallel: 4
    pipeline_stage: 2
    use_seq_parallel: True
    micro_batch_num: 4
    vocab_emb_dp: False

  optimizer:  # 优化器配置
    type: 'adamw'
    adam_beta1: 0.9
    adam_beta2: 0.95
    eps: 1.0e-8
    weight_decay: 0.01
    opt_offload: False

  lr_schedule:  # 学习率配置
    lr_decay_style: 'cosine'
    lr: 5.0e-7
    min_lr: 1.0e-10
    warmup_step: 10
    decay_steps: 200000


ref_config:
  ref_model_batch_size: 2  # reference模型的batch size
  sync_ref_model: False  # 训练过程中是否需要更新reference模型的权重

  parallel_config:  # reference模型的并行配置
    data_parallel: 2
    model_parallel: 4
    pipeline_stage: 1


generate_config:
  infer_model_batch_size: 2  # generate模型的batch size

  parallel_config:  # generate模型的并行配置
    data_parallel: 2
    model_parallel: 4
    pipeline_stage: 1

  sampling_config:  # 采样配置
    max_tokens: 512
    min_tokens: 2
    temperature: 0.8
    repetition_penalty: 1.05
    top_p: 0.8
    top_k: 20
```

# 4. 实验

每个step的精度曲线如下：

![img.png](../docs/images/grpo_scores.png)
