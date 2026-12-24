## 介绍
该目录代码主要用于介绍模型转换功能，包含convert_hf_to_ms.py与convert_ms_to_hf.py代码。

## 用法
### HuggingFace权重转换为MindSpore权重
```shell
cd /home/ma-user/cmb/cmb/convert_weight/
python convert_hf_to_ms.py \
--hf_safetensors_path /path/hf_dir \
--ms_safetensors_path /path/transform.safetensors
```

参数说明
```text
--hf_safetensors_path: HuggingFace权重目录
--ms_safetensors_path: 转换后的MindSpore权重文件路径
```

### MindSpore权重转换为HuggingFace权重

#### 非LoRA场景

```shell
cd /home/ma-user/cmb/cmb/convert_weight/
python convert_ms_to_hf.py \
--ms_safetensors_path /path/ \
--hf_safetensors_path /path/output_dir/ \
--ckpt_strategy /path/strategy/
```

参数说明
```text
--ms_safetensors_path：MindSpore权重文件路径或目录，分布式权重为目录，完整权重为文件路径
--hf_safetensors_path: 转换后的HuggingFace权重文件目录
--ckpt_strategy: 若源权重为分布式权重，则需要提供策略文件所在目录；否则不传该参数
```

#### LoRA场景

```shell
cd /home/ma-user/cmb/cmb/convert_weight/
python convert_ms_to_hf.py \
--ms_safetensors_path /path/mindspore.safetensors \
--hf_safetensors_path /path/output_dir/ \
--ckpt_strategy /path/strategy/ \
--lora_safetensors_path /path/checkpoint_trainable/ \
--lora_scaling 1.0
```

参数说明
```text
--ms_safetensors_path：MindSpore权重文件路径
--hf_safetensors_path: 转换后的HuggingFace权重文件目录
--ckpt_strategy: 若LoRA训练的权重为分布式权重，则需要提供策略文件所在目录；否则不传该参数
--lora_safetensors_path：LoRA训练的权重文件路径或目录，分布式权重为目录，完整权重为文件路径
--lora_scaling：LoRA在合并模型权重时的缩放比例，通常默认是 lora_alpha/lora_rank，具体数值参考训练中配置文件
```
