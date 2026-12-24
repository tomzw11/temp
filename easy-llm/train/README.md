# 1. 前言
此文档主要描述如何使用MindSpore+MindFormers进行LLM大模型**预训练**及**微调**。

# 2. 训练运行命令

```shell
cd /home/ma-user/cmb/cmb/train
python run_train.py \
       --load_checkpoint "/path/weights" \
       --train_dataset_dir "/path/dataset/" \
       --config "/home/ma-user/cmb/cmb/configs/qwen2_5/3b/pretrain.yaml" \
       --auto_trans_ckpt True \
       --seq_length 4096 \
       --output_dir ./output \
       --enable_tensorboard False  
```

```text
参数说明：
--load_checkpoint: 训练需要加载的权重文件夹路径，支持直接加载huggingface权重，lora训练时需要先将huggingface的safetensors权重转换mindspore的safetensors权重(转换脚本路径:../convert_weight/convert_hf_to_ms.py)。
--train_dataset_dir: 训练数据集路径，支持文件夹或mindrecord文件路径。
--config: 模型配置文件，请参考/home/ma-user/cmb/cmb/configs。
--auto_trans_ckpt: 自动进行权重切分，默认为**True**；**只有在非共享存储场景需要设置为False**。
--seq_length: 训练时设置训练长度，需要与数据集长度保持一致。
--output_dir: 训练权重及训练日志保存路径。
--enable_tensorboard: 训练时是否打开tensorborad数据采集loss/grad norm等训练信息，数据路径在output_dir目录的tensorboard文件夹下。
```

# 3. dryrun功能
该脚本可实现两个功能：
1) 可以使用DryRun分析所需内存是否超过最大可用内存。如果超过，需要重新调整配置
2) 生成分布式策略文件

```shell
cd /home/ma-user/cmb/cmb/train
bash dry_run.sh [CONFIG_PATH] [RANK_SIZE] [TRAIN_DATASET_DIR] [SEQ_LEN]
```

```text
参数说明：
CONFIG_PATH: 模型配置文件，请参考/home/ma-user/cmb/cmb/configs。
RANK_SIZE: 需要仿真的卡数，即后续实验计划运行的卡数。
TRAIN_DATASET_DIR: 训练数据集路径，支持文件夹或mindrecord文件路径。
SEQ_LEN: 训练时设置训练长度，需要与数据集长度保持一致。
```

# 4. 合并策略文件
当集群中无共享存储时，需要提前将分布式切分策略文件进行合并

```shell
cd /home/ma-user/cmb/cmb/train
python merge_strategy.py \
    --src_strategy_dirs /home/ma-user/cmb/cmb/train/output_dryrun/strategy \
    --dst_strategy_file /home/ma-user/cmb/cmb/train/output_dryrun/strategy/merged.ckpt 
```

```text
参数说明：
--src_strategy_dirs: 第三步dryrun得到的切分策略文件目录。
--dst_strategy_file: 合并后的切分策略文件路径。
```
