## 介绍
该目录代码主要用于数据集转为mindrecord格式，包含alpaca格式转sharegpt格式，sharegpt格式转mindrecord文件用于预训练或微调训练：

[MindRecord](https://www.mindspore.cn/search?inputValue=mindrecord)是MindSpore开发的一种高效数据格式，此模块提供了一些方法帮助用户将不同数据集转换为MindRecord格式， 也提供了一些操作MindRecord数据文件的方法如读取、写入、检索等。 用户可以使用FileWriter API生成MindRecord格式数据集，并使用MindDataset API加载MindRecord格式数据集。

用户还可以通过相应的子模块将其他格式数据集转换为MindRecord格式数据集。

用户也可以配置加密、解密和完整性校验，保证MindRecord格式数据集的安全。

## 用法
### 预训练数据处理
jsonl内容tokenizer后，生成mindrecord文件
```shell
python wiki_jsonl_to_mindrecord.py --model qwen2_5 --input_file_path_or_dir /path/wiki.jsonl --output_dir /path/ --vocab_dir /path/hf_config_dir/ --seq_length 4096
```

### 微调训练数据处理
### alpaca数据格式转sharegpt格式(如果数据集格式为sharegpt格式则跳过该操作)
```shell
python alpaca_to_sharegpt_jsonl.py --alpaca_file_path /path/alpaca.json --sharegpt_file_path /path/sharegpt.jsonl
```
jsonl内容tokenizer后，生成mindrecord文件
```shell
python sharegpt_jsonl_to_mindrecord.py --sharegpt_file_path /path/sharegpt.jsonl --output_dir /path/ --tokenizer_dir /path/hf_config_dir/ --seq_length 4096
```

### 强化学习数据处理

以gsm8k为例，数据集可以从[OpenAI官网](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data)下载。

使用如下命令转换格式：

```bash
cd /home/ma-user/cmb/cmb/dataset_process/
python rlhf_data.py \
--vocab_path /path/vocab.json \
--merges_file_path /path/merges.txt \
--file_path /path/train.jsonl/ \
--output_path /path/gsm8k_train.mindrecord \
--max_prompt_length 2048 \
--seq_length 4096 \
--dataset_type gsm8k
```

参数说明：
```text
--vocab_path: qwen2.5-7b模型对应的tokenizer文件vocab.json路径
--merges_file_path: qwen2.5-7b模型对应的tokenizer文件merges.txt路径
--file_path: GSM8K训练数据集train.jsonl文件路径
--output_path: 输出mindrecord文件路径
--max_prompt_length: prompt长度
--seq_length: 模型最大可处理长度
--dataset_type: 数据类型，当前支持："gsm8k", "openR1math", "other"
```

## 常用数据集接口介绍
### 查看生成mindrecord文件，数据条数
import mindspore.dataset as ds
dataset = ds.MindDataset(dataset_files=["your mindrecord file path"])
dataset_num = dataset.get_dataset_size()

### 查看生成mindrecord文件，数据内容
import mindspore.dataset as ds
dataset = ds.MindDataset(dataset_files=["your mindrecord file path"])
for data in dataset.create_dict_iterator(output_numpy=True):
    print(data)
