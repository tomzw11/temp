# 1. 前言
1.此文档主要描述如何使用vLLM_MindSpore+AISBench benchmark进行LLM大模型精度评测和性能评测，详细文档请参考/home/ma-user/cmb/benchmark/README.md

2.AISBench benchmark评测工具是基于opencompass开发的评测工具，兼容opencompass的配置文件、数据集、模型后端等具体实现。目前支持评测推理精度。

3.在起评测任务前，需要先启动推理服务，具体操作请参考/home/ma-user/cmb/cmb/predict/README.md

# 2. 数据集准备
准备数据集，将数据集放在ais_bench/datasets路径下;
具体参见/home/ma-user/cmb/benchmark/README.md 章节:--datasets支持的数据集。

以gsm8k为示例：

![Alt text](../docs/images/benchmark_dataset_demo.png)

# 3. sampling 参数确认与修改
精度和性能评测前，请确认与修改sampling参数，文件路径：

/home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/models/vllm_api/xxx.py
```shell
vi /home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py
```

```python
models = [
    dict(
        attr="service", # local or service
        type=VLLMCustomAPIChat,
        abbr='vllm-api-general-chat',
        path="",    #性能评测时需要配置，tokenizer文件所在文件夹路径
        model="",   #精度和者性能评测时需要配置，权重所在文件夹路径，如果启推理服务时指定了--output_dir,则该值为$output_dir/configs/，如果没有指定，则该值为/tmp/configs/
        max_seq_len = 4096,
        request_rate = 0,
        rpm_verbose = False,
        retry = 2,
        host_ip = "localhost", # 推理服务的IP，启动推理服务后会打印
        host_port = 8080, # 推理服务的端口，启动推理服务后会打印
        enable_ssl = False,
        max_out_len = 2048, # 最大输出tokens长度
        batch_size=256, # 推理的最大并发数

        # 后处理参数参考https://docs.vllm.ai/en/latest/api/inference_params.html#sampling-params 中的Parameters
        generation_kwargs = dict(
            temperature = 0.0,         # 根据自身需求进行修改
            top_k = 10,                # 根据自身需求进行修改
            top_p = 0.95,              # 根据自身需求进行修改
            seed = None,               # 根据自身需求进行修改
            repetition_penalty = 1.03, # 根据自身需求进行修改
        )
    )
]
```


# 4. 精度评测运行命令

```shell
cd /home/ma-user/cmb/cmb/eval
python run_eval.py --models model --datasets dataset
```

```shell
#example:
python run_eval.py --models vllm_api_general_chat --datasets gsm8k_gen_0_shot_cot_chat_prompt
```

```text
参数说明：
--models: /home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/models/vllm_api/ 目录下python文件名
--datasets: /home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/datasets/xxx/ 目录下python文件名

其他可选参数详细见/home/ma-user/cmb/benchmark/README.md
bool参数传给run_eval.py时，需要指定值False or True
可选bool参数--debug, --dry-run, --dump-eval-details, --dump-extract-rate, --merge-ds, --num-prompts
```

# 5. 性能评测运行命令

``` shell
cd /home/ma-user/cmb/cmb/eval
python run_eval.py --models model --datasets dataset --mode perf
```

```shell
#example:
python run_eval.py --models vllm_api_general_chat --datasets gsm8k_gen_0_shot_cot_chat_prompt --mode perf
```

```text
参数说明：
--models: /home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/models/vllm_api/ 目录下python文件名
--datasets: /home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/datasets/xxx/ 目录下python文件名
--mode: 运行模式["all", "infer", "eval", "viz", "perf", "perf_viz"]，默认"all"。详细参数解释请查看/home/ma-user/cmb/benchmark/README.md 章节:运行模式说明

其他可选参数详细见/home/ma-user/cmb/benchmark/README.md
bool参数传给run_eval.py时，需要指定值False or True
可选bool参数--debug, --dry-run, --dump-eval-details, --dump-extract-rate, --merge-ds, --num-prompts
```

# 6. 注意事项
1./home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/models/vllm_api/ 路径下的脚本名称区别:

vllm_api_general_chat.py：chat型模型，跟模型本身有关

vllm_api_general_stream.py：stream型模型，跟模型本身有关

vllm_api_general.py：str型模型，跟模型本身有关

2./home/ma-user/cmb/benchmark/ais_bench/benchmark/configs/datasets/xxx/ 路径下脚本名称区别：

0_shot：不提示，适用于模型能力强的模型

4_shot：增加4个同类问题的提示，适用于模型能力弱的模型

# 7. 精度评测结果
在run_eval.py脚本所在目录路径下会生成output目录。

推理过程:
```shell
tail -f outputs/default/20250126_165049/logs/infer/vllm-api-general/xxx.out
```
推理结果:
```shell
vim outputs/default/20250126_165049/predictions/vllm-api-general/xxx.json
```
测评结果:
```shell
vim outputs/default/20250126_165049/results/vllm-api-general/xxx.json
```
测评结果也会在评测结束后打印：

| dataset | version | metric | mode | vllm-api-general-chat |
|----- | ----- | ----- | ----- | -----|
| gsm8k | 84f965 | accuracy | gen | 91.51 |

# 8. 性能评测结果
在run_eval.py脚本所在目录路径下会生成output目录。

推理过程:
```shell
tail -f outputs/default/20250424_202220/logs/infer/vllm-api-general-stream/xxx.out
```
测评结果:
```shell
vim outputs/default/20250126_165049/performances/vllm-api-general-chat/xxx.json
```

测评结果也会在评测结束后打印：
```text
╒══════════════════════════╤══════════════════╤══════════════════╤═════════════════╤═════════════════╤══════════════════╤══════════════════╤══════════════════╤═════╕
│ Performance Parameters   │ Average          │ Min              │ Max             │ Median          │ P75              │ P90              │ P99              │  N  │
╞══════════════════════════╪══════════════════╪══════════════════╪═════════════════╪═════════════════╪══════════════════╪══════════════════╪══════════════════╪═════╡
│ E2EL                     │ 247.3742 ms      │ 228.6353 ms      │ 333.7616 ms     │ 236.4125 ms     │ 242.6227 ms      │ 255.2081 ms      │ 325.9063 ms      │ 10  │
├──────────────────────────┼──────────────────┼──────────────────┼─────────────────┼─────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ TTFT                     │ 33.2358 ms       │ 25.2582 ms       │ 45.8889 ms      │ 28.3079 ms      │ 42.6303 ms       │ 45.2839 ms       │ 45.8284 ms       │ 10  │
├──────────────────────────┼──────────────────┼──────────────────┼─────────────────┼─────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ TPOT                     │ 14.258 ms        │ 12.1703 ms       │ 19.713 ms       │ 13.9914 ms      │ 14.3534 ms       │ 15.0067 ms       │ 19.2424 ms       │ 10  │
├──────────────────────────┼──────────────────┼──────────────────┼─────────────────┼─────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ ITL                      │ 14.258 ms        │ 0.0282 ms        │ 86.33 ms        │ 14.1294 ms      │ 14.5019 ms       │ 14.8771 ms       │ 18.1429 ms       │ 10  │
├──────────────────────────┼──────────────────┼──────────────────┼─────────────────┼─────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ InputTokens              │ 10.7             │ 10.0             │ 17.0            │ 10.0            │ 10.0             │ 10.7             │ 16.37            │ 10  │
├──────────────────────────┼──────────────────┼──────────────────┼─────────────────┼─────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ OutputTokens             │ 15.9             │ 15.0             │ 16.0            │ 16.0            │ 16.0             │ 16.0             │ 16.0             │ 10  │
├──────────────────────────┼──────────────────┼──────────────────┼─────────────────┼─────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ OutputTokenThroughput    │ 64.943 token/s   │ 47.9384 token/s  │ 67.8586 token/s │ 67.0042 token/s │ 67.7489 token/s  │ 67.8179 token/s  │ 67.8545 token/s  │ 10  │
╘══════════════════════════╧══════════════════╧══════════════════╧═════════════════╧═════════════════╧══════════════════╧══════════════════╧══════════════════╧═════╛
╒══════════════════════════╤══════════════════╕
│ Common Metric            │ Value            │
╞══════════════════════════╪══════════════════╡
│ Benchmark Duration       │ 2481.3 ms        │
├──────────────────────────┼──────────────────┤
│ Total Requests           │ 10               │
├──────────────────────────┼──────────────────┤
│ Failed Requests          │ 0                │
├──────────────────────────┼──────────────────┤
│ Success Requests         │ 10               │
├──────────────────────────┼──────────────────┤
│ Concurrency              │ 0.9969           │
├──────────────────────────┼──────────────────┤
│ Max Concurrency          │ 1                │
├──────────────────────────┼──────────────────┤
│ Request Throughput       │ 4.0301 req/s     │
├──────────────────────────┼──────────────────┤
│ Total Input Tokens       │ 107              │
├──────────────────────────┼──────────────────┤
│ Prefill Token Throughput │ 321.9418 token/s │
├──────────────────────────┼──────────────────┤
│ Total Output Tokens      │ 159              │
├──────────────────────────┼──────────────────┤
│ Input Token Throughput   │ 43.1224 token/s  │
├──────────────────────────┼──────────────────┤
│ Output Token Throughput  │ 64.079 token/s   │
├──────────────────────────┼──────────────────┤
│ Total Token Throughput   │ 107.2014 token/s │
╘══════════════════════════╧══════════════════╛
```
参数解释请查看：/home/ma-user/cmb/benchmark/README.md 章节:性能测评结果说明
