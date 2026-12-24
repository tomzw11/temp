# 1. 前言
此文件夹文件主要记录mindformers适配客户ZH文件

# 2. 修改内容
## mindformers/run_mindformer.py
功能及修改点：
1、增加自动断点续训功能
2、增加enable_tensorboard,seq_length参数

## mindformers/mindformers/tools/util.py
功能及修改点：
1、修改LOCAL_DEFAULT_PATH，可通过环境变量设置
2、PLOG_PATH与LOCAL_DEFAULT_PATH关联，位于同级目录
3、训练日志LOG与LOCAL_DEFAULT_PATH关联，位于同级目录
2、check_in_modelarts()设置为False