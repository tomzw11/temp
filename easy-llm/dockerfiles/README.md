## 1、文件准备（根据实际需求进行版本修改）
### CANN

### requirements.txt
位于dockerfiles目录下，需要增加的安装包，请自己添加

## 2、将下载文件放置本仓dockerfiles同级目录
文件目录如下所示：
```txt
├── dockerfile_unified
└── requirements.txt
```

## 3、执行下述命令构建镜像
```shell
docker build -f dockerfile_unified --tag mindspore2_6_0:v1 .
```

## 4、执行下述命令保存镜像
```shell
docker save -o mindspore2_6_0_v1.tar mindspore2_6_0:v1
```

## 5、基于镜像创建容器
```bash
image_name=mindspore2_6_0:v1  # 镜像名称
docker_name=container_name  # 容器名称
docker run -itd -h localhost \
--ipc=host --net=host \
--privileged \
--device=/dev/davinci0 \
--device=/dev/davinci1 \
--device=/dev/davinci2 \
--device=/dev/davinci3 \
--device=/dev/davinci4 \
--device=/dev/davinci5 \
--device=/dev/davinci6 \
--device=/dev/davinci7 \
--device=/dev/davinci_manager \
--device=/dev/devmm_svm \
--device=/dev/hisi_hdc \
-v /etc/localtime:/etc/localtime \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/bin/hccn_tool \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /var/log/npu:/usr/slog \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /etc/hccn.conf:/etc/hccn.conf \
--name "$docker_name" \
"$image_name" /bin/bash
```
