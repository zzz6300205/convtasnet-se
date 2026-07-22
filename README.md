# convtasnet-se
基于ConvTasNet-Se的歌曲伴奏和人声的分离系统。该系统采用ConvTasNet的端到端的架构，并修改网络框架，加入了SE的自注意力机制的模块，使得网络模型的学习能力更加有效。通过Mir-1k的数据集的训练后，该网络有较好的分离人声和伴奏的能力，并在后续的分离系统中加入了谱减法和维纳斯滤波器的算法，使得后续的分离更加干净和可用。该模型在小数据的训练的实时的运用有着极快的反应。作者的能力有限，承蒙各位的意见和修改。

软件配置：pytorch2.5.1，cuda12.1
硬件配置：RTX3060 6Gb

#config.py
关于网络模型的超参数的配置

#dataset.py
数据集的配置

#train.py
网络训练的算法

#python evaluate_metrics.py
网络模型性能指标的评价

#separate_external.py
分离外部的歌曲，这个可以替换成任意的歌曲
