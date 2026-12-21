from models.timesnet import TimesNet

# 模型注册表：key为命令行--model_name参数，value对应模型类
MODEL_REGISTRY = {
    "timesnet": TimesNet,
    # 后续新增模型直接在这里添加，示例：
    # "dlinear": DLinear,
    # "patchtst": PatchTST,
    # "autoformer": Autoformer,
}