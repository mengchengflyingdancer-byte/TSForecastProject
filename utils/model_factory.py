from models import MODEL_REGISTRY

def create_model(args):
    """
    通用模型工厂，根据args.model_name自动实例化对应时序模型
    :param args: 全局配置参数
    :return: 继承BaseTimeSeriesModel的模型实例
    """
    model_name = args.model_name.lower()
    if model_name not in MODEL_REGISTRY:
        support_list = list(MODEL_REGISTRY.keys())
        raise ValueError(f"不支持模型 {model_name}，当前支持：{support_list}")
    model_cls = MODEL_REGISTRY[model_name]
    model = model_cls(args)
    return model