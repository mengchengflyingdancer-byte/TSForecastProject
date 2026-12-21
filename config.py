import argparse

def get_args():
    parser = argparse.ArgumentParser(description="TimesNet Multi-task Forecasting")

    # ===================== 任务类型 =====================
    parser.add_argument("--task_name", type=str, default="long_term_forecast",
                        choices=["long_term_forecast", "short_term_forecast", "imputation", "anomaly_detection", "classification"])
    parser.add_argument("--model_name", type=str, default="timesnet", help="选择时序模型，如timesnet",
                        choices=["timesnet"])
    parser.add_argument("--num_class", type=int, default=2, help="分类任务类别数")

    # ===================== 数据配置 =====================
    parser.add_argument("--data_path", type=str, default="./data/ETTh1.csv")
    parser.add_argument("--target_col", type=str, default="")
    parser.add_argument("--features", type=str, default="MS", choices=["M", "S", "MS"])
    parser.add_argument("--freq", type=str, default="d")
    # 新增拆分模式开关
    parser.add_argument("--split_mode", type=str, default="ratio", choices=["ratio", "custom"],
                        help="数据拆分方式：ratio按比例切分 / custom自定义时间区间切分")
    # 自定义时间区间参数，仅split_mode=custom时生效
    parser.add_argument("--train_end_date", type=str, default="", help="自定义模式：训练集截止日期 YYYY-MM-DD")
    parser.add_argument("--val_end_date", type=str, default="", help="自定义模式：验证集截止日期 YYYY-MM-DD")

    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.1)

    # ===================== 序列长度 =====================
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=0)
    parser.add_argument("--pred_len", type=int, default=96)

    # ===================== TimesNet模型超参 =====================
    parser.add_argument("--time_feat_dim", type=int, default=11)
    parser.add_argument("--d_model", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=32)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--num_kernels", type=int, default=6)
    parser.add_argument("--embed", type=str, default="sin_cos", choices=["fixed", "timeF", "sin_cos"])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--enc_in", type=int, default=7)
    parser.add_argument("--c_out", type=int, default=1)

    # ===================== 训练-损失函数 =====================
    parser.add_argument("--loss_type", type=str, default="mse",
                        choices=["mse", "mae", "cross_entropy", "bce"])
    parser.add_argument("--alpha_loss", type=float, default=0.7)

    # ===================== 优化器 & 学习率调度 =====================
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd", "rmsprop"])
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["cosine", "step", "plateau", "none"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    # StepLR 参数
    parser.add_argument("--step_size", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.5)
    # Cosine 参数
    parser.add_argument("--t_max", type=int, default=10)
    # ReduceLROnPlateau
    parser.add_argument("--patience_lr", type=int, default=2)

    # ===================== 训练通用配置 =====================
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_path", type=str, default="./checkpoints/timesnet_best.pth")

    # ===================== ONNX导出配置 =====================
    parser.add_argument("--export_onnx", action="store_true", help="训练完成导出onnx")
    parser.add_argument("--onnx_path", type=str, default="./timesnet.onnx")
    parser.add_argument("--onnx_dynamic", action="store_true", help="onnx动态batch维度")

    args = parser.parse_args()
    return args