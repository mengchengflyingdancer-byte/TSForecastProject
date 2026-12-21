import os
import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import get_args
from data_loader import load_csv_data
from utils.model_factory import create_model

def get_infer_args():
    parser = argparse.ArgumentParser(description="TimesNet PyTorch Native Inference")
    # 复用训练配置参数
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/timesnet_best.pth", help="训练保存的权重路径")
    parser.add_argument("--infer_data_path", type=str, default="", help="推理csv文件，为空则用测试集")
    parser.add_argument("--save_pred_csv", action="store_true", help="是否保存预测结果csv")
    parser.add_argument("--pred_save_path", type=str, default="./predict_result.csv")
    parser.add_argument("--plot_result", action="store_true", help="绘制预测对比图")
    parser.add_argument("--batch_infer", action="store_true", help="批量推理整个数据集；关闭则只取第一条样本可视化")
    # 复用原有全部模型/数据参数，直接复用get_args参数
    temp_args, _ = parser.parse_known_args()
    train_args = get_args()
    # 合并参数
    infer_args = parser.parse_args()
    for k, v in vars(train_args).items():
        if not hasattr(infer_args, k):
            setattr(infer_args, k, v)
    return infer_args

def native_torch_infer(args):
    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Inference device: {device}")

    # 1. 加载数据 & 标准化均值方差（沿用训练集归一化参数）
    if args.infer_data_path != "" and os.path.exists(args.infer_data_path):
        args.data_path = args.infer_data_path
    train_loader, val_loader, test_loader, train_mean, train_std = load_csv_data(args)
    infer_loader = test_loader  # 默认推理使用测试集，可替换自定义数据集

    # 2. 初始化模型 + 加载权重
    model = create_model(args).to(device)
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    print(f"Loaded model weight from {args.checkpoint}")

    # 3. 推理循环
    all_preds = []
    all_trues = []
    with torch.no_grad():
        for batch_idx, (batch_x, batch_y) in enumerate(infer_loader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            # 前向传播，无x_mark、无mask
            pred = model(batch_x, None, batch_y, None, mask=None)

            if args.task_name == "classification":
                # 分类任务：输出logits，取预测类别
                pred_cls = torch.argmax(pred, dim=-1)
                all_preds.append(pred_cls.cpu().numpy())
                all_trues.append(batch_y[:, 0, 0].long().cpu().numpy())
            else:
                # 回归/预测/填充/异常检测：反标准化还原真实尺度
                pred_denorm = pred * torch.from_numpy(train_std).to(device) + torch.from_numpy(train_mean).to(device)
                label = batch_y[:, -args.pred_len:, :]
                label_denorm = label * torch.from_numpy(train_std).to(device) + torch.from_numpy(train_mean).to(device)
                all_preds.append(pred_denorm.cpu().numpy())
                all_trues.append(label_denorm.cpu().numpy())

            # 单样本快速可视化（非批量模式）
            if not args.batch_infer and batch_idx == 0:
                print("==== Single Sample Inference Output ====")
                print(f"Pred shape: {pred_denorm.shape}")
                print(f"Prediction sample:\n{pred_denorm[0, :, 0].cpu().numpy()}")
                print(f"Ground Truth sample:\n{label_denorm[0, :, 0].cpu().numpy()}")

                if args.plot_result:
                    plt.figure(figsize=(14, 5))
                    plt.plot(label_denorm[0, :, 0].cpu().numpy(), label="Ground Truth", linewidth=2)
                    plt.plot(pred_denorm[0, :, 0].cpu().numpy(), label="Prediction", alpha=0.7, linewidth=2)
                    plt.title(f"TimesNet {args.task_name} Inference | pred_len={args.pred_len}")
                    plt.legend()
                    plt.grid(alpha=0.3)
                    plt.savefig("./infer_single_sample.png", dpi=150)
                    plt.show()
                break

    # 4. 批量推理结果拼接、指标计算、保存CSV
    if args.batch_infer:
        preds_np = np.concatenate(all_preds, axis=0)
        trues_np = np.concatenate(all_trues, axis=0)
        print(f"\nTotal inference samples: {preds_np.shape[0]}")

        if args.task_name == "classification":
            # 分类任务准确率
            acc = np.mean(preds_np.flatten() == trues_np.flatten())
            print(f"Classification Accuracy: {acc:.4f}")
            df = pd.DataFrame({
                "true_label": trues_np.flatten(),
                "pred_label": preds_np.flatten()
            })
        else:
            # 回归任务MSE、MAE指标
            mse = np.mean((preds_np - trues_np) ** 2)
            mae = np.mean(np.abs(preds_np - trues_np))
            print(f"Batch Inference MSE: {mse:.4f} | MAE: {mae:.4f}")
            # 展平保存多变量预测结果
            B, L, C = preds_np.shape
            pred_flat = preds_np.reshape(B * L, C)
            true_flat = trues_np.reshape(B * L, C)
            df = pd.DataFrame(np.hstack([true_flat, pred_flat]),
                              columns=[f"true_feat_{i}" for i in range(C)] + [f"pred_feat_{i}" for i in range(C)])

        if args.save_pred_csv:
            df.to_csv(args.pred_save_path, index=False)
            print(f"Prediction result saved to {args.pred_save_path}")

if __name__ == "__main__":
    infer_args = get_infer_args()
    print("===== Inference Config =====")
    for k, v in vars(infer_args).items():
        print(f"{k}: {v}")
    print("===========================")
    native_torch_infer(infer_args)