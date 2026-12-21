import tqdm
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
from utils.onnx_export import export_timesnet_onnx, onnx_infer_demo

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from utils.loss_factory import DualDepositLoss

def train_val_test(args, train_loader, val_loader, test_loader, train_mean, train_std):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # 1. 初始化模型、损失、优化器
    from utils.model_factory import create_model
    model = create_model(args).to(device)
    criterion = DualDepositLoss(alpha=args.alpha_loss)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_loss = float("inf")
    patience_count = 0
    best_model_path = args.save_path

    # 2. 训练循环
    for epoch in range(args.epochs):
        model.train()
        train_total_loss = 0.0
        train_delta_loss = 0.0
        train_end_loss = 0.0
        for batch in train_loader:
            # 完整解包6元组，修复too many values to unpack
            x_enc, x_dec, x_mark_enc, x_mark_dec, delta_label, end_label = batch
            x_enc = x_enc.to(device)
            x_dec = x_dec.to(device)
            x_mark_enc = x_mark_enc.to(device)
            x_mark_dec = x_mark_dec.to(device)
            delta_label = delta_label.to(device)
            end_label = end_label.to(device)

            # 训练在线增强
            scale = torch.empty_like(x_enc[:, :, :1]).uniform_(0.97, 1.03)
            x_enc = x_enc * scale
            noise = torch.randn_like(x_enc) * 0.003
            x_enc = x_enc + noise

            pred_delta, pred_end, _, _ = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            loss, l_d, l_e = criterion(pred_delta, delta_label, pred_end, end_label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_total_loss += loss.item()
            train_delta_loss += l_d.item()
            train_end_loss += l_e.item()

        scheduler.step()
        train_total_loss /= len(train_loader)
        train_delta_loss /= len(train_loader)
        train_end_loss /= len(train_loader)

        # 3. 验证阶段
        model.eval()
        val_total_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x_enc, x_dec, x_mark_enc, x_mark_dec, delta_label, end_label = batch
                x_enc = x_enc.to(device)
                x_dec = x_dec.to(device)
                x_mark_enc = x_mark_enc.to(device)
                x_mark_dec = x_mark_dec.to(device)
                delta_label = delta_label.to(device)
                end_label = end_label.to(device)

                pred_delta, pred_end, _, _ = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
                loss, _, _ = criterion(pred_delta, delta_label, pred_end, end_label)
                val_total_loss += loss.item()
        val_total_loss /= len(val_loader)

        print(f"Epoch {epoch+1:02d} | Train Loss:{train_total_loss:.4f} Δ:{train_delta_loss:.4f} End:{train_end_loss:.4f} | Val Loss:{val_total_loss:.4f}")

        # 早停 + 保存最优pth
        if val_total_loss < best_val_loss:
            best_val_loss = val_total_loss
            patience_count = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"Best model saved to {best_model_path}, best val loss:{best_val_loss:.4f}")
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"Early stop at epoch {epoch+1}")
                break

    # 4. 加载最优模型做测试集评估
    print("\n==== Test Set Evaluation ====")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    test_total_loss = 0.0
    test_delta_loss = 0.0
    test_end_loss = 0.0
    with torch.no_grad():
        for batch in test_loader:
            x_enc, x_dec, x_mark_enc, x_mark_dec, delta_label, end_label = batch
            x_enc = x_enc.to(device)
            x_dec = x_dec.to(device)
            x_mark_enc = x_mark_enc.to(device)
            x_mark_dec = x_mark_dec.to(device)
            delta_label = delta_label.to(device)
            end_label = end_label.to(device)

            pred_delta, pred_end, _, _ = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            loss, l_d, l_e = criterion(pred_delta, delta_label, pred_end, end_label)
            test_total_loss += loss.item()
            test_delta_loss += l_d.item()
            test_end_loss += l_e.item()
    test_total_loss /= len(test_loader)
    test_delta_loss /= len(test_loader)
    test_end_loss /= len(test_loader)
    print(f"Test Total Loss:{test_total_loss:.4f} | Delta Loss:{test_delta_loss:.4f} | End Loss:{test_end_loss:.4f}")

    # 5. ONNX 导出（可选开关 --export_onnx）
    if args.export_onnx:
        onnx_path = args.onnx_path
        # 构造dummy输入匹配模型输入维度
        B = 1
        L = args.seq_len
        C = args.enc_in
        dummy_x_enc = torch.randn(B, L, C).to(device)
        dummy_x_dec = torch.randn(B, L + args.pred_len, C).to(device)
        dummy_x_mark_enc = torch.randn(B, L, args.time_feat_dim).to(device) if args.embed == "sin_cos" else None
        dummy_x_mark_dec = torch.randn(B, L + args.pred_len, args.time_feat_dim).to(device) if args.embed == "sin_cos" else None

        input_names = ["x_enc", "x_dec", "x_mark_enc", "x_mark_dec"]
        output_names = ["pred_delta", "pred_end", "means", "stdev"]
        dynamic_axes = None
        if args.onnx_dynamic:
            dynamic_axes = {
                "x_enc": {0: "batch_size"},
                "x_dec": {0: "batch_size"},
                "x_mark_enc": {0: "batch_size"},
                "x_mark_dec": {0: "batch_size"},
                "pred_delta": {0: "batch_size"},
                "pred_end": {0: "batch_size"},
                "means": {0: "batch_size"},
                "stdev": {0: "batch_size"},
            }
        torch.onnx.export(
            model,
            (dummy_x_enc, dummy_x_mark_enc, dummy_x_dec, dummy_x_mark_dec),
            onnx_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True
        )
        print(f"ONNX model exported to {onnx_path}")

    return model, train_mean, train_std