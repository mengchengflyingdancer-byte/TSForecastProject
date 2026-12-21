import torch
import onnxruntime as ort
import numpy as np

def export_timesnet_onnx(model, args, dummy_inputs, onnx_path):
    """
    导出TimesNet为ONNX
    dummy_inputs: (x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
    """
    model.eval()
    x_enc, x_mark_enc, x_dec, x_mark_dec, mask = dummy_inputs
    dynamic_axes = None
    if args.onnx_dynamic:
        dynamic_axes = {
            "x_enc": {0: "batch_size"},
            "x_mark_enc": {0: "batch_size"},
            "x_dec": {0: "batch_size"},
            "x_mark_dec": {0: "batch_size"},
            "mask": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    torch.onnx.export(
        model,
        args=dummy_inputs,
        f=onnx_path,
        input_names=["x_enc", "x_mark_enc", "x_dec", "x_mark_dec", "mask"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True
    )
    print(f"ONNX模型已导出至: {onnx_path}")

def onnx_infer_demo(onnx_path, dummy_inputs):
    """ONNX Runtime推理演示"""
    sess = ort.InferenceSession(onnx_path)
    x_enc, x_mark_enc, x_dec, x_mark_dec, mask = dummy_inputs
    feed = {
        "x_enc": x_enc.cpu().numpy(),
        "x_mark_enc": x_mark_enc.cpu().numpy() if x_mark_enc is not None else np.zeros_like(x_enc[:,:,:0]),
        "x_dec": x_dec.cpu().numpy(),
        "x_mark_dec": x_mark_dec.cpu().numpy() if x_mark_dec is not None else np.zeros_like(x_dec[:,:,:0]),
        "mask": mask.cpu().numpy() if mask is not None else np.zeros((x_enc.shape[0], x_enc.shape[1]))
    }
    pred = sess.run(["output"], feed)[0]
    print("ONNX推理输出shape:", pred.shape)
    return pred