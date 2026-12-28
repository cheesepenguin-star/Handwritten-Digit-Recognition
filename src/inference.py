import torch
from .model import MLP

def predict_single(model, image):
    if image.shape != (1, 28, 28):
        raise ValueError(
            f"输入形状错误，实际为{image.shape}"
        )

    # 添加 batch 维度
    image = image.unsqueeze(0)

    # 前向传播
    model.eval()
    with torch.no_grad():
        logits = model(image)
        probs = torch.softmax(logits, dim=1)
        probs = probs.squeeze(0)

    # 获取预测类别和置信度
    pred = probs.argmax().item()
    conf = probs[pred].item()

    return pred, conf, probs

 
def load_model(checkpoint_path):
    # 加载检查点
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )
    # 实例化模型
    model = MLP()
    # 恢复模型参数
    model.load_state_dict(checkpoint["model_state_dict"])

    # 切换到评估模式
    model.eval()
    # 返回模型
    return model