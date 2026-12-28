"""从白底深色单数字图片运行 CPU 推理。"""
import pickle
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.cli import parse_args
from src.inference import load_model, predict_single
from src.preprocess import preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "mlp_epoch10.pth"


def main() -> int:
    args = parse_args()
    try:
        with Image.open(args.image) as image:
            image.load()
            image_tensor = preprocess_image(image)
    except UnidentifiedImageError:
        print(f"无法识别图片格式：{args.image}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"图片读取失败：{exc}", file=sys.stderr)
        return 1
    except (ValueError, Image.DecompressionBombError) as exc:
        print(f"图片预处理失败：{exc}", file=sys.stderr)
        return 1

    try:
        model = load_model(CHECKPOINT_PATH)
    except FileNotFoundError:
        print(f"模型文件未找到：{CHECKPOINT_PATH}", file=sys.stderr)
        return 1
    except KeyError as exc:
        print(f"检查点缺少必要字段：{exc}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, pickle.UnpicklingError, EOFError) as exc:
        print(f"模型加载失败：{exc}", file=sys.stderr)
        return 1

    pred, conf, probs = predict_single(model, image_tensor)
    print(f"预测类别：{pred}")
    print(f"预测置信度：{conf:.2%}")
    print(f"概率分布：{probs}")
    if conf < args.threshold:
        print("处理方式：人工审核")
    else:
        print("处理方式：自动识别")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
