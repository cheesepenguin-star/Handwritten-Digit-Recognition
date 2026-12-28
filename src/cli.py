import argparse
from pathlib import Path

def parse_args():
    # 1. 创建参数解析器
    parser = argparse.ArgumentParser(
    description="手写数字识别程序"
    )

    # 2. 定义图片路径参数
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="待识别图片的路径"
    )
    

    # 3. 定义置信度阈值参数
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="自动识别的置信度阈值"
    )

    # 4. 解析命令行参数
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("置信度阈值必须在[0,1]范围内")

    if not args.image.is_file():
        parser.error(f"图片文件不存在或路径不是文件：{args.image}")


    return args

# 5. 使用参数
if __name__ == "__main__":
    args = parse_args()
    print(args)
    print(args.image, type(args.image))
    print(args.threshold, type(args.threshold))