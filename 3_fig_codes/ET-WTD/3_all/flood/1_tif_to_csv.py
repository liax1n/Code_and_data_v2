import os
import rasterio
import pandas as pd

# 输入根目录（包含多个子文件夹）
input_root = r'./'  # 改成你的总目录

# 输入根目录（包含多个子文件夹）
input_root = r'./'   # 改成你的总目录

# 遍历所有子文件夹
for root, dirs, files in os.walk(input_root):
    for file in files:
        if file.lower().endswith('.tif'):
            tif_path = os.path.join(root, file)

            # 构建 CSV 文件路径（同目录、同文件名）
            base_name = os.path.splitext(file)[0]
            csv_path = os.path.join(root, base_name + '.csv')

            # 读取 tif
            with rasterio.open(tif_path) as src:
                data = src.read(1)

            # 转为 DataFrame（保持原形状）
            df = pd.DataFrame(data)

            # 保存 CSV
            df.to_csv(
                csv_path,
                index=False,
                header=False,
                float_format="%.5f"
            )

            print(f"已转换: {tif_path} → {csv_path}")

print("全部 tif 文件已处理完成。")
