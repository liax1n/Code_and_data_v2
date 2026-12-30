import rasterio
import pandas as pd

# 读取 TIFF 文件
area_path = './1_diff_2019_2000.tif'

# 读取坡度数据
with rasterio.open(area_path) as area_src:
    area_data = area_src.read(1)

# 转换为 DataFrame
area_df = pd.DataFrame(area_data)

# 保存为 CSV 文件，保留三位小数
area_df.to_csv(
    './1_diff_2019_2000.csv',
    index=False,
    header=False,
    float_format="%.2f"
)

print("CSV 文件已成功保存，保留三位小数。")
