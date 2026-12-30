clc; clear;

%% 1 读取参考GeoTIFF（保持坐标系和范围）
[ref_data, R] = readgeoraster('2_irrigation.tif');

[rows, cols] = size(ref_data);

% 创建空栅格
mine_map = nan(rows, cols);

%% 2 读取CSV
T = readtable('mine_production_selected_data.csv');

lat = T.lat;
lon = T.lon;
flux = T.production;

%% 3 经纬度转栅格索引
[row, col] = geographicToDiscrete(R, lat, lon);

%% 4 写入栅格
for i = 1:length(flux)

    r = row(i);
    c = col(i);

    if r >= 1 && r <= rows && c >= 1 && c <= cols
        mine_map(r,c) = flux(i);
    end

end

%% 5 输出GeoTIFF
geotiffwrite('3_mine_flux_map.tif', single(mine_map), R)

disp('煤矿开采分布tif已生成')