# MaixCAM2 视觉测量程序

这是一个面向赛题目标板的 MaixCAM2 视觉工程，基于 OpenCV 几何检测实现，不依赖神经网络。

## 功能

- 识别竖放 A4 目标板
- 输出水平距离
- 识别目标板中心的黑色图形，并测量边长或半径
- 识别发挥部分的正方形，并输出编号和边长
- 在屏幕上高亮目标轮廓

## 目录

- `main.py`：运行入口，只负责流程编排
- `vision_config.py`：参数配置
- `vision_detect.py`：矩形、图形、编号正方形检测
- `vision_render.py`：图像转换、叠加绘制、结果文本
- `maixcam_undistort.py`：标定与坐标矫正
- `img/`：本地测试样例，`04~10` 为发挥部分图片

## 运行方式

把这些文件放进 MaixPy 工程后，直接运行 `main.py`。

建议保持以下前提一致：

- 相机分辨率和标定 profile 一致
- 目标板按竖放 A4 放置
- 现场光照稳定，黑色图形轮廓清晰

## 编号正方形

- `REQUESTED_SQUARE_NUMBER = None`：返回最小面积正方形
- `REQUESTED_SQUARE_NUMBER = 0~9`：返回对应编号正方形
- 也可以在项目目录或 `/root/data/target_number.txt` 中写入编号

## 日志格式

默认只输出比赛要求的内容：(如有调试需求见后文调试开关)

```text
RESULT F123 | DIST=93.4cm | SHAPE=square#3 SIDE=49.6mm
NUMBERED #1 SIDE=69.8mm | #2 SIDE=89.0mm | #3 SIDE=49.6mm
```

说明：

- `DIST` 是水平距离
- `SHAPE` 是当前识别到的图形结果
- `SIDE` 或 `RADIUS` 是图形尺寸
- `NUMBERED` 只在识别到带编号正方形时出现

## 调试开关

- `RESULT_LOG_INTERVAL = 4`：每 4 帧输出一次结果
- `LOG_VERBOSE = False`：默认关闭详细调试日志

如果需要排查速度或误检，可以把 `LOG_VERBOSE` 改成 `True`。

## 测试样例

`img/04~10` 可用于本地对照验证。

- `04~09`：普通发挥目标物
- `10`：带编号的发挥目标物

## 注意

- 目标板内框按竖放 A4 处理
- 距离和图形测量共用同一帧识别结果
- 若结果偏差明显，优先检查分辨率、镜头和标定 profile 是否一致
- 该工程默认面向 MaixCAM2 实机运行，建议先在样例图上验证，再上板测试

## 运行效果

水平测距误差小于1cm，边长测距误差小于1cm
发挥题部分编号数字识别效果一般
后续可以结合yolo或者其他深度学习方案提高数字识别准确度