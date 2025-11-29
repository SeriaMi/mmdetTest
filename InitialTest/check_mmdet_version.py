# 1. 保留必要导入，清理冗余
from mmdet.apis import init_detector, inference_detector
from mmdet.registry import VISUALIZERS
import mmcv
import os

# 2. 配置核心参数（按需修改路径！）
config_file = "mask-rcnn_r50_fpn_2x_coco.py"
checkpoint_file = "mask_rcnn_r50_fpn_2x_coco_bbox_mAP-0.392__segm_mAP-0.354_20200505_003907-3e542a40.pth"
image_dir = "./demo_images"  # 改为【图片目录】（原代码错误用文件路径）
save_dir = "demosavepath"    # 结果保存目录
score_thr = 0.3              # 置信度阈值
device = "cuda:0"               # 有GPU则改为"cuda:0"

# 3. 初始化模型（补充device，避免默认GPU报错）
model = init_detector(config_file, checkpoint_file, device=device)

# 4. 初始化可视化器
visualizer = VISUALIZERS.build(model.cfg.visualizer, default_args=dict(save_dir=save_dir))
visualizer.dataset_meta = model.dataset_meta  # 加载类别元信息

# 5. 创建保存目录（避免保存时目录不存在报错）
os.makedirs(save_dir, exist_ok=True)

# 6. 检查图片目录是否存在
if not os.path.isdir(image_dir):
    raise ValueError(f"错误：{image_dir} 不是有效目录！请创建该目录并放入图片")

# 7. 遍历目录下的所有图片（过滤非图片文件）
supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')  # 支持的图片格式
for filename in os.listdir(image_dir):
    # 跳过非图片文件
    if not filename.lower().endswith(supported_formats):
        print(f"跳过非图片文件：{filename}")
        continue
    
    # 拼接完整图片路径
    img_path = os.path.join(image_dir, filename)
    print('处理中: ', img_path)
    
    # 读取图片（mmcv.imread兼容MMDet 3.x）
    img = mmcv.imread(img_path)
    if img is None:
        print(f"警告：无法读取图片 {img_path}，跳过")
        continue
    
    # 关键：每张图片单独推理（原代码复用同一result的核心错误）
    result = inference_detector(model, img_path)
    
    # 拼接保存路径
    out_file = os.path.join(save_dir, filename)
    
    # 可视化并保存结果
    visualizer.add_datasample(
        name='result',
        image=img,
        data_sample=result,
        draw_gt=False,          # 无标注时设为False
        show=False,             # 批量处理不显示窗口，仅保存
        wait_time=0,
        out_file=out_file,      # 保存到指定路径
        pred_score_thr=score_thr     # 使用正确的参数名
    )

print(f"\n所有图片处理完成！结果已保存至：{os.path.abspath(save_dir)}")