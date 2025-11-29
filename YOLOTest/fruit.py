_base_ = ['yolov3_mobilenetv2_8xb24-ms-416-300e_coco.py']
#继承该配置文件

train_dataloader = dict(
    dataset=dict(
        data_root='data/fruit/',
        ann_file='train.json',
        img_prefix='train/',
    )
)