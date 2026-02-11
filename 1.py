import mmcv
import numpy as np

# 读取您的 Info 文件
# 如果您的文件名不是这个，请修改路径
pkl_path = '/root/autodl-tmp/FOD/data/osdar23_infos_train.pkl'
print(f"Loading {pkl_path}...")
data = mmcv.load(pkl_path)

# [核心修复] 自动判断是 List 还是 Dict
if isinstance(data, list):
    infos = data
    print("✅ Detected format: List (Direct)")
elif isinstance(data, dict) and 'infos' in data:
    infos = data['infos']
    print("✅ Detected format: Dict (Wrapped)")
else:
    raise TypeError(f"Unknown pkl format. Type: {type(data)}")

# 取第一个样本
info = infos[0]

print("-" * 30)
print(f"Sample ID: {info.get('sample_idx', 'Unknown')}")
print(f"Lidar Path: {info.get('lidar_path', 'Unknown')}")

# 检查 GT Boxes
# 注意：不同生成方式，key 可能是 'gt_boxes' 也可能是 'annos'
if 'gt_boxes' in info:
    boxes = info['gt_boxes']
    names = info['gt_names']
    print(f"\n🔍 [GT Check - gt_boxes]")
    print(f"Num GT: {len(boxes)}")
    if len(boxes) > 0:
        print(f"First Box (x,y,z,dx,dy,dz,rot): \n{boxes[0]}")
        print(f"First Name: '{names[0]}'")
        
        # 检查是否在范围内 (204.8m)
        x, y = boxes[0][0], boxes[0][1]
        in_range = (0 < x < 204.8) and (-44.8 < y < 44.8)
        print(f"Is inside [0, 204.8] x [-44.8, 44.8]? {'✅ YES' if in_range else '❌ NO'}")

elif 'annos' in info:
    # 有些旧版本 mmdet3d 把信息放在 'annos' 里
    annos = info['annos']
    print(f"\n🔍 [GT Check - annos]")
    if 'name' in annos:
        print(f"First Name: '{annos['name'][0]}'")
    if 'gt_bboxes_3d' in annos:
        print(f"First Box: {annos['gt_bboxes_3d'][0]}")
        x = annos['gt_bboxes_3d'][0][0]
        y = annos['gt_bboxes_3d'][0][1]
        in_range = (0 < x < 204.8) and (-44.8 < y < 44.8)
        print(f"Is inside range? {'✅ YES' if in_range else '❌ NO'}")
else:
    print("\n❌ No 'gt_boxes' or 'annos' found! Check keys:")
    print(info.keys())

print("-" * 30)