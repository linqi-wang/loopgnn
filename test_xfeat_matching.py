import cv2
import torch
import numpy as np
from loopgnn.utils.keypoints import xFeatExtractor, LiftFeatExtractor

def test_xfeat_matching():
    # 图像路径
    img1_path = "/home/wxm/Loopgnn/data/HAUD/train/sequence_01/000005_cam0.png"
    img2_path = "/home/wxm/Loopgnn/data/HAUD/train/sequence_01/000007_cam0.png"

    # 1. 初始化提取器
    #extractor = xFeatExtractor(device="cuda", max_num_keypoints=4000)#, mode="semi-dense"
    extractor = LiftFeatExtractor(device="cuda", max_num_keypoints=4000)

    # 2. 提取特征
    print("提取特征点和描述子...")
    k1, d1 = extractor.forward(extractor.load_image(img1_path))
    k2, d2 = extractor.forward(extractor.load_image(img2_path))

    # 3. 转换为 numpy
    k1 = k1.detach().cpu().numpy()
    k2 = k2.detach().cpu().numpy()
    d1 = d1.detach().cpu().numpy().astype("float32")
    d2 = d2.detach().cpu().numpy().astype("float32")

    print(f"图像1: {len(k1)} 个关键点")
    print(f"图像2: {len(k2)} 个关键点")

    # 4. 特征匹配
    print("进行特征匹配...")
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(d1, d2, k=2)

    # 5. Lowe's ratio test 过滤
    good = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    good = sorted(good, key=lambda m: m.distance)#[:200]
    print(f"匹配后: {len(good)} 个好匹配")

    # 6. 加载图像用于绘制
    img1_cv = cv2.imread(img1_path)
    img2_cv = cv2.imread(img2_path)

    # 7. 转换关键点为 OpenCV 格式
    kp1_cv = [cv2.KeyPoint(x=float(x), y=float(y), size=3) for x, y in k1]
    kp2_cv = [cv2.KeyPoint(x=float(x), y=float(y), size=3) for x, y in k2]

    # 8. 绘制匹配结果
    print("绘制匹配结果...")
    out = cv2.drawMatches(
        img1_cv, kp1_cv,
        img2_cv, kp2_cv,
        good, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    #output_path = "/home/wxm/Loopgnn/xfeat_matches.png"
    output_path = "/home/wxm/Loopgnn/liftfeat_matches.png"
    cv2.imwrite(output_path, out)
    print(f"保存结果到: {output_path}")

    # 10. 统计信息
    print("\n=== 匹配统计 ===")
    print(f"总关键点对: {len(k1)} × {len(k2)}")
    print(f"KNN匹配数: {len(matches)}")
    print(f"通过ratio test: {len(good)}")
    print(f"匹配率: {len(good)/len(matches)*100:.2f}%" if matches else "无匹配")
    
    if good:
        distances = [m.distance for m in good]
        print(f"距离范围: {min(distances):.4f} - {max(distances):.4f}")
        print(f"平均距离: {np.mean(distances):.4f}")

if __name__ == "__main__":
    test_xfeat_matching()
