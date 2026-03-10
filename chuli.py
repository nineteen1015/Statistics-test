import matplotlib
matplotlib.use('TkAgg')  # 必须在其他 matplotlib 导入前设置

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern
from sklearn.decomposition import PCA

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def preprocess_features(img_path):
    # 读取图像
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 创建画布
    plt.figure(figsize=(20, 15))

    # 1. 颜色特征（HSV+PCA）
    plt.subplot(2, 3, 1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pca = PCA(n_components=3)
    hsv_pca = pca.fit_transform(hsv.reshape(-1, 3)).reshape(hsv.shape)
    plt.imshow(hsv_pca.astype(np.uint8))
    plt.title('颜色特征（HSV PCA）')

    # 2. 纹理特征（LBP改进版）
    plt.subplot(2, 3, 2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 计算局部二值模式
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    plt.imshow(lbp, cmap='jet')
    plt.title('纹理特征（LBP模式）')
    plt.colorbar()

    # 3. 边缘特征（Canny）
    plt.subplot(2, 3, 3)
    edges = cv2.Canny(gray, 100, 200)
    plt.imshow(edges, cmap='gray')
    plt.title('边缘特征（Canny）')

    # 4. 亮度特征
    plt.subplot(2, 3, 4)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    plt.plot(hist)
    plt.title('亮度直方图')

    # 5. 形态学梯度特征
    plt.subplot(2, 3, 5)
    kernel = np.ones((5, 5), np.uint8)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    plt.imshow(gradient, cmap='gray')
    plt.title(f'形态学梯度（均值={np.mean(gradient):.1f}）')

    plt.tight_layout()
    plt.savefig('预处理特征图.jpg')
    plt.show()
def weather_simulation(img_path):
    img = cv2.imread(img_path)

    # 雨天效果
    rain = np.zeros_like(img)
    rows, cols = img.shape[:2]
    for _ in range(2000):  # 添加雨滴
        x, y = np.random.randint(0, cols), np.random.randint(0, rows)
        cv2.line(rain, (x, y), (x + 3, y + 20), (200, 200, 200), 1)
    rainy_img = cv2.addWeighted(img, 0.7, rain, 0.3, 0)
    cv2.imwrite('雨天_图片.jpg', rainy_img)

    # 雾天效果
    fog = cv2.GaussianBlur(img, (15, 15), 20)
    foggy_img = cv2.addWeighted(img, 0.5, fog, 0.5, 0)
    cv2.imwrite('雾天_图片.jpg', foggy_img)

    # 强光效果
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.5, 0, 255)  # 提高亮度
    sunny_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.imwrite('强光_图片.jpg', sunny_img)


# 使用示例

if __name__ == "__main__":
    img_path = "p.jpg"  # 输入图片路径

    # 特征预处理可视化
    preprocess_features(img_path)

    # 天气模拟增强
    weather_simulation(img_path)