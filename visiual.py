import matplotlib.pyplot as plt
import numpy as np

def plot_spectrum(sample_spectrum, wavelength_start=400, wavelength_end=1000, title="Average Reflectance Spectrum"):
    """
    绘制光谱曲线图

    参数:
    ----------
    sample_spectrum : np.ndarray
        一维光谱向量 (形状: [B,])
    wavelength_start : float
        波长起始值 (nm)
    wavelength_end : float
        波长结束值 (nm)
    title : str
        图像标题

    返回:
    ----------
    None
    """
    # 检查输入
    if not isinstance(sample_spectrum, np.ndarray):
        sample_spectrum = np.array(sample_spectrum)
    B = len(sample_spectrum)

    # 构造波长坐标
    wavelengths = np.linspace(wavelength_start, wavelength_end, B)

    # 绘制曲线
    plt.figure(figsize=(8, 5))
    plt.plot(wavelengths, sample_spectrum, color='red', linewidth=2)
    plt.title(title)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
