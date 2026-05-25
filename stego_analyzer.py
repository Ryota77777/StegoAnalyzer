import cv2
import numpy as np
import os
import glob
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

# ================== СТЕГО-ФУНКЦИИ ==================
def extract_bit_plane(img, k):
    bit_index = k-1
    bit_plane = (img >> bit_index) & 1
    return (bit_plane * 255).astype(np.uint8)

def embed_message(img, message_bits, k):
    """Внедряет биты сообщения в k-ю плоскость (k=1..8)"""
    h, w = img.shape
    total_pixels = h * w
    msg_bits = message_bits[:total_pixels]
    img_modified = img.copy()
    bit_index = k - 1
    
    # Плоская версия
    flat = img_modified.reshape(-1)
    msg_bits_np = np.array(msg_bits, dtype=np.uint8)
    
    # Маска для обнуления бита
    mask = 255 ^ (1 << bit_index)
    
    # Векторизованное внедрение (быстро и надежно)
    for i in range(len(msg_bits_np)):
        flat[i] = (flat[i] & mask) | (msg_bits_np[i] << bit_index)
    
    return img_modified, len(msg_bits)

def extract_message(img, total_bits, k):
    bit_index = k-1
    flat = img.flatten()
    return [(flat[i] >> bit_index) & 1 for i in range(total_bits)]

def text_to_bits(text):
    bytes_data = text.encode('utf-8')
    bits = []
    for b in bytes_data:
        for i in range(8):
            bits.append((b >> (7-i)) & 1)
    return bits

def bits_to_text(bits):
    bytes_data = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for j in range(8):
            if i+j < len(bits):
                byte = (byte << 1) | bits[i+j]
        bytes_data.append(byte)
    return bytes_data.decode('utf-8', errors='ignore')

def calculate_metrics(original, stego):
    """Расчет MSE, PSNR (вручную), SSIM"""
    orig = original.astype(np.float64)
    steg = stego.astype(np.float64)
    
    mse = np.mean((orig - steg) ** 2)
    
    if mse == 0:
        psnr_val = 100.0  
    else:
        psnr_val = 10 * np.log10((255.0 ** 2) / mse)
    
    ssim_val = ssim(original, stego, data_range=255)
    
    return mse, psnr_val, ssim_val

def bit_plane_variance(img, k):
    bit_index = k-1
    bit_plane = (img >> bit_index) & 1
    return np.var(bit_plane)

# ================== ОБРАБОТКА НАБОРА ==================
def process_dataset(folder_path, dataset_name, message_bits, ks=[1,2,3]):
    extensions = ['*.bmp', '*.BMP', '*.png', '*.PNG', '*.pgm', '*.tif', '*.jpg']
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
    
    files = sorted(files)[:100]
    print(f"\n{dataset_name}: найдено {len(files)} изображений")
    
    results = []
    
    # Флаг для диагностики (только первый файл)
    diagnostics_done = False
    
    for file_idx, filepath in enumerate(files):
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  Пропуск: не удалось прочитать {filepath}")
            continue
        
        original_shape = img.shape
        if img.shape[0] != 512 or img.shape[1] != 512:
            img = cv2.resize(img, (512, 512))
        
        # ========== ДИАГНОСТИКА (только для первого файла) ==========
        if not diagnostics_done:
            print(f"\n  [ДИАГНОСТИКА] Первое изображение: {os.path.basename(filepath)}")
            print(f"    Исходный размер: {original_shape}")
            print(f"    После ресайза: {img.shape}")
            print(f"    Тип данных: {img.dtype}")
            print(f"    Уникальных значений: {len(np.unique(img))}")
            print(f"    Минимум/максимум: {img.min()}/{img.max()}")
            print(f"    Длина message_bits: {len(message_bits)}")
            print(f"    Первые 20 бит сообщения: {message_bits[:20]}")
            print(f"    Сумма первых 20 бит: {sum(message_bits[:20])} (если 0 -> все нули)")
            diagnostics_done = True
        # ===========================================================
        
        for k in ks:
            stego, bits_written = embed_message(img.copy(), message_bits, k)
            
            # ========== ДИАГНОСТИКА ВНУТРИ ЦИКЛА ==========
            if file_idx == 0:  # только для первого файла
                diff = np.abs(img.astype(np.int16) - stego.astype(np.int16))
                max_diff = diff.max()
                nonzero_pixels = np.count_nonzero(diff)
                print(f"\n    [k={k}] bits_written = {bits_written}")
                print(f"    max diff = {max_diff}, ненулевых пикселей = {nonzero_pixels}")
                
                if max_diff == 0:
                    print(f"    КРИТИЧЕСКАЯ ОШИБКА: внедрение не меняет изображение!")
                
                # Проверяем первые 10 пикселей
                print(f"    Первые 10 пикселей (оригинал): {img.flatten()[:10]}")
                print(f"    Первые 10 пикселей (стего):    {stego.flatten()[:10]}")
            # =============================================
            
            mse, psnr_val, ssim_val = calculate_metrics(img, stego)
            var_before = bit_plane_variance(img, k)
            var_after = bit_plane_variance(stego, k)
            
            results.append({
                'dataset': dataset_name,
                'file': os.path.basename(filepath),
                'k': k,
                'psnr': psnr_val,
                'ssim': ssim_val,
                'mse': mse,
                'bitplane_var_before': var_before,
                'bitplane_var_after': var_after,
                'bits_written': bits_written
            })
        
        if (file_idx+1) % 20 == 0:
            print(f"  Обработано {file_idx+1}/{len(files)}")
    
    return pd.DataFrame(results)

# ================== ДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ ==================
def confidence_interval(data, alpha=0.05):
    mean = np.mean(data)
    sem = stats.sem(data)
    ci = stats.t.interval(1-alpha, len(data)-1, loc=mean, scale=sem)
    return mean, ci[0], ci[1]

def print_ci_table(df, metric='psnr'):
    print(f"\n{'='*70}")
    print(f"Доверительные интервалы (α=0.05) для {metric.upper()}")
    print(f"{'Dataset':<20} {'k':<5} {'Среднее':<10} {'Нижняя гр.':<12} {'Верхняя гр.':<12}")
    print(f"{'-'*70}")
    
    for dataset in df['dataset'].unique():
        for k in sorted(df['k'].unique()):
            subset = df[(df['dataset']==dataset) & (df['k']==k)]
            values = subset[metric].values
            if len(values) > 0:
                mean, lo, hi = confidence_interval(values)
                print(f"{dataset:<20} {k:<5} {mean:<10.3f} {lo:<12.3f} {hi:<12.3f}")
    print(f"{'='*70}")

def plot_ci_comparison(df, metric='psnr', title=None):
    datasets = df['dataset'].unique()
    ks = sorted(df['k'].unique())
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(datasets))
    width = 0.25
    
    colors = ['blue', 'green', 'red']
    for idx, k in enumerate(ks):
        means = []
        errors = []
        for ds in datasets:
            subset = df[(df['dataset']==ds) & (df['k']==k)]
            values = subset[metric].values
            if len(values) > 0:
                mean, lo, hi = confidence_interval(values)
                means.append(mean)
                errors.append([mean-lo, hi-mean])
            else:
                means.append(0)
                errors.append([0,0])
        
        ax.bar(x + idx*width, means, width, label=f'k={k}', 
               color=colors[idx], yerr=np.array(errors).T, capsize=3)
    
    ax.set_xlabel('Тип контейнера')
    ax.set_ylabel(metric.upper())
    ax.set_title(title or f'Сравнение {metric.upper()} с доверительными интервалами (α=0.05)')
    ax.set_xticks(x + width)
    ax.set_xticklabels(datasets)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'ci_{metric}.png', dpi=150)
    plt.show()

# ================== ВИЗУАЛИЗАЦИЯ ==================
def demonstrate_samples(folder_path, dataset_name, num_samples=5):
    files = []
    for ext in ['*.bmp', '*.png', '*.pgm']:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
    files = sorted(files)[:num_samples]
    
    print(f"\n=== Демонстрация {dataset_name} ===")
    for filepath in files:
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape[0] != 512 or img.shape[1] != 512:
            img = cv2.resize(img, (512, 512))
        
        print(f"  {os.path.basename(filepath)}:")
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(f'{dataset_name} - {os.path.basename(filepath)}')
        
        for k in range(1, 9):
            row = (k-1)//4
            col = (k-1)%4
            plane = extract_bit_plane(img, k)
            axes[row, col].imshow(plane, cmap='gray')
            axes[row, col].set_title(f'k={k}')
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{dataset_name}_{os.path.basename(filepath)}_bitplanes.png', dpi=100)
        plt.close()

# ================== ГЛАВНАЯ ==================
def main():
    print("Создание тестового сообщения 30 КБ...")
    test_text = "СТЕГАНОГРАФИЧЕСКОЕ_СООБЩЕНИЕ_30KB_" * 1000
    test_text = test_text[:30000]
    message_bits = text_to_bits(test_text)
    print(f"Сообщение: {len(message_bits)} бит (~{len(message_bits)//8} байт)")
    
    # ========== ДИАГНОСТИКА СООБЩЕНИЯ ==========
    print(f"\n[ДИАГНОСТИКА СООБЩЕНИЯ]")
    print(f"  Длина в битах: {len(message_bits)}")
    print(f"  Первые 50 бит: {message_bits[:50]}")
    print(f"  Единиц в первых 100 битах: {sum(message_bits[:100])}")
    print(f"  Нулей в первых 100 битах: {100 - sum(message_bits[:100])}")
    if sum(message_bits[:100]) == 0:
        print("  ПРОБЛЕМА: все биты нулевые!")
    else:
        print("  OK: биты ненулевые")
    # ==========================================
    
    datasets = {
        'BOSSbase': r'C:\Users\slavk\Desktop\Steg\BOSS_1.01',
        'Medical': r'C:\Users\slavk\Desktop\Steg\medical',
        'Other': r'C:\Users\slavk\Desktop\Steg\other'
    }
    
    all_results = []
    for name, path in datasets.items():
        if os.path.exists(path):
            df = process_dataset(path, name, message_bits, ks=[1,2,3])
            all_results.append(df)
        else:
            print(f"Папка не найдена: {path}")
    
    if not all_results:
        print("Нет доступных наборов!")
        return
    
    results_df = pd.concat(all_results, ignore_index=True)
    results_df.to_csv('stego_results_full.csv', index=False)
    print(f"\nРезультаты сохранены в stego_results_full.csv")
    
    print_ci_table(results_df, 'psnr')
    plot_ci_comparison(results_df, 'psnr', 'Сравнение PSNR с доверительными интервалами (α=0.05)')
    
    print_ci_table(results_df, 'bitplane_var_before')
    plot_ci_comparison(results_df, 'bitplane_var_before', 'Дисперсия младших битов до внедрения')
    
    for name, path in datasets.items():
        if os.path.exists(path):
            demonstrate_samples(path, name, num_samples=5)
    
    print("\n" + "="*70)
    print("ИТОГОВЫЕ ВЫВОДЫ:")
    print("="*70)
    for dataset in results_df['dataset'].unique():
        print(f"\n{dataset}:")
        for k in [1,2,3]:
            subset = results_df[(results_df['dataset']==dataset) & (results_df['k']==k)]
            psnr_mean = subset['psnr'].mean()
            psnr_std = subset['psnr'].std()
            var_mean = subset['bitplane_var_before'].mean()
            print(f"  k={k}: PSNR = {psnr_mean:.2f} ± {psnr_std:.2f} dB, дисперсия бит.пл. = {var_mean:.4f}")

if __name__ == "__main__":
    main()