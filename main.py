import cv2
import numpy as np
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from tqdm import tqdm
from pathlib import Path


def calculate_psnr_from_mse(mse, max_pixel_value=255.0):
    """MSEからPSNRを計算"""
    if mse == 0:
        return float("inf")
    return 20 * np.log10(max_pixel_value / np.sqrt(mse))


def ssim_gpu(img1, img2, window_size=11, K1=0.01, K2=0.03, L=255):
    """
    GPU上でSSIMを計算

    Parameters:
    img1, img2: PyTorchテンソル (B, H, W) or (H, W)
    window_size: ガウシアンウィンドウのサイズ
    """
    if img1.dim() == 2:
        img1 = img1.unsqueeze(0).unsqueeze(0)
        img2 = img2.unsqueeze(0).unsqueeze(0)
    elif img1.dim() == 3:
        img1 = img1.unsqueeze(1)
        img2 = img2.unsqueeze(1)

    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    # ガウシアンウィンドウを作成
    sigma = 1.5
    gauss = torch.Tensor(
        [
            np.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    )
    gauss = gauss / gauss.sum()

    # 2Dウィンドウを作成
    window = gauss.unsqueeze(1) * gauss.unsqueeze(0)
    window = window.unsqueeze(0).unsqueeze(0).to(img1.device)

    # 平均を計算
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=1)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=1)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    # 分散と共分散を計算
    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=1) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=1) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=1) - mu1_mu2
    )

    # SSIMを計算
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    return ssim_map.mean(dim=(1, 2, 3))


class VideoFrameReader:
    """動画フレームを効率的に読み込むクラス"""

    def __init__(self, video_path, start_frame=0, end_frame=None):
        self.cap = cv2.VideoCapture(video_path)
        self.start_frame = start_frame
        self.end_frame = (
            end_frame if end_frame else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        )
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    def read_batch(self, batch_size):
        """複数フレームを一度に読み込む"""
        frames = []
        for _ in range(batch_size):
            if self.cap.get(cv2.CAP_PROP_POS_FRAMES) >= self.end_frame:
                break
            ret, frame = self.cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
        return frames

    def __del__(self):
        self.cap.release()


def process_video_chunk_full_gpu(args):
    """
    完全GPU実装版のフレームチャンク処理

    Parameters:
    args: (開始フレーム, 終了フレーム, ビデオ1のパス, ビデオ2のパス, バッチサイズ, デバイスID)
    """
    start_frame, end_frame, video1_path, video2_path, batch_size, device_id = args

    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")

    reader1 = VideoFrameReader(video1_path, start_frame, end_frame)
    reader2 = VideoFrameReader(video2_path, start_frame, end_frame)

    chunk_metrics = {"psnr": [], "ssim": [], "mse": []}

    try:
        while True:
            # バッチ読み込み
            frames1 = reader1.read_batch(batch_size)
            frames2 = reader2.read_batch(batch_size)

            if not frames1 or not frames2:
                break

            # バッチサイズを揃える
            min_len = min(len(frames1), len(frames2))
            frames1 = frames1[:min_len]
            frames2 = frames2[:min_len]

            # NumPy配列に変換してGPUに転送
            batch1 = torch.from_numpy(np.stack(frames1)).float().to(device)
            batch2 = torch.from_numpy(np.stack(frames2)).float().to(device)

            # MSEを計算
            mse_batch = torch.mean((batch1 - batch2) ** 2, dim=(1, 2)).cpu().numpy()

            # PSNRを計算
            psnr_batch = [calculate_psnr_from_mse(mse) for mse in mse_batch]

            # SSIMをGPU上で計算
            ssim_batch = ssim_gpu(batch1, batch2).cpu().numpy()

            # メトリクスに追加
            chunk_metrics["mse"].extend(mse_batch.tolist())
            chunk_metrics["psnr"].extend(psnr_batch)
            chunk_metrics["ssim"].extend(ssim_batch.tolist())

    except Exception as e:
        print(f"Error processing chunk {start_frame}-{end_frame}: {e}")

    return chunk_metrics


def compare_videos_full_gpu(video1_path, video2_path, num_workers=4, batch_size=64):
    """
    完全GPU実装版の動画比較

    Parameters:
    video1_path: 動画1のパス
    video2_path: 動画2のパス
    num_workers: 並列処理のワーカー数（スレッド数）
    batch_size: GPUバッチ処理のサイズ
    """
    if not torch.cuda.is_available():
        raise RuntimeError("このスクリプトにはCUDA対応GPUが必要です")

    # 動画の情報を取得
    cap1 = cv2.VideoCapture(video1_path)
    total_frames = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    cap1.release()

    num_gpus = torch.cuda.device_count()

    print(f"総フレーム数: {total_frames}")
    print(f"ワーカー数（スレッド）: {num_workers}")
    print(f"バッチサイズ: {batch_size}")
    print(f"利用可能なGPU数: {num_gpus}")

    # チャンクを作成（複数GPUに分散）
    chunk_size = total_frames // num_workers
    chunks = []

    for i in range(num_workers):
        start_frame = i * chunk_size
        end_frame = (i + 1) * chunk_size if i < num_workers - 1 else total_frames
        device_id = i % num_gpus  # GPUをラウンドロビンで割り当て
        chunks.append(
            (start_frame, end_frame, video1_path, video2_path, batch_size, device_id)
        )

    # 並列処理（スレッドプール使用）
    all_metrics = {"psnr": [], "ssim": [], "mse": []}

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(process_video_chunk_full_gpu, chunk) for chunk in chunks
        ]

        for future in tqdm(as_completed(futures), total=len(futures), desc="処理中"):
            try:
                chunk_metrics = future.result()
                all_metrics["psnr"].extend(chunk_metrics["psnr"])
                all_metrics["ssim"].extend(chunk_metrics["ssim"])
                all_metrics["mse"].extend(chunk_metrics["mse"])
            except Exception as e:
                print(f"チャンク処理エラー: {e}")

    # 統計情報を計算
    results = {
        "psnr": {
            "mean": np.mean(all_metrics["psnr"]),
            "std": np.std(all_metrics["psnr"]),
            "min": np.min(all_metrics["psnr"]),
            "max": np.max(all_metrics["psnr"]),
        },
        "ssim": {
            "mean": np.mean(all_metrics["ssim"]),
            "std": np.std(all_metrics["ssim"]),
            "min": np.min(all_metrics["ssim"]),
            "max": np.max(all_metrics["ssim"]),
        },
        "mse": {
            "mean": np.mean(all_metrics["mse"]),
            "std": np.std(all_metrics["mse"]),
            "min": np.min(all_metrics["mse"]),
            "max": np.max(all_metrics["mse"]),
        },
    }

    return results, all_metrics


def main():
    parser = argparse.ArgumentParser(
        description="動画の画質比較ツール（完全GPU実装版）"
    )
    parser.add_argument("video1", help="比較する動画1のパス")
    parser.add_argument("video2", help="比較する動画2のパス")
    parser.add_argument("--workers", type=int, default=4, help="並列処理のワーカー数")
    parser.add_argument("--batch-size", type=int, default=8, help="GPUバッチサイズ")

    args = parser.parse_args()

    video1_path = Path(args.video1)
    video2_path = Path(args.video2)

    if not video1_path.exists() and not video2_path.exists():
        raise FileNotFoundError

    results, all_metrics = compare_videos_full_gpu(
        args.video1, args.video2, num_workers=args.workers, batch_size=args.batch_size
    )

    print("\n=== 比較結果 ===")
    print(
        f"PSNR: 平均={results['psnr']['mean']:.2f}, 標準偏差={results['psnr']['std']:.2f}, "
        f"最小={results['psnr']['min']:.2f}, 最大={results['psnr']['max']:.2f}"
    )
    print(
        f"SSIM: 平均={results['ssim']['mean']:.4f}, 標準偏差={results['ssim']['std']:.4f}, "
        f"最小={results['ssim']['min']:.4f}, 最大={results['ssim']['max']:.4f}"
    )
    print(
        f"MSE: 平均={results['mse']['mean']:.2f}, 標準偏差={results['mse']['std']:.2f}, "
        f"最小={results['mse']['min']:.2f}, 最大={results['mse']['max']:.2f}"
    )


if __name__ == "__main__":
    main()
