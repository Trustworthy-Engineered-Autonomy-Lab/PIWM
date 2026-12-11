import numpy as np

lundar = np.load("visual_recon_eval/metrics.npz")

lundar_iou = float(np.mean(lundar["iou"]))
lundar_area = float(np.mean(lundar["area_change"]))
lundar_centroid = float(np.nanmean(lundar["centroid_shift"]))
lundar_bg_mae = float(np.mean(lundar["bg_mae"]))
lundar_bg_psnr = float(np.mean(lundar["bg_psnr"]))

# Previously measured on the intrinsic PIWM background-supervised VAE
piwm_iou = 0.4551
piwm_area = 13.93
piwm_centroid = 3.06

print()
print("=" * 76)
print("RECONSTRUCTION COMPARISON")
print("=" * 76)

print(f"{'Metric':<30}{'Intrinsic PIWM':>20}{'LundarLanderWM':>20}")
print("-" * 76)

print(f"{'Lander mask IoU':<30}{piwm_iou:>20.4f}{lundar_iou:>20.4f}")
print(f"{'Area change (%)':<30}{piwm_area:>20.2f}{lundar_area:>20.2f}")
print(f"{'Centroid shift (px)':<30}{piwm_centroid:>20.2f}{lundar_centroid:>20.2f}")

print("-" * 76)

print(f"{'Lundar background MAE':<30}{'-':>20}{lundar_bg_mae:>20.6f}")
print(f"{'Lundar background PSNR':<30}{'-':>20}{lundar_bg_psnr:>19.2f} dB")

print("=" * 76)

print()
print("NOTE:")
print("The two systems currently use different input resolutions / preprocessing.")
print("This comparison diagnoses reconstruction behavior; it is not yet a")
print("strictly controlled architecture benchmark.")
