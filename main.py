# Gerekli kütüphaneleri yükleme
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import cv2
from ultralytics import YOLO
from IPython.display import Image, display
import os
from pathlib import Path

# 1. MODELİ YÜKLEME
model_path = "best.pt"  # Eğitilmiş model dosyanızın yolu
model = YOLO(model_path)

# 2. TEST GÖRÜNTÜLERİNİN YOLU
test_images_path = "test_images"  # Test görüntülerinin bulunduğu klasör

# 3. TAHMİN YAPMA
print("🔍 Tahmin yapılıyor...")
results = model.predict(
    source=test_images_path,
    conf=0.5,        # Confidence threshold
    iou=0.45,        # IOU threshold
    save=True,       # Görüntüleri kaydet
    save_txt=True,   # TXT dosyalarını kaydet
    save_conf=True,  # Confidence değerlerini kaydet
    project="test_results",
    name="predictions",
    exist_ok=True
)

print("✅ Tahmin tamamlandı!")

# 4. PERFORMANS METRİKLERİNİ GÖSTERME
print("\n📊 PERFORMANS METRİKLERİ:")
print("=" * 40)

# Modelin metriklerine erişim
if hasattr(model, 'metrics'):
    metrics = model.metrics
    print(f"mAP50: {metrics.get('map50', 'N/A'):.3f}")
    print(f"mAP50-95: {metrics.get('map', 'N/A'):.3f}")
    print(f"Precision: {metrics.get('precision', 'N/A'):.3f}")
    print(f"Recall: {metrics.get('recall', 'N/A'):.3f}")

# 5. TAHMİN SONUÇLARINI ANALİZ ETME
def analyze_predictions(results):
    """Tahmin sonuçlarını analiz eder"""
    
    print("\n🔍 TAHMİN ANALİZİ:")
    print("=" * 40)
    
    total_detections = 0
    confidence_scores = []
    class_distribution = {}
    
    for result in results:
        if result.boxes is not None:
            num_detections = len(result.boxes)
            total_detections += num_detections
            
            # Confidence skorlarını topla
            if hasattr(result.boxes, 'conf'):
                confidence_scores.extend(result.boxes.conf.cpu().numpy())
            
            # Sınıf dağılımını hesapla
            if hasattr(result.boxes, 'cls'):
                classes = result.boxes.cls.cpu().numpy()
                for cls in classes:
                    class_name = f"Class_{int(cls)}"
                    class_distribution[class_name] = class_distribution.get(class_name, 0) + 1
    
    print(f"Toplam Tespit Sayısı: {total_detections}")
    
    if confidence_scores:
        print(f"Ortalama Confidence: {np.mean(confidence_scores):.3f}")
        print(f"Max Confidence: {np.max(confidence_scores):.3f}")
        print(f"Min Confidence: {np.min(confidence_scores):.3f}")
    
    print(f"\nSınıf Dağılımı:")
    for cls, count in class_distribution.items():
        print(f"  {cls}: {count} tespit")

# Analizi çalıştır
analyze_predictions(results)

# 6. ÖRNEK TAHMİN GÖRÜNTÜLERİNİ GÖSTERME
def show_sample_predictions(results_path="test_results/predictions", num_samples=3):
    """Örnek tahmin görüntülerini gösterir"""
    
    print(f"\n🖼️  ÖRNEK TAHMİN GÖRÜNTÜLERİ ({num_samples} adet):")
    print("=" * 50)
    
    pred_path = Path(results_path)
    if pred_path.exists():
        image_files = list(pred_path.glob("*.jpg")) + list(pred_path.glob("*.png"))
        
        for i, img_path in enumerate(image_files[:num_samples]):
            if i >= num_samples:
                break
            print(f"\nGörüntü {i+1}: {img_path.name}")
            display(Image(filename=str(img_path), width=600))
    else:
        print("Tahmin klasörü bulunamadı!")

# Örnek görüntüleri göster
show_sample_predictions()

# 7. DETAYLI İSTATİSTİKLER
def detailed_statistics(results):
    """Detaylı istatistikler oluşturur"""
    
    print("\n📈 DETAYLI İSTATİSTİKLER:")
    print("=" * 40)
    
    all_confidences = []
    all_classes = []
    
    for result in results:
        if result.boxes is not None:
            if hasattr(result.boxes, 'conf'):
                all_confidences.extend(result.boxes.conf.cpu().numpy())
            if hasattr(result.boxes, 'cls'):
                all_classes.extend(result.boxes.cls.cpu().numpy())
    
    if all_confidences:
        print(f"Confidence Dağılımı:")
        print(f"  Ortalama: {np.mean(all_confidences):.3f}")
        print(f"  Standart Sapma: {np.std(all_confidences):.3f}")
        print(f"  Medyan: {np.median(all_confidences):.3f}")
    
    if all_classes:
        unique_classes, counts = np.unique(all_classes, return_counts=True)
        print(f"\nSınıf Bazlı Tespit Sayıları:")
        for cls, count in zip(unique_classes, counts):
            print(f"  Class {int(cls)}: {count} tespit")

# Detaylı istatistikleri göster
detailed_statistics(results)

# 8. PERFORMANS RAPORU OLUŞTURMA
def create_performance_report(results, output_file="performance_report.txt"):
    """Performans raporu oluşturur"""
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("YOLOv8 MODEL PERFORMANS RAPORU\n")
        f.write("=" * 40 + "\n\n")
        
        total_detections = 0
        confidences = []
        
        for i, result in enumerate(results):
            f.write(f"Görüntü {i+1}:\n")
            if result.boxes is not None:
                num_detections = len(result.boxes)
                total_detections += num_detections
                f.write(f"  Tespit Sayısı: {num_detections}\n")
                
                if hasattr(result.boxes, 'conf'):
                    confs = result.boxes.conf.cpu().numpy()
                    confidences.extend(confs)
                    if len(confs) > 0:
                        f.write(f"  Ortalama Confidence: {np.mean(confs):.3f}\n")
            
            f.write("\n")
        
        f.write(f"TOPLAM İSTATİSTİKLER:\n")
        f.write(f"Toplam Tespit Sayısı: {total_detections}\n")
        if confidences:
            f.write(f"Genel Ortalama Confidence: {np.mean(confidences):.3f}\n")
            f.write(f"En Yüksek Confidence: {np.max(confidences):.3f}\n")
            f.write(f"En Düşük Confidence: {np.min(confidences):.3f}\n")
    
    print(f"✅ Performans raporu oluşturuldu: {output_file}")

# Performans raporu oluştur
create_performance_report(results)

print("\n🎯 TEST VE ANALİZ TAMAMLANDI!")
print("Tüm sonuçlar 'test_results' klasöründe kaydedildi.")
