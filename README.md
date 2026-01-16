#  Kişiselleştirilmiş Recovery ve Antrenman Zekâsı

Bu proje, kaggledan alınan 100.000+ günlük sağlık ve aktivite kaydı üzerinden çalışan, uçtan uca bir makine öğrenmesi karar sistemidir. Amaç yalnızca bir recovery skoru tahmin etmek değil; kullanıcının o gün ne kadar yüklenmesinin güvenli olduğu konusunda anlamlı ve gerçekçi kararlar üretmektir.

*** Proje, sağlık verisinin doğası gereği kişiye özgü ve dengesiz olduğunu kabul ederek tasarlanmıştır. Bu nedenle odak noktası “en yüksek doğruluk” değil, doğru riski doğru zamanda yakalamak olmuştur. ***

##  Veri Seti 

https://www.kaggle.com/datasets/likithagedipudi/whoop-fitness-dataset

## 🎯 Ele Alınan Sorular

Çalışma üç temel soruya odaklanır:

Recovery skorunu sayısal olarak tahmin edebilir miyiz?
Bu skoru antrenman kararlarına uygun bölgelere (Green / Yellow / Red) ayırabilir miyiz?
En önemlisi, kullanıcının o gün antrenman yapmasının riskli olup olmadığını güvenilir şekilde tespit edebilir miyiz?

Bu sorular, gerçek giyilebilir ürünlerin izlediği karar zinciriyle uyumludur: tahmin → sınıflandırma → koruma.

##  İlk Yaklaşım ve Tespit Edilen Sorun

Başlangıçta recovery zone problemi tek bir çok sınıflı model ile ele alındı. Yüzeysel olarak sonuçlar makul görünse de detaylı incelemede ciddi bir sorun ortaya çıktı: Red günler neredeyse hiç yakalanamıyordu. Bunun temel sebebi, Red sınıfının veri setinde çok nadir olmasıydı.

Bu noktada şu fark edildi: Sağlık ve risk odaklı problemler için ortalama doğruluk yeterli değildir. Nadir ama kritik durumları kaçırmak, modelin pratikte işe yaramaz hale gelmesine neden olur. Sorun modelin ayarlarında değil, problemin yanlış formüle edilmesindeydi.

##  Mimari Değişiklik: İki Aşamalı Karar Sistemi

Bu nedenle sistem iki aşamalı bir yapıya dönüştürüldü.

İlk aşamada, problem ikili risk algılama olarak yeniden tanımlandı: “Bugün yüksek risk var mı, yok mu?” Red günleri kaçırmamak öncelik haline getirildi ve cost-sensitive XGBoost kullanıldı. Model karar üretmez; olasılık üretir. Karar eşiği ise Precision–Recall eğrileri üzerinden, veriye dayalı şekilde seçilir. Böylece manuel if/else kurallarından kaçınılır.

İkinci aşama yalnızca riskli olmayan günlerde devreye girer. Bu aşamada Green ve Yellow günler ayrıştırılarak, kullanıcının o gün ne kadar yüklenebileceği belirlenir. Bu ayrım, risk algılama ile performans optimizasyonunun birbirine karışmasını engeller.

Bu nedenle proje, tek bir modelle her şeyi çözmeye çalışmak yerine, her adımı kendi amacı doğrultusunda optimize eden bir sistem olarak kurgulanmıştır.

## 🏁 Sonuç

Bu çalışma, basit bir makine öğrenmesi denemesinden ziyade, sağlık verisinin gerçek dünyadaki kısıtlarını dikkate alan ürün odaklı bir karar destek sistemi ortaya koyar. Amaç en yüksek metriği elde etmek değil, kullanıcıyı yanlış yönlendirmemek ve riskli durumları zamanında yakalamaktır.


## Oluşturulan bazı görseller 

#  Kişiselleştirilmiş Recovery ve Antrenman Zekâsı

Bu proje, kaggledan alınan 100.000+ günlük sağlık ve aktivite kaydı üzerinden çalışan, uçtan uca bir makine öğrenmesi karar sistemidir. Amaç yalnızca bir recovery skoru tahmin etmek değil; kullanıcının o gün ne kadar yüklenmesinin güvenli olduğu konusunda anlamlı ve gerçekçi kararlar üretmektir.

*** Proje, sağlık verisinin doğası gereği kişiye özgü ve dengesiz olduğunu kabul ederek tasarlanmıştır. Bu nedenle odak noktası “en yüksek doğruluk” değil, doğru riski doğru zamanda yakalamak olmuştur. ***

##  Veri Seti 

https://www.kaggle.com/datasets/likithagedipudi/whoop-fitness-dataset

## 🎯 Ele Alınan Sorular

Çalışma üç temel soruya odaklanır:

Recovery skorunu sayısal olarak tahmin edebilir miyiz?
Bu skoru antrenman kararlarına uygun bölgelere (Green / Yellow / Red) ayırabilir miyiz?
En önemlisi, kullanıcının o gün antrenman yapmasının riskli olup olmadığını güvenilir şekilde tespit edebilir miyiz?

Bu sorular, gerçek giyilebilir ürünlerin izlediği karar zinciriyle uyumludur: tahmin → sınıflandırma → koruma.

##  İlk Yaklaşım ve Tespit Edilen Sorun

Başlangıçta recovery zone problemi tek bir çok sınıflı model ile ele alındı. Yüzeysel olarak sonuçlar makul görünse de detaylı incelemede ciddi bir sorun ortaya çıktı: Red günler neredeyse hiç yakalanamıyordu. Bunun temel sebebi, Red sınıfının veri setinde çok nadir olmasıydı.

Bu noktada şu fark edildi: Sağlık ve risk odaklı problemler için ortalama doğruluk yeterli değildir. Nadir ama kritik durumları kaçırmak, modelin pratikte işe yaramaz hale gelmesine neden olur. Sorun modelin ayarlarında değil, problemin yanlış formüle edilmesindeydi.

##  Mimari Değişiklik: İki Aşamalı Karar Sistemi

İlk aşamada, problem ikili risk algılama olarak yeniden tanımlandı: “Bugün yüksek risk var mı, yok mu?” Red günleri kaçırmamak öncelik haline getirildi ve cost-sensitive XGBoost kullanıldı. Model karar üretmez; olasılık üretir. Karar eşiği ise Precision–Recall eğrileri üzerinden, veriye dayalı şekilde seçilir. Böylece manuel if/else kurallarından kaçınılır.

İkinci aşama yalnızca riskli olmayan günlerde devreye girer. Bu aşamada Green ve Yellow günler ayrıştırılarak, kullanıcının o gün ne kadar yüklenebileceği belirlenir. Bu ayrım, risk algılama ile performans optimizasyonunun birbirine karışmasını engeller.

Bu nedenle proje, tek bir modelle her şeyi çözmeye çalışmak yerine, her adımı kendi amacı doğrultusunda optimize eden bir sistem olarak kurgulanmıştır.

## 🏁 Sonuç

Bu çalışma, basit bir makine öğrenmesi denemesinden ziyade, sağlık verisinin gerçek dünyadaki kısıtlarını dikkate alan ürün odaklı bir karar destek sistemi ortaya koyar. Amaç en yüksek metriği elde etmek değil, kullanıcıyı yanlış yönlendirmemek ve riskli durumları zamanında yakalamaktır.


## Oluşturulan bazı görseller 
<img width="1152" height="864" alt="07_recovery_true_vs_pred" src="https://github.com/user-attachments/assets/fdcb75ed-37cd-4bab-a0bc-6a0cd1db8a76" />
<img width="1152" height="864" alt="08_recovery_zone_confusion_matrix" src="https://github.com/user-attachments/assets/07c5ccca-cf5c-4ab6-951c-70697e44850f" />

