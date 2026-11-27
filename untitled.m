function goruntu_isleme_proje()
    
    video = VideoReader('videoo_converted.avi'); %video okuma;;
    detector = yolov4ObjectDetector('csp-darknet53-coco'); %yolov4 entegre etmek;;
    
    %videonun özellikleri::
    videoWidth = video.Width;
    videoHeight = video.Height;
    frameRate = video.FrameRate;
    kasaBolgesi = videoWidth * 0.26; %kasa bölgesinin tanımlanması::

    personTracker = [];  %takip algoritmasını boş dizi olarak başlatmak;;
    nextID = 1; % id ataması
    frameCount = 0;
    prevBboxes = [];
    cashierAreaVisitors = 0;
    
    maxActiveCustomers = 0; %en yüksek müşteri sayısını belirleme::
    
    frameNumbers = []; %frame verisinin grafikte tutulması::
    activePeopleCount = []; %aktif insan verisinin grafikte tutulması::
    cashierAreaCount = []; %alan tanımlanması::
    
    %takip parametreleri;;
    useTracking = true;
    iouThreshold = 0.5; % iou-->> insan olduğunu anlaması için eşik değeri
    
    fig = figure('Name', 'İnsan Takip Sistemi', 'Position', [100, 100, videoWidth, videoHeight]);
    
    %videonun işleme döngüsü;;;
    while hasFrame(video)
        frame = readFrame(video);
        frameCount = frameCount + 1;
        originalSize = size(frame);
        
        frame = imadjust(frame, stretchlim(frame, [0.01 0.99])); %görüntü ön işleme frame'leri
        frame = imgaussfilt(frame, 0.5);
        
        resizedFrame = imresize(frame, 0.6); %tespit hızını arttırmak için yeniden boyutlandırma::
        
        %her n karede bir tespit tazeleme::
        if ~useTracking || mod(frameCount, 3) == 1 || isempty(prevBboxes)
            [bboxes, scores, labels] = detect(detector, resizedFrame, 'Threshold', 0.3);
            
            insanlar = labels == 'person'; %sadece insan tespit etmek için tanımladım::
            bboxes = bboxes(insanlar, :);
            scores = scores(insanlar);
            
            %koordinat çerçeve eşleme::
            scaleFactor = originalSize(2) / size(resizedFrame, 2);
            bboxes = bboxes * scaleFactor;
            
            prevBboxes = bboxes; %kusur azaltma
        else
            bboxes = prevBboxes;
        end
        
        
        peopleInFrame = size(bboxes, 1); %aktif kişileri güncelle:
        cashierAreaPeopleNow = 0;
        
        %en yüksek müşteri sayısını her an kontrol et ve güncelle::
        if peopleInFrame > maxActiveCustomers
            maxActiveCustomers = peopleInFrame;
        end
        
       
        if isempty(personTracker) %mevcut kişileri işaretle::
            alreadyTrackedInThisFrame = logical([]);
        else
            alreadyTrackedInThisFrame = false(1, length(personTracker));
        end
        
        %her tespit edilen kişi için bu döngü:::
        for i = 1:size(bboxes, 1)
            currentBbox = bboxes(i, :);
            matched = false;
            bestIoU = 0;
            bestMatchIdx = 0;
            
            
            for j = 1:length(personTracker) %takip edilen kişiler eşleşme kontrolü
                if j <= length(alreadyTrackedInThisFrame) && ~alreadyTrackedInThisFrame(j)
                    %iou hesaplaması::
                    iou = bboxOverlapRatio(currentBbox, personTracker(j).bbox, 'Union');
                    
                    if iou > iouThreshold && iou > bestIoU
                        bestIoU = iou;
                        bestMatchIdx = j;
                        matched = true;
                    end
                end
            end
            
%eşleşme bulunursa bulunan eşleşmeyi güncelle::
            if matched && bestMatchIdx > 0 && bestMatchIdx <= length(personTracker)
                personTracker(bestMatchIdx).bbox = currentBbox;
                personTracker(bestMatchIdx).lastSeen = frameCount;
                personTracker(bestMatchIdx).totalFrames = personTracker(bestMatchIdx).totalFrames + 1;
                personTracker(bestMatchIdx).active = true;
                
                if bestMatchIdx <= length(alreadyTrackedInThisFrame)
                    alreadyTrackedInThisFrame(bestMatchIdx) = true;
                end
                
 % kasa bölgesinde olup olmadığının kontrolü::
                centerX = currentBbox(1) + currentBbox(3)/2;
                if centerX < kasaBolgesi
                    personTracker(bestMatchIdx).inCashierArea = true;
                    cashierAreaPeopleNow = cashierAreaPeopleNow + 1;
                end
            else
  % eğer yeni bir kişi tespit edilirse döndüürr:::
                newPerson = struct();
                newPerson.id = nextID;
                newPerson.bbox = currentBbox;
                newPerson.firstSeen = frameCount;
                newPerson.lastSeen = frameCount;
                newPerson.totalFrames = 1;
                newPerson.active = true;
                
   %tespit edilen kişinin kasa bölgesinde olup olmadığını kontrol et:::
                centerX = currentBbox(1) + currentBbox(3)/2;
                newPerson.inCashierArea = (centerX < kasaBolgesi);
                
                if newPerson.inCashierArea
                    cashierAreaPeopleNow = cashierAreaPeopleNow + 1;
                end
                
 %tespitleri diziye ekleme. sonuç dizisi:
                if isempty(personTracker)
                    personTracker = newPerson;
                else
                    personTracker(end + 1) = newPerson;
                end
                
                nextID = nextID + 1;
            end
            
 %tracker çerçevesine insan ve id etiketi ekle:::
            personID = 0;
            for j = 1:length(personTracker)
                if isequal(personTracker(j).bbox, currentBbox)
                    personID = personTracker(j).id;
                    break;
                end
            end
            
            frame = insertObjectAnnotation(frame, 'rectangle', ...
                currentBbox, ['İnsan #', num2str(personID)], 'Color', 'magenta', 'LineWidth', 3);
        end
        
%10 saniye kaybolan insanı pasif olarak işaretlemek için:::
        maxDisappearFrames = 10; %kaybolma toleransı
        for i = 1:length(personTracker)
            if (frameCount - personTracker(i).lastSeen) > maxDisappearFrames
                personTracker(i).active = false;
            end
        end
        
 %kasa bölgesii;;;
        frame = insertShape(frame, 'Line', [kasaBolgesi, 0, kasaBolgesi, videoHeight], 'Color', 'yellow', 'LineWidth', 2);
        frame = insertText(frame, [10, 30], ['Aktif Kişi: ', num2str(peopleInFrame)], 'FontSize', 18, 'BoxColor', 'green', 'BoxOpacity', 0.4, 'TextColor', 'black');
        frame = insertText(frame, [10, 60], ['Kasa Bölgesi: ', num2str(cashierAreaPeopleNow)], 'FontSize', 18, 'BoxColor', 'cyan', 'BoxOpacity', 0.4, 'TextColor', 'black');
        frame = insertText(frame, [10, 90], ['Max Kişi: ', num2str(maxActiveCustomers)], 'FontSize', 18, 'BoxColor', 'yellow', 'BoxOpacity', 0.4, 'TextColor', 'black');
        
%verileri kaydet:
        frameNumbers(end+1) = frameCount;
        activePeopleCount(end+1) = peopleInFrame;
        cashierAreaCount(end+1) = cashierAreaPeopleNow;
        
 %görüntüyü göster
        imshow(frame);
        drawnow;
    end
    
    
    disp('Video analizi tamamlandı!'); %analizler yğkleniyor:.
    
 %en yüksek müşteri sayısına göre verileri filtrele
 %tüm müşterilerden ilk maxActiveCustomers kadarını al
    allCustomers = [];
    for i = 1:length(personTracker)
        if isempty(allCustomers)
            allCustomers = personTracker(i);
        else
            allCustomers(end+1) = personTracker(i);
        end
    end
    
    
    customersToShow = min(maxActiveCustomers, length(allCustomers)); %müşteri sayısı belirleme::
    
    
    stayDurations = zeros(1, length(allCustomers)); %müştrerileri kalış süresine göre ayarla::
    for i = 1:length(allCustomers)
        stayDurations(i) = (allCustomers(i).lastSeen - allCustomers(i).firstSeen) / frameRate;
    end
    
    [~, sortIndices] = sort(stayDurations, 'descend');
    allCustomers = allCustomers(sortIndices);
    
%ilk olarak en çok aktif olan müşteri listelendi:::
    reportCustomers = allCustomers(1:customersToShow);
    
%en yüksek müşteri sayısı::
    disp(['En yüksek müşteri sayısı: ', num2str(maxActiveCustomers)]);
    disp(['Raporda gösterilecek müşteri sayısı: ', num2str(customersToShow)]);
    
    cashierVisits = 0;
    for i = 1:length(reportCustomers)
        if reportCustomers(i).inCashierArea
            cashierVisits = cashierVisits + 1;
        end
    end
    disp(['Kasa bölgesini ziyaret eden müşteri sayısı: ', num2str(cashierVisits)]);
    
    try
  %her müşteri için mağazada kalınan süre::
        figure('Name', 'Müşteri Analizi', 'Position', [150, 150, 1200, 800]);
        
  %müşteri sayısı değişiminin anlık gösterimi::
        subplot(2, 2, 1);
        plot(frameNumbers / frameRate, activePeopleCount, 'b-', 'LineWidth', 2);
        title('Zamana Göre Mağazadaki Müşteri Sayısı');
        xlabel('Zaman (saniye)');
        ylabel('Müşteri Sayısı');
        grid on;
        
  %kasa bölgesindeki müşteri sayısı:::
        subplot(2, 2, 2);
        plot(frameNumbers / frameRate, cashierAreaCount, 'r-', 'LineWidth', 2);
        title('Zamana Göre Kasa Bölgesindeki Müşteri Sayısı');
        xlabel('Zaman (saniye)');
        ylabel('Müşteri Sayısı');
        grid on;
        
%seçilen her müşterinin kaldığı süreler:::
        stayDurations = zeros(1, length(reportCustomers));
        customerIDs = zeros(1, length(reportCustomers));
        for i = 1:length(reportCustomers)
            duration = (reportCustomers(i).lastSeen - reportCustomers(i).firstSeen) / frameRate;
            stayDurations(i) = duration;
            customerIDs(i) = reportCustomers(i).id;
        end
        
        subplot(2, 2, 3);
        bar(customerIDs, stayDurations);
        title(['En Uzun Kalan ', num2str(customersToShow), ' Müşterinin Mağazada Kalış Süresi']);
        xlabel('Müşteri ID');
        ylabel('Süre (saniye)');
        grid on;
        
  %kasa bölgesinde müşterinin kalma durumu:::
        subplot(2, 2, 4);
        if customersToShow > 0
            pie([cashierVisits, customersToShow-cashierVisits]);
            title(['Kasa Bölgesi Ziyaret Oranı (İlk ', num2str(customersToShow), ' Müşteri)']);
            legend({'Kasa Ziyareti Yapan', 'Kasa Ziyareti Yapmayan'});
        else
            text(0.5, 0.5, 'Veri Yok', 'HorizontalAlignment', 'center');
            title('Kasa Bölgesi Ziyaret Oranı');
        end
        
%istatistik tablosu oluşturma;;;
        figure('Name', ['En Uzun Kalan ', num2str(customersToShow), ' Müşteri Detayları'], 'Position', [200, 200, 800, 600]);
        
 %tablo verileri girdileri:::
        customerData = cell(length(reportCustomers)+1, 5);
        customerData(1,:) = {'Müşteri ID', 'İlk Görülme (s)', 'Son Görülme (s)', 'Kalış Süresi (s)', 'Kasa Ziyareti'};
        
        for i = 1:length(reportCustomers)
            firstSeen = reportCustomers(i).firstSeen / frameRate;
            lastSeen = reportCustomers(i).lastSeen / frameRate;
            duration = (reportCustomers(i).lastSeen - reportCustomers(i).firstSeen) / frameRate;
            
            kasaZiyareti = 'Hayır';
            if reportCustomers(i).inCashierArea
                kasaZiyareti = 'Evet';
            end
            
            customerData(i+1,:) = {reportCustomers(i).id, firstSeen, lastSeen, duration, kasaZiyareti};
        end
        
      
        uitable('Data', customerData(2:end,:), 'ColumnName', customerData(1,:), ...
            'Position', [20, 20, 760, 560]); %tablo oluşturma..
        
  %özet istatistiklerrr::
        avgStayTime = mean(stayDurations);
        maxStayTime = max(stayDurations);
        
  %sonuç dosyasında istatistiklerin yazılması::
        fileID = fopen('musteri_analiz_sonuclari.txt', 'w');
        fprintf(fileID, 'MAĞAZA MÜŞTERİ ANALİZ SONUÇLARI\n');
        fprintf(fileID, '===============================\n\n');
        fprintf(fileID, 'Maksimum müşteri sayısı: %d\n', maxActiveCustomers);
        fprintf(fileID, 'Kasa bölgesini ziyaret eden müşteri sayısı: %d\n', cashierVisits);
        
        if customersToShow > 0
            fprintf(fileID, 'Kasa ziyaret oranı: %.2f%%\n', (cashierVisits/customersToShow)*100);
        else
            fprintf(fileID, 'Kasa ziyaret oranı: 0%%\n');
        end
        
        fprintf(fileID, 'Ortalama kalış süresi: %.2f saniye\n', avgStayTime);
        fprintf(fileID, 'En uzun kalış süresi: %.2f saniye\n\n', maxStayTime);
        
        fprintf(fileID, 'EN UZUN KALAN %d MÜŞTERİ DETAYLARI:\n', customersToShow);
        fprintf(fileID, '=======================================\n\n');
        fprintf(fileID, 'ID\tİlk Görülme(s)\tSon Görülme(s)\tKalış Süresi(s)\tKasa Ziyareti\n');
        
        for i = 1:length(reportCustomers)
            firstSeen = reportCustomers(i).firstSeen / frameRate;
            lastSeen = reportCustomers(i).lastSeen / frameRate;
            duration = (reportCustomers(i).lastSeen - reportCustomers(i).firstSeen) / frameRate;
            
            kasaZiyareti = 'Hayır';
            if reportCustomers(i).inCashierArea
                kasaZiyareti = 'Evet';
            end
            
            fprintf(fileID, '%d\t%.2f\t\t%.2f\t\t%.2f\t\t%s\n', ...
                reportCustomers(i).id, firstSeen, lastSeen, duration, kasaZiyareti);
        end
        
        fclose(fileID);
        disp('Analiz sonuçları "musteri_analiz_sonuclari.txt" dosyasına kaydedildi.');
    catch e
        disp('Grafikleri oluşturma sırasında bir hata oluştu:'); %null
        disp(e.message);
    end
end

% iou hesaplama fonksiyonu
function iou = bboxOverlapRatio(boxA, boxB, method)

    if isempty(boxA) || isempty(boxB) %hata kontrolü:
        iou = 0;
        return;
    end
    
%kut
%kutuların köşe noktalarının hesaplanması:::
    boxA_x1 = boxA(1);
    boxA_y1 = boxA(2);
    boxA_x2 = boxA(1) + boxA(3);
    boxA_y2 = boxA(2) + boxA(4);
    
    boxB_x1 = boxB(1);
    boxB_y1 = boxB(2);
    boxB_x2 = boxB(1) + boxB(3);
    boxB_y2 = boxB(2) + boxB(4);
    
%kesişim alanı:::
    xOverlap = max(0, min(boxA_x2, boxB_x2) - max(boxA_x1, boxB_x1));
    yOverlap = max(0, min(boxA_y2, boxB_y2) - max(boxA_y1, boxB_y1));
    intersection = xOverlap * yOverlap;
    
%birleşim alanı:::
    boxAArea = boxA(3) * boxA(4);
    boxBArea = boxB(3) * boxB(4);
    
    if strcmp(method, 'Union')
        union = boxAArea + boxBArea - intersection;
    else % min metodu;;
        union = min(boxAArea, boxBArea);
    end
    
 %sıfıra bölme ile bir hata gelirse önle::
    if union <= 0
        iou = 0;
    else

        iou = intersection / union; %iou hesapla:
    end
end