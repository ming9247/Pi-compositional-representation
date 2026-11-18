 
 






const lwLang = (document.documentElement.getAttribute('lang') || 'en').slice(0, 2).toLowerCase();
const LW_I18N = {
  ar: { too_large_title: 'هذا الملف كبير جدًا. يُرجى استخدام LimeWire بدلاً من ذلك!', too_large_body: 'يُرجى العلم أننا ندعم الملفات حتى 4 جيجابايت فقط. خطط LimeWire المدفوعة تقبل ملفات تصل إلى 500 جيجابايت: الزر أدناه ينقلك إلى LimeWire.', switch_cta: 'انتقل إلى LimeWire', redirect: 'جارٍ تحويلك إلى LimeWire ...', failed_title: 'تعذّر رفع الملف', limit_title: 'بلغت الحد اليومي', limit_files_body: 'يمكن إرسال {n} ملف يوميًا من العنوان نفسه بدون حساب. يُعاد ضبط العدّاد الساعة 00:00 بتوقيت UTC. حساب LimeWire يرفع هذا الحد.', limit_bytes_body: 'استُنفد الحجم اليومي للرفع من هذا العنوان ({limit}). يُعاد ضبط العدّاد الساعة 00:00 بتوقيت UTC. حساب LimeWire يرفع هذا الحد.', retry_cta: 'إعادة المحاولة', unreadable_body: 'تعذّرت قراءة هذا الملف من جهازك — ربما تغيّر أو نُقل أو ما زال يُزامَن من السحابة. احفظه على جهازك ثم اختره مرة أخرى.', ready_title: 'رابطك جاهز', ready_opened: 'فُتح في LimeWire في علامة تبويب جديدة. هذه الصفحة تبقى مفتوحة لإرسال المزيد.', ready_open_cta: 'افتح الرابط في LimeWire', ready_more_cta: 'إرسال ملفات أخرى', ready_body: 'رابطك جاهز في LimeWire: افتحه لنسخه ومشاركته.', done_cta: 'تم', limit_nearby: 'الإرسال إلى جهاز قريب بلا حدود.', share_title: 'ملفاتك جاهزة!', share_body: 'انسخ هذا الرابط وأرسله — تنتهي صلاحيته بعد 3 أيام.', share_copy: 'نسخ الرابط', share_copied: 'تم النسخ!', share_upsell: 'تحتاج إلى ملفات أكبر من 4 جيجابايت أو روابط لا تنتهي صلاحيتها؟ {link}.', share_upsell_cta: 'اطّلع على خطط LimeWire المدفوعة' },
  de: { too_large_title: 'Diese Datei ist zu groß. Bitte nutze stattdessen LimeWire!', too_large_body: 'Wir unterstützen Dateien mit maximal 4 GB. Bezahlte LimeWire-Tarife nehmen Dateien bis zu 500 GB an: Die Schaltfläche unten bringt dich zu LimeWire.', switch_cta: 'Zu LimeWire wechseln', redirect: 'Du wirst zu LimeWire weitergeleitet ...', failed_title: 'Upload fehlgeschlagen', limit_title: 'Tageslimit erreicht', limit_files_body: 'Ohne Konto lassen sich pro Tag {n} Dateien von derselben Adresse senden. Der Zähler wird um 00:00 UTC zurückgesetzt. Mit einem LimeWire-Konto ist das Limit höher.', limit_bytes_body: 'Das Tagesvolumen für Uploads von dieser Adresse ist aufgebraucht ({limit}). Der Zähler wird um 00:00 UTC zurückgesetzt. Mit einem LimeWire-Konto ist das Limit höher.', retry_cta: 'Erneut versuchen', unreadable_body: 'Diese Datei lässt sich auf deinem Gerät nicht mehr lesen – sie wurde vielleicht geändert, verschoben oder wird noch aus der Cloud synchronisiert. Speichere sie auf dem Gerät und wähle sie erneut aus.', ready_title: 'Dein Link ist fertig', ready_opened: 'Er wurde in LimeWire in einem neuen Tab geöffnet. Diese Seite bleibt offen für weitere Dateien.', ready_open_cta: 'Link in LimeWire öffnen', ready_more_cta: 'Weitere Dateien senden', ready_body: 'Dein Link liegt in LimeWire bereit: öffne ihn, um ihn zu kopieren und zu teilen.', done_cta: 'Fertig', limit_nearby: 'Senden an ein Gerät in der Nähe hat kein Limit.', share_title: 'Ihre Dateien sind bereit!', share_body: 'Kopieren Sie diesen Link und senden Sie ihn – er läuft in 3 Tagen ab.', share_copy: 'Link kopieren', share_copied: 'Kopiert!', share_upsell: 'Dateien über 4 GB oder Links, die nie ablaufen? {link}.', share_upsell_cta: 'Bezahlte LimeWire-Tarife ansehen' },
  es: { too_large_title: 'Este archivo es demasiado grande. Usa LimeWire en su lugar.', too_large_body: 'Solo admitimos archivos de hasta 4 GB. Los planes de pago de LimeWire admiten archivos de hasta 500 GB: el botón de abajo te lleva a LimeWire.', switch_cta: 'Cambiar a LimeWire', redirect: 'Redirigiéndote a LimeWire ...', failed_title: 'No se pudo subir', limit_title: 'Límite diario alcanzado', limit_files_body: 'Sin cuenta se pueden enviar {n} archivos al día desde la misma dirección. El contador se reinicia a las 00:00 UTC. Con una cuenta de LimeWire el límite es mayor.', limit_bytes_body: 'El volumen diario de subida desde esta dirección se ha agotado ({limit}). El contador se reinicia a las 00:00 UTC. Con una cuenta de LimeWire el límite es mayor.', retry_cta: 'Reintentar', unreadable_body: 'No se puede leer este archivo desde tu dispositivo: puede que haya cambiado, se haya movido o aún se esté sincronizando desde la nube. Guárdalo en tu dispositivo y vuelve a seleccionarlo.', ready_title: 'Tu enlace está listo', ready_opened: 'Se abrió en LimeWire en una pestaña nueva. Esta página sigue abierta para enviar más.', ready_open_cta: 'Abrir el enlace en LimeWire', ready_more_cta: 'Enviar más archivos', ready_body: 'Tu enlace está listo en LimeWire: ábrelo para copiarlo y compartirlo.', done_cta: 'Listo', limit_nearby: 'Enviar a un dispositivo cercano no tiene límite.', share_title: '¡Tus archivos están listos!', share_body: 'Copia este enlace y envíalo: caduca en 3 días.', share_copy: 'Copiar enlace', share_copied: '¡Copiado!', share_upsell: '¿Necesitas archivos de más de 4 GB o enlaces que no caduquen? {link}.', share_upsell_cta: 'Ver los planes de pago de LimeWire' },
  fa: { too_large_title: 'این فایل بسیار بزرگ است. لطفاً به‌جای آن از LimeWire استفاده کنید.', too_large_body: 'ما فقط از فایل‌های تا ۴ گیگابایت پشتیبانی می‌کنیم. طرح‌های پولی LimeWire فایل‌های تا ۵۰۰ گیگابایت را می‌پذیرند: دکمهٔ زیر شما را به LimeWire می‌برد.', switch_cta: 'رفتن به LimeWire', redirect: 'در حال انتقال شما به LimeWire ...', failed_title: 'بارگذاری انجام نشد', limit_title: 'به سقف روزانه رسیدید', limit_files_body: 'بدون حساب، روزانه {n} فایل از یک نشانی قابل ارسال است. شمارنده ساعت ۰۰:۰۰ UTC صفر می‌شود. با حساب LimeWire این سقف بالاتر است.', limit_bytes_body: 'حجم روزانهٔ بارگذاری از این نشانی تمام شده است ({limit}). شمارنده ساعت ۰۰:۰۰ UTC صفر می‌شود. با حساب LimeWire این سقف بالاتر است.', retry_cta: 'تلاش دوباره', unreadable_body: 'این فایل دیگر از دستگاه شما خوانده نمی‌شود — شاید تغییر کرده، جابه‌جا شده یا هنوز از فضای ابری همگام می‌شود. آن را روی دستگاه ذخیره کنید و دوباره انتخاب کنید.', ready_title: 'پیوند شما آماده است', ready_opened: 'در LimeWire در زبانه‌ای تازه باز شد. این صفحه برای ارسال فایل‌های بیشتر باز می‌ماند.', ready_open_cta: 'باز کردن پیوند در LimeWire', ready_more_cta: 'ارسال فایل‌های دیگر', ready_body: 'پیوند شما در LimeWire آماده است: آن را باز کنید تا کپی و هم‌رسانی کنید.', done_cta: 'تمام', limit_nearby: 'ارسال به دستگاه نزدیک محدودیتی ندارد.', share_title: 'فایل‌های شما آماده است!', share_body: 'این پیوند را کپی و ارسال کنید — پس از ۳ روز منقضی می‌شود.', share_copy: 'کپی پیوند', share_copied: 'کپی شد!', share_upsell: 'به فایل‌های بزرگ‌تر از ۴ گیگابایت یا پیوندهای بدون انقضا نیاز دارید؟ {link}.', share_upsell_cta: 'طرح‌های پولی LimeWire را ببینید' },
  fr: { too_large_title: 'Ce fichier est trop volumineux. Utilisez plutôt LimeWire.', too_large_body: 'Nous acceptons les fichiers jusqu’à 4 Go. Les offres payantes de LimeWire acceptent les fichiers jusqu’à 500 Go : le bouton ci-dessous vous mène à LimeWire.', switch_cta: 'Passer à LimeWire', redirect: 'Redirection vers LimeWire ...', failed_title: 'Échec de l’envoi', limit_title: 'Limite quotidienne atteinte', limit_files_body: 'Sans compte, {n} fichiers par jour peuvent être envoyés depuis la même adresse. Le compteur est remis à zéro à 00:00 UTC. Un compte LimeWire relève cette limite.', limit_bytes_body: 'Le volume d’envoi quotidien depuis cette adresse est épuisé ({limit}). Le compteur est remis à zéro à 00:00 UTC. Un compte LimeWire relève cette limite.', retry_cta: 'Réessayer', unreadable_body: 'Ce fichier ne peut plus être lu depuis votre appareil : il a peut-être été modifié, déplacé ou est encore en cours de synchronisation depuis le cloud. Enregistrez-le sur votre appareil et sélectionnez-le à nouveau.', ready_title: 'Votre lien est prêt', ready_opened: 'Il s’est ouvert dans LimeWire dans un nouvel onglet. Cette page reste ouverte pour envoyer d’autres fichiers.', ready_open_cta: 'Ouvrir le lien dans LimeWire', ready_more_cta: 'Envoyer d’autres fichiers', ready_body: 'Votre lien est prêt dans LimeWire : ouvrez-le pour le copier et le partager.', done_cta: 'Terminé', limit_nearby: 'L’envoi vers un appareil à proximité est illimité.', share_title: 'Vos fichiers sont prêts !', share_body: 'Copiez ce lien et envoyez-le : il expire dans 3 jours.', share_copy: 'Copier le lien', share_copied: 'Copié !', share_upsell: 'Besoin de fichiers de plus de 4 Go ou de liens sans expiration ? {link}.', share_upsell_cta: 'Découvrez les offres payantes de LimeWire' },
  hi: { too_large_title: 'यह फ़ाइल बहुत बड़ी है। इसके बजाय LimeWire का उपयोग करें।', too_large_body: 'हम अधिकतम 4 GB तक की फ़ाइलें ही स्वीकार करते हैं। LimeWire के सशुल्क प्लान 500 GB तक की फ़ाइलें स्वीकार करते हैं: नीचे दिया बटन आपको LimeWire पर ले जाएगा।', switch_cta: 'LimeWire पर जाएँ', redirect: 'आपको LimeWire पर ले जाया जा रहा है ...', failed_title: 'अपलोड नहीं हो सका', limit_title: 'दैनिक सीमा पूरी', limit_files_body: 'बिना खाते के एक ही पते से दिन में {n} फ़ाइलें भेजी जा सकती हैं। काउंटर 00:00 UTC पर रीसेट होता है। LimeWire खाते में सीमा अधिक है।', limit_bytes_body: 'इस पते से दैनिक अपलोड की मात्रा समाप्त हो गई है ({limit})। काउंटर 00:00 UTC पर रीसेट होता है। LimeWire खाते में सीमा अधिक है।', retry_cta: 'फिर कोशिश करें', unreadable_body: 'यह फ़ाइल अब आपके डिवाइस से पढ़ी नहीं जा सकती — शायद यह बदल गई, हटाई गई या अभी भी क्लाउड से सिंक हो रही है। इसे डिवाइस पर सेव करें और फिर से चुनें।', ready_title: 'आपका लिंक तैयार है', ready_opened: 'यह LimeWire में नए टैब में खुल गया। और फ़ाइलें भेजने के लिए यह पेज खुला रहेगा।', ready_open_cta: 'LimeWire में लिंक खोलें', ready_more_cta: 'और फ़ाइलें भेजें', ready_body: 'आपका लिंक LimeWire में तैयार है: कॉपी और शेयर करने के लिए इसे खोलें।', done_cta: 'हो गया', limit_nearby: 'पास के डिवाइस पर भेजने की कोई सीमा नहीं है।', share_title: 'आपकी फ़ाइलें तैयार हैं!', share_body: 'यह लिंक कॉपी करें और भेजें — यह 3 दिनों में समाप्त हो जाएगा।', share_copy: 'लिंक कॉपी करें', share_copied: 'कॉपी हो गया!', share_upsell: '4 GB से बड़ी फ़ाइलें या कभी न समाप्त होने वाले लिंक चाहिए? {link}।', share_upsell_cta: 'LimeWire के सशुल्क प्लान देखें' },
  id: { too_large_title: 'File ini terlalu besar. Silakan gunakan LimeWire sebagai gantinya.', too_large_body: 'Kami hanya mendukung file dengan ukuran maksimal 4 GB. Paket berbayar LimeWire menerima file hingga 500 GB: tombol di bawah akan membawa Anda ke LimeWire.', switch_cta: 'Beralih ke LimeWire', redirect: 'Mengalihkan Anda ke LimeWire ...', failed_title: 'Unggahan gagal', limit_title: 'Batas harian tercapai', limit_files_body: 'Tanpa akun, {n} berkas per hari dapat dikirim dari alamat yang sama. Penghitung direset pukul 00:00 UTC. Akun LimeWire menaikkan batas ini.', limit_bytes_body: 'Volume unggahan harian dari alamat ini sudah habis ({limit}). Penghitung direset pukul 00:00 UTC. Akun LimeWire menaikkan batas ini.', retry_cta: 'Coba lagi', unreadable_body: 'File ini tidak bisa dibaca lagi dari perangkat Anda — mungkin sudah diubah, dipindahkan, atau masih disinkronkan dari cloud. Simpan ke perangkat lalu pilih lagi.', ready_title: 'Tautan Anda siap', ready_opened: 'Tautan terbuka di LimeWire pada tab baru. Halaman ini tetap terbuka untuk mengirim lagi.', ready_open_cta: 'Buka tautan di LimeWire', ready_more_cta: 'Kirim file lain', ready_body: 'Tautan Anda siap di LimeWire: buka untuk menyalin dan membagikannya.', done_cta: 'Selesai', limit_nearby: 'Mengirim ke perangkat terdekat tidak dibatasi.', share_title: 'File Anda sudah siap!', share_body: 'Salin tautan ini dan kirimkan — berlaku selama 3 hari.', share_copy: 'Salin tautan', share_copied: 'Disalin!', share_upsell: 'Perlu file lebih dari 4 GB atau tautan yang tidak kedaluwarsa? {link}.', share_upsell_cta: 'Lihat paket berbayar LimeWire' },
  pl: { too_large_title: 'Ten plik jest za duży. Skorzystaj z LimeWire.', too_large_body: 'Obsługujemy pliki do 4 GB. Płatne plany LimeWire przyjmują pliki do 500 GB: przycisk poniżej przeniesie Cię do LimeWire.', switch_cta: 'Przejdź do LimeWire', redirect: 'Przekierowujemy Cię do LimeWire ...', failed_title: 'Nie udało się wysłać', limit_title: 'Osiągnięto dzienny limit', limit_files_body: 'Bez konta z jednego adresu można wysłać {n} plików dziennie. Licznik zeruje się o 00:00 UTC. Konto LimeWire podnosi ten limit.', limit_bytes_body: 'Dzienny limit objętości wysyłki z tego adresu został wyczerpany ({limit}). Licznik zeruje się o 00:00 UTC. Konto LimeWire podnosi ten limit.', retry_cta: 'Spróbuj ponownie', unreadable_body: 'Nie można już odczytać tego pliku z urządzenia — mógł zostać zmieniony, przeniesiony lub wciąż synchronizuje się z chmury. Zapisz go na urządzeniu i wybierz ponownie.', ready_title: 'Twój link jest gotowy', ready_opened: 'Otworzył się w LimeWire w nowej karcie. Ta strona zostaje otwarta, by wysłać więcej.', ready_open_cta: 'Otwórz link w LimeWire', ready_more_cta: 'Wyślij kolejne pliki', ready_body: 'Twój link czeka w LimeWire: otwórz go, aby skopiować i udostępnić.', done_cta: 'Gotowe', limit_nearby: 'Wysyłanie na urządzenie w pobliżu nie ma limitu.', share_title: 'Twoje pliki są gotowe!', share_body: 'Skopiuj ten link i wyślij go — wygasa po 3 dniach.', share_copy: 'Kopiuj link', share_copied: 'Skopiowano!', share_upsell: 'Potrzebujesz plików większych niż 4 GB lub linków bez terminu ważności? {link}.', share_upsell_cta: 'Zobacz płatne plany LimeWire' },
  pt: { too_large_title: 'Este arquivo é muito grande. Use o LimeWire em vez disso.', too_large_body: 'Só aceitamos arquivos de até 4 GB. Os planos pagos do LimeWire aceitam arquivos de até 500 GB: o botão abaixo leva você ao LimeWire.', switch_cta: 'Mudar para o LimeWire', redirect: 'Redirecionando você para o LimeWire ...', failed_title: 'Falha no envio', limit_title: 'Limite diário atingido', limit_files_body: 'Sem conta é possível enviar {n} arquivos por dia a partir do mesmo endereço. O contador zera às 00:00 UTC. Com uma conta LimeWire o limite é maior.', limit_bytes_body: 'O volume diário de envio deste endereço acabou ({limit}). O contador zera às 00:00 UTC. Com uma conta LimeWire o limite é maior.', retry_cta: 'Tentar de novo', unreadable_body: 'Não é mais possível ler este arquivo do seu dispositivo — ele pode ter sido alterado, movido ou ainda estar sincronizando com a nuvem. Salve-o no dispositivo e selecione-o novamente.', ready_title: 'Seu link está pronto', ready_opened: 'Ele abriu no LimeWire em uma nova aba. Esta página continua aberta para enviar mais.', ready_open_cta: 'Abrir o link no LimeWire', ready_more_cta: 'Enviar mais arquivos', ready_body: 'Seu link está pronto no LimeWire: abra-o para copiar e compartilhar.', done_cta: 'Concluído', limit_nearby: 'Enviar para um dispositivo próximo não tem limite.', share_title: 'Seus arquivos estão prontos!', share_body: 'Copie este link e envie — ele expira em 3 dias.', share_copy: 'Copiar link', share_copied: 'Copiado!', share_upsell: 'Precisa de arquivos maiores que 4 GB ou links que nunca expiram? {link}.', share_upsell_cta: 'Veja os planos pagos do LimeWire' },
  tr: { too_large_title: 'Bu dosya çok büyük. Bunun yerine LimeWire’ı kullanın.', too_large_body: 'Yalnızca 4 GB’a kadar dosyaları destekliyoruz. LimeWire’ın ücretli planları 500 GB’a kadar dosyaları kabul eder: aşağıdaki düğme sizi LimeWire’a götürür.', switch_cta: 'LimeWire’a geç', redirect: 'LimeWire’a yönlendiriliyorsunuz ...', failed_title: 'Yükleme başarısız', limit_title: 'Günlük sınıra ulaşıldı', limit_files_body: 'Hesap olmadan aynı adresten günde {n} dosya gönderilebilir. Sayaç 00:00 UTC’de sıfırlanır. LimeWire hesabıyla sınır daha yüksektir.', limit_bytes_body: 'Bu adresten günlük yükleme hacmi tükendi ({limit}). Sayaç 00:00 UTC’de sıfırlanır. LimeWire hesabıyla sınır daha yüksektir.', retry_cta: 'Yeniden dene', unreadable_body: 'Bu dosya artık cihazınızdan okunamıyor — değiştirilmiş, taşınmış ya da hâlâ buluttan eşitleniyor olabilir. Dosyayı cihazınıza kaydedip yeniden seçin.', ready_title: 'Bağlantınız hazır', ready_opened: 'LimeWire yeni bir sekmede açıldı. Bu sayfa daha fazlasını göndermeniz için açık kalıyor.', ready_open_cta: 'Bağlantıyı LimeWire’da aç', ready_more_cta: 'Başka dosya gönder', ready_body: 'Bağlantınız LimeWire’da hazır: kopyalayıp paylaşmak için açın.', done_cta: 'Tamam', limit_nearby: 'Yakındaki bir cihaza göndermenin sınırı yok.', share_title: 'Dosyalarınız hazır!', share_body: 'Bu bağlantıyı kopyalayıp gönderin — 3 gün sonra sona erer.', share_copy: 'Bağlantıyı kopyala', share_copied: 'Kopyalandı!', share_upsell: '4 GB\'tan büyük dosyalar veya süresi dolmayan bağlantılar mı lazım? {link}.', share_upsell_cta: 'LimeWire ücretli planlarını görün' },
  vi: { too_large_title: 'Tệp này quá lớn. Vui lòng dùng LimeWire thay thế.', too_large_body: 'Chúng tôi chỉ hỗ trợ tệp tối đa 4 GB. Các gói trả phí của LimeWire nhận tệp tối đa 500 GB: nút bên dưới sẽ đưa bạn đến LimeWire.', switch_cta: 'Chuyển sang LimeWire', redirect: 'Đang chuyển bạn tới LimeWire ...', failed_title: 'Tải lên thất bại', limit_title: 'Đã đạt giới hạn trong ngày', limit_files_body: 'Không có tài khoản thì mỗi ngày gửi được {n} tệp từ cùng một địa chỉ. Bộ đếm đặt lại lúc 00:00 UTC. Tài khoản LimeWire nâng giới hạn này lên.', limit_bytes_body: 'Dung lượng tải lên trong ngày từ địa chỉ này đã hết ({limit}). Bộ đếm đặt lại lúc 00:00 UTC. Tài khoản LimeWire nâng giới hạn này lên.', retry_cta: 'Thử lại', unreadable_body: 'Không thể đọc tệp này từ thiết bị của bạn nữa — có thể tệp đã bị thay đổi, di chuyển hoặc vẫn đang đồng bộ từ đám mây. Hãy lưu tệp vào thiết bị rồi chọn lại.', ready_title: 'Liên kết đã sẵn sàng', ready_opened: 'Đã mở trong LimeWire ở thẻ mới. Trang này vẫn mở để bạn gửi thêm.', ready_open_cta: 'Mở liên kết trong LimeWire', ready_more_cta: 'Gửi thêm tệp', ready_body: 'Liên kết đã sẵn sàng trong LimeWire: mở để sao chép và chia sẻ.', done_cta: 'Xong', limit_nearby: 'Gửi tới thiết bị ở gần không giới hạn.', share_title: 'Tệp của bạn đã sẵn sàng!', share_body: 'Sao chép liên kết này và gửi đi — liên kết hết hạn sau 3 ngày.', share_copy: 'Sao chép liên kết', share_copied: 'Đã sao chép!', share_upsell: 'Cần tệp lớn hơn 4 GB hoặc liên kết không bao giờ hết hạn? {link}.', share_upsell_cta: 'Xem các gói trả phí của LimeWire' },
  zh: { too_large_title: '此文件过大，请改用 LimeWire。', too_large_body: '我们仅支持最大 4 GB 的文件。LimeWire 付费套餐支持最大 500 GB 的文件：点击下方按钮即可前往 LimeWire。', switch_cta: '切换到 LimeWire', redirect: '正在将您转到 LimeWire ...', failed_title: '上传失败', limit_title: '已达每日上限', limit_files_body: '未登录时，同一地址每天可发送 {n} 个文件。计数在 00:00 UTC 重置。使用 LimeWire 账号上限更高。', limit_bytes_body: '该地址今天的上传容量已用完（{limit}）。计数在 00:00 UTC 重置。使用 LimeWire 账号上限更高。', retry_cta: '重试', unreadable_body: '无法再从你的设备读取此文件——它可能已被修改、移动，或仍在从云端同步。请先将其保存到设备上，然后重新选择。', ready_title: '链接已就绪', ready_opened: '已在新标签页的 LimeWire 中打开。此页面保持打开，可继续发送。', ready_open_cta: '在 LimeWire 中打开链接', ready_more_cta: '发送更多文件', ready_body: '链接已在 LimeWire 中就绪：打开即可复制和分享。', done_cta: '完成', limit_nearby: '发送到附近设备不受限制。', share_title: '文件已准备好！', share_body: '复制此链接并发送——链接 3 天后过期。', share_copy: '复制链接', share_copied: '已复制！', share_upsell: '需要大于 4 GB 的文件或永不过期的链接？{link}。', share_upsell_cta: '查看 LimeWire 付费套餐' },
};
function lwT(key, fallback) { return (LW_I18N[lwLang] || {})[key] || fallback; }




const LW_APP_LOCALES = ['ar', 'de', 'es', 'fa', 'fr', 'hi', 'id', 'pl', 'pt', 'tr', 'vi', 'zh'];
const lwAppLang = LW_APP_LOCALES.indexOf(lwLang) >= 0 ? lwLang : '';

const lwLinkBase = lwAppLang ? 'https://limewire.com/' + lwAppLang : 'https://limewire.com/';




const lwAuthUrl = 'https://limewire.com/auth?' + (lwAppLang ? 'lang=' + lwAppLang + '&' : '')
  + 'utm_source=file.io&utm_medium=satellite&utm_campaign=upload&referrer=pq7i8xx7p2&utm_content=' + encodeURIComponent(location.pathname);
 

 






let lwFailureShown = false;







const lwCompat = [];
try {
  if (typeof AbortController === 'function' && typeof AbortSignal === 'function') {
    const lwNoReason = () => new DOMException('signal is aborted without reason', 'AbortError');
    if (!('reason' in AbortSignal.prototype)) {
      const reasons = new WeakMap();
      const abort = AbortController.prototype.abort;
      AbortController.prototype.abort = function (reason) {
        if (!this.signal.aborted) { reasons.set(this.signal, reason === undefined ? lwNoReason() : reason); }
        return abort.call(this);
      };
      Object.defineProperty(AbortSignal.prototype, 'reason', {
        configurable: true,
        get() { return reasons.has(this) ? reasons.get(this) : (this.aborted ? lwNoReason() : undefined); },
      });
      lwCompat.push('abort-reason');
    }
    if (typeof AbortSignal.prototype.throwIfAborted !== 'function') {
      AbortSignal.prototype.throwIfAborted = function () { if (this.aborted) { throw this.reason; } };
      lwCompat.push('throw-if-aborted');
    }
  }
  if (window.crypto && window.crypto.getRandomValues && typeof window.crypto.randomUUID !== 'function') {
    window.crypto.randomUUID = () => {
      const b = window.crypto.getRandomValues(new Uint8Array(16));
      b[6] = (b[6] & 0x0f) | 0x40;
      b[8] = (b[8] & 0x3f) | 0x80;
      const h = Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');
      return h.slice(0, 8) + '-' + h.slice(8, 12) + '-' + h.slice(12, 16) + '-' + h.slice(16, 20) + '-' + h.slice(20);
    };
    lwCompat.push('random-uuid');
  }
} catch (e) {   }



const lwRealMessage = (message) => {
  const text = message === undefined || message === null ? '' : String(message).trim();
  return /^(undefined|null|\[object object\])?$/i.test(text) ? '' : text;
};



const lwFT = (key, fallback) => (typeof lwT === 'function' ? lwT(key, fallback) : fallback);
const lwFAuthUrl = () => (typeof lwAuthUrl === 'string' ? lwAuthUrl : 'https://limewire.com/auth');




const lwLimitUrl = () => {
  const auth = lwFAuthUrl().replace('utm_campaign=upload', 'utm_campaign=limit');
  const pricing = '/' + (typeof lwAppLang === 'string' && lwAppLang ? lwAppLang + '/' : '') + 'pricing';
  return auth + (auth.indexOf('?') >= 0 ? '&' : '?') + 'redirectTo=' + encodeURIComponent(pricing);
};



const lwFailureText = (message) => {
  const text = String(message || '');
  const files = /daily upload limit of ([\d\s,.]+) files/i.exec(text);
  if (files) {
    return {
      limit: true,
      title: lwFT('limit_title', 'Daily limit reached'),
      body: lwFT('limit_files_body', 'Up to {n} files a day can be sent from one address without an account. The counter resets at 00:00 UTC. A LimeWire account raises the limit.').replace('{n}', files[1].trim()),
    };
  }
  const bytes = /daily upload limit of ([^.]+)\./i.exec(text);
  if (bytes) {
    return {
      limit: true,
      title: lwFT('limit_title', 'Daily limit reached'),
      body: lwFT('limit_bytes_body', 'The daily upload volume from this address is used up ({limit}). The counter resets at 00:00 UTC. A LimeWire account raises the limit.').replace('{limit}', bytes[1].trim()),
    };
  }
  
  
  
  if (lwReasonOf(text) === 'source_read') {
    return { limit: false, title: lwFT('failed_title', 'Upload failed'), body: lwFT('unreadable_body', "This file can't be read from your device anymore — it may have changed, moved or still be syncing from the cloud. Save it to your device and select it again.") };
  }
  
  
  
  return { limit: false, title: lwFT('failed_title', 'Upload failed'), body: lwRealMessage(text) };
};



const lwReasonOf = (message) => {
  const text = String(message || '');
  if (/could not read the file from this device/i.test(text)) { return 'source_read'; }
  if (/xhr error|xhr stalled|failed to fetch|networkerror|network error|load failed|fetcherror/i.test(text)) { return 'connection'; }
  if (/array buffer allocation failed/i.test(text)) { return 'memory'; }
  return 'other';
};






const lwSignatureOf = (message) => String(message || '')
  .toLowerCase()
  .replace(/https?:\/\/\S+/g, '<url>')
  .replace(/[0-9a-f]{8,}/g, '<id>')
  .replace(/\d+([.,]\d+)?/g, '#')
  .replace(/\s+/g, ' ')
  .trim()
  .slice(0, 80) || 'empty';













const LW_SENTRY_ENVELOPE = 'https://o4505008135340032.ingest.sentry.io/api/4505114707099648/envelope/?sentry_key=3914d239cc544007a8bc3b33c2e276e7&sentry_version=7&sentry_client=lw.satellite%2F1';
const lwReportFailure = (code, message, reason, stage) => {
  try {
    if (code === 'upload_limit_reached' || typeof fetch !== 'function') { return; }
    
    const rate = typeof window.lwFailureSampleRate === 'number' ? window.lwFailureSampleRate : 0.1;
    if (Math.random() >= rate) { return; }
    const bytes = new Uint8Array(16);
    if (window.crypto && window.crypto.getRandomValues) { window.crypto.getRandomValues(bytes); }
    else { for (let i = 0; i < 16; i += 1) { bytes[i] = Math.floor(Math.random() * 256); } }
    const id = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
    
    
    
    let who = '';
    try {
      who = localStorage.getItem('lwReporterId') || '';
      if (!who) { who = 'sat-' + id.slice(0, 16); localStorage.setItem('lwReporterId', who); }
    } catch (e) { who = 'sat-' + id.slice(0, 16); }
    const host = location.host;
    const kind = String(code || 'none').slice(0, 64);
    const step = String(stage || 'unknown').slice(0, 64);
    const real = lwRealMessage(message);
    const value = real || (code ? kind : 'Upload failed without a reason from the browser (stage: ' + step + ')');
    const expected = reason === 'source_read';
    const event = {
      event_id: id,
      timestamp: Date.now() / 1000,
      platform: 'javascript',
      level: expected ? 'warning' : 'error',
      environment: 'production',
      logger: 'satellite-uploader',
      exception: { values: [{ type: 'SatelliteUploadFailed', value: value.slice(0, 500) }] },
      tags: {
        'upload.failed': 'true', 'upload.surface': 'satellite', 'upload.host': host, 'upload.reason': reason, 'upload.code': kind,
        'upload.stage': step, 'upload.compat': lwCompat.join(',') || 'native', 'upload.expected': expected ? 'true' : 'false',
      },
      fingerprint: reason === 'other'
        ? ['satellite-upload-failed', host, reason, kind, real ? lwSignatureOf(real) : 'no-reason']
        : ['satellite-upload-failed', host, reason, kind],
      user: { id: who },
      request: { url: location.origin + location.pathname, headers: { 'User-Agent': navigator.userAgent } },
      sdk: { name: 'lw.satellite', version: '1' },
    };
    const body = [JSON.stringify({ event_id: id, sent_at: new Date().toISOString() }), JSON.stringify({ type: 'event' }), JSON.stringify(event)].join('\n');
    
    fetch(LW_SENTRY_ENVELOPE, { method: 'POST', body, keepalive: true, credentials: 'omit' }).catch(() => {});
  } catch (e) {   }
};

const lwShowUploadFailure = (uploadEntry) => {
  const result = uploadEntry && uploadEntry.result;
  if (!result || result.ok !== false) { return false; }
  if (lwFailureShown) { return true; }
  lwFailureShown = true;

  const info = lwFailureText(result.error && result.error.message);
  const modal = $('body').find('.lw_modal');
  modal.removeClass('initializing').addClass('has_upload_failure').show();
  modal.find('.lw_loading_spinner').hide();
  
  
  modal.find('.lw_modal_files_container').hide();

  const dialog = modal.find('.lw_redirect_dialog');
  dialog.empty();
  
  dialog.append($('<strong class="lw_failure_title"></strong>').text(info.title));
  dialog.append($('<br>'));
  dialog.append($('<span class="lw_failure_body"></span>').text(info.body));

  const actions = $('<div class="lw_modal_cta lw_failure_cta"></div>');
  if (info.limit) {
    const plans = $('<a class="lw_modal_to_lw_btn lw_limit_plans" target="_blank" rel="noopener"></a>').attr('href', lwLimitUrl()).text(lwFT('switch_cta', 'Switch to LimeWire'));
    plans.on('click', () => { try { if (typeof gtag === 'function') gtag('event', 'limit_plans_click'); } catch (e) {   } });
    actions.append(plans);
    
    if (window.lwP2p) dialog.append($('<span class="lw_failure_body lw_failure_hint"></span>').text(lwFT('limit_nearby', 'Sending to a device nearby has no limit.')));
  }
  
  const retry = $('<button type="button" class="lw_modal_to_lw_btn lw_btn_secondary lw_failure_retry"></button>')
    .text(info.limit ? lwFT('done_cta', 'Done') : lwFT('retry_cta', 'Try again'));
  retry.on('click', () => { window.location.reload(); });
  actions.append(retry);
  modal.find('.lw_modal_footer').append(actions);

  try {
    if (typeof gtag === 'function') {
      gtag('event', 'upload_failed', { reason: (result.error && result.error.code) || 'unknown' });
    }
  } catch (e) {   }
  const rawMessage = result.error && result.error.message;
  lwReportFailure(result.error && result.error.code, rawMessage, lwReasonOf(rawMessage), uploadEntry.stage || uploadEntry.status);

  return true;
};
 
const isStaging = window.location?.href?.startsWith('https://staging.file.io');

const lwEnv = ['dev', 'stage'].find((e) => e === new URLSearchParams(window.location.search).get('lwenv')) || 'stage';
const lwAppBaseUrl = isStaging ? `https://${lwEnv}.bluegreenenv.com` : 'https://limewire.com';
const lwApiBaseUrl = isStaging ? `https://api-${lwEnv}.bluegreenenv.com` : 'https://api.limewire.com';
const libUrl = `${lwAppBaseUrl}/file-sharing-lib/file-sharing-lib.es.js`;
const fileSharingLib = await import(libUrl);

window.fileSharingLib = fileSharingLib;

var allFiles = [];
var filesUploaded = [];

const uploadFilesInput = document.querySelector('#select-files-input');
const uploadFolderInput = document.querySelector('#upload-folder');
const uploadDragDrop = document.querySelector('#upload-drag-drop');
const uploadEntriesElement = document.querySelector('#upload-entries');

const { Upload, getDataTransferFiles, getUploadEntryIcon, getFileExtension, getFileSize, canUploadAllFiles } = window.fileSharingLib;

const createHtmlElement = (htmlString) => {
  const div = document.createElement('div');
  
  return div.firstChild;
}
const getUploadEntryHtml = (uploadEntry) => {
  const { result } = uploadEntry;

  const resultText = result ? result.ok ? 'Uploaded' : result.error.message : '';
  const error = result && !result.ok;
  const success = result && result.ok;
  const preview = uploadEntry.previews[0];
  const icon = getUploadEntryIcon(uploadEntry);

  
}


var lwClaimStarted = false;








const lwLabelClaimLink = (claimLink) => {
  try {
    const url = new URL(claimLink);
    url.searchParams.set('utm_source', 'file.io');
    url.searchParams.set('utm_medium', 'satellite');
    url.searchParams.set('utm_campaign', 'link');
    url.searchParams.set('utm_content', location.pathname);
    return url.href;
  } catch (e) { return claimLink; }
};
const lwShowLinkReady = (claimLink) => {
  claimLink = lwLabelClaimLink(claimLink);
  const modal = $('body').find('.lw_modal');
  modal.addClass('has_link_ready');
  modal.find('.lw_loading_spinner').hide();
  const dialog = modal.find('.lw_redirect_dialog');
  dialog.empty();
  dialog.append($('<strong class="lw_failure_title"></strong>').text(lwT('ready_title', 'Your link is ready')));
  const body = $('<span class="lw_failure_body"></span>').text(lwT('ready_body', 'Your link is ready on LimeWire: open it to copy and share it.'));
  dialog.append(body);
  const actions = $('<div class="lw_modal_cta lw_failure_cta"></div>');
  const open = $('<a class="lw_modal_to_lw_btn lw_link_open" target="_blank" rel="noopener"></a>')
    .attr('href', claimLink).text(lwT('ready_open_cta', 'Open the link on LimeWire'));
  const done = $('<button type="button" class="lw_modal_to_lw_btn lw_btn_secondary lw_link_done"></button>').text(lwT('done_cta', 'Done')).hide();
  done.on('click', () => { window.location.reload(); });
  open.on('click', () => {
    try { if (typeof gtag === 'function') gtag('event', 'link_open_click', { auto: 0 }); } catch (e) {   }
    body.text(lwT('ready_opened', 'It opened on LimeWire in a new tab. This page stays open to send more.'));
    done.show();
  });
  actions.append(open, done);
  modal.find('.lw_modal_footer').append(actions);
  try { if (typeof gtag === 'function') gtag('event', 'link_ready', { auto_open: 0 }); } catch (e) {   }
};

const sharingBucketUpload = new Upload({
  apiBaseUrl: lwApiBaseUrl,
  linkBaseUrl: isStaging ? lwAppBaseUrl : lwLinkBase,
  sharingBucketName: (files) => {
    return files[0].name;
  },
  entryAdded: (uploadEntry) => {
    const uploadEntryElement = createHtmlElement(getUploadEntryHtml(uploadEntry));

    $('body').find('.lw_modal').removeClass('initializing').show();

    $('body').find('.lw_modal_files_container').append('<div data-upload-id="' + uploadEntry.id + '" data-upload-size="' + uploadEntry.file.size + '" class="lw_modal_file"><div class="lw_file_name">' + uploadEntry.file.name + '</div><div class="lw_file_size">' + getFileSize(uploadEntry.file.size) + '</div><div class="lw_file_progress"><div class="lw_progress_bar" style="width: 0%"></div><div class="lw_progress_percentage">0%</div></div><div class="lw_file_icon"></div></div>');

  },
  entryUpdated: (uploadEntry) => {
    if (lwShowUploadFailure(uploadEntry)) { return; }
    const uploadEntryElement = document.querySelector('#upload-entry-' + uploadEntry.id);

    var numberOfFiles = parseInt($('body').find('[data-upload-id]').length);

    $('body').find('[data-upload-id]').each(function () {

      if ($.inArray(uploadEntry.id, allFiles) == -1) {
        allFiles.push(uploadEntry.id);
      }

      if ($(this).attr('data-upload-id') == uploadEntry.id) {

        
        

        var progress100 = (uploadEntry.file.uploadProgress * 100).toFixed(0);

        $(this).find('.lw_file_progress').attr('data-upload-progress', progress100);
        $(this).find('.lw_file_progress .lw_progress_bar').css('width', progress100 + '%');
        $(this).find('.lw_file_progress .lw_progress_percentage').text(progress100 + '%');

        if (uploadEntry.file.uploadProgress == 1 && ($.inArray(uploadEntry.id, filesUploaded) == -1)) {
          filesUploaded.push(uploadEntry.id);
        }

        
        
      }

    });

    if (allFiles.length == filesUploaded.length && !lwClaimStarted) {
      lwClaimStarted = true;

      $('body').find('.lw_redirect_dialog span').text(lwT('redirect', 'Redirecting you to LimeWire ...'));

      sharingBucketUpload.getClaimLink('pq7i8xx7p2', true).then(lwShowLinkReady);
    }
  }
});



uploadFilesInput.addEventListener('change', (event) => {
  const { target } = event;

  $('body').find('.lw_modal').addClass('initializing').fadeIn();
	
  if (sharingBucketUpload.canUploadAllFiles(target.files)) {
    sharingBucketUpload.addEntries(target.files);
  }
  else {
    console.log('Too big!');

	  $('body').find('.lw_modal').addClass('has_login_signup_popup').fadeIn();
	  $('body').find('.lw_modal_container .lw_modal_footer').append('<div class="in_login_signup_popup lw_modal_text"> <p><strong>' + lwT('too_large_title', 'This file is too large. Please use LimeWire instead!') + '</strong></p> <p>' + lwT('too_large_body', 'Please note that we can only support files with a maximum size of 4 GB. Paid LimeWire plans take files of up to 500 GB: the button below takes you to LimeWire.') + '</p> </div> <div class="in_login_signup_popup lw_modal_cta"> <a class="in_login_signup_popup lw_modal_to_lw_btn" target="_blank" rel="noopener" href="' + lwAuthUrl + '">' + lwT('switch_cta', 'Switch to LimeWire') + '</a> </div>');
    
  }
});

uploadFolderInput.addEventListener('change', (event) => {
  const { target } = event;

  $('body').find('.lw_modal').addClass('initializing').fadeIn();
	
  if (sharingBucketUpload.canUploadAllFiles(target.files)) {
    sharingBucketUpload.addEntries(target.files);
  }
  else {
    console.log('Too big!');

	  $('body').find('.lw_modal').addClass('has_login_signup_popup').fadeIn();
	  $('body').find('.lw_modal_container .lw_modal_footer').append('<div class="in_login_signup_popup lw_modal_text"> <p><strong>' + lwT('too_large_title', 'This file is too large. Please use LimeWire instead!') + '</strong></p> <p>' + lwT('too_large_body', 'Please note that we can only support files with a maximum size of 4 GB. Paid LimeWire plans take files of up to 500 GB: the button below takes you to LimeWire.') + '</p> </div> <div class="in_login_signup_popup lw_modal_cta"> <a class="in_login_signup_popup lw_modal_to_lw_btn" target="_blank" rel="noopener" href="' + lwAuthUrl + '">' + lwT('switch_cta', 'Switch to LimeWire') + '</a> </div>');
    
  }
});

uploadDragDrop.addEventListener('dragover', (event) => {
  event.preventDefault();
});
uploadDragDrop.addEventListener('drop', async (event) => {
  event.preventDefault();

  $('body').find('.lw_modal').addClass('initializing').fadeIn();
	
  const files = await getDataTransferFiles(event.dataTransfer);
  if (canUploadAllFiles(files.flat())) {
    files.forEach((fileDescriptors) => {
      sharingBucketUpload.addEntries(fileDescriptors);
    });  
  } else {
    console.log('Too big!');

	  $('body').find('.lw_modal').addClass('has_login_signup_popup').fadeIn();
	  $('body').find('.lw_modal_container .lw_modal_footer').append('<div class="in_login_signup_popup lw_modal_text"> <p><strong>' + lwT('too_large_title', 'This file is too large. Please use LimeWire instead!') + '</strong></p> <p>' + lwT('too_large_body', 'Please note that we can only support files with a maximum size of 4 GB. Paid LimeWire plans take files of up to 500 GB: the button below takes you to LimeWire.') + '</p> </div> <div class="in_login_signup_popup lw_modal_cta"> <a class="in_login_signup_popup lw_modal_to_lw_btn" target="_blank" rel="noopener" href="' + lwAuthUrl + '">' + lwT('switch_cta', 'Switch to LimeWire') + '</a> </div>');
    
  }
});
 

 


(() => {
  const track = (name, params) => {
    if (typeof window.gtag !== 'function') return;
    try {
      window.gtag('event', name, { site: location.hostname, ...params });
    } catch (error) {
      console.error('upload analytics failed', error);
    }
  };

  const measure = (files) => {
    try {
      const list = Array.from(files ?? []).flat();
      return {
        file_count: list.length,
        size_mb: Math.round(list.reduce((sum, file) => sum + (file?.size || 0), 0) / 1048576),
      };
    } catch (error) {
      return {};
    }
  };

  let startReported = false;

  const originalAddEntries = sharingBucketUpload.addEntries.bind(sharingBucketUpload);
  sharingBucketUpload.addEntries = (files, ...rest) => {
    
    if (!startReported) {
      startReported = true;
      track('upload_started', measure(files));
    }
    return originalAddEntries(files, ...rest);
  };

  const originalCanUpload = sharingBucketUpload.canUploadAllFiles.bind(sharingBucketUpload);
  sharingBucketUpload.canUploadAllFiles = (files, ...rest) => {
    const allowed = originalCanUpload(files, ...rest);
    if (!allowed) {
      track('upload_blocked_size', measure(files));
    }
    return allowed;
  };

  
  ['getSharingLink', 'getClaimLink'].forEach((method) => {
    if (typeof sharingBucketUpload[method] !== 'function') return;
    const original = sharingBucketUpload[method].bind(sharingBucketUpload);
    sharingBucketUpload[method] = (...args) => {
      track('upload_completed', {});
      return original(...args);
    };
  });

  
  window.jQuery?.(document).on('lw:modal-closed', () => {
    startReported = false;
  });
})();
